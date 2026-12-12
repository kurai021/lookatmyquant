"""Persistent-resource Vulkan packed linear: allocate once, map once, record once, submit per call."""
from __future__ import annotations

import ctypes as C
import numpy as np

from .gemv import (VulkanTrellisGEMV, VulkanLMGEMV, pack_lm_for_vulkan, compile_lm_shader,
                   compile_shader, compile_lm_splitk_shader, compile_trellis_splitk_shader,
                   compile_splitk_reduce_shader, compile_trellis_t_shader, compile_lm_t_shader)
from .rht import VulkanFWHT
from runtime_cuda.format_metadata import is_rtr_fmt, rtr_wpr, rtr_bit_offsets


def splitk_for(fmt: str, m: int, n: int) -> int:
    """Heuristic split-K factor from real-device microbenchmarks (Phase H).

    Split-K wins when rows alone underfill the device (small m) or the row
    length is large; gains saturate once ~16k threads are in flight.
    Targets ~16384 threads with per-thread chunks of at least 32 columns.
    """
    sk = max(1, min(16, 16384 // max(m, 1)))
    while sk > 1 and (n + sk - 1) // sk < 32:
        sk //= 2
    return sk


class PersistentPackedLinear:
    """T=1 packed linear with no per-call allocation, descriptor update or command recording."""

    def __init__(self, ctx, fmt: str, codes: np.ndarray, scales: np.ndarray, lut: np.ndarray,
                 n: int, s_in: np.ndarray | None = None, s_out: np.ndarray | None = None,
                 row_scale: np.ndarray | None = None, splitk: int = 1, local_size: int = 64,
                 transposed: bool = False):
        self.ctx = ctx
        self.fmt = fmt
        self.n = n
        self.m = codes.shape[0]
        self.s_in = s_in
        self.s_out = s_out
        self.row_scale = None if row_scale is None else np.ascontiguousarray(row_scale, dtype=np.float32)
        # Phase J §6: FWHT resources only when signs actually require them,
        # with explicit dimension validation (no silent unsupported shapes).
        def _fwht_ok(v):
            return 0 < v <= 4096 and (v & (v - 1)) == 0
        if self.s_in is not None and not _fwht_ok(n):
            raise ValueError(f"FWHT s_in requires power-of-two n<=4096, got n={n}")
        if self.s_out is not None and not _fwht_ok(self.m):
            raise ValueError(f"FWHT s_out requires power-of-two m<=4096, got m={self.m}")
        self.fwht = VulkanFWHT(ctx) if (self.s_in is not None or self.s_out is not None) else None
        self.splitk = int(splitk)
        self.local_size = int(local_size)
        self.transposed = bool(transposed)
        self._use_partials = self.transposed or self.splitk > 1
        if self.splitk < 1:
            raise ValueError("splitk must be >= 1")
        self.reduce_pipeline = None
        if is_rtr_fmt(fmt):
            if self.transposed:
                self.gemv_pipeline = ctx.create_pipeline(
                    compile_trellis_t_shader(self.local_size), binding_count=7,
                    local_size_x=self.local_size)
            elif self.splitk > 1:
                self.gemv_pipeline = ctx.create_pipeline(
                    compile_trellis_splitk_shader(self.local_size), binding_count=7,
                    local_size_x=self.local_size)
            else:
                self.gemv_pipeline = VulkanTrellisGEMV(ctx).pipeline
            self.codes = np.ascontiguousarray(codes, dtype=np.uint32)
            self.bit_off = np.ascontiguousarray(rtr_bit_offsets(n, __import__(
                "runtime_cuda.format_metadata", fromlist=["PERIODIC_RTR_KSEQ"]).PERIODIC_RTR_KSEQ[fmt]),
                dtype=np.uint32)
            self.gemv_bindings = 7
        elif fmt.startswith("lm") and fmt[2:].isdigit():
            bits = int(fmt[2:])
            if self.transposed:
                self.gemv_pipeline = ctx.create_pipeline(
                    compile_lm_t_shader(bits, self.local_size), binding_count=6,
                    local_size_x=self.local_size)
            elif self.splitk > 1:
                self.gemv_pipeline = ctx.create_pipeline(
                    compile_lm_splitk_shader(bits, self.local_size), binding_count=6,
                    local_size_x=self.local_size)
            else:
                self.gemv_pipeline = VulkanLMGEMV(ctx).pipelines[bits][1]
            self.codes = pack_lm_for_vulkan(codes, bits, n)
            self.bit_off = None
            self.gemv_bindings = 6
        else:
            raise ValueError(f"unsupported format {fmt}")
        if self._use_partials:
            self.reduce_pipeline = ctx.create_pipeline(
                compile_splitk_reduce_shader(self.local_size), binding_count=3,
                local_size_x=self.local_size)

        self.scales_f = np.ascontiguousarray(scales, dtype=np.float32)
        self.lut_f = np.ascontiguousarray(lut, dtype=np.float32)
        self._build()

    def _build(self):
        ctx = self.ctx
        m, n = self.m, self.n
        U = 0x20 | 0x4      # STORAGE | TRANSFER_SRC
        D = 0x20 | 0x2 | 0x4  # STORAGE | TRANSFER_DST | TRANSFER_SRC
        self.x = ctx.create_buffer(size=n * 4, usage=D)
        self.xr = ctx.create_buffer(size=n * 4, usage=D)
        self.y = ctx.create_buffer(size=m * 4, usage=D)
        self.yout = ctx.create_buffer(size=m * 4, usage=D)
        codes_data = (np.ascontiguousarray(self.codes.T).tobytes() if self.transposed
                      else self.codes.tobytes())
        self.codes_buf = ctx.create_buffer(data=codes_data, usage=U)
        self.scales_buf = ctx.create_buffer(data=self.scales_f.tobytes(), usage=U)
        self.lut_buf = ctx.create_buffer(data=self.lut_f.tobytes(), usage=U)
        self.sin_buf = (ctx.create_buffer(data=np.ascontiguousarray(self.s_in, np.float32), usage=U)
                        if self.s_in is not None else None)
        self.sout_buf = (ctx.create_buffer(data=np.ascontiguousarray(self.s_out, np.float32), usage=U)
                         if self.s_out is not None else None)
        self.chunk = (n + self.splitk - 1) // self.splitk
        if self._use_partials:
            self.partials = ctx.create_buffer(size=m * self.splitk * 4, usage=D)
            self.params_r = ctx.create_buffer(
                data=np.array([m, self.splitk, 0, 0], np.uint32).tobytes(), usage=U)
            self.params_g = ctx.create_buffer(data=np.array(
                [m, n, self.codes.shape[1], 0, self.chunk, self.splitk, 0, 0], np.uint32).tobytes(), usage=U)
        else:
            self.partials = None
            self.params_r = None
            self.params_g = ctx.create_buffer(data=np.array([m, n, self.codes.shape[1], 0], np.uint32).tobytes(), usage=U)
        self.params_in = (ctx.create_buffer(data=np.array([n, 1, 1, 0], np.uint32).tobytes(), usage=U)
                          if self.s_in is not None else None)
        self.params_out = (ctx.create_buffer(data=np.array([m, 1, 2, 0], np.uint32).tobytes(), usage=U)
                           if self.s_out is not None else None)
        out_buf = self.partials if self.partials is not None else self.y
        bufs_g = [self.codes_buf, self.scales_buf, self.lut_buf, self.xr, out_buf, self.params_g]
        if self.bit_off is not None:
            self.off_buf = ctx.create_buffer(data=self.bit_off.tobytes(), usage=U)
            bufs_g.insert(4, self.off_buf)
        self.dset_g = ctx.create_descriptor_set(self.gemv_pipeline, bufs_g)
        self.dset_r = (ctx.create_descriptor_set(self.reduce_pipeline,
                                                 [self.partials, self.y, self.params_r])
                       if self.partials is not None else None)
        self.dset_in = (ctx.create_descriptor_set(self.fwht.pipeline,
                                                  [self.x, self.sin_buf, self.xr, self.params_in])
                        if self.s_in is not None else None)
        self.dset_out = (ctx.create_descriptor_set(self.fwht.pipeline,
                                                   [self.y, self.sout_buf, self.yout, self.params_out])
                         if self.s_out is not None else None)
        self.x_ptr = ctx.map_buffer(self.x)
        self.xr_ptr = ctx.map_buffer(self.xr)
        self.final_buf = self.yout if self.s_out is not None else self.y
        self.y_ptr = ctx.map_buffer(self.final_buf)
        self.recorder = ctx.create_recorder()
        self.recorder.begin()
        if self.s_in is not None:
            self.recorder.dispatch(self.fwht.pipeline, self.dset_in, 1)
            self.recorder.barrier()
        self._record_gemv(self.recorder)
        if self.s_out is not None:
            self.recorder.barrier()
            self.recorder.dispatch(self.fwht.pipeline, self.dset_out, 1)
        self.recorder.barrier()
        self.recorder.end()

    def update_weights(self, codes: np.ndarray, scales: np.ndarray, lut: np.ndarray):
        """Replace staged weights in the already-created persistent buffers."""
        if self.transposed:
            data = np.ascontiguousarray(np.asarray(codes).T)
        else:
            data = np.ascontiguousarray(codes)
        self.ctx.write_buffer(self.codes_buf, data)
        self.ctx.write_buffer(self.scales_buf, np.ascontiguousarray(scales, np.float32))
        self.ctx.write_buffer(self.lut_buf, np.ascontiguousarray(lut, np.float32))

    def stage_input(self, x: np.ndarray):
        """Write one input row into the mapped buffers (batch-recording helper)."""
        x = np.ascontiguousarray(x, dtype=np.float32).reshape(-1)
        self.ctx.write_mapped(self.x_ptr, x.tobytes(), x.nbytes)
        if self.s_in is None:
            self.ctx.write_mapped(self.xr_ptr, x.tobytes(), x.nbytes)

    def _record_gemv(self, recorder):
        if self.partials is not None:
            ls = self.local_size
            recorder.dispatch(self.gemv_pipeline, self.dset_g,
                              (self.m * self.splitk + ls - 1) // ls)
            recorder.barrier()
            recorder.dispatch(self.reduce_pipeline, self.dset_r, (self.m + ls - 1) // ls)
        else:
            recorder.dispatch(self.gemv_pipeline, self.dset_g, (self.m + 63) // 64)

    def record_into(self, recorder):
        """Append this engine's dispatch chain to a shared recorder (Phase G batching)."""
        if self.s_in is not None:
            recorder.dispatch(self.fwht.pipeline, self.dset_in, 1)
            recorder.barrier()
        self._record_gemv(recorder)
        if self.s_out is not None:
            recorder.barrier()
            recorder.dispatch(self.fwht.pipeline, self.dset_out, 1)
        recorder.barrier()

    def read_output(self) -> np.ndarray:
        self.ctx.invalidate_obj(self.final_buf, self.m * 4)
        out = np.ctypeslib.as_array(
            C.cast(C.c_void_p(self.y_ptr), C.POINTER(C.c_float)), shape=(self.m,)).copy()
        if self.row_scale is not None:
            out = out * self.row_scale
        return out

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(x, dtype=np.float32).reshape(-1)
        self.ctx.write_mapped(self.x_ptr, x.tobytes(), x.nbytes)
        if self.s_in is None:
            self.ctx.write_mapped(self.xr_ptr, x.tobytes(), x.nbytes)
        self.recorder.submit(wait=True)
        self.ctx.invalidate_obj(self.final_buf, self.m * 4)
        out = np.ctypeslib.as_array(
            C.cast(C.c_void_p(self.y_ptr), C.POINTER(C.c_float)), shape=(self.m,)).copy()
        if self.row_scale is not None:
            out = out * self.row_scale
        return out
