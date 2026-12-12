"""Vulkan packed-trellis GEMV: decode 12-bit states and dot with a pre-rotated activation."""
from __future__ import annotations

import ctypes as C
import subprocess
from pathlib import Path

import numpy as np

from runtime_cuda.format_metadata import PERIODIC_RTR_KSEQ, rtr_bit_offsets, rtr_wpr

_SHADER_DIR = Path(__file__).with_name("shaders")
_GLSL = _SHADER_DIR / "trellis_gemv.comp"
_SPV = _SHADER_DIR / "trellis_gemv.spv"
_LM_GLSL = _SHADER_DIR / "lm_gemv.comp"


def compile_shader(force: bool = False) -> bytes:
    """Compile GLSL with glslc (max Vulkan 1.2 target) and validate for Vulkan 1.4."""
    if _SPV.exists() and not force:
        return _SPV.read_bytes()
    subprocess.run(["glslc", "--target-env=vulkan1.2", "-o", str(_SPV), str(_GLSL)], check=True)
    subprocess.run(["spirv-val", "--target-env", "vulkan1.4", str(_SPV)], check=True)
    return _SPV.read_bytes()


class VulkanTrellisGEMV:
    """Compute `y[m] = sum_j lut[state(codes[m],j)] * scale[m] * x_rot[j]`.

    Input rotation is expected to have been applied on the host (`rht_in` / `fwht_pow2_np`).
    Output rotation, if any, is applied by the caller to the returned float32 vector.
    """

    def __init__(self, ctx):
        self.ctx = ctx
        self.spv = compile_shader()
        self.pipeline = ctx.create_pipeline(self.spv, binding_count=7, local_size_x=64)

    def __call__(self, x_rot: np.ndarray, codes: np.ndarray, scales: np.ndarray,
                 lut: np.ndarray, fmt: str, n: int, lut_offset: int = 0) -> np.ndarray:
        m, wpr = codes.shape
        if wpr != rtr_wpr(n, fmt):
            raise ValueError(f"codes width {wpr} != rtr_wpr({n},{fmt})")
        x_rot = np.ascontiguousarray(x_rot, dtype=np.float32)
        codes = np.ascontiguousarray(codes, dtype=np.uint32)
        scales_f = np.ascontiguousarray(scales, dtype=np.float32)
        lut_f = np.ascontiguousarray(lut, dtype=np.float32)
        offs = np.ascontiguousarray(rtr_bit_offsets(n, PERIODIC_RTR_KSEQ[fmt]), dtype=np.uint32)
        params = np.array([m, n, wpr, lut_offset], dtype=np.uint32)
        ctx = self.ctx
        bufs = [
            ctx.create_buffer(data=codes.tobytes(), usage=0x20 | 0x4),
            ctx.create_buffer(data=scales_f.tobytes(), usage=0x20 | 0x4),
            ctx.create_buffer(data=lut_f.tobytes(), usage=0x20 | 0x4),
            ctx.create_buffer(data=x_rot.tobytes(), usage=0x20 | 0x4),
            ctx.create_buffer(data=offs.tobytes(), usage=0x20 | 0x4),
            ctx.create_buffer(size=m * 4, usage=0x20 | 0x2 | 0x4),
            ctx.create_buffer(data=params.tobytes(), usage=0x20 | 0x4),
        ]
        dset = ctx.create_descriptor_set(self.pipeline, bufs)
        ctx.dispatch(self.pipeline, dset, (m + 63) // 64)
        raw = ctx.read_buffer(bufs[5], m * 4)
        return np.frombuffer(raw, dtype=np.float32).copy()


def compile_lm_shader(bits: int, force: bool = False) -> bytes:
    spv = _SHADER_DIR / f"lm_gemv_{bits}.spv"
    if spv.exists() and not force:
        return spv.read_bytes()
    subprocess.run(["glslc", "--target-env=vulkan1.2", f"-DBITS={bits}",
                    "-o", str(spv), str(_LM_GLSL)], check=True)
    subprocess.run(["spirv-val", "--target-env", "vulkan1.4", str(spv)], check=True)
    return spv.read_bytes()


def _compile_named(comp_name: str, spv_name: str, defines=(), force: bool = False) -> bytes:
    spv = _SHADER_DIR / spv_name
    if spv.exists() and not force:
        return spv.read_bytes()
    args = ["glslc", "--target-env=vulkan1.2", *defines, "-o", str(spv),
            str(_SHADER_DIR / comp_name)]
    subprocess.run(args, check=True)
    subprocess.run(["spirv-val", "--target-env", "vulkan1.4", str(spv)], check=True)
    return spv.read_bytes()


def compile_lm_splitk_shader(bits: int, ls: int = 64, force: bool = False) -> bytes:
    return _compile_named("lm_gemv_splitk.comp", f"lm_gemv_splitk_{bits}_{ls}.spv",
                          (f"-DBITS={bits}", f"-DLS={ls}"), force)


def compile_trellis_splitk_shader(ls: int = 64, force: bool = False) -> bytes:
    return _compile_named("trellis_gemv_splitk.comp", f"trellis_gemv_splitk_{ls}.spv",
                          (f"-DLS={ls}",), force)


def compile_splitk_reduce_shader(ls: int = 64, force: bool = False) -> bytes:
    return _compile_named("splitk_reduce.comp", f"splitk_reduce_{ls}.spv",
                          (f"-DLS={ls}",), force)


def compile_trellis_t_shader(ls: int = 64, force: bool = False) -> bytes:
    return _compile_named("trellis_gemv_t.comp", f"trellis_gemv_t_{ls}.spv",
                          (f"-DLS={ls}",), force)


def compile_lm_t_shader(bits: int, ls: int = 64, force: bool = False) -> bytes:
    return _compile_named("lm_gemv_t.comp", f"lm_gemv_t_{bits}_{ls}.spv",
                          (f"-DBITS={bits}", f"-DLS={ls}"), force)


def pack_lm_for_vulkan(codes: np.ndarray, bits: int, n: int) -> np.ndarray:
    """Convert repository LM packing into the true u32 stream consumed by lm_gemv.comp.

    Phase G: packs codes at their native bit width (lm8: 4/word, lm6: 4 codes in
    the low 24 bits of a word, lm4: 8/word) instead of expanding every stored
    byte to a uint32, cutting staged weight bytes ~4x for lm6/lm8. Inputs that
    are already u32 streams of the true width pass through unchanged, so
    callers may pack once and engines may re-pack safely.
    """
    codes = np.asarray(codes)
    true_wpr = {8: n // 4, 4: n // 8, 6: n // 4, 5: n * 5 // 32}.get(bits)
    if true_wpr is None:
        raise ValueError(f"unsupported lm bits={bits}")
    if codes.dtype in (np.uint32, np.int32):
        assert codes.shape[1] == true_wpr, (codes.shape, bits, n)
        return codes.astype(np.uint32, copy=False)
    if bits == 8:
        assert codes.shape == (codes.shape[0], n)
        b = codes.reshape(codes.shape[0], n // 4, 4).astype(np.uint32)
        return b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16) | (b[..., 3] << 24)
    if bits == 4:
        assert codes.shape == (codes.shape[0], n // 2)
        b = codes.reshape(codes.shape[0], n // 8, 4).astype(np.uint32)
        return b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16) | (b[..., 3] << 24)
    if bits == 6:
        assert codes.shape == (codes.shape[0], 3 * n // 4)
        b = codes.reshape(codes.shape[0], n // 4, 3).astype(np.uint32)
        return b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16)
    # bits == 5: repository storage is a byte stream viewed as u32 words.
    assert codes.shape == (codes.shape[0], n * 5 // 8)
    b = codes.reshape(codes.shape[0], true_wpr, 4).astype(np.uint32)
    return b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16) | (b[..., 3] << 24)


class VulkanLMGEMV:
    """Vulkan GEMV for lm4/lm5/lm6/lm8 packed weights (one pipeline per bit width)."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.pipelines = {}
        for bits in (4, 5, 6, 8):
            spv = compile_lm_shader(bits)
            self.pipelines[bits] = (spv, ctx.create_pipeline(spv, binding_count=6, local_size_x=64))

    def __call__(self, x_rot: np.ndarray, codes_u32: np.ndarray, scales: np.ndarray,
                 lut: np.ndarray, fmt: str, n: int, lut_offset: int = 0) -> np.ndarray:
        bits = int(fmt[2:])
        spv, pipeline = self.pipelines[bits]
        m, codes_len = codes_u32.shape
        x_rot = np.ascontiguousarray(x_rot, dtype=np.float32)
        codes_u32 = np.ascontiguousarray(codes_u32, dtype=np.uint32)
        scales_f = np.ascontiguousarray(scales, dtype=np.float32)
        lut_f = np.ascontiguousarray(lut, dtype=np.float32)
        params = np.array([m, n, codes_len, lut_offset], dtype=np.uint32)
        ctx = self.ctx
        bufs = [
            ctx.create_buffer(data=codes_u32.tobytes(), usage=0x20 | 0x4),
            ctx.create_buffer(data=scales_f.tobytes(), usage=0x20 | 0x4),
            ctx.create_buffer(data=lut_f.tobytes(), usage=0x20 | 0x4),
            ctx.create_buffer(data=x_rot.tobytes(), usage=0x20 | 0x4),
            ctx.create_buffer(size=m * 4, usage=0x20 | 0x2 | 0x4),
            ctx.create_buffer(data=params.tobytes(), usage=0x20 | 0x4),
        ]
        dset = ctx.create_descriptor_set(pipeline, bufs)
        ctx.dispatch(pipeline, dset, (m + 63) // 64)
        return np.frombuffer(ctx.read_buffer(bufs[4], m * 4), dtype=np.float32).copy()
