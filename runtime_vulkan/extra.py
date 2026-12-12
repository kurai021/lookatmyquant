"""Vulkan dense FP16/BF16 GEMV, block-16 RHT and NVFP4 GEMV."""
from __future__ import annotations

import subprocess
from pathlib import Path
import numpy as np

_SHADER = Path(__file__).with_name("shaders")


def _compile(name: str, force: bool = False) -> bytes:
    glsl = _SHADER / f"{name}.comp"
    spv = _SHADER / f"{name}.spv"
    if spv.exists() and not force:
        return spv.read_bytes()
    subprocess.run(["glslc", "--target-env=vulkan1.2", "-o", str(spv), str(glsl)], check=True)
    subprocess.run(["spirv-val", "--target-env", "vulkan1.4", str(spv)], check=True)
    return spv.read_bytes()


class VulkanDenseGEMV:
    def __init__(self, ctx):
        self.ctx = ctx
        self.spv = _compile("dense_gemv")
        self.pipeline = ctx.create_pipeline(self.spv, binding_count=4)

    def __call__(self, x: np.ndarray, w: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(x, np.float32)
        w = np.ascontiguousarray(w, np.float32)
        m, n = w.shape
        params = np.array([m, n, 0, 0], np.uint32)
        ctx = self.ctx
        bufs = [ctx.create_buffer(data=w.tobytes(), usage=0x20 | 0x4),
                ctx.create_buffer(data=x.tobytes(), usage=0x20 | 0x4),
                ctx.create_buffer(size=m * 4, usage=0x20 | 0x2 | 0x4),
                ctx.create_buffer(data=params.tobytes(), usage=0x20 | 0x4)]
        dset = ctx.create_descriptor_set(self.pipeline, bufs)
        ctx.dispatch(self.pipeline, dset, (m + 63) // 64)
        return np.frombuffer(ctx.read_buffer(bufs[2], m * 4), np.float32).copy()


class VulkanBlock16RHT:
    """`xr = FWHT16(x * s_blk) / 4` for n divisible by 16."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.spv = _compile("block16_rht")
        self.pipeline = ctx.create_pipeline(self.spv, binding_count=4, local_size_x=16)

    def __call__(self, x: np.ndarray, s_blk: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(x, np.float32)
        s = np.ascontiguousarray(s_blk, np.float32)
        n = x.shape[-1]
        assert n % 16 == 0 and s.shape[-1] == 16
        params = np.array([n, 0, 0, 0], np.uint32)
        ctx = self.ctx
        bufs = [ctx.create_buffer(data=x.tobytes(), usage=0x20 | 0x4),
                ctx.create_buffer(data=s.tobytes(), usage=0x20 | 0x4),
                ctx.create_buffer(size=x.nbytes, usage=0x20 | 0x2 | 0x4),
                ctx.create_buffer(data=params.tobytes(), usage=0x20 | 0x4)]
        dset = ctx.create_descriptor_set(self.pipeline, bufs)
        ctx.dispatch(self.pipeline, dset, n // 16)
        return np.frombuffer(ctx.read_buffer(bufs[2], x.nbytes), np.float32).copy()


class VulkanNVFP4GEMV:
    def __init__(self, ctx):
        self.ctx = ctx
        self.spv = _compile("nvfp4_gemv")
        self.pipeline = ctx.create_pipeline(self.spv, binding_count=7)

    def __call__(self, xr: np.ndarray, codes_u32: np.ndarray, scales_u32: np.ndarray,
                 e4m3: np.ndarray, outer: np.ndarray) -> np.ndarray:
        xr = np.ascontiguousarray(xr, np.float32)
        m = outer.shape[0]
        n = xr.shape[-1]
        params = np.array([m, n, codes_u32.shape[1], scales_u32.shape[1]], np.uint32)
        ctx = self.ctx
        bufs = [ctx.create_buffer(data=np.ascontiguousarray(codes_u32, np.uint32).tobytes(), usage=0x20 | 0x4),
                ctx.create_buffer(data=np.ascontiguousarray(scales_u32, np.uint32).tobytes(), usage=0x20 | 0x4),
                ctx.create_buffer(data=np.ascontiguousarray(e4m3, np.float32).tobytes(), usage=0x20 | 0x4),
                ctx.create_buffer(data=np.ascontiguousarray(outer, np.float32).tobytes(), usage=0x20 | 0x4),
                ctx.create_buffer(data=xr.tobytes(), usage=0x20 | 0x4),
                ctx.create_buffer(size=m * 4, usage=0x20 | 0x2 | 0x4),
                ctx.create_buffer(data=params.tobytes(), usage=0x20 | 0x4)]
        dset = ctx.create_descriptor_set(self.pipeline, bufs)
        ctx.dispatch(self.pipeline, dset, (m + 63) // 64)
        return np.frombuffer(ctx.read_buffer(bufs[5], m * 4), np.float32).copy()
