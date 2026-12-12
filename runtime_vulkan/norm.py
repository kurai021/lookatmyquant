"""Vulkan RMSNorm matching runtime_cuda.qwen4.model.qwen4_rms_norm (1+weight form)."""
from __future__ import annotations

import struct
import subprocess
from pathlib import Path
import numpy as np

_SHADER = Path(__file__).with_name("shaders") / "rmsnorm.comp"
_SPV = _SHADER.with_suffix(".spv")


class VulkanRMSNorm:
    def __init__(self, ctx):
        if not _SPV.exists():
            subprocess.run(["glslc", "--target-env=vulkan1.2", "-o", str(_SPV), str(_SHADER)], check=True)
            subprocess.run(["spirv-val", "--target-env", "vulkan1.4", str(_SPV)], check=True)
        self.ctx = ctx
        self.spv = _SPV.read_bytes()
        self.pipeline = ctx.create_pipeline(self.spv, binding_count=4)

    def __call__(self, x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        x = np.ascontiguousarray(x, np.float32)
        rows, D = x.reshape(-1, x.shape[-1]).shape
        w = np.ascontiguousarray(weight, np.float32)
        eps_bits = struct.unpack("<I", struct.pack("<f", np.float32(eps)))[0]
        params = np.array([rows, D, eps_bits, D], np.uint32)
        ctx = self.ctx
        bufs = [ctx.create_buffer(data=x.tobytes(), usage=0x20 | 0x4),
                ctx.create_buffer(data=w.tobytes(), usage=0x20 | 0x4),
                ctx.create_buffer(size=x.nbytes, usage=0x20 | 0x2 | 0x4),
                ctx.create_buffer(data=params.tobytes(), usage=0x20 | 0x4)]
        dset = ctx.create_descriptor_set(self.pipeline, bufs)
        ctx.dispatch(self.pipeline, dset, rows)
        return np.frombuffer(ctx.read_buffer(bufs[2], x.nbytes), np.float32).reshape(x.shape).copy()
