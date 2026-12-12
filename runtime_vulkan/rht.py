"""Vulkan Walsh-Hadamard (FWHT) with optional sign pre-multiplication (`rht_in` path)."""
from __future__ import annotations

import subprocess
from pathlib import Path
import numpy as np

_SHADER_DIR = Path(__file__).with_name("shaders")
_GLSL = _SHADER_DIR / "fwht.comp"
_SPV = _SHADER_DIR / "fwht.spv"


def _compile(force: bool = False) -> bytes:
    if _SPV.exists() and not force:
        return _SPV.read_bytes()
    subprocess.run(["glslc", "--target-env=vulkan1.2", "-o", str(_SPV), str(_GLSL)], check=True)
    subprocess.run(["spirv-val", "--target-env", "vulkan1.4", str(_SPV)], check=True)
    return _SPV.read_bytes()


class VulkanFWHT:
    """Compute `y = FWHT(x * signs) / sqrt(n)` on the GPU for power-of-two n <= 4096."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.spv = _compile()
        self.pipeline = ctx.create_pipeline(self.spv, binding_count=4, local_size_x=64)

    def __call__(self, x: np.ndarray, signs: np.ndarray | None = None, signs_mode: int = 1) -> np.ndarray:
        """`signs_mode`: 0 none, 1 pre-multiply (rht_in), 2 post-multiply (rht_out)."""
        x = np.ascontiguousarray(x, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, :]
        rows, n = x.shape
        if n > 4096 or n & (n - 1):
            raise ValueError("FWHT shader supports power-of-two n <= 4096")
        if signs is None:
            signs = np.ones(n, dtype=np.float32)
        signs = np.ascontiguousarray(signs, dtype=np.float32)
        params = np.array([n, rows, signs_mode, 0], dtype=np.uint32)
        ctx = self.ctx
        bufs = [
            ctx.create_buffer(data=x.tobytes(), usage=0x20 | 0x4),
            ctx.create_buffer(data=signs.tobytes(), usage=0x20 | 0x4),
            ctx.create_buffer(size=x.nbytes, usage=0x20 | 0x2 | 0x4),
            ctx.create_buffer(data=params.tobytes(), usage=0x20 | 0x4),
        ]
        dset = ctx.create_descriptor_set(self.pipeline, bufs)
        ctx.dispatch(self.pipeline, dset, rows)
        return np.frombuffer(ctx.read_buffer(bufs[2], x.nbytes), dtype=np.float32).reshape(rows, n).copy()
