"""Vulkan row gather for dense (BF16/FP16-staged) token embedding tables."""
from __future__ import annotations

import subprocess
from pathlib import Path
import numpy as np

_SHADER = Path(__file__).with_name("shaders") / "embed_gather.comp"
_SPV = _SHADER.with_suffix(".spv")


class VulkanEmbedding:
    def __init__(self, ctx, table: np.ndarray):
        if not _SPV.exists():
            subprocess.run(["glslc", "--target-env=vulkan1.2", "-o", str(_SPV), str(_SHADER)], check=True)
            subprocess.run(["spirv-val", "--target-env", "vulkan1.4", str(_SPV)], check=True)
        self.ctx = ctx
        self.spv = _SPV.read_bytes()
        self.pipeline = ctx.create_pipeline(self.spv, binding_count=4)
        self.table = np.ascontiguousarray(table, np.float32)
        self.V, self.D = self.table.shape
        self.table_buf = ctx.create_buffer(data=self.table.tobytes(), usage=0x20 | 0x4)

    def __call__(self, token_ids: np.ndarray | list[int]) -> np.ndarray:
        ids = np.asarray(token_ids, np.uint32).reshape(-1)
        T = ids.shape[0]
        ctx = self.ctx
        id_buf = ctx.create_buffer(data=ids.tobytes(), usage=0x20 | 0x4)
        out = ctx.create_buffer(size=T * self.D * 4, usage=0x20 | 0x2 | 0x4)
        params = ctx.create_buffer(data=np.array([T, self.D, 0, 0], np.uint32).tobytes(), usage=0x20 | 0x4)
        dset = ctx.create_descriptor_set(self.pipeline, [id_buf, self.table_buf, out, params])
        ctx.dispatch(self.pipeline, dset, (T * self.D + 63) // 64)
        return np.frombuffer(ctx.read_buffer(out, T * self.D * 4), np.float32).reshape(T, self.D).copy()
