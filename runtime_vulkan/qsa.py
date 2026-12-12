"""Vulkan QSA group ranking (bit-exact tie handling vs CPU reference)."""
from __future__ import annotations

import subprocess
from pathlib import Path
import numpy as np
import torch

_SHADER = Path(__file__).with_name("shaders") / "qsa_rank.comp"
_SPV = _SHADER.with_suffix(".spv")


class VulkanQSARank:
    def __init__(self, ctx):
        if not _SPV.exists():
            subprocess.run(["glslc", "--target-env=vulkan1.2", "-o", str(_SPV), str(_SHADER)], check=True)
            subprocess.run(["spirv-val", "--target-env", "vulkan1.4", str(_SPV)], check=True)
        self.ctx = ctx
        self.spv = _SPV.read_bytes()
        self.pipeline = ctx.create_pipeline(self.spv, binding_count=5)

    def __call__(self, iq: torch.Tensor, compressed: torch.Tensor, pos_t, budget: int, gs: int):
        iq = iq.detach().float().cpu().numpy()
        cmp = compressed.detach().float().cpu().numpy()
        B, T, H, D = iq.shape
        G = cmp.shape[1]
        K = min(budget // gs, G)
        if K == 0:
            return torch.zeros((B, T, 0), dtype=torch.int32)
        pos = np.asarray(pos_t, np.uint32).reshape(-1)
        params = np.array([B, T, H, D, G, K, gs, 0], np.uint32)
        ctx = self.ctx
        bufs = [ctx.create_buffer(data=np.ascontiguousarray(iq).tobytes(), usage=0x20 | 0x4),
                ctx.create_buffer(data=np.ascontiguousarray(cmp).tobytes(), usage=0x20 | 0x4),
                ctx.create_buffer(data=pos.tobytes(), usage=0x20 | 0x4),
                ctx.create_buffer(data=params.tobytes(), usage=0x20 | 0x4),
                ctx.create_buffer(size=B * T * K * 4, usage=0x20 | 0x2 | 0x4)]
        dset = ctx.create_descriptor_set(self.pipeline, bufs)
        ctx.dispatch(self.pipeline, dset, (B * T + 63) // 64)
        out = np.frombuffer(ctx.read_buffer(bufs[4], B * T * K * 4), np.int32).reshape(B, T, K)
        return torch.from_numpy(out.copy())
