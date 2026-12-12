"""Vulkan sparse QSA attention over quantized KV (single-token decode, T=1)."""
from __future__ import annotations

import subprocess
from pathlib import Path
import numpy as np

_SHADER = Path(__file__).with_name("shaders") / "qsa_attn.comp"
_SPV = _SHADER.with_suffix(".spv")


class VulkanQSAAttention:
    def __init__(self, ctx):
        if not _SPV.exists():
            subprocess.run(["glslc", "--target-env=vulkan1.2", "-o", str(_SPV), str(_SHADER)], check=True)
            subprocess.run(["spirv-val", "--target-env", "vulkan1.4", str(_SPV)], check=True)
        self.ctx = ctx
        self.spv = _SPV.read_bytes()
        self.pipeline = ctx.create_pipeline(self.spv, binding_count=8)

    def __call__(self, q, k, v, ks, vs, top_g, pos: int, gs: int, budget: int, mode_id: int = 1):
        q = np.ascontiguousarray(q.detach().float().numpy() if hasattr(q, "detach") else q, np.float32)
        H, D = q.shape
        KVH, N, _ = k.shape
        k_i = np.ascontiguousarray(k, np.int32).reshape(-1)
        v_i = np.ascontiguousarray(v, np.int32).reshape(-1)
        ks_f = np.ascontiguousarray(ks, np.float32).reshape(-1)
        vs_f = np.ascontiguousarray(vs, np.float32).reshape(-1)
        top = np.ascontiguousarray(top_g, np.int32).reshape(-1)
        K = top.size
        params = np.array([H, KVH, N, D, gs, K, pos, mode_id], np.uint32)
        ctx = self.ctx
        bufs = [ctx.create_buffer(data=q.tobytes(), usage=0x20 | 0x4),
                ctx.create_buffer(data=k_i.tobytes(), usage=0x20 | 0x4),
                ctx.create_buffer(data=v_i.tobytes(), usage=0x20 | 0x4),
                ctx.create_buffer(data=ks_f.tobytes(), usage=0x20 | 0x4),
                ctx.create_buffer(data=vs_f.tobytes(), usage=0x20 | 0x4),
                ctx.create_buffer(data=top.tobytes(), usage=0x20 | 0x4),
                ctx.create_buffer(data=params.tobytes(), usage=0x20 | 0x4),
                ctx.create_buffer(size=H * D * 4, usage=0x20 | 0x2 | 0x4)]
        dset = ctx.create_descriptor_set(self.pipeline, bufs)
        ctx.dispatch(self.pipeline, dset, 1)
        return np.frombuffer(ctx.read_buffer(bufs[7], H * D * 4), np.float32).reshape(H, D).copy()
