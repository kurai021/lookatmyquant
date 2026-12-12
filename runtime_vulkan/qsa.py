"""Vulkan QSA group ranking (bit-exact tie handling vs CPU reference).

Phase J §2: the used-group set is a per-query SSBO bitset (binding 5) instead
of a fixed-size local array, so any group count G works. Scratch buffers are
persistent and grow-only; the returned IDs API is unchanged for tests/fallback.
"""
from __future__ import annotations

import subprocess
from pathlib import Path
import numpy as np
import torch

_SHADER = Path(__file__).with_name("shaders") / "qsa_rank.comp"
_SPV = _SHADER.with_suffix(".spv")


def _compile(force: bool = False) -> bytes:
    if _SPV.exists() and not force:
        return _SPV.read_bytes()
    subprocess.run(["glslc", "--target-env=vulkan1.2", "-o", str(_SPV), str(_SHADER)], check=True)
    subprocess.run(["spirv-val", "--target-env", "vulkan1.4", str(_SPV)], check=True)
    return _SPV.read_bytes()


class VulkanQSARank:
    def __init__(self, ctx):
        self.ctx = ctx
        self.spv = _compile()
        self.pipeline = ctx.create_pipeline(self.spv, binding_count=6)
        self._caps: dict[str, int] = {}
        self._bufs: dict[str, object] = {}
        self._dset = None

    def _ensure(self, name: str, elems: int, usage: int):
        if elems <= self._caps.get(name, 0):
            return self._bufs[name]
        buf = self.ctx.create_buffer(size=max(elems, 1) * 4, usage=usage)
        if name in self._caps:
            self.ctx.note_scratch_resize()
        self._caps[name] = elems
        self._bufs[name] = buf
        self._dset = None
        return buf

    def __call__(self, iq: torch.Tensor, compressed: torch.Tensor, pos_t, budget: int, gs: int):
        iq_n = np.ascontiguousarray(iq.detach().float().cpu().numpy(), np.float32)
        cmp_n = np.ascontiguousarray(compressed.detach().float().cpu().numpy(), np.float32)
        B, T, H, D = iq_n.shape
        G = cmp_n.shape[1]
        K = min(budget // gs, G)
        if K == 0:
            return torch.zeros((B, T, 0), dtype=torch.int32)
        W = (G + 31) // 32
        pos = np.asarray(pos_t, np.uint32).reshape(-1)
        ctx = self.ctx
        iq_buf = self._ensure("iq", B * T * H * D, 0x20 | 0x4)
        cmp_buf = self._ensure("cmp", B * G * D, 0x20 | 0x4)
        pos_buf = self._ensure("pos", T, 0x20 | 0x4)
        top_buf = self._ensure("topg", B * T * K, 0x20 | 0x2 | 0x4)
        used_buf = self._ensure("used", B * T * W, 0x20 | 0x2 | 0x4)
        par_buf = self._ensure("params", 8, 0x20 | 0x4)
        ctx.write_buffer(iq_buf, iq_n)
        ctx.write_buffer(cmp_buf, cmp_n)
        ctx.write_buffer(pos_buf, pos)
        ctx.write_buffer(par_buf, np.array([B, T, H, D, G, K, gs, W], np.uint32))
        if self._dset is None:
            self._dset = ctx.create_descriptor_set(
                self.pipeline, [iq_buf, cmp_buf, pos_buf, par_buf, top_buf, used_buf])
        ctx.dispatch(self.pipeline, self._dset, (B * T + 63) // 64)
        out = np.frombuffer(ctx.read_buffer(top_buf, B * T * K * 4), np.int32).reshape(B, T, K)
        return torch.from_numpy(out.copy())
