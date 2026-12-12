"""Vulkan sparse QSA attention.

Phase J: the resident engine consumes the persistent Vulkan KV cache buffers
directly (layer offset in shader params), keeps QSA ranking output on the
GPU, and records rank -> barrier -> attention in one submission. The legacy
per-call `VulkanQSAAttention` remains as a test/fallback adapter over the
same streaming shader (online softmax, no fixed token capacity).
"""
from __future__ import annotations

import subprocess
from pathlib import Path
import numpy as np
import torch

from .qsa import _compile as _compile_rank

_SHADER = Path(__file__).with_name("shaders") / "qsa_attn_r.comp"
_SPV = _SHADER.with_suffix(".spv")
_RANK_SHADER = Path(__file__).with_name("shaders") / "qsa_rank.comp"
_RANK_SPV = _RANK_SHADER.with_suffix(".spv")


def _compile_attn(force: bool = False) -> bytes:
    if _SPV.exists() and not force:
        return _SPV.read_bytes()
    subprocess.run(["glslc", "--target-env=vulkan1.2", "-o", str(_SPV), str(_SHADER)], check=True)
    subprocess.run(["spirv-val", "--target-env", "vulkan1.4", str(_SPV)], check=True)
    return _SPV.read_bytes()


class VulkanQSAAttention:
    """Legacy per-call adapter (tests/diagnostics): uploads per-layer arrays."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.spv = _compile_attn()
        self.pipeline = ctx.create_pipeline(self.spv, binding_count=9)

    def __call__(self, q, k, v, ks, vs, top_g, pos: int, gs: int, budget: int, mode_id: int = 1):
        q_n = np.ascontiguousarray(q.detach().float().numpy() if hasattr(q, "detach") else q, np.float32)
        H, D = q_n.shape
        KVH, N, _ = k.shape
        k_i = np.ascontiguousarray(k, np.int32).reshape(-1)
        v_i = np.ascontiguousarray(v, np.int32).reshape(-1)
        ks_f = np.ascontiguousarray(ks, np.float32).reshape(-1)
        vs_f = np.ascontiguousarray(vs, np.float32).reshape(-1)
        top = np.ascontiguousarray(top_g, np.int32).reshape(-1)
        K = top.size
        params = np.array([1, 1, H, KVH, N, D, gs, K, 0, mode_id], np.uint32)
        ctx = self.ctx
        bufs = [ctx.create_buffer(data=q_n, usage=0x20 | 0x4),
                ctx.create_buffer(data=k_i, usage=0x20 | 0x4),
                ctx.create_buffer(data=v_i, usage=0x20 | 0x4),
                ctx.create_buffer(data=ks_f, usage=0x20 | 0x4),
                ctx.create_buffer(data=vs_f, usage=0x20 | 0x4),
                ctx.create_buffer(data=top, usage=0x20 | 0x4),
                ctx.create_buffer(data=np.array([pos], np.uint32), usage=0x20 | 0x4),
                ctx.create_buffer(data=params, usage=0x20 | 0x4),
                ctx.create_buffer(size=H * D * 4, usage=0x20 | 0x2 | 0x4)]
        dset = ctx.create_descriptor_set(self.pipeline, bufs)
        ctx.dispatch(self.pipeline, dset, (H + 63) // 64)
        return np.frombuffer(ctx.read_buffer(bufs[8], H * D * 4), np.float32).reshape(H, D).copy()


class VulkanQSAEngine:
    """Persistent resident QSA engine bound to one VulkanKVCache (Phase J §3)."""

    def __init__(self, ctx, vc):
        self.ctx = ctx
        self.vc = vc
        self.rank_pipeline = ctx.create_pipeline(_compile_rank(), binding_count=6)
        self.attn_pipeline = ctx.create_pipeline(_compile_attn(), binding_count=9)
        self._caps: dict[str, int] = {}
        self._bufs: dict[str, object] = {}
        self._rank_dset = None
        self._attn_dset = None
        self._vc_buf_key = None
        self._rec = None
        self._rec_used = False

    def _ensure(self, name: str, elems: int, usage: int):
        if elems <= self._caps.get(name, 0):
            return self._bufs[name]
        buf = self.ctx.create_buffer(size=max(elems, 1) * 4, usage=usage)
        if name in self._caps:
            self.ctx.note_scratch_resize()
        self._caps[name] = elems
        self._bufs[name] = buf
        if name in ("iq", "cmp", "pos", "used", "topg", "rank_params"):
            self._rank_dset = None
        if name in ("q", "topg", "pos", "out", "attn_params"):
            self._attn_dset = None
        return buf

    def _recorder(self):
        if self._rec is None:
            self._rec = self.ctx.create_recorder()
        if self._rec_used:
            self._rec.reset()
        self._rec_used = True
        return self._rec

    def attend(self, q, iq, compressed, pos, budget, gs, layer: int, sparse: bool):
        ctx = self.ctx
        vc = self.vc
        B, H, T, D = q.shape
        if D > 256:
            raise ValueError(f"resident QSA attention supports head_dim<=256, got {D}")
        Hi, Di = iq.shape[2], iq.shape[3]
        G = int(compressed.shape[1]) if compressed is not None else 0
        pos_arr = np.atleast_1d(np.asarray(
            pos.detach().cpu().numpy() if hasattr(pos, "detach") else pos, np.uint32)).reshape(-1)
        if pos_arr.size != T:
            pos_arr = np.arange(T, dtype=np.uint32) if pos_arr.size == 0 else pos_arr[:T]
        K = min(budget // gs, G) if sparse else 0
        if sparse:
            Kmax = K
            W = (G + 31) // 32
        else:
            lens = [min(int(p) // gs + 1, budget // gs) for p in pos_arr]
            Kmax = max(lens) if lens else 0
            W = 0
        # Persistent scratch (grow-only).
        iq_buf = cmp_buf = used_buf = None
        if sparse:
            iq_buf = self._ensure("iq", B * T * Hi * Di, 0x20 | 0x4)
            cmp_buf = self._ensure("cmp", B * G * Di, 0x20 | 0x4)
            used_buf = self._ensure("used", max(B * T * W, 1), 0x20 | 0x2 | 0x4)
        pos_buf = self._ensure("pos", T, 0x20 | 0x4)
        top_buf = self._ensure("topg", max(B * T * Kmax, 1), 0x20 | 0x2 | 0x4)
        q_buf = self._ensure("q", B * H * T * D, 0x20 | 0x4)
        out_buf = self._ensure("out", B * H * T * D, 0x20 | 0x2 | 0x4)
        rank_par = self._ensure("rank_params", 8, 0x20 | 0x4)
        attn_par = self._ensure("attn_params", 10, 0x20 | 0x4)
        # Host -> device: only current activations (never the KV cache itself).
        ctx.write_buffer(q_buf, np.ascontiguousarray(
            q.detach().float().cpu().numpy(), np.float32))
        ctx.write_buffer(pos_buf, pos_arr)
        ctx.write_buffer(attn_par, np.array(
            [B, T, H, vc.KVH, vc.N, D, gs, Kmax, layer, 1], np.uint32))
        if sparse:
            ctx.write_buffer(iq_buf, np.ascontiguousarray(
                iq.detach().float().cpu().numpy(), np.float32))
            ctx.write_buffer(cmp_buf, np.ascontiguousarray(
                compressed.detach().float().cpu().numpy(), np.float32))
            ctx.write_buffer(rank_par, np.array([B, T, Hi, Di, G, K, gs, W], np.uint32))
            if self._rank_dset is None:
                self._rank_dset = ctx.create_descriptor_set(
                    self.rank_pipeline,
                    [iq_buf, cmp_buf, pos_buf, rank_par, top_buf, used_buf])
        else:
            top = np.full((B, T, Kmax), -1, np.int32)
            for t in range(T):
                ln = min(int(pos_arr[t]) // gs + 1, budget // gs)
                if ln > 0:
                    top[:, t, :ln] = np.arange(ln, dtype=np.int32)
            ctx.write_buffer(top_buf, top.reshape(-1))
        vc_key = (id(vc.k_codes), id(vc.v_codes), id(vc.k_scales), id(vc.v_scales), vc.N)
        if self._attn_dset is None or vc_key != self._vc_buf_key:
            self._attn_dset = ctx.create_descriptor_set(
                self.attn_pipeline,
                [q_buf, vc.k_codes, vc.v_codes, vc.k_scales, vc.v_scales,
                 top_buf, pos_buf, attn_par, out_buf])
            self._vc_buf_key = vc_key
        rec = self._recorder()
        rec.begin()
        if sparse and K > 0:
            rec.dispatch(self.rank_pipeline, self._rank_dset, (B * T + 63) // 64)
            rec.barrier()
        rec.dispatch(self.attn_pipeline, self._attn_dset, (B * T * H + 63) // 64)
        rec.barrier()  # shader writes -> host read in read_buffer below
        rec.end()
        rec.submit(wait=True)
        out = ctx.read_buffer(out_buf, B * H * T * D * 4)
        arr = np.frombuffer(out, np.float32).reshape(B, H, T, D).copy()
        return torch.from_numpy(arr).to(q.dtype)
