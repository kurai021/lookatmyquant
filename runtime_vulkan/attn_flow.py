"""Bridge the real Qwen4 attention call to the resident Vulkan QSA engine.

Phase J: attention consumes the persistent Vulkan KV cache directly (no
full-cache CPU readback, no per-call K/V re-upload), cache/layer resolution
is by buffer identity (not first-registered-cache), explicit positions are
mirrored exactly, and unsupported configurations (ring/host/zv modes other
than q8) fall back to the CPU reference.
"""
from __future__ import annotations

import numpy as np
import torch

from runtime_cuda.qwen4 import attention as cpu_attention
from runtime_cuda.qwen4.model import Qwen4Cache
from .attention import VulkanQSAEngine
from .kvcache import VulkanKVCache

_ORIG_ATTEND = cpu_attention.attend
_ORIG_WRITE_KV = Qwen4Cache.write_kv
_CACHE_MAP: dict[int, VulkanKVCache] = {}
_LAST_LAYER: dict[int, int] = {}
_BUF_CACHE: dict[int, tuple[int, int]] = {}  # id(k tensor) -> (cache_id, layer_idx)
_ENGINES: dict[int, VulkanQSAEngine] = {}    # id(VulkanKVCache) -> engine
_ENABLED = False


def _engine_for(vc: VulkanKVCache) -> VulkanQSAEngine:
    key = id(vc)
    eng = _ENGINES.get(key)
    if eng is None:
        eng = VulkanQSAEngine(vc.ctx, vc)
        _ENGINES[key] = eng
    return eng


def install_attention_bridge(ctx):
    global _ENABLED
    if _ENABLED:
        return

    def write_kv(self, layer_idx, k, v, start_pos, pos=None):
        out = _ORIG_WRITE_KV(self, layer_idx, k, v, start_pos, pos)
        vc = _CACHE_MAP.get(id(self))
        if vc is not None:
            # Phase J §7: mirror the exact positions the CPU cache used.
            if pos is None:
                positions = torch.arange(start_pos, start_pos + k.shape[2]).numpy()
            else:
                positions = pos.detach().cpu().numpy() if hasattr(pos, "detach") else np.asarray(pos)
            positions = np.asarray(positions, np.uint32).reshape(-1)
            need = max(self.cap, int(positions.max()) + 1 if positions.size else 0)
            if need > vc.N:
                vc.grow(need)
            vc.write(layer_idx, k, v, positions)
            _LAST_LAYER[id(self)] = layer_idx
            if out is not None and out[0] is not None:
                _BUF_CACHE[id(out[0])] = (id(self), int(layer_idx))
        return out

    def attend(q, iq, compressed, buffers, pos, budget, gs, mode_id, host, *, end, dynamic,
               sparse, ring=None, ring_min_pos=None):
        def fallback():
            return _ORIG_ATTEND(q, iq, compressed, buffers, pos, budget, gs, mode_id, host,
                                end=end, dynamic=dynamic, sparse=sparse, ring=ring,
                                ring_min_pos=ring_min_pos)
        # Unsupported configurations keep the exact CPU semantics.
        if ring is not None or host is not None or mode_id != 1:
            return fallback()
        cache_id = layer_idx = None
        if buffers is not None and buffers[0] is not None:
            ent = _BUF_CACHE.get(id(buffers[0]))
            if ent is not None:
                cache_id, layer_idx = ent
        if cache_id is None and len(_CACHE_MAP) == 1:
            cache_id = next(iter(_CACHE_MAP))
            layer_idx = _LAST_LAYER.get(cache_id, 0)
        vc = _CACHE_MAP.get(cache_id) if cache_id is not None else None
        if vc is None or layer_idx is None:
            return fallback()
        if sparse and compressed is None:
            return fallback()
        if not sparse:
            # Dense beyond the group budget is not representable by the sparse
            # gather (selected groups + tail); keep exact CPU dense semantics.
            pos_arr = np.atleast_1d(np.asarray(
                pos.detach().cpu().numpy() if hasattr(pos, "detach") else pos)).reshape(-1)
            if pos_arr.size and int(pos_arr.max()) // gs >= budget // gs:
                return fallback()
        return _engine_for(vc).attend(q, iq, compressed, pos, budget, gs, int(layer_idx), sparse)

    cpu_attention.attend = attend
    Qwen4Cache.write_kv = write_kv
    _ENABLED = True


def bind_cache(cache, ctx, max_seq: int | None = None):
    vc = VulkanKVCache(ctx, cache.cfg.num_hidden_layers, cache.cfg.num_key_value_heads,
                       max_seq or cache.cap, cache.cfg.head_dim)
    _CACHE_MAP[id(cache)] = vc
    return vc


def remove_attention_bridge():
    global _ENABLED
    if _ENABLED:
        cpu_attention.attend = _ORIG_ATTEND
        Qwen4Cache.write_kv = _ORIG_WRITE_KV
        _CACHE_MAP.clear()
        _LAST_LAYER.clear()
        _BUF_CACHE.clear()
        _ENGINES.clear()
        _ENABLED = False
