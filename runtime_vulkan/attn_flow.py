"""Bridge the real Qwen4 attention call to Vulkan QSA ranking + sparse attention + KV cache."""
from __future__ import annotations

import numpy as np
import torch

from runtime_cuda.qwen4 import attention as cpu_attention
from runtime_cuda.qwen4.model import Qwen4Cache
from .qsa import VulkanQSARank
from .attention import VulkanQSAAttention
from .kvcache import VulkanKVCache

_ORIG_ATTEND = cpu_attention.attend
_ORIG_WRITE_KV = Qwen4Cache.write_kv
_CACHE_MAP: dict[int, VulkanKVCache] = {}
_LAST_LAYER: dict[int, int] = {}
_ENABLED = False


def install_attention_bridge(ctx):
    global _ENABLED
    if _ENABLED:
        return
    rank = VulkanQSARank(ctx)
    attn = VulkanQSAAttention(ctx)

    def write_kv(self, layer_idx, k, v, start_pos, pos=None):
        out = _ORIG_WRITE_KV(self, layer_idx, k, v, start_pos, pos)
        vc = _CACHE_MAP.get(id(self))
        if vc is not None:
            if self.cap > vc.N:
                vc.grow(self.cap)
            vc.write(layer_idx, k, v, torch.arange(start_pos, start_pos + k.shape[2]).numpy())
            _LAST_LAYER[id(self)] = layer_idx
        return out

    def attend(q, iq, compressed, buffers, pos, budget, gs, mode_id, host, *, end, dynamic,
               sparse, ring=None, ring_min_pos=None):
        cache_id = next(iter(_CACHE_MAP), None)
        vc = _CACHE_MAP.get(cache_id)
        layer_idx = _LAST_LAYER.get(cache_id, 0)
        if vc is None:
            return _ORIG_ATTEND(q, iq, compressed, buffers, pos, budget, gs, mode_id, host,
                                end=end, dynamic=dynamic, sparse=sparse, ring=ring,
                                ring_min_pos=ring_min_pos)
        B, H, T, D = q.shape
        k_codes, v_codes, k_scales, v_scales = vc.read_numpy()
        KVH = buffers[0].shape[1]
        out = np.empty((B, H, T, D), np.float32)
        for b in range(B):
            for t in range(T):
                p = int(pos[t])
                if sparse:
                    top = rank(iq[b:b+1, t:t+1], compressed[b:b+1], pos[t:t+1], budget, gs)
                    top = top[0, 0].numpy()
                else:
                    top = np.arange(min(p // gs + 1, budget // gs), dtype=np.int32)
                out[b, :, t] = attn(q[b, :, t], k_codes[layer_idx], v_codes[layer_idx],
                                     k_scales[layer_idx], v_scales[layer_idx],
                                     top, p, gs, budget, mode_id)
        return torch.from_numpy(out).to(q.dtype)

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
        _ENABLED = False
