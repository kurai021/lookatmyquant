"""Vulkan quantized KV cache with incremental writes and persistent buffers."""
from __future__ import annotations

import subprocess
from pathlib import Path
import numpy as np
import torch

_SHADER = Path(__file__).with_name("shaders") / "kv_write.comp"
_SPV = _SHADER.with_suffix(".spv")


class VulkanKVCache:
    """q8_0 cache: int8 codes + fp32 scales per 32 channels, ring slot = pos % N."""

    def __init__(self, ctx, num_layers: int, num_kv_heads: int, capacity: int, head_dim: int):
        if not _SPV.exists():
            subprocess.run(["glslc", "--target-env=vulkan1.2", "-o", str(_SPV), str(_SHADER)], check=True)
            subprocess.run(["spirv-val", "--target-env", "vulkan1.4", str(_SPV)], check=True)
        self.ctx = ctx
        self.spv = _SPV.read_bytes()
        self.pipeline = ctx.create_pipeline(self.spv, binding_count=5, local_size_x=32)
        self.L, self.KVH, self.N, self.D = num_layers, num_kv_heads, capacity, head_dim
        zero_codes = np.zeros((self.L, self.KVH, self.N, self.D), np.int32)
        zero_scales = np.zeros((self.L, self.KVH, self.N, self.D // 32), np.float32)
        self.k_codes = ctx.create_buffer(data=zero_codes.tobytes(), usage=0x20 | 0x2 | 0x4)
        self.v_codes = ctx.create_buffer(data=zero_codes.tobytes(), usage=0x20 | 0x2 | 0x4)
        self.k_scales = ctx.create_buffer(data=zero_scales.tobytes(), usage=0x20 | 0x2 | 0x4)
        self.v_scales = ctx.create_buffer(data=zero_scales.tobytes(), usage=0x20 | 0x2 | 0x4)
        # Persistent staging + descriptor sets: one pair per (layer, kv head).
        # Allocating them inside write() exhausted the 4096-set pool after ~83 steps.
        self._sets = {}
        self._staging_tokens = max(64, capacity)
        self._write_rec = None
        self._write_rec_used = False

    def grow(self, new_N: int):
        if new_N <= self.N:
            return
        oldN = self.N
        ctx = self.ctx
        nc = np.zeros((self.L, self.KVH, new_N, self.D), np.int32).nbytes
        ns = np.zeros((self.L, self.KVH, new_N, self.D // 32), np.float32).nbytes
        new = [ctx.create_buffer(size=nc, usage=0x20 | 0x2 | 0x4) for _ in range(2)] + \
              [ctx.create_buffer(size=ns, usage=0x20 | 0x2 | 0x4) for _ in range(2)]
        old = [self.k_codes, self.v_codes, self.k_scales, self.v_scales]
        rec = ctx.create_recorder(); rec.begin()
        for l in range(self.L):
            for h in range(self.KVH):
                for i in range(4):
                    per_token = self.D if i < 2 else self.D // 32
                    elem_bytes = 4
                    rec.copy(old[i], new[i], oldN * per_token * elem_bytes,
                             (l * self.KVH + h) * oldN * per_token * elem_bytes,
                             (l * self.KVH + h) * new_N * per_token * elem_bytes)
        rec.end(); rec.submit(wait=True)
        self.k_codes, self.v_codes, self.k_scales, self.v_scales = new
        self.N = new_N
        self._staging_tokens = max(self._staging_tokens, new_N)
        # Old descriptor sets point at the previous buffers; rebuild them. The
        # Vulkan runtime has no free-descriptor-set API, but grow() is rare.
        self._sets.clear()

    def _resources(self, layer: int, h: int, D: int):
        key = (layer, h)
        res = self._sets.get(key)
        if res is not None:
            return res
        ctx = self.ctx
        cap = self._staging_tokens
        kbuf = ctx.create_buffer(size=cap * D * 4, usage=0x20 | 0x4)
        vbuf = ctx.create_buffer(size=cap * D * 4, usage=0x20 | 0x4)
        pbuf = ctx.create_buffer(size=cap * 4, usage=0x20 | 0x4)
        gbuf = ctx.create_buffer(size=8 * 4, usage=0x20 | 0x4)
        kset = ctx.create_descriptor_set(self.pipeline,
                                         [kbuf, pbuf, self.k_codes, self.k_scales, gbuf])
        vset = ctx.create_descriptor_set(self.pipeline,
                                         [vbuf, pbuf, self.v_codes, self.v_scales, gbuf])
        res = (kbuf, vbuf, pbuf, gbuf, kset, vset)
        self._sets[key] = res
        return res

    def write(self, layer: int, k_new, v_new, positions):
        k = np.ascontiguousarray(k_new.detach().float().numpy() if hasattr(k_new, "detach") else k_new, np.float32)
        v = np.ascontiguousarray(v_new.detach().float().numpy() if hasattr(v_new, "detach") else v_new, np.float32)
        pos = np.asarray(positions, np.uint32).reshape(-1)
        T, D = k.shape[-2], k.shape[-1]
        KVH = k.shape[1] if k.ndim == 4 else 1
        if k.ndim == 3:
            k = k[None]; v = v[None]
        ctx = self.ctx
        if T > self._staging_tokens:
            # Longer prefill than anticipated: recreate sets with a larger staging buffer.
            self._staging_tokens = T
            self._sets.clear()
        # Phase J §4: all heads' K+V writes in ONE submission (was 2 submits/head).
        if self._write_rec is None:
            self._write_rec = ctx.create_recorder()
        if self._write_rec_used:
            self._write_rec.reset()
        self._write_rec_used = True
        rec = self._write_rec
        rec.begin()
        for h in range(KVH):
            kbuf, vbuf, pbuf, gbuf, kset, vset = self._resources(layer, h, D)
            params = np.array([T, self.N, D, KVH, layer, h, 0, 0], np.uint32)
            ctx.write_buffer(kbuf, np.ascontiguousarray(k[0, h]))
            ctx.write_buffer(vbuf, np.ascontiguousarray(v[0, h]))
            ctx.write_buffer(pbuf, pos)
            ctx.write_buffer(gbuf, params)
            rec.dispatch(self.pipeline, kset, T, D // 32, 1)
            rec.dispatch(self.pipeline, vset, T, D // 32, 1)
        rec.end()
        rec.submit(wait=True)

    def read_buffers(self):
        return self.k_codes, self.v_codes, self.k_scales, self.v_scales

    def read_numpy(self):
        shape = (self.L, self.KVH, self.N, self.D)
        sc = (self.L, self.KVH, self.N, self.D // 32)
        return (np.frombuffer(self.ctx.read_buffer(self.k_codes), np.int32).reshape(shape),
                np.frombuffer(self.ctx.read_buffer(self.v_codes), np.int32).reshape(shape),
                np.frombuffer(self.ctx.read_buffer(self.k_scales), np.float32).reshape(sc),
                np.frombuffer(self.ctx.read_buffer(self.v_scales), np.float32).reshape(sc))
