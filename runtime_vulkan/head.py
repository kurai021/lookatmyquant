"""Block-staged Vulkan LM head: reusable buffers per format, logits assembled by row index."""
from __future__ import annotations

import numpy as np
import torch

from .persistent import PersistentPackedLinear
from .extra import VulkanDenseGEMV
from .gemv import pack_lm_for_vulkan
from runtime_cuda.format_metadata import rtr_wpr


class VulkanLMHeadStaged:
    """Processes each bucket in row blocks so peak Vulkan memory stays bounded."""

    def __init__(self, ctx, head, block_rows: int = 8192):
        self.ctx = ctx
        self.V = head.V
        self.D = head.D
        self.block_rows = block_rows
        from runtime_cuda.inkling.formats import rht_in
        self.rht_in = rht_in
        self.buckets = []
        self.impls = {}
        for bk in head.buckets:
            fmt = bk["fmt"]
            rows = bk["rows"].numpy()
            s_in = bk.get("s_in")
            s_in = None if s_in is None else s_in.detach().clone().float()
            lut = bk.get("lut")
            if lut is None and fmt != "fp16":
                lut = head.luts[fmt]
            self.buckets.append((fmt, rows, bk, s_in, lut))
            if fmt == "fp16":
                continue
            if fmt not in self.impls:
                if fmt.startswith("lm"):
                    bits = int(fmt[2:])
                    wpr = self.D // 4 if bits in (8, 6) else (self.D // 8 if bits == 4 else self.D * 5 // 32)
                else:
                    wpr = rtr_wpr(self.D, fmt)
                zero_codes = np.zeros((block_rows, wpr), np.uint32)
                zero_scales = np.zeros(block_rows, np.float16)
                lut = lut.numpy() if hasattr(lut, "numpy") else np.asarray(lut, np.float32)
                self.impls[fmt] = PersistentPackedLinear(
                    ctx, fmt, zero_codes, zero_scales, lut, self.D,
                    s_in=None, s_out=None)
        self.dense_impl = None
        for fmt, rows, bk, s_in, lut in self.buckets:
            if fmt == "fp16":
                class _L: pass
                obj=_L(); obj.codes=bk["dense"]; obj.m=len(rows); obj.n=self.D
                from runtime_vulkan.integration import VulkanDenseLinear
                self.dense_impl = VulkanDenseLinear(ctx, obj)
                break
        # Phase G: one persistent engine per packed bucket (weights uploaded
        # once at construction) instead of re-staging every block per token.
        # Total staged head codes on the real checkpoint are ~0.46 GiB.
        self.bucket_impls = {}
        for idx, (fmt, rows, bk, s_in, lut) in enumerate(self.buckets):
            if fmt == "fp16":
                continue
            codes = bk["codes"].numpy()
            packed = codes if fmt.startswith("rtr") else pack_lm_for_vulkan(codes, int(fmt[2:]), self.D)
            scales = bk["scales"].numpy() if bk.get("scales") is not None \
                else np.ones(len(rows), np.float16)
            lut_np = lut.numpy() if hasattr(lut, "numpy") else np.asarray(lut, np.float32)
            from .persistent import splitk_for
            self.bucket_impls[idx] = PersistentPackedLinear(
                ctx, fmt, packed, scales, lut_np, self.D, s_in=None, s_out=None,
                splitk=splitk_for(fmt, len(rows), self.D), transposed=True)

    def __call__(self, x: torch.Tensor) -> np.ndarray:
        arr = x.detach().float().cpu().reshape(-1, self.D)
        logits = np.empty((arr.shape[0], self.V), np.float32)
        for idx, (fmt, rows, bk, s_in, lut) in enumerate(self.buckets):
            use = self.rht_in(arr, s_in.float()).numpy().astype(np.float32) if s_in is not None \
                else arr.numpy().astype(np.float32)
            codes = None
            scales = bk["scales"].numpy() if bk.get("scales") is not None else None
            lut = lut.numpy() if hasattr(lut, "numpy") else np.asarray(lut, np.float32)
            if fmt == "fp16":
                class _X:
                    dtype = torch.float32
                    def __init__(self, a): self.a = a
                    def detach(self): return self
                    def float(self): return self
                    def cpu(self): return self
                    def numpy(self): return self.a
                    def reshape(self, *sh): return _X(self.a.reshape(*sh))
                    @property
                    def shape(self): return self.a.shape
                    def to(self, *a, **k): return torch.from_numpy(self.a)
                out = self.dense_impl(_X(use), None)
                logits[:, rows] = out.numpy() if hasattr(out, "numpy") else np.asarray(out)
                continue
            bimpl = self.bucket_impls.get(idx)
            if bimpl is not None:
                logits[:, rows] = np.stack([bimpl(row) for row in use])
                continue
            impl = self.impls[fmt]
            codes = bk["codes"].numpy()
            packed = codes if fmt.startswith("rtr") else pack_lm_for_vulkan(codes, int(fmt[2:]), self.D)
            for start in range(0, len(rows), self.block_rows):
                stop = min(start + self.block_rows, len(rows))
                n = stop - start
                c = packed[start:stop]
                if c.shape[0] < self.block_rows:
                    c = np.concatenate([c, np.zeros((self.block_rows - n, c.shape[1]), c.dtype)], 0)
                s = scales[start:stop] if scales is not None else np.zeros(n, np.float16)
                if s.shape[0] < self.block_rows:
                    s = np.concatenate([s, np.zeros(self.block_rows - n, s.dtype)], 0)
                impl.update_weights(c, s, lut)
                out = np.stack([impl(row) for row in use])
                logits[:, rows[start:stop]] = out[:, :n]
        return logits
