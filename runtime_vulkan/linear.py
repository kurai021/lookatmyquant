"""End-to-end Vulkan packed linear: host-free input/output RHT + quantized GEMV."""
from __future__ import annotations

import numpy as np

from .gemv import VulkanTrellisGEMV, VulkanLMGEMV, pack_lm_for_vulkan
from .rht import VulkanFWHT
from runtime_cuda.format_metadata import is_rtr_fmt


class VulkanPackedLinear:
    """Equivalent of `PackedQwen4Linear` for T=1 decode on the Vulkan path."""

    def __init__(self, ctx, fmt: str, codes: np.ndarray, scales: np.ndarray, lut: np.ndarray,
                 n: int, s_in: np.ndarray | None = None, s_out: np.ndarray | None = None,
                 row_scale: np.ndarray | None = None):
        self.ctx = ctx
        self.fmt = fmt
        self.n = n
        self.m = codes.shape[0]
        self.s_in = None if s_in is None else np.ascontiguousarray(s_in, dtype=np.float32)
        self.s_out = None if s_out is None else np.ascontiguousarray(s_out, dtype=np.float32)
        self.row_scale = None if row_scale is None else np.ascontiguousarray(row_scale, dtype=np.float32)
        self.fwht = VulkanFWHT(ctx)
        if is_rtr_fmt(fmt):
            self.gemv = VulkanTrellisGEMV(ctx)
            self.codes = np.ascontiguousarray(codes, dtype=np.uint32)
        elif fmt.startswith("lm") and fmt[2:].isdigit():
            bits = int(fmt[2:])
            self.gemv = VulkanLMGEMV(ctx)
            self.codes = pack_lm_for_vulkan(codes, bits, n)
        else:
            raise ValueError(f"unsupported Vulkan linear format {fmt}")
        self.scales = np.ascontiguousarray(scales, dtype=np.float32)
        self.lut = np.ascontiguousarray(lut, dtype=np.float32)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(x, dtype=np.float32)
        if x.ndim == 2 and x.shape[0] == 1:
            x = x[0]
        xr = self.fwht(x, self.s_in, 1) if self.s_in is not None else x
        y = self.gemv(xr, self.codes, self.scales, self.lut, self.fmt, self.n)
        if self.s_out is not None:
            y = self.fwht(y, self.s_out, 2)[0]
        if self.row_scale is not None:
            y = y * self.row_scale
        return y.astype(np.float32)
