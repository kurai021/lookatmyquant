"""Bridge real Qwen4 model linears to Vulkan while keeping the original control flow."""
from __future__ import annotations

from collections.abc import Iterable
import numpy as np
import torch

from runtime_cuda.qwen4.model import PackedQwen4Linear, PackedQwen4MoE, FusedPackedStage
from .vkcore import VulkanContext
from .persistent import PersistentPackedLinear
from .extra import VulkanDenseGEMV, VulkanBlock16RHT, VulkanNVFP4GEMV


from runtime_cuda.qwen4.model import PackedQwen4LMHead

_ORIG_LINEAR_CALL = PackedQwen4Linear.__call__
_ORIG_HEAD_CALL = PackedQwen4LMHead.__call__
_ORIG_MOE_RUN = PackedQwen4MoE._run_one_expert
_ORIG_MOE_CALL = PackedQwen4MoE.__call__
_ORIG_FUSED_CALL = FusedPackedStage.__call__
_REGISTRY: dict[int, object] = {}
_HEAD_REGISTRY: dict[int, object] = {}
_MOE_REGISTRY: dict[int, object] = {}
_FUSED_REGISTRY: dict[int, object] = {}
_PATCHED = False
_HEAD_PATCHED = False
_MOE_PATCHED = False
_FUSED_PATCHED = False


def _install_patch():
    global _PATCHED
    if _PATCHED:
        return
    def _call(self, x):
        impl = _REGISTRY.get(id(self))
        if impl is None:
            return _ORIG_LINEAR_CALL(self, x)
        return impl(self, x)
    PackedQwen4Linear.__call__ = _call
    _PATCHED = True


def _uninstall_patch():
    global _PATCHED, _HEAD_PATCHED
    if _PATCHED:
        PackedQwen4Linear.__call__ = _ORIG_LINEAR_CALL
        _PATCHED = False
    if _HEAD_PATCHED:
        PackedQwen4LMHead.__call__ = _ORIG_HEAD_CALL
        _HEAD_PATCHED = False


def _install_moe_patch():
    global _MOE_PATCHED
    if _MOE_PATCHED:
        return
    def _run(self, e, x_e, xr_gu):
        impl = _MOE_REGISTRY.get(id(self))
        if impl is None:
            return _ORIG_MOE_RUN(self, e, x_e, xr_gu)
        return impl.run_one_expert(e, x_e, xr_gu)
    def _call(self, hidden):
        impl = _MOE_REGISTRY.get(id(self))
        if impl is None:
            return _ORIG_MOE_CALL(self, hidden)
        out = impl.call_batched(hidden)
        return _ORIG_MOE_CALL(self, hidden) if out is None else out
    PackedQwen4MoE._run_one_expert = _run
    PackedQwen4MoE.__call__ = _call
    _MOE_PATCHED = True


def _uninstall_moe_patch():
    global _MOE_PATCHED
    if _MOE_PATCHED:
        PackedQwen4MoE._run_one_expert = _ORIG_MOE_RUN
        PackedQwen4MoE.__call__ = _ORIG_MOE_CALL
        _MOE_PATCHED = False


def _run_fused_batched(ent, x):
    """One submission for all linears of a FusedPackedStage at T=1 (Phase H)."""
    entries, rec = ent["entries"], ent["rec"]
    orig = x.shape[:-1]
    n0 = entries[0][1].n
    if x.reshape(-1, n0).shape[0] != 1:
        return None
    if ent["used"]:
        rec.reset()
    ent["used"] = True
    rec.begin()
    prepared = []
    for L, impl in entries:
        arr = x.detach().float().cpu()
        if impl.cpu_rotation and impl.s_in is not None:
            arr = impl.rht_in(arr.reshape(-1, impl.n), impl.s_in.float())
        row = arr.numpy().reshape(-1, impl.n).astype(np.float32)[0]
        impl.impl.stage_input(row)
        impl.impl.record_into(rec)
        prepared.append((L, impl))
    rec.barrier()  # shader writes -> host reads below
    rec.end()
    rec.submit(wait=True)
    outs = []
    for L, impl in prepared:
        y = impl.impl.read_output()[:L.m]
        out = torch.from_numpy(np.array(y, copy=True).reshape(1, L.m)).float()
        if impl.cpu_rotation and impl.s_out is not None:
            out = impl.rht_out(out.reshape(-1, L.m), impl.s_out.float()).reshape(*orig, L.m)
        else:
            out = out.reshape(*orig, L.m)
        outs.append(L._post(out.to(x.dtype), x))
    return outs


def _install_fused_patch():
    global _FUSED_PATCHED
    if _FUSED_PATCHED:
        return
    def _call(self, x):
        ent = _FUSED_REGISTRY.get(id(self))
        if ent is None:
            return _ORIG_FUSED_CALL(self, x)
        out = _run_fused_batched(ent, x)
        return _ORIG_FUSED_CALL(self, x) if out is None else out
    FusedPackedStage.__call__ = _call
    _FUSED_PATCHED = True


def _uninstall_fused_patch():
    global _FUSED_PATCHED
    if _FUSED_PATCHED:
        FusedPackedStage.__call__ = _ORIG_FUSED_CALL
        _FUSED_PATCHED = False


def _walk_stages(obj, seen, out):
    if id(obj) in seen:
        return
    seen.add(id(obj))
    if isinstance(obj, FusedPackedStage):
        out.append(obj)
        return
    d = getattr(obj, "__dict__", None)
    if isinstance(d, dict):
        for v in d.values():
            if hasattr(v, "__dict__") or isinstance(v, (list, tuple)):
                _walk_stages(v, seen, out)
    if isinstance(obj, (list, tuple)):
        for v in obj:
            _walk_stages(v, seen, out)


def _install_head_patch():
    global _HEAD_PATCHED
    if _HEAD_PATCHED:
        return
    def _call(self, x):
        impl = _HEAD_REGISTRY.get(id(self))
        if impl is None:
            return _ORIG_HEAD_CALL(self, x)
        return torch.from_numpy(impl(x).reshape(x.shape[:-1] + (self.V,))).to(torch.float32)
    PackedQwen4LMHead.__call__ = _call
    _HEAD_PATCHED = True


def _walk(obj, seen):
    if id(obj) in seen:
        return []
    seen.add(id(obj))
    out = []
    d = getattr(obj, "__dict__", None)
    if isinstance(d, dict):
        for v in d.values():
            if isinstance(v, PackedQwen4Linear):
                out.append(v)
            elif hasattr(v, "__dict__") or isinstance(v, (list, tuple)):
                out.extend(_walk(v, seen))
    if isinstance(obj, (list, tuple)):
        for v in obj:
            out.extend(_walk(v, seen))
    return out


class VulkanNVFP4Linear:
    """Packed linear for `nvfp4r` using Vulkan block-16 RHT + NVFP4 GEMV."""

    def __init__(self, ctx: VulkanContext, L: PackedQwen4Linear):
        self.ctx = ctx
        self.fmt = L.fmt
        self.n = L.n
        self.m = L.m
        self.codes = np.ascontiguousarray(L.codes.numpy(), np.uint32)
        self.scales = np.ascontiguousarray(L.block_scales.numpy(), np.uint32)
        self.outer = np.ascontiguousarray(L.outer.reshape(-1).numpy(), np.float32)
        if self.outer.shape[0] == 1:
            self.outer = np.repeat(self.outer, self.m)
        self.s_blk = np.ascontiguousarray(L.s_blk.numpy(), np.float32)
        self.e4m3 = __import__("runtime_cuda.format_metadata", fromlist=["e4m3_table_np"]).e4m3_table_np().astype(np.float32)
        self.rht = VulkanBlock16RHT(ctx)
        self.gemv = VulkanNVFP4GEMV(ctx)

    def __call__(self, x: torch.Tensor, owner: PackedQwen4Linear) -> torch.Tensor:
        arr = x.detach().float().cpu().numpy().reshape(-1, self.n).astype(np.float32)
        outs = []
        for row in arr:
            xr = self.rht(row, self.s_blk)
            y = self.gemv(xr, self.codes, self.scales, self.e4m3, self.outer)
            outs.append(y)
        return torch.from_numpy(np.stack(outs).reshape(*x.shape[:-1], self.m)).to(x.dtype)


class VulkanDenseLinear:
    """Persistent dense linear: buffers, descriptor and command buffer created once."""

    def __init__(self, ctx, L):
        self.ctx = ctx
        self.engine = VulkanDenseGEMV(ctx)
        self.w = np.ascontiguousarray(L.codes.float().numpy(), np.float32)
        self.m, self.n = self.w.shape
        self.wbuf = ctx.create_buffer(data=self.w.tobytes(), usage=0x20 | 0x4)
        self.xbuf = ctx.create_buffer(size=self.n * 4, usage=0x20 | 0x4)
        self.ybuf = ctx.create_buffer(size=self.m * 4, usage=0x20 | 0x2 | 0x4)
        self.pbuf = ctx.create_buffer(data=np.array([self.m, self.n, 0, 0], np.uint32).tobytes(),
                                      usage=0x20 | 0x4)
        self.dset = ctx.create_descriptor_set(self.engine.pipeline,
                                              [self.wbuf, self.xbuf, self.ybuf, self.pbuf])
        self.rec = ctx.create_recorder()
        self.rec.begin()
        self.rec.dispatch(self.engine.pipeline, self.dset, (self.m + 63) // 64)
        self.rec.end()

    def __call__(self, x, owner):
        arr = x.detach().float().cpu().numpy().reshape(-1, self.n).astype(np.float32)
        outs = []
        for row in arr:
            self.ctx.write_buffer(self.xbuf, row.tobytes())
            self.rec.submit(wait=True)
            outs.append(np.frombuffer(self.ctx.read_buffer(self.ybuf, self.m * 4), np.float32).copy())
        return torch.from_numpy(np.stack(outs).reshape(*x.shape[:-1], self.m)).to(x.dtype)


_ENGINE_CACHE: dict[tuple, object] = {}


class VulkanPackedLinearImpl:
    """Shared staged engine per (context, format, n): no buffer per linear."""

    def __init__(self, ctx, L, cpu_rotation: bool = True, max_rows: int = 8192,
                 persistent_weights: bool = False):
        from runtime_cuda.inkling.formats import rht_in, rht_out
        from runtime_cuda.format_metadata import rtr_wpr
        from runtime_vulkan.gemv import pack_lm_for_vulkan
        self.ctx = ctx
        self.fmt = L.fmt
        self.n = L.n
        self.m = L.m
        self.cpu_rotation = cpu_rotation
        self.rht_in = rht_in
        self.rht_out = rht_out
        self.s_in = None if L.s_in is None else L.s_in.detach().clone().float()
        self.s_out = None if L.s_out is None else L.s_out.detach().clone().float()
        codes = L.codes.numpy()
        if L.fmt.startswith("lm") and L.fmt[2:].isdigit():
            codes = pack_lm_for_vulkan(codes, int(L.fmt[2:]), L.n)
        wpr = codes.shape[1]
        self.packed_codes = np.ascontiguousarray(codes, np.uint32)
        self.scales = np.ascontiguousarray(L.scales.numpy() if L.scales is not None
                                           else np.ones(L.m, np.float16), np.float16)
        self.lut = np.ascontiguousarray(L.lut.numpy() if L.lut is not None
                                        else np.zeros(1, np.float32), np.float32)
        self._own = persistent_weights
        if persistent_weights:
            # Phase G: weights uploaded once; no per-token staging copy. Viable
            # in heap terms now that lm codes are truly bit-packed.
            # Phase H: rotations on GPU (same submission) when FWHT-valid.
            from .persistent import splitk_for
            def _fwht_ok(v):
                return 0 < v <= 4096 and (v & (v - 1)) == 0
            gpu_rot = ((self.s_in is None or _fwht_ok(L.n))
                       and (self.s_out is None or _fwht_ok(L.m)))
            if gpu_rot:
                self.cpu_rotation = False
            self.impl = PersistentPackedLinear(
                ctx, L.fmt, self.packed_codes, self.scales, self.lut, L.n,
                s_in=(self.s_in.numpy() if gpu_rot and self.s_in is not None else None),
                s_out=(self.s_out.numpy() if gpu_rot and self.s_out is not None else None),
                splitk=splitk_for(L.fmt, L.m, L.n), transposed=True)
        else:
            key = (id(ctx), L.fmt, L.n, wpr)
            impl = _ENGINE_CACHE.get(key)
            if impl is None:
                zeros_c = np.zeros((max_rows, wpr), np.uint32)
                zeros_s = np.zeros(max_rows, np.float16)
                zeros_l = np.zeros(4096, np.float32)
                impl = PersistentPackedLinear(ctx, L.fmt, zeros_c, zeros_s, zeros_l, L.n,
                                              s_in=None, s_out=None)
                _ENGINE_CACHE[key] = impl
            self.impl = impl

    def __call__(self, L, x):
        if not self._own:
            self.impl.update_weights(self.packed_codes, self.scales, self.lut)
        arr = x.detach().float().cpu()
        if self.cpu_rotation and self.s_in is not None:
            arr = self.rht_in(arr.reshape(-1, self.n), self.s_in.float())
        arr = arr.numpy().reshape(-1, self.n).astype(np.float32)
        outs = [self.impl(row)[:self.m] for row in arr]
        out = torch.from_numpy(np.stack(outs).reshape(*x.shape[:-1], self.m)).float()
        if self.cpu_rotation and self.s_out is not None:
            out = self.rht_out(out.reshape(-1, self.m), self.s_out.float()).reshape(*x.shape[:-1], self.m)
        return L._post(out.to(x.dtype), x)


class VulkanModelBridge:
    def __init__(self, model, ctx: VulkanContext | None = None, verbose: bool = True,
                 gdn_vulkan: bool = False, head_vulkan: bool = False,
                 moe_vulkan: bool = False, persistent_dense: bool = False):
        self.model = model
        self.ctx = ctx or VulkanContext()
        self.impls = []
        self.unsupported = []
        self.gdn_layers = []
        seen = set()
        for L in _walk(model, seen):
            try:
                if L.fmt == "nvfp4r":
                    impl = VulkanNVFP4Linear(self.ctx, L)
                elif L.fmt == "fp16":
                    impl = VulkanDenseLinear(self.ctx, L)
                else:
                    impl = VulkanPackedLinearImpl(self.ctx, L, persistent_weights=persistent_dense)
                self.impls.append((L, impl))
                if isinstance(impl, VulkanPackedLinearImpl):
                    _REGISTRY[id(L)] = impl.__call__
                else:
                    _REGISTRY[id(L)] = (lambda lin, x, implementation=impl: implementation(x, lin))
            except Exception as exc:  # keep model runnable; log and fall back to CPU for this linear
                self.unsupported.append((L.fmt, L.m, L.n, repr(exc)))
        _install_patch()
        if head_vulkan:
            from .head import VulkanLMHeadStaged
            _HEAD_REGISTRY[id(model.lm_head)] = VulkanLMHeadStaged(self.ctx, model.lm_head)
            _install_head_patch()
        if gdn_vulkan:
            from .gdn_flow import make_vulkan_gdn
            for layer in getattr(model, "layers", []):
                if getattr(layer, "layer_type", None) == "linear_attention":
                    layer._run_gdn = make_vulkan_gdn(self.ctx, layer)
                    self.gdn_layers.append(layer)
        self.moe_impls = []
        if moe_vulkan:
            from .moe import VulkanMoEExperts
            for layer in getattr(model, "layers", []):
                moe = getattr(layer, "mlp", None)
                if isinstance(moe, PackedQwen4MoE):
                    impl = VulkanMoEExperts(self.ctx, moe)
                    impl._orig_run = (lambda e, x, xr, m=moe: _ORIG_MOE_RUN(m, e, x, xr))
                    _MOE_REGISTRY[id(moe)] = impl
                    self.moe_impls.append((moe, impl))
            _install_moe_patch()
        self.fused_impls = []
        if persistent_dense:
            own = {id(L): impl for L, impl in self.impls
                   if isinstance(impl, VulkanPackedLinearImpl) and impl._own}
            stages: list = []
            _walk_stages(model, set(), stages)
            for stage in stages:
                entries = [(L, own[id(L)]) for L in stage.linears if id(L) in own]
                if len(entries) == len(stage.linears) and entries:
                    _FUSED_REGISTRY[id(stage)] = {
                        "entries": entries, "rec": self.ctx.create_recorder(), "used": False}
                    self.fused_impls.append(stage)
            if self.fused_impls:
                _install_fused_patch()
        if verbose:
            print(f"[vulkan-bridge] patched {len(self.impls)} linears, unsupported {len(self.unsupported)}", flush=True)
            for u in self.unsupported[:10]:
                print("  fallback:", u, flush=True)

    def restore(self):
        # Phase J §8: remove only entries owned by this bridge; class patches
        # stay installed while any other bridge still has live entries.
        for L, _ in self.impls:
            _REGISTRY.pop(id(L), None)
        for layer in self.gdn_layers:
            layer.__dict__.pop("_run_gdn", None)
        _HEAD_REGISTRY.pop(id(self.model.lm_head), None)
        for moe, _impl in getattr(self, "moe_impls", []):
            _MOE_REGISTRY.pop(id(moe), None)
        for stage in getattr(self, "fused_impls", []):
            _FUSED_REGISTRY.pop(id(stage), None)
        if not _MOE_REGISTRY:
            _uninstall_moe_patch()
        if not _FUSED_REGISTRY:
            _uninstall_fused_patch()
        if not _REGISTRY and not _HEAD_REGISTRY:
            _uninstall_patch()
