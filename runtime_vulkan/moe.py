"""Vulkan expert/MoE path: hot expert side + shared expert + weighted reduction."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .linear import VulkanPackedLinear
from .persistent import PersistentPackedLinear
from runtime_cuda.format_metadata import is_rtr_fmt, rtr_wpr


class VulkanExpert:
    """One resident Qwen4 expert: gate/up projection, SwiGLU, down projection."""

    def __init__(self, ctx, gu: VulkanPackedLinear, dn: VulkanPackedLinear, inter: int):
        self.gu = gu
        self.dn = dn
        self.inter = inter

    def __call__(self, x: np.ndarray) -> np.ndarray:
        gu = self.gu(x)
        gate, up = gu[:self.inter], gu[self.inter:]
        mid = (gate / (1.0 + np.exp(-gate))) * up
        return self.dn(mid)


class VulkanMoE:
    """CPU router + Vulkan expert sides + CPU weighted reduction (T=1 decode)."""

    def __init__(self, ctx, experts: dict[int, VulkanExpert], router_w: np.ndarray,
                 shared: VulkanExpert | None = None, top_k: int = 8,
                 shared_gate_w: np.ndarray | None = None):
        self.ctx = ctx
        self.experts = experts
        self.router_w = np.ascontiguousarray(router_w, dtype=np.float32)
        self.shared = shared
        self.top_k = top_k
        self.shared_gate_w = shared_gate_w

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(x, dtype=np.float32).reshape(-1)
        logits = self.router_w @ x
        idx = np.argsort(-logits)[:self.top_k]
        selected = logits[idx]
        w = np.exp(selected - selected.max())
        w /= w.sum()
        out = np.zeros_like(self.router_w[0], dtype=np.float32)
        for e, weight in zip(idx, w):
            expert = self.experts.get(int(e))
            if expert is None:
                raise KeyError(f"expert {e} is not resident in this Vulkan MoE")
            out += weight * expert(x)
        if self.shared is not None:
            gate = float(np.dot(self.shared_gate_w, x)) if self.shared_gate_w is not None else 1.0
            out += (1.0 / (1.0 + np.exp(-gate))) * self.shared(x)
        return out


_EXPERT_ENGINE_CACHE: dict[tuple, PersistentPackedLinear] = {}
_LANE_ENGINE_CACHE: dict[tuple, PersistentPackedLinear] = {}


def _expert_engine(ctx, fmt: str, m: int, n: int) -> PersistentPackedLinear:
    """Shared staged trellis engine for one (fmt, m, n) expert matrix shape."""
    key = (id(ctx), fmt, m, n)
    eng = _EXPERT_ENGINE_CACHE.get(key)
    if eng is None:
        wpr = rtr_wpr(n, fmt)
        from .persistent import splitk_for
        eng = PersistentPackedLinear(
            ctx, fmt, np.zeros((m, wpr), np.uint32), np.zeros(m, np.float16),
            np.zeros(4096, np.float32), n, s_in=None, s_out=None,
            splitk=splitk_for(fmt, m, n))
        _EXPERT_ENGINE_CACHE[key] = eng
    return eng


class VulkanMoEExperts:
    """Vulkan routed-expert GEMVs for one PackedQwen4MoE (Phase G).

    Replicates PackedQwen4MoE._run_one_expert for rtr* experts (hot slabs and
    cold blobs) with the GEMVs on Vulkan; rotations stay on CPU exactly as in
    the dense bridge. Non-rtr formats fall back to the original CPU method.
    """

    def __init__(self, ctx, moe):
        self.ctx = ctx
        self.moe = moe
        self._lut_cache: dict[tuple, np.ndarray] = {}
        self._orig_run = None  # bound by the integration patch installer
        self._lanes: dict[tuple, PersistentPackedLinear] = {}
        self._rec = None
        self._rec_used = False

    def _lut(self, side: str, fmt: str) -> np.ndarray:
        key = (side, fmt)
        v = self._lut_cache.get(key)
        if v is None:
            lut = self.moe.gu_luts[fmt] if side == "gu" else self.moe.dn_luts[fmt]
            v = np.ascontiguousarray(lut.detach().cpu().float().numpy(), np.float32)
            self._lut_cache[key] = v
        return v

    def _gemv(self, fmt: str, m: int, n: int, x_rows: np.ndarray,
              codes_u32: np.ndarray, scales: np.ndarray, lut: np.ndarray) -> np.ndarray:
        eng = _expert_engine(self.ctx, fmt, m, n)
        eng.update_weights(codes_u32, scales, lut)
        return np.stack([eng(row) for row in x_rows])

    def _expert_weights(self, e: int, raw=None):
        """Resolve (codes, scales, luts, signs) for one routed expert, or None if non-rtr."""
        from runtime_cuda.qwen4.codec import ID_TO_FMT, unpack_signs_np
        moe = self.moe
        gf = ID_TO_FMT[int(moe.gu_fmt[e])]
        df = ID_TO_FMT[int(moe.dn_fmt[e])]
        if not (is_rtr_fmt(gf) and is_rtr_fmt(df)):
            return None
        g_sl = int(moe.gu_slot[e])
        d_sl = int(moe.dn_slot[e])
        H, I = moe.H, moe.I
        if g_sl >= 0:
            gs = moe.gu_slabs[gf]
            ds = moe.dn_slabs[df]
            gu_codes = gs["codes"][g_sl].numpy().view(np.uint32)
            gu_scales = gs["scales"][g_sl].numpy()
            gu_sout = gs["s_out"][g_sl] if "s_out" in gs else None
            dn_codes = ds["codes"][d_sl].numpy().view(np.uint32)
            dn_scales = ds["scales"][d_sl].numpy()
            dn_sin = ds["s_in"][d_sl] if "s_in" in ds else None
            dn_sout = ds["s_out"][d_sl] if "s_out" in ds else None
        else:
            if raw is None:
                raw = moe.cold_store.get_expert_raw(moe.layer_idx, e)
            gu_d, dn_d = raw["gu"], raw["dn"]
            gu_codes = np.asarray(gu_d["codes"]).view(np.uint32)
            gu_scales = gu_d["scales"]
            gu_sout = moe._output_signs("gu", gf, gu_d.get("s_out_bits"), 2 * I)
            dn_codes = np.asarray(dn_d["codes"]).view(np.uint32)
            dn_scales = dn_d["scales"]
            dn_sin = torch.from_numpy(unpack_signs_np(dn_d["s_in_bits"], I)).float()
            dn_sout = moe._output_signs("dn", df, dn_d.get("s_out_bits"), H)
        return (gf, df, gu_codes, gu_scales, self._lut("gu", gf), gu_sout,
                dn_codes, dn_scales, self._lut("dn", df), dn_sin, dn_sout)

    def run_one_expert(self, e: int, x_e: torch.Tensor, xr_gu: torch.Tensor) -> torch.Tensor:
        from runtime_cuda.qwen4.model import _fast_rht_in, _fast_rht_out
        w = self._expert_weights(e)
        if w is None:
            return self._orig_run(e, x_e, xr_gu)
        (gf, df, gu_codes, gu_scales, gu_lut, gu_sout,
         dn_codes, dn_scales, dn_lut, dn_sin, dn_sout) = w
        H, I = self.moe.H, self.moe.I
        xr = xr_gu.detach().float().cpu().numpy().reshape(-1, H).astype(np.float32)
        gu_y = torch.from_numpy(self._gemv(gf, 2 * I, H, xr, gu_codes, gu_scales, gu_lut))
        if gu_sout is not None:
            gu_y = _fast_rht_out(gu_y, gu_sout.float())
        gate, up = gu_y.chunk(2, dim=-1)
        mid = F.silu(gate) * up
        if dn_sin is not None:
            mid = _fast_rht_in(mid, dn_sin.float())
        dn_y = torch.from_numpy(self._gemv(df, H, I, mid.numpy().astype(np.float32),
                                           dn_codes, dn_scales, dn_lut))
        if dn_sout is not None:
            dn_y = _fast_rht_out(dn_y, dn_sout.float())
        return dn_y.to(x_e.dtype)

    def _lane_engine(self, side: str, fmt: str, lane: int) -> PersistentPackedLinear:
        # Global cache across layers: at most 8 lanes x formats engines total.
        # (A per-layer cache multiplied engines by 40 and exhausted the heap.)
        moe = self.moe
        m, n = (2 * moe.I, moe.H) if side == "gu" else (moe.H, moe.I)
        key = (id(self.ctx), side, fmt, lane)
        eng = _LANE_ENGINE_CACHE.get(key)
        if eng is None:
            from .persistent import splitk_for
            eng = PersistentPackedLinear(
                self.ctx, fmt, np.zeros((m, rtr_wpr(n, fmt)), np.uint32),
                np.zeros(m, np.float16), np.zeros(4096, np.float32), n,
                s_in=None, s_out=None,
                splitk=splitk_for(fmt, m, n),
                transposed=(side == "gu"))
            _LANE_ENGINE_CACHE[key] = eng
        return eng

    def _batch_recorder(self):
        if self._rec is None:
            self._rec = self.ctx.create_recorder()
        if self._rec_used:
            self._rec.reset()
        self._rec_used = True
        return self._rec

    @staticmethod
    def _apply_signs(rows: torch.Tensor, signs_list, fn) -> torch.Tensor:
        idx = [i for i, s in enumerate(signs_list) if s is not None]
        if not idx:
            return rows
        sub = rows[idx].unsqueeze(1)
        signs = torch.stack([signs_list[i].float() for i in idx])
        rows[idx] = fn(sub, signs).squeeze(1)
        return rows

    def run_routed_batched(self, xr_row: np.ndarray, topk_idx, topk_w):
        """All K experts of one token: one GU submission + one DN submission (Phase H)."""
        from runtime_cuda.qwen4.model import _fast_rht_in, _fast_rht_out
        moe = self.moe
        H, I = moe.H, moe.I
        ids = [int(e) for e in topk_idx]
        infos = [self._expert_weights(e) for e in ids]
        if any(w is None for w in infos):
            return None
        rec = self._batch_recorder()
        rec.begin()
        gu_engs = []
        for lane, w in enumerate(infos):
            gf = w[0]
            eng = self._lane_engine("gu", gf, lane)
            gu_engs.append(eng)
            eng.update_weights(w[2], w[3], w[4])
            eng.stage_input(xr_row)
            eng.record_into(rec)
        rec.end()
        rec.submit(wait=True)
        gu_y = torch.from_numpy(np.stack([e.read_output() for e in gu_engs]))
        gu_y = self._apply_signs(gu_y, [w[5] for w in infos], _fast_rht_out)
        gate, up = gu_y.chunk(2, dim=-1)
        mid = F.silu(gate) * up
        mid = self._apply_signs(mid, [w[9] for w in infos], _fast_rht_in)
        rec = self._batch_recorder()
        rec.begin()
        dn_engs = []
        mid_np = mid.detach().float().cpu().numpy().astype(np.float32)
        for lane, w in enumerate(infos):
            eng = self._lane_engine("dn", w[1], lane)
            dn_engs.append(eng)
            eng.update_weights(w[6], w[7], w[8])
            eng.stage_input(mid_np[lane])
            eng.record_into(rec)
        rec.end()
        rec.submit(wait=True)
        dn_y = torch.from_numpy(np.stack([e.read_output() for e in dn_engs]))
        dn_y = self._apply_signs(dn_y, [w[10] for w in infos], _fast_rht_out)
        return (dn_y * topk_w.float().unsqueeze(-1)).sum(0)

    def call_batched(self, hidden: torch.Tensor):
        """N==1 decode path replicating PackedQwen4MoE.__call__; None => use original."""
        moe = self.moe
        B, T, H = hidden.shape
        x = hidden.reshape(-1, H)
        if int(x.shape[0]) != 1:
            return None
        from runtime_cuda.qwen4.model import _fast_rht_in
        sh_g, sh_u = moe.shared_gu_fused(x)
        sh = moe.shared_down(F.silu(sh_g) * sh_u)
        sh = torch.sigmoid(F.linear(x.float(), moe.shared_gate_w)).to(x.dtype) * sh
        logits = F.linear(x.float(), moe.router_w)
        probs = F.softmax(logits, dim=-1)
        K = moe.cfg.num_experts_per_tok
        tw, tidx = torch.topk(probs, K, dim=-1)
        if moe.cfg.norm_topk_prob:
            tw = tw / tw.sum(dim=-1, keepdim=True)
        xr_all = _fast_rht_in(x, moe.gu_s_in)
        routed = self.run_routed_batched(
            xr_all[0].detach().float().cpu().numpy().astype(np.float32), tidx[0], tw[0])
        if routed is None:
            return None
        return (routed.to(x.dtype).view(1, H) + sh).reshape(B, T, H)
