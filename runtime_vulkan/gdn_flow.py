"""Real-model GDN flow using the Vulkan delta-rule step for the recurrence."""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn.functional as F

from runtime_cuda.qwen4.model import qwen4_rms_norm_gated
from .gdn import VulkanGDNStep


def make_vulkan_gdn(ctx, layer):
    cfg = layer.cfg
    HK = cfg.linear_num_key_heads
    HV = cfg.linear_num_value_heads
    DK = cfg.linear_key_head_dim
    DV = cfg.linear_value_head_dim
    rep = HV // HK
    step = VulkanGDNStep(ctx, HV, DK, DV)
    idx = layer.layer_idx
    cache_id = [None]  # Phase J: step state lives on GPU; reset on cache change,
    # and only read state back when recording history (no per-token readback).

    def run(x, cache=None, *, record_hist=False):
        B, T, _ = x.shape
        if cache is None:
            step.reset()
        elif cache_id[0] != id(cache):
            step.reset()
            cache_id[0] = id(cache)
        mixed_qkv, z_raw = layer.qkvz_fused(x)
        b_p = x.float() @ layer.in_proj_b.T
        a_p = x.float() @ layer.in_proj_a.T
        st_len = cfg.linear_conv_kernel_dim - 1
        Cdim = mixed_qkv.shape[-1]
        c_st = (cache.gdn_conv[idx].transpose(1, 2) if cache is not None
                else torch.zeros((B, Cdim, st_len), device=x.device, dtype=mixed_qkv.dtype))
        c_cat = torch.cat([c_st, mixed_qkv.transpose(1, 2)], dim=-1)
        if cache is not None:
            cache.gdn_conv[idx].copy_(c_cat[:, :, -st_len:].transpose(1, 2))
        conv_y = F.conv1d(c_cat.to(layer.conv_w.dtype), layer.conv_w, groups=Cdim)
        conv_y = F.silu(conv_y[:, :, -T:].float()).to(x.dtype).transpose(1, 2)
        q, k, v = torch.split(conv_y, [HK * DK, HK * DK, HV * DV], dim=-1)
        q = q.reshape(B, T, HK, DK).float()
        k = k.reshape(B, T, HK, DK).float()
        q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) * (DK ** -0.5)
        k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        gate = F.softplus(a_p.float() + layer.dt_bias)
        beta = torch.sigmoid(b_p.float())
        decay = torch.exp(layer.A_exp_neg * gate)
        if rep > 1:
            q = q.repeat_interleave(rep, dim=2)
            k = k.repeat_interleave(rep, dim=2)
        outs = []
        for t in range(T):
            got = step.step(q[:, t].numpy(), k[:, t].numpy(), v[:, t].float().numpy(),
                            decay[:, t].numpy(), beta[:, t].numpy())
            outs.append(got.reshape(B, HV, DV))
            if cache is not None and record_hist:
                cache.gdn_rec[idx].copy_(torch.from_numpy(step.read_state()).unsqueeze(0))
        core = torch.stack([torch.from_numpy(o) for o in outs], dim=1).to(x.dtype)
        z = z_raw.reshape(B, T, HV, DV)
        core = qwen4_rms_norm_gated(core.reshape(-1, DV), z.reshape(-1, DV),
                                    layer.gdn_norm_w, cfg.rms_norm_eps,
                                    cfg.output_gate_type).reshape(B, T, -1)
        return layer.out_proj(core)

    return run
