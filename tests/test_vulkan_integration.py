"""End-to-end fixture inference: CPU reference vs Vulkan-bridged packed linears."""
from __future__ import annotations

import ctypes.util
import pytest
import numpy as np
import torch

pytestmark = pytest.mark.skipif(ctypes.util.find_library("vulkan") is None,
                                reason="Vulkan loader unavailable")


@pytest.fixture(scope="module")
def ctx():
    from runtime_vulkan import VulkanContext
    return VulkanContext()


@pytest.fixture(scope="module")
def fixture_dir(tmp_path_factory):
    from tests.test_qwen4_runtime import _make_mini_qwen4_fixture
    root = tmp_path_factory.mktemp("vulkan_integration")
    whole, _, _ = _make_mini_qwen4_fixture(root)
    return whole


def test_qsa_rank_and_attention(ctx):
    from runtime_cuda.qwen4.attention import quantize_kv, qsa_attention_torch, select_qsa_groups
    from runtime_vulkan import VulkanQSARank, VulkanQSAAttention
    rank = VulkanQSARank(ctx)
    iq = torch.tensor([[1, 0], [0, 2**-11]], dtype=torch.float32).expand(1, 4, -1, -1)
    keys = torch.tensor([[0,-2],[-1,2048],[1,-1],[1,2**-12],[0,0],[1,0]]).unsqueeze(0)
    pos = torch.tensor([0, 7, 15, 23])
    assert torch.equal(rank(iq, keys, pos, 16, 4), select_qsa_groups(iq, keys, pos, 16, 4))
    rng = np.random.default_rng(77)
    H, KVH, D, N, gs = 4, 2, 64, 16, 4
    q = torch.from_numpy(rng.normal(0,.3,(1,H,1,D)).astype(np.float32))
    kf = torch.from_numpy(rng.normal(0,1,(1,KVH,N,D)).astype(np.float32))
    vf = torch.from_numpy(rng.normal(0,1,(1,KVH,N,D)).astype(np.float32))
    k, ks = quantize_kv(kf, "q8_0"); v, vs = quantize_kv(vf, "q8_0")
    top = torch.tensor([[[0,1,2,3]]], dtype=torch.int32)
    p = torch.tensor([15], dtype=torch.int32)
    want = qsa_attention_torch(q,k,v,ks,vs,top,p,D**-0.5,gs,1)
    got = VulkanQSAAttention(ctx)(q[0,:,0], k[0].numpy(), v[0].numpy(),
                                  ks[0].numpy(), vs[0].numpy(), top[0,0].numpy(), 15, gs, 16, 1)
    assert np.abs(got - want[0,:,0].numpy()).max() < 2e-3 * max(float(np.abs(want).max()), 1e-12)


def test_kv_cache_incremental_writes(ctx):
    from runtime_cuda.qwen4.attention import quantize_kv
    from runtime_vulkan import VulkanKVCache
    rng = np.random.default_rng(91)
    vc = VulkanKVCache(ctx, 1, 2, 32, 64)
    kc = np.zeros((2,32,64), np.int32); ks = np.zeros((2,32,2), np.float32)
    for positions in ([0,1,2,3], [8,9,10,11], [31,0]):
        k = torch.from_numpy(rng.normal(0,1,(1,2,len(positions),64)).astype(np.float32))
        v = torch.from_numpy(rng.normal(0,1,(1,2,len(positions),64)).astype(np.float32))
        vc.write(0, k, v, positions)
        qk, sk = quantize_kv(k, "q8_0")
        for i,p in enumerate(positions):
            kc[:,p%32] = qk[0,:,i].numpy().astype(np.int32)
            ks[:,p%32] = sk[0,:,i].float().numpy()
        got = vc.read_numpy()
        assert np.array_equal(got[0][0], kc)
        assert np.abs(got[2][0] - ks).max() < 3e-5


def test_cached_greedy_matches_cpu(fixture_dir, ctx):
    from runtime_cuda.qwen4.model import Qwen4CUDAModel
    from runtime_vulkan import (VulkanModelBridge, install_attention_bridge,
                                bind_cache, remove_attention_bridge)
    a = Qwen4CUDAModel(str(fixture_dir), device="cpu", kv_mode="q8_0")
    b = Qwen4CUDAModel(str(fixture_dir), device="cpu", kv_mode="q8_0")
    bridge = VulkanModelBridge(b, ctx, verbose=False, head_vulkan=True)

    def run(model, cache, prompt, steps):
        seq, logits = [], []
        with torch.no_grad():
            for tok in prompt:
                model.forward(torch.tensor([[tok]]), cache=cache, use_cuda_graph=False)
            for _ in range(steps):
                last = seq[-1] if seq else prompt[-1]
                out = model.forward(torch.tensor([[last]]), cache=cache, use_cuda_graph=False)
                logits.append(out[0, -1].float().numpy().copy())
                seq.append(int(out[0, -1].argmax()))
        return seq, logits

    try:
        for plen in (1, 3, 8, 20):
            prompt = list(range(plen))
            sa, la = run(a, a.make_cache(max_seq=64), prompt, 3)
            cache_b = b.make_cache(max_seq=64)
            bind_cache(cache_b, ctx)
            install_attention_bridge(ctx)
            try:
                sb, lb = run(b, cache_b, prompt, 3)
            finally:
                remove_attention_bridge()
            assert sa == sb
            assert max(float(np.abs(x - y).max()) for x, y in zip(la, lb)) < 0.2
    finally:
        bridge.restore()


def test_staged_head_and_embedding(fixture_dir):
    from runtime_cuda.qwen4.model import Qwen4CUDAModel
    from runtime_vulkan import VulkanContext, VulkanLMHeadStaged, VulkanEmbedding

    ctx = VulkanContext()
    model = Qwen4CUDAModel(str(fixture_dir), device="cpu")
    head = VulkanLMHeadStaged(ctx, model.lm_head)
    rng = np.random.default_rng(31)
    x = torch.from_numpy(rng.normal(0, .5, (1, model.config.hidden_size)).astype(np.float32))
    with torch.no_grad():
        want = model.lm_head(x).float().numpy()
    assert np.abs(head(x) - want).max() < 1e-3

    table = rng.normal(0, 1, (model.config.vocab_size, model.config.hidden_size)).astype(np.float32)
    emb = VulkanEmbedding(ctx, table)
    ids = [3, 17, 42]
    assert np.array_equal(emb(ids), table[ids])


def test_vulkan_bridge_logits_and_greedy(fixture_dir):
    from runtime_cuda.qwen4.model import Qwen4CUDAModel
    from runtime_vulkan import VulkanContext, VulkanModelBridge

    ctx = VulkanContext()
    ref = Qwen4CUDAModel(str(fixture_dir), device="cpu")
    dev = Qwen4CUDAModel(str(fixture_dir), device="cpu")
    bridge = VulkanModelBridge(dev, ctx, verbose=False)
    try:
        ids = torch.tensor([[3, 17, 42, 88, 5]])
        with torch.no_grad():
            a = ref.forward(ids, cache=None, use_cuda_graph=False)
            b = dev.forward(ids, cache=None, use_cuda_graph=False)
        err = float(np.abs(b.float().numpy() - a.float().numpy()).max())
        assert err < 5e-2

        seq_a, seq_b = [], []
        cur_a, cur_b = [3, 17, 42], [3, 17, 42]
        for _ in range(4):
            with torch.no_grad():
                la = ref.forward(torch.tensor([cur_a]), cache=None, use_cuda_graph=False)
                lb = dev.forward(torch.tensor([cur_b]), cache=None, use_cuda_graph=False)
            ta, tb = int(la[0, -1].argmax()), int(lb[0, -1].argmax())
            seq_a.append(ta); seq_b.append(tb)
            cur_a.append(ta); cur_b.append(tb)
        assert seq_a == seq_b
    finally:
        bridge.restore()

@pytest.fixture(scope="module")
def periodic_dir(tmp_path_factory):
    from tests.test_qwen4_runtime import _make_mini_qwen4_fixture
    root = tmp_path_factory.mktemp("vulkan_periodic")
    whole, _, _ = _make_mini_qwen4_fixture(root, periodic=True)
    return whole


def _cached_run(model, cache, prompt, steps):
    seq, logits = [], []
    with torch.no_grad():
        for tok in prompt:
            model.forward(torch.tensor([[tok]]), cache=cache, use_cuda_graph=False)
        for _ in range(steps):
            last = seq[-1] if seq else prompt[-1]
            out = model.forward(torch.tensor([[last]]), cache=cache, use_cuda_graph=False)
            logits.append(out[0, -1].float().numpy().copy())
            seq.append(int(out[0, -1].argmax()))
    return seq, logits


def test_periodic_scaled_fixture_matches_cpu(periodic_dir, ctx):
    from runtime_cuda.qwen4.model import Qwen4CUDAModel
    from runtime_vulkan import (VulkanModelBridge, install_attention_bridge,
                                bind_cache, remove_attention_bridge)
    a = Qwen4CUDAModel(str(periodic_dir), device="cpu", kv_mode="q8_0")
    b = Qwen4CUDAModel(str(periodic_dir), device="cpu", kv_mode="q8_0")
    bridge = VulkanModelBridge(b, ctx, verbose=False, head_vulkan=True)
    try:
        sa, la = _cached_run(a, a.make_cache(max_seq=64), [3, 17, 42], 4)
        cb = b.make_cache(max_seq=64)
        bind_cache(cb, ctx)
        install_attention_bridge(ctx)
        try:
            sb, lb = _cached_run(b, cb, [3, 17, 42], 4)
        finally:
            remove_attention_bridge()
        assert sa == sb
        assert max(float(np.abs(x - y).max()) for x, y in zip(la, lb)) < 0.2
    finally:
        bridge.restore()


def test_vulkan_moe_and_persistent_dense_match_cpu(periodic_dir, ctx):
    """Fase G: routed experts on Vulkan + persistent dense weights vs CPU."""
    from runtime_cuda.qwen4.model import Qwen4CUDAModel
    from runtime_vulkan import (VulkanModelBridge, install_attention_bridge,
                                bind_cache, remove_attention_bridge)
    a = Qwen4CUDAModel(str(periodic_dir), device="cpu", kv_mode="q8_0")
    b = Qwen4CUDAModel(str(periodic_dir), device="cpu", kv_mode="q8_0")
    bridge = VulkanModelBridge(b, ctx, verbose=False, head_vulkan=True,
                               moe_vulkan=True, persistent_dense=True)
    try:
        sa, la = _cached_run(a, a.make_cache(max_seq=64), [3, 17, 42], 4)
        cb = b.make_cache(max_seq=64)
        bind_cache(cb, ctx)
        install_attention_bridge(ctx)
        try:
            sb, lb = _cached_run(b, cb, [3, 17, 42], 4)
        finally:
            remove_attention_bridge()
        assert len(bridge.moe_impls) > 0
        assert sa == sb
        assert max(float(np.abs(x - y).max()) for x, y in zip(la, lb)) < 0.2
    finally:
        bridge.restore()


def test_long_context_ring_wrap_matches_cpu(ctx, fixture_dir):
    from runtime_cuda.qwen4.model import Qwen4CUDAModel
    from runtime_vulkan import (VulkanModelBridge, install_attention_bridge,
                                bind_cache, remove_attention_bridge)
    a = Qwen4CUDAModel(str(fixture_dir), device="cpu", kv_mode="q8_0")
    b = Qwen4CUDAModel(str(fixture_dir), device="cpu", kv_mode="q8_0")
    bridge = VulkanModelBridge(b, ctx, verbose=False, head_vulkan=True)
    prompt = list(range(40))
    try:
        sa, la = _cached_run(a, a.make_cache(max_seq=32), prompt, 6)
        cb = b.make_cache(max_seq=32)
        bind_cache(cb, ctx)
        install_attention_bridge(ctx)
        try:
            sb, lb = _cached_run(b, cb, prompt, 6)
        finally:
            remove_attention_bridge()
        assert sa == sb
        assert max(float(np.abs(x - y).max()) for x, y in zip(la, lb)) < 0.2
    finally:
        bridge.restore()
