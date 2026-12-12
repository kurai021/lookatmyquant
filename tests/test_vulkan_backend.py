"""Executable validation of the experimental Vulkan backend against NumPy references.

Skipped automatically when the host Vulkan loader is unavailable.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import pytest
import numpy as np

from runtime_cuda.qwen4.codec import decode_trellis_np, unpack_lm_codes_np, fwht_pow2_np
from runtime_cuda.format_metadata import rtr_wpr

pytestmark = pytest.mark.skipif(
    ctypes.util.find_library("vulkan") is None,
    reason="Vulkan loader unavailable",
)


@pytest.fixture(scope="module")
def ctx():
    from runtime_vulkan import VulkanContext
    c = VulkanContext()
    yield c
    c.close()


def _linear_case(fmt, n, m):
    rng = np.random.default_rng(abs(hash(fmt)) % 10000 + n)
    if fmt.startswith("lm"):
        bits = int(fmt[2:])
        k = n if bits == 8 else (n // 2 if bits == 4 else 3 * n // 4)
        codes = rng.integers(0, 256, (m, k), dtype=np.uint8)
        lut = rng.normal(0, 1.5, 1 << bits).astype(np.float32)
        idx = unpack_lm_codes_np(codes, n, bits)
    else:
        codes = rng.integers(0, 1 << 32, (m, rtr_wpr(n, fmt)), dtype=np.uint32)
        lut = rng.normal(0, 1.5, 4096).astype(np.float32)
        idx = None
    scales = rng.uniform(.01, .04, m).astype(np.float16)
    si = rng.choice(np.array([-1, 1], np.float32), n)
    so = rng.choice(np.array([-1, 1], np.float32), m)
    x = rng.normal(0, 1, n).astype(np.float32)
    xr = fwht_pow2_np(x * si)
    W = (lut[idx] * scales.astype(np.float32)[:, None]) if idx is not None \
        else decode_trellis_np(codes.astype(np.int32), scales, lut, n, fmt)
    want = fwht_pow2_np(xr @ W.T) * so
    return x, codes, scales, lut, si, so, want


@pytest.mark.parametrize("fmt,n", [("rtr2", 2048), ("rtr1p5", 512),
                                   ("rtr2p25", 512), ("rtr5", 2048),
                                   ("lm6", 512), ("lm8", 2048)])
def test_vulkan_packed_linear_matches_numpy(ctx, fmt, n):
    from runtime_vulkan import VulkanPackedLinear
    from runtime_vulkan.gemv import pack_lm_for_vulkan
    x, codes, scales, lut, si, so, want = _linear_case(fmt, n, 64)
    if fmt.startswith("lm"):
        codes = pack_lm_for_vulkan(codes, int(fmt[2:]), n)
    got = VulkanPackedLinear(ctx, fmt, codes, scales, lut, n, s_in=si, s_out=so)(x)
    assert got.shape == want.shape
    assert np.abs(got - want).max() <= 2e-3 * max(float(np.abs(want).max()), 1e-6)


@pytest.mark.parametrize("fmt,n", [("rtr2", 2048), ("lm6", 512)])
def test_persistent_packed_linear_matches_numpy(ctx, fmt, n):
    from runtime_vulkan import PersistentPackedLinear
    x, codes, scales, lut, si, so, want = _linear_case(fmt, n, 64)
    got = PersistentPackedLinear(ctx, fmt, codes, scales, lut, n, s_in=si, s_out=so)(x)
    assert np.abs(got - want).max() <= 2e-3 * max(float(np.abs(want).max()), 1e-6)


@pytest.mark.parametrize("fmt,n,sk", [("rtr2", 2048, 8), ("lm6", 512, 8), ("lm8", 2048, 4)])
def test_splitk_packed_linear_matches_numpy(ctx, fmt, n, sk):
    """Phase H: split-K GEMV must match the row-per-thread kernel's reference."""
    from runtime_vulkan import PersistentPackedLinear
    x, codes, scales, lut, si, so, want = _linear_case(fmt, n, 64)
    got = PersistentPackedLinear(ctx, fmt, codes, scales, lut, n,
                                 s_in=si, s_out=so, splitk=sk)(x)
    assert np.abs(got - want).max() <= 2e-3 * max(float(np.abs(want).max()), 1e-6)


@pytest.mark.parametrize("fmt,n,sk", [("rtr2", 2048, 8), ("lm6", 512, 8)])
def test_transposed_splitk_matches_numpy(ctx, fmt, n, sk):
    """Phase I: transposed/coalesced layout must match the same reference."""
    from runtime_vulkan import PersistentPackedLinear
    x, codes, scales, lut, si, so, want = _linear_case(fmt, n, 64)
    got = PersistentPackedLinear(ctx, fmt, codes, scales, lut, n,
                                 s_in=si, s_out=so, splitk=sk, transposed=True)(x)
    assert np.abs(got - want).max() <= 2e-3 * max(float(np.abs(want).max()), 1e-6)


def test_vulkan_dense_gemv_matches_numpy(ctx):
    from runtime_vulkan import VulkanDenseGEMV
    rng = np.random.default_rng(17)
    w = rng.normal(0, .04, (128, 512)).astype(np.float32)
    x = rng.normal(0, 1, 512).astype(np.float32)
    got = VulkanDenseGEMV(ctx)(x, w)
    assert np.abs(got - x @ w.T).max() < 2e-3 * np.abs(x @ w.T).max()


def test_vulkan_block16_rht_matches_numpy(ctx):
    from runtime_vulkan import VulkanBlock16RHT
    rng = np.random.default_rng(19)
    x = rng.normal(0, 1, 1024).astype(np.float32)
    s = rng.choice(np.array([-1, 1], np.float32), 16)
    got = VulkanBlock16RHT(ctx)(x, s)
    want = fwht_pow2_np(x.reshape(-1, 16) * s[None, :]).reshape(-1)
    assert np.array_equal(got, want)


def test_vulkan_nvfp4_gemv_matches_reference(ctx):
    import torch
    from runtime_cuda.format_metadata import e4m3_table_np
    from runtime_cuda.inkling.formats import decode_nvfp4
    from runtime_vulkan import VulkanNVFP4GEMV, VulkanBlock16RHT
    rng = np.random.default_rng(29)
    m, n = 64, 512
    codes = rng.integers(0, 256, (m, n // 2), dtype=np.uint8)
    scales = rng.integers(48, 64, (m, n // 16), dtype=np.uint8)
    outer = np.full(m, 0.015, np.float32)
    s_blk = rng.choice(np.array([-1, 1], np.float32), 16)
    xr = VulkanBlock16RHT(ctx)(rng.normal(0, 1, n).astype(np.float32), s_blk)
    w = decode_nvfp4(torch.from_numpy(codes), torch.from_numpy(scales),
                     torch.from_numpy(outer)).numpy()
    got = VulkanNVFP4GEMV(ctx)(xr, codes.astype(np.uint32), scales.astype(np.uint32),
                               e4m3_table_np().astype(np.float32), outer)
    want = xr @ w.T
    assert np.abs(got - want).max() < 2e-3 * max(float(np.abs(want).max()), 1e-12)


def test_vulkan_gdn_step_matches_cpu_loop(ctx):
    from runtime_vulkan import VulkanGDNStep
    HV, DK, DV = 32, 128, 128
    rng = np.random.default_rng(23)
    gpu = VulkanGDNStep(ctx, HV, DK, DV)
    S = np.zeros((HV, DK, DV), np.float32)
    for _ in range(2):
        q = rng.normal(0, .5, (HV, DK)).astype(np.float32)
        k = rng.normal(0, .5, (HV, DK)).astype(np.float32)
        v = rng.normal(0, 1, (HV, DV)).astype(np.float32)
        dec = rng.uniform(.8, .99, HV).astype(np.float32)
        beta = rng.uniform(.1, .9, HV).astype(np.float32)
        S = S * dec[:, None, None]
        delta = (v - (S * k[:, :, None]).sum(-2)) * beta[:, None]
        S = S + k[:, :, None] * delta[:, None, :]
        want = (S * q[:, :, None]).sum(-2)
        got = gpu.step(q, k, v, dec, beta).reshape(HV, DV)
        assert np.abs(got - want).max() < 2e-4 * max(1.0, float(np.abs(want).max()))


@pytest.mark.parametrize("n", [256, 512, 2048, 4096])
def test_vulkan_fwht_matches_numpy(ctx, n):
    from runtime_vulkan import VulkanFWHT
    rng = np.random.default_rng(n)
    x = rng.normal(0, 1, (2, n)).astype(np.float32)
    s = rng.choice(np.array([-1, 1], np.float32), n)
    got = VulkanFWHT(ctx)(x, s, 1)
    assert np.array_equal(got, fwht_pow2_np(x * s[None, :]))


def test_read_buffer_large_repeated(ctx):
    """Phase J §1 regression: large read_buffer mappings are remembered, not re-mapped."""
    data = np.arange(1 << 19, dtype=np.uint32)
    buf = ctx.create_buffer(data=data, usage=0x20 | 0x2 | 0x4)
    first = np.frombuffer(ctx.read_buffer(buf), np.uint32)
    second = np.frombuffer(ctx.read_buffer(buf), np.uint32)
    assert np.array_equal(first, data)
    assert np.array_equal(second, data)


def test_noncoherent_flush_invalidate_path(ctx):
    """Audit follow-up: HOST_READ mask, MAPPED_MEMORY_RANGE sType, whole-size ranges.

    Forces the non-coherent branch on this (coherent) host so the real
    vkFlush/vkInvalidate calls with the corrected structures are exercised.
    """
    from runtime_vulkan.vkcore import (VK_ACCESS_HOST_READ, VK_ACCESS_HOST_WRITE,
                                       VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, VK_WHOLE_SIZE)
    assert VK_ACCESS_HOST_READ == 0x2000
    assert VK_ACCESS_HOST_WRITE == 0x4000
    assert VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE == 6
    data = np.arange(1024, dtype=np.uint32)
    buf = ctx.create_buffer(size=data.nbytes, usage=0x20 | 0x2 | 0x4)
    r = ctx._mapped_range(buf)
    assert r.sType == 6 and r.offset == 0 and r.size == VK_WHOLE_SIZE
    saved = ctx._host_coherent
    try:
        ctx._host_coherent = False
        ctx.write_buffer(buf, data)
        ctx.invalidate_obj(buf)
        got = np.frombuffer(ctx.read_buffer(buf), np.uint32)
        assert np.array_equal(got, data)
    finally:
        ctx._host_coherent = saved


def test_mapping_covers_allocation(ctx):
    """Audit follow-up: read_buffer's first mapping covers the whole allocation."""
    # Size-only creation: no initial write/mapping, so read_buffer below must
    # take its fresh-mapping branch (not the already-mapped shortcut).
    buf = ctx.create_buffer(size=(1 << 19) * 4, usage=0x20 | 0x2 | 0x4)
    assert buf["mapped"] is None and buf["mapped_size"] == 0
    assert buf["alloc_size"] >= buf["size"]
    got = ctx.read_buffer(buf)
    assert len(got) == buf["size"]
    assert buf["mapped"] is not None
    assert buf["mapped_size"] == buf["alloc_size"] >= buf["size"]
    r = ctx._mapped_range(buf)
    assert r.offset == 0 and r.size == 0xFFFFFFFFFFFFFFFF


def test_map_buffer_covers_allocation(ctx):
    """map_buffer() persistent mapping also spans the whole allocation."""
    buf = ctx.create_buffer(size=4096, usage=0x20 | 0x2 | 0x4)
    assert buf["mapped"] is None
    ptr = ctx.map_buffer(buf)
    assert buf["mapped"] == ptr
    assert buf["mapped_size"] == buf["alloc_size"] >= buf["size"]
    r = ctx._mapped_range(buf)
    assert r.offset == 0 and r.size == 0xFFFFFFFFFFFFFFFF
    data = np.arange(1024, dtype=np.uint32)
    ctx.write_mapped(ptr, data.tobytes())
    got = np.frombuffer(ctx.read_buffer(buf), np.uint32)
    assert np.array_equal(got, data)


def test_command_recorder_reuse_10000(ctx):
    """Phase J §5: reset/re-record/submit one recorder 10000 times without error."""
    from runtime_vulkan import PersistentPackedLinear
    rng = np.random.default_rng(9)
    m, n = 64, 64
    codes = rng.integers(0, 1 << 32, (m, rtr_wpr(n, "rtr2")), dtype=np.uint32)
    scales = rng.uniform(.01, .04, m).astype(np.float16)
    lut = rng.normal(0, 1, 4096).astype(np.float32)
    eng = PersistentPackedLinear(ctx, "rtr2", codes, scales, lut, n)
    x = rng.normal(0, 1, n).astype(np.float32)
    want = eng(x)
    before = ctx.stats()["submissions"]
    for _ in range(10000):
        eng.recorder.reset()
        eng.recorder.begin()
        eng._record_gemv(eng.recorder)
        eng.recorder.end()
        eng.recorder.submit(wait=True)
    got = eng(x)
    assert np.abs(got - want).max() < 1e-4 * max(float(np.abs(want).max()), 1e-6)
    assert ctx.stats()["submissions"] - before >= 10000
