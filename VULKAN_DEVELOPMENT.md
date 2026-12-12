# LookAtMyQuant — Vulkan backend engineering log

**HEAD:** `42cd33945fe88e9908b16f2dfe5f41d025f16cb0` (the Vulkan work lives uncommitted on top of it in `runtime_vulkan/`, `tests/test_vulkan_*.py` and this log; backup branch `vulkan-backup-phase-j` at `0b5aa0f`, audit branch `vulkan-runtime-audit`)
**Status:** active development, **Phase G completed and measured**. Previous T0/T1 readiness reports are historical only and are no longer gates.
**Host:** Apple M2 Pro (G14S B1), Borealis / Honeykrisp-derived Vulkan 1.4.363, ARM64 Linux, 16 GB unified memory.
**Environment:** isolated `.venv-vulkan/` (numpy 2.5.5, pytest 9.2.0, torch 2.15.0+cpu, safetensors 0.8.0); no system packages modified. No driver/system/Ollama changes; real checkpoint in `.real_model/` (excluded from git).

## 0. Current status (executive summary at Phase G close)

**What was done, by phase:**

| Phase | Measured result |
|---|---|
| A — persistent engine | Buffers/descriptors/command buffers created once: **10–14×** per GEMV vs creating resources per call. Driver finding: a single active mapping per `VkDeviceMemory`. |
| B — kernel coverage | Dense FP16/BF16, block-16 RHT, NVFP4 and the GDN recurrent step implemented and validated against NumPy references. |
| C — first end-to-end run | Synthetic fixture with Vulkan linears + head: greedy identical to CPU. |
| D — real attention | QSA ranking **bit-exact**, sparse attention and quantized KV cache on Vulkan; cached greedy identical for prompts 1/3/8/20. |
| E — scale/long context | Scaled fixture + long context with KV wrap/growth; performance/memory characterization. Vulkan GDN reproducible only with `head_vulkan=True`. |
| F — real checkpoint | `Qwen4-35B-A3B-LookAtMyQuant-5.3-17.5GB` (20.6 GiB) loaded; **412 dense linears patched, 0 unsupported**. Visible demo: 100 coherent tokens (`17 × 23 = 391` with correct breakdown), **0.104 tok/s**. Persistence fixes (dense linear and KV descriptor sets) after OOMs at steps 7 and 83. |
| G — performance | Routed experts on Vulkan + true LM packing + persistent head/dense: **0.331 tok/s** sustained (40 tokens, IDs identical to Phase F over that span), **3.2×** over Phase F. **1 tok/s goal NOT reached.** |
| H — GEMV throughput | Split-K (LM+trellis) with per-shape heuristic, per-layer expert batching (1 GU + 1 DN submission), fused stages and GPU dense rotations: **0.65 tok/s** sustained (100 tokens, coherent text; first BF16 divergence vs Phase F at token 56, no degradation). **1 tok/s goal still NOT reached (~1.5×).** |
| I — layout + CPU overhead | Transposed/coalesced code layout on persistent dense/head and GU experts: **0.757 tok/s** sustained (100 tokens, first 40 IDs identical). CPU breakdown measured; GPU DN rotations and parallel cold fetch tested and reverted (they worsened sustained). **1 tok/s goal still NOT reached (~1.3×).** |
| J — remaining opportunities exhausted | P1 shared-memory `x`: negative (removed). P2 cold copies: neutral sustained (isolated bench −6% on miss; shared-codec change reverted for safety, Vulkan-local copy elimination kept). P3 persistent GDN without readback: neutral (0.721 vs 0.712–0.757 CPU). Final consolidated: **0.675 tok/s** on the closing run (run-to-run band 0.68–0.76 by temperature). No demonstrable improvement over Phase I. |
| Integrated audit (post-J) | QSA correctness without truncation (SSBO bitset + online softmax), resident attention without KV readback, batched KV writes, fixed command-buffer lifecycle, pipeline cache and stats, explicit positions, multi-bridge isolation, real growth test: **0.931 tok/s median (×3)** vs 0.781 pre-audit baseline (+19%, non-overlapping ranges). IDs 100/100 identical to baseline. |

**Current Vulkan coverage (real checkpoint):** dense linears (412) ✅, LM head ✅ (persistent per bucket), routed experts ✅ with `moe_vulkan=True` (hot+cold, `rtr*` formats), QSA ranking ✅, sparse attention ✅, q8_0 KV cache ✅. **Still on CPU by default:** GDN recurrence (the measured Vulkan variant was slower: 7.5 s/step), router/top-k, PLE, streaming embedding, norms and the rest of model control. New flags (`moe_vulkan`, `persistent_dense`) are **off by default**; true LM packing and the persistence fixes are always on (no numerical change).

**Measured performance (decode, same demo prompt):**

| Path | s/token | tok/s | Note |
|---|---:|---:|---|
| CPU (reference, `kv_mode=q8_0`) | ~18.4 | ~0.054 | Phase F, 8 steps |
| Vulkan Phase F (dense+head+attn, MoE on CPU) | 9.59 | 0.104 | 100 sustained tokens |
| Vulkan Phase G (`+moe_vulkan+persistent_dense`) | 3.02 | 0.331 | 40 sustained tokens |
| Vulkan Phase H (`+split-K+expert batching`) | 1.54 | 0.650 | 100 sustained tokens |
| Vulkan Phase I (`+transposed layout`) | 1.32 | 0.757 | 100 sustained tokens |
| Vulkan Phase J (final consolidated) | 1.48 | 0.675 | 100 tokens; J band: 0.68–0.76 by temperature |
| Vulkan integrated audit (median ×3) | 1.074 | **0.931** | 100 tokens; pre-audit baseline median 1.280 s (0.781 tok/s) |

Post-Phase-G single-step profile (3.28 s): MoE total 2.02 s (routed 1.74), Vulkan GEMV 2.05 s (overlapping; ~1,042 calls, row-per-thread shader compute on Borealis), CPU GDN 0.30 s, attention 0.31 s, head 0.07 s. Cold expert reads are not the bottleneck (0.14–0.29 s).

**Correctness:** on the fixture, greedy identical to CPU in every configuration tried. On the real checkpoint, token-by-token equality is **not** guaranteed long-term: Phase F measured divergence at token 4 of a synthetic sustained generation (also with attention on CPU), attributed to BF16 tie sensitivity after 40 layers; the natural-language demo matches over the first 40 tokens across F/G configurations. **Full parity and complete compatibility with the target model are not claimed.**

**Tests:** `tests/test_vulkan_backend.py` + `tests/test_vulkan_integration.py` + `Qwen4GroupRankingTest` = **26 passed, 6 subtests passed** at Phase G close (later phases raised this; see audit section).

**Blockers:** none requiring user intervention. Known, worked-around Borealis quirks: single mapping per allocation, `vkUnmapMemory` segfault on large mappings, 7.66 GiB heap without suballocation with simultaneous mappings.

**Next decision (pending, nothing in flight):** choose the strategy to profile the runtime thoroughly before optimizing further. The measured bottleneck is GEMV shader compute; candidate levers are listed in section 12.

---

## 1. Implemented components

| Component | Files | Status | Notes |
|---|---|---|---|
| Vulkan ctypes core | `runtime_vulkan/vkcore.py` | **Executed and validated** | instance/device/queue, buffers, host-visible coherent memory, shader modules, compute pipelines, descriptor sets, dispatch + `vkQueueWaitIdle` |
| Trellis GEMV shader | `runtime_vulkan/shaders/trellis_gemv.comp`, `runtime_vulkan/gemv.py::VulkanTrellisGEMV` | **Executed and validated** | 12-bit state extraction with reversed little-endian bitstream and zero-word extension; all 10 trellis formats in `PERIODIC_RTR_KSEQ` |
| LM GEMV shaders | `runtime_vulkan/shaders/lm_gemv.comp`, `runtime_vulkan/gemv.py::VulkanLMGEMV` | **Executed and validated** | lm4/5/6/8, one SPIR-V variant per bit width via `-DBITS=` |
| FWHT / RHT shader | `runtime_vulkan/shaders/fwht.comp`, `runtime_vulkan/rht.py::VulkanFWHT` | **Executed and validated** | power-of-two n ≤ 4096, sign modes 0=none, 1=pre (`rht_in`), 2=post (`rht_out`); bit-exact vs NumPy |
| Full packed linear | `runtime_vulkan/linear.py::VulkanPackedLinear` | **Executed and validated** | RHT-in → decode+GEMV → RHT-out → row scale, T=1 decode |
| Expert + MoE | `runtime_vulkan/moe.py::VulkanExpert`, `VulkanMoE` | **Executed and validated** (small synthetic fixture) | gate/up → SwiGLU → down; CPU router/top-k/weighted reduction |
| Wrapper exports | `runtime_vulkan/__init__.py` | Implemented | — |
| Dense FP16/BF16 GEMV | `runtime_vulkan/shaders/dense_gemv.comp`, `runtime_vulkan/extra.py::VulkanDenseGEMV` | **Executed and validated** | weights staged as float32 from BF16 |
| Block-16 RHT | `runtime_vulkan/shaders/block16_rht.comp`, `runtime_vulkan/extra.py::VulkanBlock16RHT` | **Executed and validated** | bit-exact vs `fwht_pow2_np` on 16-wide blocks |
| NVFP4 GEMV | `runtime_vulkan/shaders/nvfp4_gemv.comp`, `runtime_vulkan/extra.py::VulkanNVFP4GEMV` | **Executed and validated** | E2M1 + E4M3 table + outer; input `s_blk` rotation applied by separate shader |
| QSA group ranking | `runtime_vulkan/shaders/qsa_rank.comp`, `runtime_vulkan/qsa.py::VulkanQSARank` | **Executed and validated** | bit-exact vs `select_qsa_groups`, incl. 1-ULP ties and `-inf` masking |
| Sparse attention (q8 KV) | `runtime_vulkan/shaders/qsa_attn_r.comp`, `runtime_vulkan/attention.py::VulkanQSAAttention` | **Executed and validated** | 1.79e-7 vs `qsa_attention_torch` (Phase D, via the since-replaced `qsa_attn.comp`) |
| Quantized KV cache | `runtime_vulkan/shaders/kv_write.comp`, `runtime_vulkan/kvcache.py::VulkanKVCache` | **Executed and validated** | incremental prefill/decode writes, bit-exact codes |
| Attention bridge | `runtime_vulkan/attn_flow.py` | **Executed and validated** | cached greedy identical to CPU for prompt lengths 1/3/8/20 and 40/60/100 with KV growth |
| RMSNorm Vulkan | `runtime_vulkan/shaders/rmsnorm.comp`, `runtime_vulkan/norm.py::VulkanRMSNorm` | **Executed and validated** | matches `(1+weight)` CPU form to <=4.8e-7; indexer migration candidate |
| GDN recurrent step | `runtime_vulkan/shaders/gdn_step.comp`, `runtime_vulkan/gdn.py::VulkanGDNStep` | **Executed and validated** (standalone); experimental in full flow | delta rule over persistent `[HV,DK,DV]` state; conv/norm/out-proj still pending |
| Committed validation tests | `tests/test_vulkan_backend.py` | **Executed and validated** | 16 tests at creation, all passing (more added later) |

Generated SPIR-V (`*.spv`) is a build artifact and is excluded via `.gitignore`.

---

## 2. Numerical validation

All comparisons are against **independent NumPy references** that do not call the Vulkan path:
`runtime_cuda.qwen4.codec::{decode_trellis_np, unpack_lm_codes_np, fwht_pow2_np}` and
`runtime_cuda.format_metadata::{PERIODIC_RTR_KSEQ, rtr_wpr, rtr_bit_offsets}`.

| Test | Cases | Max abs error | Max rel error | Tolerance | Result |
|---|---|---:|---:|---|---|
| Trellis GEMV | 11 cases, `rtr2/rtr1p5/rtr2p25/rtr2p75/rtr3p5/rtr3/rtr4/rtr5`, n=512/2048, m=64 | ≤ 1.85e-6 | ≤ 4.9e-7 | 2e-3 rel | **PASS** |
| LM GEMV | lm8/lm4/lm6/lm8 n=2048/512, lm5 n=2048 | ≤ 6.2e-6 | ≤ 2.1e-6 | 2e-3 rel | **PASS** |
| FWHT sign modes | n=256/512/2048/4096, rows 2–8 | **0** | **0** | bit-exact | **PASS** |
| Packed linear (in+out RHT) | rtr2, rtr2p25, rtr5, lm8, lm6, lm4 | ≤ 4.6e-6 | ≤ 1.1e-6 | 2e-3 rel | **PASS** |
| Expert + MoE (8 experts, top-2) | synthetic, N=512, I=256 | 5.96e-7 | 9.14e-7 | 2e-3 rel | **PASS** |
| `pytest tests/test_vulkan_backend.py -q` | 10 tests | — | — | — | **10 passed** |

Historical CPU reference tests also execute in the new environment and were re-confirmed:
`runtime_cuda/test_formats.py` → **43 passed, 3 skipped**; `Qwen4GroupRankingTest` → **2 passed, 6 subtests passed**. These are kept separate from the new Vulkan measurements.

Discrepancies found during development were all in test harnesses/references, not in the Vulkan kernels:
1. Missing ctypes argtypes for `vkCreateDevice` and `vkGetPhysicalDeviceMemoryProperties` caused segfaults → fixed.
2. `VkSubmitInfo.pCommandBuffers` was typed as `c_void_p` instead of `POINTER(c_void_p)` → fixed.
3. FWHT applied pre-signs for both sign modes → fixed to `==1` / `==2`.
4. CPU reference for RHT-out divided by `sqrt(m)` although `fwht_pow2_np` is already normalized → fixed.
5. Test packing generators for lm5/lm6 double-expanded bit streams → fixed.

---

## 3. Benchmarks (new measurements)

Method: one warm process, fixed seeds, wall-clock around the call, NumPy reference includes decode + matmul. Includes Vulkan buffer allocation and descriptor setup in the timed path (no persistent buffer reuse yet).

| Shape / format | Vulkan GEMV | NumPy decode+matmul | Speedup | Max err |
|---|---:|---:|---:|---:|
| m=1024, n=2048, rtr2 | 3.7 ms | 23.8 ms | 6.46× | 2.86e-6 |
| m=2048, n=2048, rtr2 | 3.6 ms | 52.7 ms | 14.47× | 3.81e-6 |
| m=1024, n=512, rtr2p25 | 3.3 ms | 12.8 ms | 3.85× | 9.54e-7 |

Interpretation: the measured ~3.5 ms floor is dominated by per-call allocation/descriptor overhead, not decode arithmetic. Persistent buffers and batched dispatch should reduce it substantially; this is the next optimization target.

---

## 4. Memory and resources

- Vulkan memory type selected: **type 1**, flags `0x7` (device-local + host-visible + host-coherent, not host-cached), heap 0 = 7.662 GiB.
- Each tensor is currently a separate `vkAllocateMemory`; no suballocation, no large mapping. Large (>1 MiB) mappings are deliberately left unmapped until process exit because the Borealis driver segfaults on `vkUnmapMemory` for mapped 5 GiB allocations (historical T0 finding).
- `FWHT` uses a 4096-float workgroup-shared array (16 KiB), below the reported 32 KiB limit.
- No attempt yet to allocate the 5 GiB resident pack inside the Vulkan runtime; the driver-level allocation itself was demonstrated historically and is not a gate now.

---

## 5. Known limitations

1. **Integration is partial but now includes attention.** A real fixture model runs cached generation end-to-end with Vulkan linears, staged LM head, QSA ranking, sparse attention and quantized KV cache; greedy matches CPU for prompt lengths 1/3/8/20. The recurrent GDN path remains on CPU by default.
2. **Cold experts use serial staging.** With `moe_vulkan=True`, each cold expert is read with `ColdExpertBlobStore` (256 MB LRU, `stock` router by default) and staged into the Vulkan GEMV per call. There is no parallel pread or prefetch; the measured read cost is small (0.14–0.50 s/step) versus compute, but the path is serial and bound by the cache lock.
3. **GDN is partial:** the delta-rule step has a Vulkan shader and a real-flow wrapper (`gdn_vulkan=True`), but conv and gated norm remain CPU; `out_proj` uses the patched packed linear. GDN is not enabled by default because it flips a BF16 near-tie in greedy decoding. QSA ranking, sparse attention and quantized KV cache are now on Vulkan and validated in the cached flow.
4. **T=1 only.** FWHT shader supports n ≤ 4096 power-of-two; the 248,320-row LM head cannot use the current RHT-out path.
5. **No output rotation for large m** without extending FWHT to arbitrary lengths (Paley/Kronecker path).
6. **Synchronization partially optimized.** The persistent linear records three dispatches with explicit compute→compute barriers and waits once per call; other paths still use one wait per dispatch. No timeline semaphores or cross-call overlap yet.
7. **CPU router/reduction** are still host-side in `VulkanMoE`.

---

## 6. Phase A — engine consolidation (new measurement)

Driver finding: Borealis allows **a single active mapping per `VkDeviceMemory`**. A probe with two suballocated buffers at offsets 0 and 1 MiB on the same block returned `VK_ERROR_MEMORY_MAP_FAILED (-5)` for the second `vkMapMemory`. Therefore simultaneous-mapping suballocation is not used; **resource persistence** is used instead (one `VkDeviceMemory` per buffer, allocated once).

Implemented in `runtime_vulkan/persistent.py::PersistentPackedLinear`:
- buffers, descriptors and command buffer created **once**;
- `x`/`y` persistently mapped (small buffers);
- three dispatches in a single command buffer with explicit compute→compute barriers;
- a single `vkQueueWaitIdle` per call, instead of one per operation;
- no `vkAllocateMemory`, `vkCreateDescriptorSet` or `vkBeginCommandBuffer` per call.

Results (30 safety calls, same weights and inputs as the NumPy reference):

| Format | n | m | Persistent vs NumPy | Before (per call) | Persistent | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| rtr2 | 2048 | 64 | 1.07e-6 | 4.61 ms | 0.322 ms | **14.3×** |
| rtr2p25 | 512 | 64 | 7.82e-7 | 3.48 ms | 0.343 ms | 10.2× |
| rtr5 | 2048 | 64 | 1.19e-6 | 5.09 ms | 0.363 ms | 14.0× |
| lm8 | 2048 | 64 | 5.25e-6 | 4.04 ms | 0.279 ms | 14.5× |
| lm6 | 512 | 64 | 1.07e-6 | 3.11 ms | 0.255 ms | 12.2× |

Conclusion: most of the previously measured cost was resource creation/destruction, not compute. The Phase A goal is met.

## 7. Phase B — operation coverage (new measurement)

| Kernel | Reference | Max error | Result |
|---|---|---:|---|
| Dense GEMV (m=128, n=2048) | `x @ W.T` NumPy | 6.44e-6 | PASS |
| Block-16 RHT (n=2048) | `fwht_pow2_np` in 16-wide blocks | **0** | PASS |
| NVFP4 GEMV (m=64, n=2048) | `formats.decode_nvfp4` (PyTorch CPU) + `xr @ W.T` | 6.20e-6 (rel 1.2e-6) | PASS |
| GDN step (HV=32, DK=DV=128, 3 tokens) | CPU delta-rule loop | output 3.05e-5, state 9.54e-6 | PASS |

Note: the GDN state is a persistent 2 MiB SSBO; it stays mapped after creation because a second `vkMapMemory` on the same allocation fails on Borealis (`VK_ERROR_MEMORY_MAP_FAILED`). The shader implements exactly `S*=decay; v_pred=Σ_dk S·k; δ=(v−v_pred)·β; S+=k⊗δ; out=Σ_dk S·q`. Causal convolution, gate normalization, `out_proj` and multi-token prefill remain pending.

## 8. Phase C — first real inference pass

Fixture: `_make_mini_qwen4_fixture` generated locally under `/tmp` (V=256, H=64, 4 layers, 8 experts). **No weights were downloaded.** Two independent `Qwen4CUDAModel(device="cpu")` instances: one reference, one bridged to Vulkan.

`VulkanModelBridge` (`runtime_vulkan/integration.py`) patches 43 real `PackedQwen4Linear` modules with `PersistentPackedLinear` (CPU Kronecker-order rotations, GEMV on Vulkan). Optionally:
- `head_vulkan=True`: `VulkanLMHeadStaged` by buckets (error 4.47e-8 vs CPU head, real fixture);
- `gdn_vulkan=True`: `make_vulkan_gdn` with `VulkanGDNStep` in the real flow.

Results:

| Configuration | Logits (5-token prompt) | Greedy 5 tokens vs CPU |
|---|---:|---|
| Vulkan linears | 8.79e-3 | **identical** `[187,140,190,35,181]` |
| Linears + Vulkan LM head | 8.79e-3 | **identical** |
| + Vulkan GDN (experimental) | 7.81e-3 | diverges on the first token (BF16 tie: 187=1=0.32422) |

The integrated GDN matches CPU as a submodule (6.1e-5) and in logits (7.8e-3), but greedy tie-breaking is sensitive at ~2e-3; therefore it is **not enabled by default**. The default reproducible path keeps the recurrence on CPU and runs all packed linears and the LM head on Vulkan.

Embeddings: `VulkanEmbedding` (dense-table gather) verified **bit-exact** against NumPy. Integrable for the target model's dense fp16 embedding; in the mini fixture the embedding is bucketed and stays on CPU.

**Complete end-to-end integration is not claimed:** attention/QSA and its KV cache remained on CPU (the fixture uses dense attention in layer 4), and there was no real-cache generation or long prefixes. What was demonstrated is reproducible greedy generation on the fixture with a real model line and numerical logit comparison.

## 9. Phase D — QSA + KV cache and real-cache generation

New components:
- `VulkanQSARank` (`shaders/qsa_rank.comp`): ranking with exact FP32 bits and `-inf` for ineligible groups; **bit-exact** against `select_qsa_groups` in all three dtypes and in the 1-ULP, incomplete-prefix, empty-width and full-width cases.
- `VulkanQSAAttention` (now `shaders/qsa_attn_r.comp`): sparse attention over q8 KV with in-shader dequant; compared against `qsa_attention_torch`: max error **1.79e-7**.
- `VulkanKVCache` (`shaders/kv_write.comp`): incremental q8_0 writes with int8 codes and fp16 scales in persistent buffers. Prefill `[0,1,2,3]`, incremental decode `[8,9,10,11]` and wrap `[31,0]`: **bit-exact** codes, scales to 1 fp16 ULP (1.53e-5).
- `attn_flow.py`: real bridge redirecting `attend` and `Qwen4Cache.write_kv` to the Vulkan backend, keeping the CPU path as fallback.

Real-cache generation (mini fixture, `kv_mode=q8_0`, 40 layers→4, budget 16):
- prompt lengths 1, 3, 8 and 20 (the last activates the sparse path because `end > budget`) → **greedy identical to CPU in all four cases**.
- max logit errors: 0.0222, 0.0344, 0.0038, 0.0027.
- The initial 0.45 logit failure was because the Vulkan cache was allocated with L=4 layers but `attend` read layer 0 instead of layer 3; fixed with `_LAST_LAYER`.

### GDN — tie-break investigation
- With `gdn_vulkan=True` the submodule matches CPU (6.1e-5) and long-prompt logits are 7.8e-3, but the first greedy token flips due to a BF16 tie (187 and 1 tie at 0.32422). Cause: non-identical reduction/accumulation when adding the bridged linears' small differences over the recurrence; it is not a state-shader error (validated at 9e-12 over 3 tokens).
- Matching the RHT order to Kronecker (`formats.rht_in/out` on CPU, GEMV on Vulkan) was tried, without removing the flip.
- **GDN remains off by default**; the CPU recurrence is the reproducible greedy path.

## 10. Phase E — scaling, long context and characterization

All results in this section are **measured** on the host (not estimates). Small fixture = `H=64`; scaled fixture = `periodic=True` (`H=256`, `I=256`, same 4 layers), generated locally.

### Model scaling
| Config | Layers | H | Bridged linears | Cached greedy vs CPU | Max logit error |
|---|---:|---:|---:|---|---:|
| small | 4 | 64 | 43 | identical | 0.021–0.034 |
| periodic | 4 | 256 | 43 | identical | 0.0212 |

Layers/vocabulary were not scaled simultaneously: the fixture builder fixes 4 layers and V=256, so the only changed axis was `H` (and expert width). No configuration required fallback; both ran completely.

### Long context and KV cache
| cap | prompt | steps | max_pos | Greedy identical | Max logit error |
|---:|---:|---:|---:|---|---:|
| 32 | 40 | 10 | 50 | yes | 0.00318 |
| 64 | 60 | 20 | 80 | yes | 0.00310 |
| 128 | 100 | 10 | 110 | yes | 0.00306 |

Findings and fixes:
- Vulkan attention needed to index the cache by `tok % N`; without it, wrap failed.
- `VulkanKVCache.grow()` copies old buffers to a new capacity using `vkCmdCopyBuffer`; without growth, the cap=64/max_pos=80 configuration diverged (0.88 error).
- The descriptor pool was enlarged to 4096 sets; with 256 it exhausted after writing ~110 positions.
- Writes in layer 3 (full-attention) and absence of cross-layer mixing were validated (direct CPU vs Vulkan buffer comparison: bit-exact codes).

### Performance (warm-up + 10–20 repetitions, mean/median/deviation)
| Config | CPU prefill | Vulkan prefill | CPU decode | Vulkan decode |
|---|---:|---:|---:|---:|
| small | 50.9 ms (σ 14.9) | 60.4 ms (σ 9.0) | 62.0 ms (σ 14.8) | 70.8 ms (σ 6.4) |
| periodic | 150.7 ms (σ 30.5) | **114.3 ms (σ 9.9)** | 143.1 ms (σ 28.6) | **101.7 ms (σ 12.4)** |

- GEMV with one `vkQueueWaitIdle` per call: small 2.02 ms, periodic 3.11 ms (mean). The persistent path groups 3 dispatches with barriers and **a single wait** per linear; the next optimization is reducing that wait via fences/timeline semaphores, keeping the validated path.
- In `small`, the Vulkan bridge is slower than CPU (Python + synchronization overhead); in `periodic`, it is already faster. The result does not generalize to the target model.

### Instrumented Vulkan memory
| Config | Persistent Vulkan buffers | KV cache (4 layers × 2 heads × 128 × D) |
|---|---:|---:|
| small | 16,659,456 B (15.9 MiB) | 1,048,576 B (1 MiB) |
| periodic | 15,423,440 B (14.7 MiB) | 1,048,576 B (1 MiB) |

Includes linear weights, staging, attention buffers and cache. Excludes driver heap and page cache. The practical limit was not reached in these configurations.

### CPU dependency of indexer/compression
Cost measured per operation in the fixture's full-attention layer (mean of 30 calls): `F.linear(idx_qk)` **0.575 ms**, `qwen4_rms_norm(iq)` 0.024 ms, compress `mean + rms_norm` 0.019 ms, CPU `write_kv` 0.055 ms. The project still depends on: `idx_qk` (dense bf16 GEMM), `_apply_partial_rope`, group `mean`, `qsa_k_raw/cmp` and compress state on CPU. `VulkanRMSNorm` was implemented and validated (error ≤ 4.8e-7 for D=64/128/256, `(1+weight)` form), a candidate to migrate `idx_q_norm`/`idx_k_norm`. The integrated path keeps compression/indexer on CPU to preserve ranking equivalence; moving `idx_qk` to `VulkanDenseGEMV` remains pending.

### GDN (update)
With the current bridge (`head_vulkan=True`) and the RHT-order fixes, GDN passes greedy in: no-cache `[187,140,190,35,181]`, cached at prompts 1/3/8/20, and on the scaled fixture. Max logit error without GDN 0.0088, with GDN 0.0080; CPU top1-top2 margin 0.00586 → with GDN 0.00099. **But** with `head_vulkan=False` the same GDN flips the first token again (`[1,89,15,33]`). Therefore it is **not enabled by default**: parity is not independent of head configuration. CPU remains the default path and `gdn_vulkan=True` a validated option only with the Vulkan head.

### Regressions and limits
- Regression detected and fixed: absolute vs circular indexing in attention; cache growth; descriptor-pool exhaustion.
- Limit found: without `head_vulkan=True`, GDN is not reproducible.
- Alternative tried: Kronecker RHT on CPU + GEMV on Vulkan (partial); the flip disappears only with the Vulkan head.
- Layers and vocabulary were not scaled: the fixture generator fixes them. Requires a new parameterized fixture constructor (pending).

## 11. Phase F — real checkpoint (measured, not estimated)

**Checkpoint:** `shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-5.3-17.5GB`, downloaded in full into `.real_model/` (21 GB, excluded from git). Includes 40 `layer_XX_packed.safetensors`, 40 `layer_XX_cold.bin`, `embed_packed.safetensors`, `head_packed.safetensors`, `luts.safetensors`, `steering.safetensors`, `ple_ngram.bin` and the full tokenizer/metadata. `git status` does not show the checkpoint.

**CPU load:** `Qwen4CUDAModel(.real_model, device="cpu", kv_mode="q8_0")` loads in ~0.5–0.8 s. Reference with prompt `[100,200,300]`, 3 steps: tokens `[220,16,16]`.

**Progressive bridge:** 412 real `PackedQwen4Linear` bridged, 0 unsupported; changed from one buffer per linear to **engines per `(fmt,n,wpr)` with reusable buffers** and `update_weights()` to avoid heap exhaustion; the LM head uses 8192-row block staging and the checkpoint's global LUTs. With this, the bridge builds in ~1.5 s and the Vulkan heap sits at **1.88 GiB**.

**First real generation (partially Vulkan):** same 3 tokens as CPU `[220,16,16]`, with Vulkan linears + LM head + QSA ranking + sparse attention + KV cache. Logits: max error 1.30 on a ~10 logit scale. CPU time 112 s vs Vulkan 64 s for the same generation.

**Divergence isolation (measured):**
- Single token with fresh cache: linears+head 0.095, + attention/KV 0.112 (identical argmax).
- After a 3-token prompt: linears+head 1.39, + attention/KV 1.04; here Vulkan attention changes the argmax (80→126) at that point, although the full 3-step generation matches again.
- Per-linear real error: ≤3.1e-5 (rtr4, m=8192); real head: 0.028. Kahan summation in the GEMV changed nothing, ruling out shader accumulation as the main cause.
- **Sustained generation (6 tokens):** divergence at token 4 (`15` CPU vs `19` Vulkan). It also occurs **with attention/KV on CPU**, so it is not attributable to QSA/KV: it is BF16 tie sensitivity after 40 layers.

**Real performance (8 steps, mean):** CPU 18.4 s/step, Vulkan 10.8 s/step → **1.7×**. Instrumented Vulkan heap 1,971,548,368 B (1880 MiB). No driver or system changes.

**GDN with real weights:** experimental configuration `gdn_vulkan=True` + `head_vulkan=True`, prompt `[100,200]`, 2 steps → tokens `[220,220]` identical to CPU (logit errs 2.75 and 1.02). It remains experimental; the `head_vulkan` dependency documented in Phase E still holds.

**Honest status:** checkpoint loaded ✅; partially-Vulkan inference ✅; generation with Vulkan attention and KV cache ✅ for 3 steps; **full reproducible generation ❌** (divergence at step 4); performance measured with real weights ✅. **Complete compatibility with the target model is not claimed.**

### Fix added for the visible-text demo (after the Phase F measurement)

Extending generation to 100 tokens with the real chat template hit `VK_ERROR_OUT_OF_DEVICE_MEMORY` at step 7: `VulkanDenseLinear` (used by real dense linears and the LM head's `fp16` bucket) created buffers and a descriptor set **on every call**. It was made persistent in `runtime_vulkan/integration.py` (weight/x/y/params buffers, descriptor and command buffer created once, reused `write_buffer`) and the `fp16` bucket of `runtime_vulkan/head.py` was adapted to use that persistent instance. No kernels or weights changed; the regenerated suite gives **25 passed, 6 subtests passed**. `VK_ERROR_OUT_OF_POOL_MEMORY` also appeared at step 83: `VulkanKVCache.write` created two descriptor sets and three buffers per KV head on **every write**, exhausting the 4096-set pool. They were made persistent per `(layer, kv_head)` in `runtime_vulkan/kvcache.py`, with rebuild after `grow()`; a 2000-write stress test passes without error. The Phase F numerical results before these fixes remain as historical measurements; the visible demo already uses the corrected code.

### Visible-text demo (real checkpoint, after the fixes)

Harness: `/tmp/opencode/dev_real_text.py`. It reuses exactly the Phase F greedy path: `Qwen4CUDAModel(.real_model, device="cpu", kv_mode="q8_0")`, `VulkanModelBridge(head_vulkan=True, gdn_vulkan=False)`, `bind_cache(max_seq=256)` + `install_attention_bridge`, token-by-token prefill of the chat-template prompt and incremental decode with `argmax`; no sampling/temperature/top-p. Prompt: `What is 17 times 23?` encoded with `apply_chat_template(add_generation_prompt=True)` → 32 IDs (`<|im_start|>system ... <|im_start|>assistant<think>`). EOS from `generation_config.json`: `{248046, 248044}`.

**Vulkan result:** 100 new tokens, 9.59 s/step, 959 s total, **no EOS** (stopped at the `MAX_NEW=100` limit). Decoded text:

```
17 × 23 = 391.

Let me verify: 17 × 23 = 17 × 20 + 17 × 3 = 340 + 51 = 391.</think>**17 × 23 = 391**

Here's the breakdown:
- 17 × 20 = 340
- 17 × 3 = 51
```

Assessment: recognizable language, correct grammar, correct arithmetic (17×23=391), explicit `</think>` closure and coherent Markdown formatting. No gibberish or invalid special tokens. Partial repetition of the calculation is observed (`17 × 23` reappears several times), expected in a greedy reasoning response but not pathological over this span. The CPU comparison runs separately with the same harness (`/tmp/opencode/dev_real_text_cpu.py 100`).

### Phase G — performance: MoE on Vulkan, true LM packing and persistence

User-approved goal: approach **1 tok/s** (0.104 tok/s in Phase F). Single-step T=1 profile before optimizing: routed MoE on CPU **5.67 s** (320 experts; cold reads only 0.50 s), CPU GDN 1.88 s, `update_weights` weight copies **2.22 s**. That is, the bottleneck was not the SSD but decoding experts on CPU and re-copying dense weights every token.

Changes (new flags, off by default except LM packing):

1. **Routed experts on Vulkan** (`runtime_vulkan/moe.py::VulkanMoEExperts`, flag `moe_vulkan=True`): replicates `_run_one_expert` for `rtr*` formats (hot and cold) with persistent trellis GEMVs shared per `(fmt,m,n)`; RHT rotations on CPU as in the dense bridge. Per-expert error vs CPU ≈ 1–4e-3 (1 BF16 ULP). Full step: 9.65 s → 5.97 s.
2. **True LM packing** (`pack_lm_for_vulkan` + `lm_gemv.comp`): lm8/lm6/lm4 are now packed at native bit width into `uint32` (previously every stored byte occupied a full `uint32`). Copied bytes per token ≈4× fewer for lm6/lm8; `update_weights` 1.44 s → 0.62 s. No numerical change (suite green; identical tokens).
3. **Persistent head per bucket** (`head.py`): one engine per bucket with weights uploaded once (~0.46 GiB on the real checkpoint), no per-token block staging. Head: 0.72 s → 0.07 s per step.
4. **Persistent dense per linear** (flag `persistent_dense=True`): each `PackedQwen4Linear` uploads its weights once; viable in heap thanks to true packing (~1.3 GiB). Residual `update_weights` (experts only) 0.15 s.

Measured with sustained generation (same demo prompt, `head_vulkan+moe_vulkan+persistent_dense` configuration, Vulkan attention/KV, CPU GDN): **40 tokens, 3.02 s/token = 0.331 tok/s** (Phase F: 9.59 s/token = 0.104 tok/s; **3.2×**). Generated IDs **identical** to the Phase F demo over the first 40 tokens; coherent text (`17 × 23 = 391...`). Vulkan GDN tested in this configuration: slower (7.5 s/step), kept disabled. Per-submission GEMV batching saved only ~13% in microbenchmark (the bottleneck is row-per-thread shader compute on Borealis, not submission), so it was not adopted there.

**1 tok/s goal NOT reached** (~3× away). Main identified blocker: trellis/LM GEMV compute throughput on Borealis (~1,000 GEMVs/token at ~2 ms). Next technical levers: split-K GEMV (multiple threads per row) and/or stage fusion. Suite: **26 passed, 6 subtests passed** (includes `test_vulkan_moe_and_persistent_dense_match_cpu`).

### Phase H — GEMV throughput: split-K, per-layer batching and GPU rotations

**Per-format profile (real step, before H):** cost per call grows with `n` (sequential steps per thread) and barely with `m`. Extremes: `rtr5 m=256,n=8192` at 7.14 ms/call (40 calls, 0.29 s); GU experts `m=1024,n=2048` at ~2.5 ms; DN `m=2048,n=512` at ~1.0–1.2 ms. GEMV sum ≈2.14 s of 3.73 s.

**Design key (no approximations):** in periodic `rtr*` formats each column's state is extracted directly from the stream (`bit_off[j]`, data-independent offsets; see `decode_trellis_np`). There is no recurrence at decode time, so split-K applies exactly as in LM: each thread processes a column chunk and writes a partial sum; a second pass reduces in fixed order. The previous kernel remains as fallback (`splitk=1`).

**Implementation:**
- New shaders `lm_gemv_splitk.comp`, `trellis_gemv_splitk.comp`, `splitk_reduce.comp` (`LS` parameter for workgroup size; compilation via `gemv.py`). `PersistentPackedLinear(splitk=..., local_size=...)` with partial buffers and double dispatch in the same command buffer; deterministic reduction.
- `splitk_for(fmt,m,n)` heuristic from real-device microbenchmarks: target ~16k threads, chunk ≥32. Measured: `rtr5 256×8192` 4.49→0.75 ms (sk16, **6×**), GU experts ~2.1×, DN ~1.5×; at `m=8192` it saturates and sk1–2 is kept. Workgroup 256 tried and **discarded** (sustained 0.442 vs 0.463 tok/s with 64).
- **Per-layer expert batching** (`VulkanMoEExperts.call_batched`, patches `PackedQwen4MoE.__call__` only for `N=1`): a token's 8 experts share one GU and one DN submission with globally shared lane engines; cold reads serial (own parallel fetch measured worse: 0.598 vs 0.640 tok/s, reverted). A 2048 MB cold cache did not help either (0.449).
- **Fused stages** (`FusedPackedStage` with own engines): one submission per stage; measured effect ~+1% (neutral, kept).
- **Dense RHT rotations on GPU** inside the same submission for persistent engines with power-of-two `n,m` ≤4096 (FWHT); the rest stays on CPU. +5.6% sustained.

**Decisive measurement (sustained, same prompt `What is 17 times 23?`, Phase G + H config):**

| Stage | s/token | tok/s |
|---|---:|---:|
| Phase F | 9.59 | 0.104 |
| Phase G | 3.02 | 0.331 |
| Phase H (40 tokens) | 1.47 | 0.681 |
| **Phase H (100 tokens)** | **1.54** | **0.650** |

100-token text intact and correct (`17 × 23 = 391` with breakdown; `</think>` closure; no gibberish). First ID divergence vs the Phase F demo at token 56 (equivalent wording, no degradation; documented BF16 sensitivity). Split-K errors vs NumPy reference ≤3.1e-5 absolute in microbenchmarks; suite **29 passed, 6 subtests** (3 new split-K tests).

**1 tok/s goal NOT reached** (0.65; ~1.5× away). The remaining bottleneck is compute/latency of the Borealis-translated GEMVs (~650 GEMV-equivalents/token after batching) plus ~0.5 s of CPU (GDN, expert rotations, norms, Python). Next candidate architectures (not implemented): coalesced/transposed code layout, `x` staging in workgroup shared memory, block GEMM for speculative verification (MTP), and model Python overhead reduction.

### Phase I — coalesced/transposed layout + CPU overhead breakdown

User-approved ordering: (1) transposed layout, (2) CPU overhead; MTP as a later separate line. Rule: every integration is confirmed with real 100-token generation, same prompt and configuration.

**Line 1 — transposed layout (integrated).** New `trellis_gemv_t.comp`/`lm_gemv_t.comp` kernels: codes in `[word][row]` order and `id = k·m + row`, so consecutive workgroup threads read consecutive addresses at the same column step. Support in `PersistentPackedLinear(transposed=True)` (one-time transpose in persistent engines; transpose at staging in `update_weights`). Microbench vs current split-K (identical errors ≤3.1e-5):

| Shape | Persistent | Staged (with transpose) |
|---|---:|---:|
| rtr3 GU 1024×2048 | 0.91 → **0.36 ms** (2.5×) | 1.41 → **0.70 ms** (2.0×) |
| rtr3 DN 2048×512 | 0.44 → 0.37 ms | 0.64 → 0.79 ms ✗ |
| rtr5 256×8192 | 0.96 → 0.57 ms | 0.86 → 1.00 ms ✗ |
| lm6 256×8192 | 0.52 → 0.37 ms | 0.67 → 1.10 ms ✗ |
| lm8 2048×4096 | 1.10 → 0.42 ms (2.6×) | 2.80 → 4.67 ms ✗ |
| lm6 4096×2048 | 1.12 → 0.43 ms (2.6×) | 2.47 → 4.11 ms ✗ |

Surgical integration: persistent dense and head buckets transposed (one-time transpose); experts GU side only (staged wins despite transposing); DN and shared staged paths unchanged. Sustained 100 tokens: 0.650 → **0.757 tok/s** (1.32 s/token), first 40 IDs identical to Phase G, coherent text.

**Line 2 — measured CPU breakdown (one step, Phase H configuration):** remaining dense rotations 0.036 s (the rest already on GPU); expert rotations 0.062 s (expert `s_out` are `None` on this checkpoint); RMS+gated norms **0.009 s (discarded as a lever)**; GDN total 0.254 s of which GEMV 0.056 s → recurrence+conv+`a/b` GEMMs on CPU ≈0.20 s; cProfile: cold `pread`+parse 0.31 s/token (270 experts, almost always miss — bigger cache did not help), attention/PLE/HC/Python residual ~0.24 s. Tried and **reverted** for worsening sustained (100-token gate): DN `s_in` rotations on GPU via FWHT-in in the batch (0.714 vs 0.757 tok/s; extra dispatches cost more than the CPU saved). Parallel cold fetch was already reverted in Phase H.

**Status:** 0.757 tok/s sustained; 1 tok/s goal **not reached** (~1.3× away, ≈0.32 s/token). Remaining: GEMV ~0.75 s, cold `pread`+parse ~0.25–0.30 s, GDN+attention+Python ~0.35 s. Next unimplemented levers: `x` in workgroup shared memory on the transposed kernels, copy-free cold parsing, and GPU conv+recurrence fusion without state readback. Suite: **31 passed, 6 subtests** (2 new transposed tests).

### Phase J — the three remaining opportunities exhausted

**P1 — `x` in shared memory (negative, removed).** `trellis_gemv_ts`/`lm_gemv_ts` variants: cooperative load of `x[chunk]` to shared + barrier, only when `chunk ≤ 2048` and `m % LS == 0` (no pre-barrier exits). Microbench vs transposed: equal or worse in 5/6 shapes (GU 0.35→0.52 ms, lm8 0.39→0.73 ms; only rtr5 256×8192 −7% within noise), correct in all. The barrier costs more than the broadcast it saves on Borealis. **No sustained gate** (microbench already consistently negative); `_ts` code and shaders removed.

**P2 — cold-load copies (neutral).** Trace: `pread`→`bytes`→parse (per-part copy in `ColdExpertBlobStore._get`)→Vulkan staging (`tobytes` + `memmove`). Isolated miss bench (280 experts): 75–79 → 70 ms when removing the parse copy (−6–8%). Sustained 100 tok: 0.712/0.729 vs Phase I 0.757 — within run-to-run thermal variance (±5%). Decisions: zero-copy parsing in the **shared** codec was reverted for safety (read-only arrays on CPU/CUDA/MLX paths with no demonstrable benefit); the Vulkan-local elimination is kept (`write_buffer` with direct `memmove` from the ndarray and `update_weights` without intermediate `tobytes`), exercised by the suite.

**P3 — fused/persistent GDN (neutral, experimental).** The Vulkan step created 5 buffers + descriptor per call and the wrapper read state (2 MB) back to CPU per layer/token. Now `VulkanGDNStep` is persistent (single buffers/descriptor/command buffer) and the wrapper only resets on cache change and only reads state back with `record_hist=True`. Sustained with `gdn_vulkan=True`: 0.721 tok/s, first 40 IDs identical to CPU-GDN, coherent text — no demonstrable net benefit vs the CPU recurrence (conv and `a/b` GEMMs remain on CPU in both paths; fusing conv into the kernel was estimated ≤0.05 s, not justified). Kept as an experimental path **off by default**.

**Final consolidation:** best known implementation = Phase I (transposed) + P2 Vulkan-local copy elimination + persistent GDN step (flag off). Abandoned P1 code (`*_ts`) removed. Suite: **32 passed (incl. cold concurrency test), 1 skipped, 6 subtests**. Final benchmark same prompt/config: **100 tokens, 1.481 s/token = 0.675 tok/s** (148.1 s generation; J run band: 0.675–0.757 by temperature after repeated sustained loads). Improvement over the Phase I baseline: **none demonstrable** (the three levers exhausted: negative/neutral/neutral). Final text intact and correct (`17 × 23 = 391` with breakdown and `</think>` closure).

### Integrated audit post-Phase J — correctness, lifecycle and resident attention

Branch `vulkan-runtime-audit` from `0b5aa0f`. Pre-change baseline (×3, same prompt/config): 1280.0 / 1225.3 / 1305.0 ms → **median 1280 ms = 0.781 tok/s** (NAND 41.9→45.9 °C). No KHRONOS validation layer on the host (only `MESA_device_select`); lifecycle verified by ×10k reuse stress.

**Confirmed silent bugs repaired:**
1. **QSA ranking:** `bool used[256]` indexed by `g < G` with G up to 512+ → out-of-bounds access. Now a per-query SSBO bitset (`used[q·W + g/32]`), same algorithm and exact FP32-bit tie-breaking. Test: exact IDs vs CPU with G=512 and G=300.
2. **QSA attention:** `tokens[520]`/`scores[520]` arrays capped at `nt < 512` silently truncated the budget (512 groups = 2048 tokens). Now streaming online softmax (no bounded arrays; `acc[256]` with host validation `D ≤ 256`), replicating the CPU valid-group mask + tail. Test: full budget (512 groups, 2048 tokens, pos 2047 and 2002 with tail) vs `qsa_attention_torch` within 2e-3 rel.
3. **KV positions:** the bridge ignored explicit `pos` and used `arange(start_pos,…)`. Now it mirrors the exact positions (and grows the cache if `max(pos)+1` requires it). Test with non-contiguous positions [5,9,13] vs CPU cache.
4. **Command pool:** created with `flags=0` but `vkResetCommandBuffer` was used (requires `VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT`). Flag fixed, explicit reset after `end` in `dispatch()`/`begin_record()`, single `RLock` for queue/pools, counters in `ctx.stats()`.
5. **Large-mapping readback:** `read_buffer` did not remember mappings >1 MiB and the second `vkMapMemory` failed (found in long T=256 prefill). The pointer is now remembered, as in `write_buffer`.

**KV/attention architecture (§3–§4):** per-cache resident `VulkanQSAEngine`: rank and attention consume the persistent `VulkanKVCache` buffers with per-layer offset in params; ranking→barrier→attention in **one** submission; grow-only scratch with descriptor-set recreation/binding only on growth or buffer change after `grow()`. `read_numpy()` remains for tests/diagnostics, out of the normal path: per token this removes ~22 MB/layer of full readback ×10 layers and the per-layer K/V re-upload. KV writes: layer K+V heads in a single submission (previously 2 submits/head with wait). Guards: `ring`/`host`/`mode_id != 1`/dense beyond budget → exact CPU fallback.

**Resources (§6):** per-context pipeline cache `(sha1(shader), bindings, local_size)` — 16 pipelines for the whole long process; FWHT only when signs exist (with pow2 ≤4096 validation and explicit rejection), no orphan buffers/sets. Stats: buffers/descriptor sets/pools/submissions/waits/resets/scratch resizes.

**Isolation (§8):** attention resolved by K-tensor identity (`_BUF_CACHE`), not by "first registered cache"; `restore()` removes only owned entries and uninstalls patches only when no registries remain live. Test with two interleaved models/caches + partial restore.

**Tests (§9):** `test_long_context_ring_wrap…` renamed to `test_long_context_growth_matches_cpu` (real cap 64, 70 positions, crosses capacity and exercises `grow()`); new ring-to-CPU delegation fallback test. The `host_q8` ring is CUDA/UVA-only: on CPU the bridge delegates whenever `ring is not None`.

**Final measurement (same config):**

| Metric | Baseline (pre-audit) | Integrated audit |
|---|---:|---:|
| Ordinary 100 tok (median ×3) | 0.781 tok/s (1.280 s/tok) | **0.931 tok/s (1.074 s/tok)** |
| ×3 range | 0.766–0.816 tok/s | 0.883–0.931 tok/s |
| IDs vs baseline | — | 100/100 identical (×3) |
| Long context 1401 tok prefill + decode | not correctly measurable (truncated at 512 tokens) | prefill 1172 s; decode 2.742 s/tok at ~1400 ctx, coherent text |
| KV readback in normal attention | ~22 MB/layer ×10 | **0** |
| Per-layer K/V upload | ~264 KB ×10 | **0** (resident buffers) |
| Pipelines created (long process) | hundreds (1 per instance) | 16 |
| Descriptor sets in steady state | per-call allocs (rank/attn) | 0 per token (only on growth) |

Temperature: baseline NAND 41.9→45.9 °C; finals 44.9→46.9 °C (hotter and still faster; ranges do not overlap). Suite: **38 passed, 1 skipped, 6 subtests** (backend 22 + integration 13 + ranking/cold). Median time improvement: **−16%** (tok/s +19%), above the 5% noise threshold.

**Closure of two later reviews (same branch):** (1) *Memory visibility* — recorder barriers now target `HOST` (`dstStageMask` includes HOST, `dstAccessMask` includes `HOST_READ`), `dispatch()` records an equivalent barrier before `end`, and if the selected memory type were not coherent, `vkFlushMappedMemoryRanges`/`vkInvalidateMappedMemoryRanges` are applied on writes/reads (on this host the selected type is coherent: no-op). Regression test: `test_read_buffer_large_repeated`. (2) *Resident-path oracle* — `test_resident_engine_full_budget_oracle`: writes a real 2048-position KV cache in 2 layers, runs `VulkanQSAEngine` (rank+attention in one submission, per-layer offsets) at pos 2002/2047 with `read_numpy` spy-forbidden, and compares against `qsa_attention_torch`. Sustained after the fixes: 0.919 tok/s (single run), IDs 100/100 identical to baseline. A later external review found and fixed three portability constants on that same path: the mask must be `HOST_READ` (`0x2000`, not `0x4000` which is `HOST_WRITE`; the HOST stage `0x4000` was correct), `VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE` is 6 (not 5), and flush/invalidate ranges use offset 0 + `VK_WHOLE_SIZE` (`nonCoherentAtomSize` alignment satisfied by construction). Covered by `test_noncoherent_flush_invalidate_path` (forces the non-coherent path and exercises the real calls); sustained after the correction: 0.903 tok/s, identical IDs. Mapping/range coherence: `create_buffer` keeps `alloc_size` (`mr.size`), the three mapping paths (`write_buffer`/`read_buffer`/`map_buffer`) map the whole allocation from offset 0 with `VK_WHOLE_SIZE` and record `mapped_size == alloc_size`, so the flush/invalidate range (`WHOLE_SIZE` from 0) reaches exactly the allocation end; the Borealis no-unmap policy for large mappings is unchanged. Covered by `test_mapping_covers_allocation`; sustained after the adjustment: 0.878 tok/s (single run), identical IDs.

### Phase F commands
```sh
.venv-vulkan/bin/python /tmp/opencode/dev_real_infer.py
.venv-vulkan/bin/python /tmp/opencode/dev_real_isolate.py
.venv-vulkan/bin/python /tmp/opencode/dev_real_layer_diff.py
.venv-vulkan/bin/python /tmp/opencode/dev_real_sustained.py
.venv-vulkan/bin/python /tmp/opencode/dev_real_gdn.py
.venv-vulkan/bin/python /tmp/opencode/dev_real_text.py
.venv-vulkan/bin/python /tmp/opencode/dev_real_text_cpu.py 100
.venv-vulkan/bin/python /tmp/opencode/dev_real_profile_moe.py
.venv-vulkan/bin/python /tmp/opencode/dev_real_moe_validate.py
.venv-vulkan/bin/python /tmp/opencode/dev_real_text_faseG.py
.venv-vulkan/bin/python /tmp/opencode/dev_splitk_bench.py
.venv-vulkan/bin/python /tmp/opencode/dev_real_profile_fmt.py
.venv-vulkan/bin/python /tmp/opencode/dev_real_text_faseH100.py
.venv-vulkan/bin/python /tmp/opencode/dev_transposed_bench.py
.venv-vulkan/bin/python /tmp/opencode/dev_faseI_cpu_profile.py
.venv-vulkan/bin/python /tmp/opencode/dev_faseI_cprofile.py
.venv-vulkan/bin/python /tmp/opencode/dev_sharedx_bench.py
.venv-vulkan/bin/python /tmp/opencode/dev_cold_bench.py
.venv-vulkan/bin/python /tmp/opencode/dev_real_text_gdnJ.py
.venv-vulkan/bin/python /tmp/opencode/dev_audit_harness.py 100 /tmp/opencode/real_text_faseH100.json
.venv-vulkan/bin/python /tmp/opencode/dev_long_context.py
```

## 12. Outstanding work (priority order)

Status after the integrated audit (0.931 tok/s median; 1 tok/s goal still open). Closed by the audit: QSA limits without truncation, resident attention without KV readback, batched KV writes, command-buffer lifecycle, pipeline/FWHT cache, explicit positions, multi-bridge isolation and the real growth test (see audit section).

1. **Profiling**: done in Phases H–J (per-component, per-format, cProfile, microbenchmarks). The T=1 autoregressive ceiling with current shaders is characterized: GEMV compute/latency on Borealis + ~0.5 s of CPU (cold, GDN, Python).
2. **Exhausted with a negative result** (do not reopen without new evidence): `x` in shared memory on transposed kernels (Phase J P1, worse in 5/6 shapes); submission batching alone (measured ~13% in expert microbench, already applied where it mattered); parallel cold fetch and larger cold cache (Phases H/J, no sustained gain); DN rotations on GPU (Phase I, worse); workgroup 256 (Phase H, worse sustained).
3. **Exhausted with a neutral result**: cold-load copies (isolated bench −6% on miss, sustained within variance; zero-copy in the shared codec reverted for safety); persistent Vulkan GDN without readback (0.721 tok/s, flag off by default; conv remains on CPU in both paths).
4. **Open — next architecture off this track**: speculative verification/MTP with block GEMMs (several tokens per iteration). A separate line by user decision; do not mix with autoregressive measurements.
5. **Open — measurement**: long-term numerical parity vs CPU on the real checkpoint (long prompts, >100 tokens) and thermal variance between sustained runs (cool down between 100-token benchmarks).
6. **Open — full GPU GDN only if measured first**: conv+delta fusion in one kernel was estimated ≤0.05 s/token; reconsider only with an isolated measurement that justifies it.

Done and closed in earlier phases (do not reopen except on regression): resource persistence (A), dense/block-16/NVFP4/GDN-step kernels (B), fixture end-to-end (C), QSA+KV (D), KV descriptor-set and `VulkanDenseLinear` persistence (Phase F fixes), routed experts + true LM packing + persistent head/dense (G), split-K + per-layer batching + GPU dense rotations (H), transposed layout (I), persistent GDN step without readback and Vulkan-local copy elimination (J), full integrated audit (post-J).

---

## 13. Blockers requiring user intervention

None. All work so far stayed inside the authorized workspace and did not require privileged operations, driver changes, or Ollama interaction.

Historical driver defect (not a current blocker): `vkUnmapMemory` segfaults on large mapped allocations under Borealis; current design avoids mapping large buffers, so development continues without intervention.

---

## 14. Reproducible commands

```sh
cd /home/kurai021/Projects/lookatmyquant
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.
.venv-vulkan/bin/python -m pytest -p no:cacheprovider tests/test_vulkan_backend.py -q
.venv-vulkan/bin/python /tmp/opencode/dev_validate_gemv.py
.venv-vulkan/bin/python /tmp/opencode/dev_validate_lm.py
.venv-vulkan/bin/python /tmp/opencode/dev_validate_fwht.py
.venv-vulkan/bin/python /tmp/opencode/dev_validate_linear.py
.venv-vulkan/bin/python /tmp/opencode/dev_validate_moe.py
.venv-vulkan/bin/python /tmp/opencode/dev_validate_qsa_rank.py
.venv-vulkan/bin/python /tmp/opencode/dev_validate_qsa_attn.py
.venv-vulkan/bin/python /tmp/opencode/dev_validate_kvcache.py
.venv-vulkan/bin/python /tmp/opencode/dev_cached_generation.py
.venv-vulkan/bin/python /tmp/opencode/dev_cached_lengths.py
.venv-vulkan/bin/python /tmp/opencode/dev_long_context.py
.venv-vulkan/bin/python /tmp/opencode/dev_scaling.py
.venv-vulkan/bin/python /tmp/opencode/dev_phase_e_perf.py
.venv-vulkan/bin/python /tmp/opencode/dev_gdn_margin.py
```
