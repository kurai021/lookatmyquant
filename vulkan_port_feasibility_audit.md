# LookAtMyQuant — Vulkan Port Feasibility Audit

**Scope:** read-only audit of `/home/kurai021/Projects/lookatmyquant` @ exact HEAD **`42cd33945fe88e9908b16f2dfe5f41d025f16cb0`** (branch `main`; clean worktree; verified to equal remote `HEAD`). No repository files, host configuration, Vulkan stack, Ollama installation, or model artifacts were modified. No packages/tools were installed; no model weights were downloaded. Public metadata JSON/JSON metadata files were read only.

**Evidence labels:** **[V]** verified directly (source/metadata/host query); **[D]** derived from verified facts; **[A]** assumption; **[U]** unknown. Every material finding cites a path and symbol/line.

---

## 0. Host environment (actual machine)

### 0.1 Verified capabilities

| Item | Verified value | How obtained |
|---|---|---|
| ICD | `/usr/share/vulkan/icd.d/asahi_icd.aarch64.json` → `/usr/lib/libvulkan_asahi.so`, `api_version 1.4.363` | ICD JSON (read-only) |
| Native `vulkaninfo` | **absent**; only x86-64/FEX copies exist (`Steam …/bin/vulkaninfo`, `/usr/share/guestos/fex-mesa/usr/bin/vulkaninfo`), not used | `file`/`ldd` |
| Host query method | read-only `ctypes` calls into `/usr/lib/libvulkan.so.1` (no files created) | `vkEnumerateInstanceVersion`, `vkCreateInstance`, `vkEnumeratePhysicalDevices`, `vkGetPhysicalDeviceProperties{,2}`, `vkGetPhysicalDeviceFeatures2`, `vkEnumerateDeviceExtensionProperties`, `vkGetPhysicalDeviceMemoryProperties`, `vkGetPhysicalDeviceQueueFamilyProperties` |
| Instance API | `0x40416b` = **Vulkan 1.4.363** | `vkEnumerateInstanceVersion` |
| Device | **`Apple M2 Pro (G14S B1)`**, `deviceType=INTEGRATED_GPU(1)`, `vendorID=0x10005` (Mesa), `deviceID=0x6020`, `driverVersion=0x6802063` | `VkPhysicalDeviceProperties` |
| Device tree / kernel | `apple,j474s`, `apple,t6020`; `Linux … 7.3.0-11-1-ARCH aarch64` | `/proc/device-tree/compatible`, `uname -a` |
| Driver identity | `driverID=0x23`, `driverName="Borealis"`, `driverInfo="Mesa 26.3.0-devel (git-a47a8a6766), Borealis, derived from Honeykrisp"`; `conformanceVersion=[0,0,0,0]` | `VkPhysicalDeviceDriverProperties` (sType `1000196000`) |
| Honeykrisp linkage | Driver strings contain `hk_report_honeykrisp_driver_id` and *“Report VK_DRIVER_ID_MESA_HONEYKRISP instead of the Borealis ID…”* → active ICD is the Asahi/Borealis driver derived from Honeykrisp | `strings /usr/lib/libvulkan_asahi.so` |
| Queue families | **1** family, flags `0xf` (graphics+compute+transfer+sparse), `queueCount=1`, `timestampValidBits=64` | `vkGetPhysicalDeviceQueueFamilyProperties` |
| Key limits | `maxStorageBufferRange=0xffffffff` (4 GiB), `maxComputeSharedMemorySize=32768`, `maxComputeWorkGroupInvocations=1024`, `maxComputeWorkGroupSize=[1024,1024,1024]`, `minStorageBufferOffsetAlignment=4`, `minUniformBufferOffsetAlignment=64`, `minMemoryMapAlignment=16384`, `nonCoherentAtomSize=64` | `VkPhysicalDeviceLimits` |
| Extensions | **175**, including `VK_KHR_16bit_storage`, `VK_KHR_8bit_storage`, `VK_KHR_shader_float16_int8`, `VK_KHR_shader_integer_dot_product`, `VK_KHR_shader_bfloat16`, `VK_KHR_cooperative_matrix`, `VK_EXT_descriptor_indexing`, `VK_KHR_timeline_semaphore`, `VK_KHR_buffer_device_address`, `VK_KHR_synchronization2`, `VK_EXT_subgroup_size_control` | `vkEnumerateDeviceExtensionProperties` |
| Core features | 16-bit storage (all), 8-bit storage (all), `shaderFloat16=1`, `shaderInt8=1`, `descriptorIndexing=1`, `bufferDeviceAddress=1`, `timelineSemaphore=1`, `scalarBlockLayout=1`, `vulkanMemoryModel=1` (device scope), `subgroupSizeControl=1`, `computeFullSubgroups=1`, `shaderIntegerDotProduct=1`, `synchronization2=1`, `maintenance4=1`; **absent:** `shaderBufferInt64Atomics`, `shaderSharedInt64Atomics`, `samplerFilterMinmax`, `vulkanMemoryModelAvailabilityVisibilityChains` | `vkGetPhysicalDeviceFeatures2` with Vk1.1/1.2/1.3 feature chains |
| Subgroups | size **32**, `supportedStages=0x3f` (compute+fragment), `supportedOperations=0x6ff` (basic, vote, arithmetic, ballot, shuffle, shuffle-relative, cluster, quad, rotate), `quadOperationsInAllStages=1` | `VkPhysicalDeviceSubgroupProperties` |
| Memory | **1 heap**, size **8,227,127,296 B = 7.662 GiB**, `DEVICE_LOCAL`; 2 types, both device-local + host-visible + host-coherent; type0 also `HOST_CACHED` | `vkGetPhysicalDeviceMemoryProperties` |
| Heap sizing note | Driver string: *“Percentage of total system memory to report as gpu heap memory (0 = driver default)”*; observed 7.66 GiB ≈ 50% of 16 GB **[D]** | `strings /usr/lib/libvulkan_asahi.so` |
| Shader tools | `glslc 2026.4` (default SPIR-V 1.0; `--target-env` max `vulkan1.2`), `glslangValidator 16.6.0` (SPIR-V 1.6), `spirv-val 2026.4` (`--target-env vulkan1.3|vulkan1.4` supported) | `--version` / `--help` |
| Host RAM | `total 15 GiB`, `used 4.9 GiB`, `available 10 GiB`, swap 7.7 GiB; 304 GiB free disk on `/home` | `free -h`, `df -h` |
| Env overrides | No `VK_*`, `HK_*`, `ASAHI_*`; only `MESA_SHADER_CACHE_MAX_SIZE=4G` | `env` |
| Ollama | present (`/usr/local/bin/ollama`, `~/.ollama`) — **not touched** | read-only check |

### 0.2 Capabilities required by the proposed design but **not yet verified**

| Required capability | Why needed | Status |
|---|---|---|
| Logical device creation with all needed features enabled | Feature bits are *supported*, not enabled; validation layer not exercised | **[U]** — Test 0 |
| Real SPIR-V compile + `spirv-val --target-env vulkan1.4` path for target shaders | `glslc` stops at Vulkan 1.2 semantics; need glslang or validation workaround | **[U]** — Test 0 |
| Actual compute dispatch produces correct results on Borealis | API version ≠ conformance; `conformanceVersion=0.0.0.0` | **[U]** — Tests 2–6 |
| Allocation of ~5 GiB inside a 7.66 GiB reported heap, plus staging | Resident pack = 4.94 GiB (§5) | **[U]** — Test 0/4 |
| Oversubscription beyond reported heap | Unified-memory semantics differ from CUDA UVA/Metal | **[U]** — Test 0/9 |
| Host-visible/coherent memory performance and coherency semantics | Cold-expert staging, KV staging | **[U]** — Test 4 |
| Timeline-semaphore / BDA / descriptor-indexing behavior under load | Synchronization and indirect expert dispatch | **[U]** — Tests 4–6 |
| Subgroup operation stability at size 32 for FWHT/reductions | RHT, split-K GEMV, top-k | **[U]** — Tests 2–3 |
| Driver-specific workarounds (watchdog, compute kick, heap % tunable) | Strings show tunables (`HK_*`, `hk_compute_timeout_ms`) but behavior unmeasured | **[U]** — Test 0 |

**Audit limitation:** no native `vulkaninfo`, no Vulkan conformance run, no device creation/dispatch performed, no shader compiled. All feature claims are *reported support*, not demonstrated behavior.

---

## 1. Repository architecture report

### 1.1 Canonical implementation
There is **no single backend-neutral Qwen4 model class**. Two near-line-for-line backend twins exist:

- **CUDA engine:** `Qwen4CUDAModel` (`runtime_cuda/qwen4/model.py:1790`), `forward` `:2011`, `prefill` `:2172`, `_run_core_body` `:1964`; layer `Qwen4DecoderLayer` `:1343`.
- **MLX engine:** `Qwen4MLXModel` (`runtime_mlx/qwen4/model.py:1904`), `__call__` `:2018`, `prefill` `:2076`; layer `Qwen4DecoderLayerMLX` `:1440`.

The specification is carried by **shared portable Python/NumPy** modules, not by either model file: `runtime_cuda/qwen4/codec.py` (docstring L1–4: *“Pure Python + NumPy (no MLX or CUDA required), imported by both…”*), `runtime_cuda/format_metadata.py`, `runtime_cuda/qwen4/embedding.py`, and constants from `runtime_mlx/vision_common.py` (`IMAGE_TOKEN_ID=248056` L31, `MROPE_SECTION=(11,11,10)` L30). **[V]**

### 1.2 Platform markers
`pyproject.toml:17–18`: `mlx`/`mlx-lm` only under `sys_platform == 'darwin' and platform_machine == 'arm64'`. No Linux/aarch64 marker, no Vulkan dependency anywhere (repo-wide grep = 0). On Linux ARM64 the default install yields only `numpy`, `pillow`, `huggingface-hub`; CUDA requires `[cuda]` extra with `torch==2.14.0`. **[V]** The MLX runtime is therefore a **behavioral reference only**, not a Linux backend.

### 1.3 Scope exclusions verified
- `runtime_swift/` = **Inkling-2-Mini** iOS/macOS package only (`Package.swift:4–22`, `Sources/…/Inkling.swift:1281`), **zero Qwen4 code**. **[V]**
- `runtime_cuda/turbo4/deltanet.py:1–14` = **Qwen3.5-4B Turbo4 SM90** kernels, not canonical Qwen4 GDN. **[V]**
- Canonical Qwen4 GDN: `runtime_cuda/qwen4/triton_kernels.py::fused_qwen4_deltanet_decode_bt1 :908`, `…verify_tk :975`, `…prefill :1238`; MLX inline Metal `_QWEN4_GDN_*` `runtime_mlx/qwen4/model.py:251–350`, invoked in `_run_gdn :1583`. **[V]**

### 1.4 File-by-file dependency map (condensed)

| Path | Key symbols | Imported/called by | Backend ownership | Text-only required? |
|---|---|---|---|---|
| `runtime_cuda/qwen4/codec.py` | `Qwen4Config:135`, `FMT_TO_ID:241`, `SplitRouters:300`, `PLETableReader:417`, `ColdExpertBlobStore:742`, `decode_trellis_np:360`, `fwht_pow2_np:320`, `compute_qwen4_ngram_ids_np:684` | both `model.py`, `embedding.py`, `inspection.py`, both `mtp.py`, CLIs | Shared P/N (lazy torch/mlx only at `:502/:513`) | **Yes** |
| `runtime_cuda/format_metadata.py` | `PERIODIC_RTR_KSEQ:11`, `is_rtr_fmt:20`, `rtr_wpr:24`, `rtr_bit_offsets:39`, `normalized_hadamard:47`, `e4m3_table_np:74`, Inkling `ID_TO_FMT:58` | both models, codec, MLX inkling kernels, `vision_common.py:22` | Shared P/N | **Yes** |
| `runtime_cuda/qwen4/embedding.py` | `StreamingEmbedding:21`, `open_if_dense:31`, `lookup:96` | both embed classes (`model.py:355`, MLX `:577`) | Shared P/N | **Yes** |
| `runtime_mlx/vision_common.py` | `MROPE_SECTION:30`, `IMAGE_TOKEN_ID:31`, mrope helpers | CUDA model `:57`, codec `:20`, inspection `:10` | Shared P/N despite path | **Yes** (constants); vision helpers optional |
| `runtime_cuda/downloads.py` | `resolve_path:72`, `resolve_with_hub_cache:58` | codec `:22`, inspection `:9`, `__init__:11` | Shared P/N | Optional (local packs) |
| `runtime_cuda/qwen4/model.py` | `Qwen4CUDAModel:1790`, `PackedQwen4Linear:235`, `…LMHead:432`, `…MoE:560`, `Qwen4Cache:976`, `Qwen4GatedResidual:893` | `runtime_cuda/__init__.py:117`, `server.py`, `mtp.py` | PT-CUDA/Triton | Yes (CUDA only) |
| `runtime_cuda/qwen4/attention.py` | `KV_MODES:11`, `quantize_kv:14`, `select_qsa_groups:36`, `qsa_attention_torch:88`, `HostKVStaging:167`, `attend:241` | CUDA model `:988`, `_run_full_attn_common:1620+` | PT-CPU + Triton | Yes (CUDA full-attn layers) |
| `runtime_cuda/qwen4/triton_kernels.py` | GDN `:908/:975/:1238`, `int8_row_gemv:1040`, `fused_qwen4_rms_norm:1128`, HC `:1169/:1197`, QSA `:1365/:1522` | CUDA model `:58–73`, attention `:8` | Triton/CUDA + PT-CPU fallbacks | Yes for full-fidelity CUDA |
| `runtime_cuda/inkling/formats.py` | `hadamard_factors_np:60`, `rht_in/out:123/132`, `decode_trellis:170`, `decode_lm:201`, `decode_nvfp4:234`, `effective_weight:206` | CUDA model `:32–38`, `rht.py:19`; **real** CPU embed/fallback path `:416–420`, `:224–228` | PT-CPU reference **and** hot-path fallback | Yes on CUDA |
| `runtime_cuda/inkling/rht.py`, `gemv.py`, `inkling/triton_kernels.py` | `rht:264`, `packed_gemv:650`, `DenseStageGEMV:881`, `packed_matmul:128` | lazy imports from CUDA model `:107/:202/:221`, etc. | Triton/CUDA + JIT CUDA C++ | Yes for CUDA |
| `runtime_cuda/inkling/reference.py` | `load_reference` (Inkling2Loop) | **no Qwen4 caller** | Reference-only PT-CPU | No |
| `runtime_mlx/qwen4/model.py` | `Qwen4MLXModel:1904`, `…MoEMLX:785`, `_qsa_attention:1377`, Metal GDN `:251–350` | MLX CLI/runtime; CUDA CLI benchmark `:146` | MLX/Metal | Yes for MLX reference |
| `runtime_mlx/inkling/{kernels,fast_kernels}.py` | `trellis_dense_matmul:421`, `DenseStage:1566`, `UnifiedMoESide:2903`, `FMT_ID:42` | MLX qwen4 model `:54–67` | MLX/Metal | Yes for MLX |
| `runtime_mlx/inkling/model.py` | `logits_to_probs:352` | MLX model `:68` | MLX/Metal | Yes for MLX sampling |
| `runtime_cuda/qwen4/{vision,mtp}.py`, `runtime_mlx/qwen4/{vision,mtp}.py` | vision tower, native MTP drafters | loaders/CLI | PT-CUDA / MLX | **No / Optional** |

### 1.5 Duplication and coupling to isolate
1. **Mirrored class families** for every role (`PackedQwen4Linear`/`…MLX`, `…MoE`/`…MoEMLX`, `Qwen4Cache`/`…MLX`, etc.) — reimplementing each projection, MoE, head, norm, RoPE, GDN, attention. **[V]**
2. **Two GDN implementations** (Triton vs inline Metal) and **two decoder implementations** (`formats.py` reference vs `kernels.py`/`fast_kernels.py`). **[V]**
3. **Bidirectional package coupling:** MLX model imports CUDA codec/embedding (`runtime_mlx/qwen4/model.py:28–49`); CUDA model imports `runtime_mlx.vision_common` (`runtime_cuda/qwen4/model.py:57`); CUDA CLI calls MLX streaming (`runtime_cuda/cli.py:146`). Importing either `model.py` pulls in its accelerator at module scope. **[V]**
4. **Engine key `"qwen4"`** dispatches to `stream_qwen4_cuda` (`runtime_cuda/__init__.py:114–135,400–409`); a Vulkan backend needs a distinct key. **[V]**

**Clean seam for PoC:** reuse `codec.py`, `format_metadata.py`, `embedding.py`, vision constants; write new Vulkan decoder-layer/MoE/GDN/attention/head kernels; avoid both `model.py` files. **[D]**

---

## 2. Quantization format inventory

### 2.1 Three distinct ID namespaces — must not be confused **[V]**

| Format | Qwen4 serialized ID (`codec.py:241`) | Inkling on-disk ID (`format_metadata.py:58`) | Metal dispatch ID (`fast_kernels.py:42`) |
|---|---|---|---|
| `rtr1` | 0 | 3 | 3 |
| `rtr2` | 1 | 4 | 4 |
| `rtr3` | 2 | 5 | 5 |
| `rtr4` | 3 | 6 | 6 |
| `lm4` | 4 | — | — |
| `lm5` | 5 | — | — |
| `lm6` | 6 | — | 10 |
| `lm8` | 7 | — | 11 |
| `nvfp4r` / `nvfp4` | 8 | 7 | 7 |
| `fp16` | 9 | — | — |
| `mean` | 10 | — | — |
| `rtr1p5`/`rtr2p25`/`rtr2p5`/`rtr2p75`/`rtr3p5`/`rtr5` | 11/12/13/14/15/16 | periodic (same names) | 12/13/14/15/16/17 |

Using an Inkling ID on a Qwen4 tensor silently changes the decoder (e.g., Qwen4 `0`=`rtr1` vs Inkling `0`=`ht1`, a hashed 4-weight format with `0x9E3779B1` multiplier and 512-entry table). **[V/D]**

### 2.2 Formats actually present in the target artifact **[V — public metadata]**

HF repo `shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-5.3-17.5GB`, sha `641679dd…`, `usedStorage=22,074,499,474 B`.

- `manifest.json → format_counts`: **`rtr5 108, lm6 168, lm8 111, rtr2 1504, rtr1p5 1728, rtr2p25 1568, rtr2p75 2080, rtr3 3680, rtr4 4838, rtr3p5 3616, lm5 9, fp16 22, rtr2p5 1472`** → 13 weight formats.
- **Absent from weight counts:** `rtr1`, `lm4`, `nvfp4r`, `mean`.
- `ple_ngram_meta.json`: 160,003,584 rows × dim 128, 21 buckets using **`lm4`, `rtr3`, `lm6`, `rtr2`** (plus `mean`/`zero` sentinel support in code). So `lm4` occurs **only in the PLE table**.
- `embed_meta.json`: one `fp16` bucket covering all 248,320 rows (payload is **BF16**, see below). `head_meta.json`: 12 buckets of `fp16`, `lm8`, `rtr5`, `lm6`.
- `nvfp4r` appears only in the optional MTP drafter/fixtures (`runtime_cuda/qwen4/model.py:2378`, `tests/test_qwen4_runtime.py:215`), **not** in the inspected target pack's weight metadata.
- `layer_00_meta.json`: e.g. `gu_formats {rtr2:44, rtr1p5:5, rtr2p25:13, rtr2p75:9}`, `dn_formats {rtr3:30, rtr2p25:14, rtr4:13, rtr3p5:9, rtr2p75:5}`, `hot_count=71`, `cold_count=185`; cold offsets `0, 925696, 1753088, …` all divisible by **4096**, `nbytes` excludes padding. **[V]**

### 2.3 Per-format decoding facts **[V unless noted]**

**Row-trellis `rtr*`:** `PERIODIC_RTR_KSEQ` steps (`format_metadata.py:11`): `rtr1 (1,)`, `rtr2 (2,)`, `rtr3 (3,)`, `rtr4 (4,)`, `rtr1p5 (1,2)`, `rtr2p25 (2,2,2,3)`, `rtr2p5 (2,3)`, `rtr2p75 (2,3,3,3)`, `rtr3p5 (3,4)`, `rtr5 (5,)`. Each column is a **12-bit state** indexed into a **4096-entry FP32 LUT**; `rtr_wpr` (`:24`) requires whole periods and whole 32-bit words; `rtr_bit_offsets` (`:39`) places the **last column at bit 0** (reversed, little-endian `uint32`); decode appends a zero word for cross-word straddle; `W = lut[state] * scale_fp16`, per-row scale. CPU ref `codec.py::decode_trellis_np :360`, PyTorch `formats.py::decode_trellis :170`. Input RHT always; output RHT iff `out_rot` true. Vulkan can decode directly from packed SSBO; 16 KB LUT fits shared memory; unpacked intermediate optional (helps prefill GEMM). **[D]**

**LM family:** `lm4` 4-bit 2/byte (`codec.py:344`), `lm5` 5-bit little-endian cross-word (`:349`), `lm6` 4 codes/3 bytes (`:338`), `lm8` 1 byte/code (`:336`). LUT = `2^bits` levels (16/32/64/256), scale FP16 per row, value `levels[idx]*scale` in FP32. CPU `unpack_lm_codes_np :334`; PyTorch `formats.py::decode_lm :201`; MLX `kernels.py:700+/778+`. Direct Vulkan decode trivial. **[D]**

**`nvfp4r` (ID 8):** `codes uint8[m,n/2]` low nibble first, E2M1 table `codec.py:E2M1_NP :237`; `block_scales uint8[m,n/16]` E4M3 via `e4m3_table_np :74` (NaN code → 0); FP32 `outer`; **input-only block-16 Hadamard** with packed 16-sign vector `s_blk`, `_block16_rht_in` (`runtime_cuda/qwen4/model.py:154`); **no output RHT** (`codec.py:268`). Not identical to Inkling NVFP4 (`formats.py:235` docstring “No rotation”). Present only in optional drafter for this target. **[V]**

**`fp16`:** despite name, payload is **little-endian BF16** (`decode_bf16_bytes_np` shifts `u16<<16` then views float32, `codec.py:389`); bit-exact reinterpret, no codes/LUT/rotation. **[V]**

**`mean`:** PLE bucket sentinel — returns one stored vector for all rows (`codec.py:632`), no payload, no kernel. **[V]**

**RHT signs:** bit-packed little-endian `uint8[...,n//8]`, expanded to ±1 by `unpack_signs_np :255`; `s_in` length n, `s_out` length m, `s_blk` length 16. Normalized Hadamard `normalized_hadamard :47`; input multiply-before, output multiply-after. **[V]**

**4096 distinction:** trellis LUT has 4096 states; `PLE_BLOCK_ROWS=4096` (`codec.py:248`) is the n-gram row-block size — unrelated. **[V]**

### 2.4 Precision constraints
- Trellis/LM index extraction and BF16 reinterpret: **bit-exact**; FP32 LUT×scale multiply. Existing tolerances: `atol=1e-4, rtol=0` for CUDA decode parity (`tests/test_qwen4_runtime.py:705`), `max_abs_err<1e-6` vs float64 (`tests/test_formats.py:216`).
- NVFP4: `max_abs_err ≤ 1e-6·max|want|` (`test_formats.py:260`).
- RHT: CUDA rel_err ~1e-7 (`rht.py:1–9`); MLX tolerance <3e-3 due to TF32-class mantissa. Vulkan should target FP32 ~1e-7, accept ~3e-3 only if subgroup FP16/TF32-like path is used. **[V/D]**

---

## 3. Backend compatibility matrix

| Capability | CPU ref | MLX/Metal | CUDA/Triton | Generic Vulkan required | Active driver (Borealis) |
|---|---|---|---|---|---|
| Portable decode (NumPy/torch) | ✅ `codec.py`, `formats.py` | ✅ via shared codec | ✅ via shared codec | ✅ reuse unchanged | N/A |
| Packed GEMV/GEMM | ✅ float64 matmul | ✅ Metal `DenseStage` | ✅ Triton `packed_gemv` | ❌ rewrite | features ✅, behavior **[U]** |
| RHT/FWHT | ✅ `fwht_pow2_np` | ✅ `fast_kernels` | ✅ warp-shuffle/CUDA C++ | ❌ rewrite (subgroup) | subgroup 32 + ops **[V]**, stability **[U]** |
| 8/16-bit storage | N/A | N/A | N/A | ✅ required | ✅ supported |
| FP16 shader arithmetic | N/A | ✅ | ✅ | ✅ required | ✅ `shaderFloat16=1` |
| INT8 dot product | N/A | ✅ | ✅ | ✅ optional accel | ✅ `shaderIntegerDotProduct=1` |
| Descriptor indexing / BDA | N/A | N/A | N/A | optional (expert dispatch) | ✅ supported |
| Timeline semaphores | N/A | N/A | ✅ events | ✅ optional sync | ✅ `timelineSemaphore=1` |
| Cooperative matrix | N/A | N/A | ✅ tensor cores | optional prefill | ✅ extension present, feature **[U]** |
| 64-bit atomics in shaders | N/A | N/A | ✅ | not required | ❌ absent (avoid design) |
| Compute queue | N/A | ✅ | ✅ | ✅ mandatory | ✅ 1 family, compute+transfer |
| Host-visible coherent memory | N/A | unified | pinned/UVA | ✅ mandatory staging | ✅ both types device-local+host-visible |
| Memory heap available | RAM | unified 16 GB | VRAM | ≥~5 GiB for pack | ⚠️ 7.66 GiB reported |
| Conformance | N/A | N/A | N/A | not assumed | ⚠️ `conformanceVersion=0.0.0.0` |
| Native diagnostics | N/A | N/A | `nvidia-smi` | `vulkaninfo` | ❌ absent (x86/FEX only) |

---

## 4. Storage, split layout, I/O, and memory analysis

### 4.1 Target metadata facts **[V — public JSON]**

`manifest.json`: `format=qwen4-packed-1-split`, `num_layers=40`, `hot_experts=1956`, `cold_experts=8284`, `alignment_bytes=4096`, `hot_expert_payload_bytes=2,548,680,960`, `cold_expert_bytes=9,572,122,624`, `cold_padding_bytes=16,435,456`, `gpu_weight_bytes=4,593,503,416`, `peak_ram_est_bytes=5,299,503,416` (= hot weights 4.5935 GB + `kv_and_runtime_gb=0.45` + `lru_mb=256`), `ple_gb=6.876`, `embed_gb=1.019`, `total_disk_gb=22.095`, `router_modes=[stock,balanced,fast]`, `default_router_mode=stock`, `head_gb=0.374`, `lut_bytes=166,248`.

`config.json`: `hidden_size=2048`, `num_hidden_layers=40`, `num_experts=256`, `num_experts_per_tok=8`, `moe_intermediate_size=512`, `shared_expert_intermediate_size=512`, `vocab_size=248320`, `head_dim=256`, `num_attention_heads=16`, `num_key_value_heads=2`, `full_attention_interval=4` → **10 full-attention + 30 linear-attention layers**, `partial_rotary_factor=0.25`, `hc_count=4`, `hc_lowrank=256`, `indexer_budget=2048`, `indexer_compress_ratio=4`, `indexer_n_heads=4`, `indexer_head_dim=128`, `ple_layer_ids=[2]` (PLE at 0-based layer 1, via `has_ple=(layer_idx+1) in cfg.ple_layer_ids`, `runtime_cuda/qwen4/model.py:1384`), `linear_conv_kernel_dim=4`, `linear_num_key_heads=16`, `linear_num_value_heads=32`, `linear_key/value_head_dim=128`, `mamba_ssm_dtype=float32`, `max_position_embeddings=1,048,576`.

`embed_meta.json`: one `fp16` bucket, 248,320×2048 → 1,017,538,560 B ≈ 1.019 GB, streamed. `head_meta.json`: 12 buckets, `fp16/lm8/rtr5/lm6`. `ple_ngram_meta.json`: `bin_bytes=6,712,925,184`, 21 buckets, `block_rows=4096`.

### 4.2 Cold expert storage **[V]**
- `ColdExpertBlobStore` (`codec.py:742–814`): one FD per layer from `experts.cold_file`; `cold_index[e] = {offset,nbytes,gu_fmt,dn_fmt,parts[]}`, parts sequentially laid out with `pos` accumulation; `dtype_map` supports only `uint8/int8/int32/uint32/float16/float32`. **[V]** (`codec.py:757–803`)
- Resident vs cold: decided by slot `>=0` (`model.py:605–606`, `expert_slab_formats` `codec.py:263`); `_run_one_expert` branches at `model.py:741–764` vs `:766–802`. Fast zero-sync MoE disabled for split (`:649–652`). **[V]**
- **Serialization:** one global `Lock` wraps cache lookup + disk read + parse + eviction (`codec.py:778–813`). **No concurrent cold reads**; test confirms 8 concurrent calls → 1 miss/7 hits, identical dict object (`tests/test_qwen4_runtime.py:1000–1014`). **[V]**
- **No async I/O, prefetch, double buffering, or read-ahead** anywhere in qwen4 runtime (grep empty). No `O_DIRECT`/`madvise`/`io_uring`. **[V]**
- Cache 256 MiB (`codec.py:745`, `model.py:1798`), LRU `OrderedDict`; eviction subtracts array nbytes but insertion adds metadata `pos` (minor accounting drift). **[V]** (`codec.py:805–813`)
- Published offsets are genuinely 4096-aligned; `nbytes` excludes padding (`layer_00_meta.json`; fixture writer `tests/test_qwen4_runtime.py:537–562`).

### 4.3 PLE table **[V]**
- `PLETableReader` (`codec.py:417–681`): compact (`ple_ngram.bin`+index+meta) or `bf16_sharded`; mmap index zero-copy views (`bucket_ids uint8`, `block_prefix uint32`, `PLE_BLOCK_ROWS=4096`) `:522–531`; hot-bucket pinning walks buckets in metadata order up to `ple_ram_budget_bytes` (default **`ple_ram_mb=0.0`**, so no pinning by default — `model.py:1799`, `codec.py:444`); 16-worker `ThreadPoolExecutor` with blocking `pool.map` `:429,607–608,652–656`; dedup via `np.unique(..., return_inverse=True)` `:601`; decode trellis/LM → inverse RHT `fwht_pow2_np × s_in` `:660–679`. Backend-independent (pure NumPy; tiny torch/mlx loads only at `:498–520`). **[V]**

### 4.4 Streaming embeddings **[V]**
- `open_if_dense` requires exactly one `fp16` bucket (`embedding.py:31–34`); parses 8-byte safetensors header, `data_start=8+header_len`, bounds checks `:40–53`; `row_bytes=4096` at dim 2048. `lookup()` iterates one **blocking `_pread_exact` per unique token** (`:96–108`); result `np.float32` → `torch.from_numpy` → `.to(bfloat16)` → `.to(device)` (`model.py:399,423–429`) = ≥2 CPU allocations/copies + H2D. No pinned staging. **[V]**

### 4.5 Storage/transfer diagram (with every copy and sync)

```
SSD / page cache
 ├─ COLD EXPERT
 │   os.pread(fd, nbytes, offset)            codec.py:791 / _pread_exact:395   [SYNC, global Lock:778]
 │   → bytes copy (short-read path)          :397
 │   → np.frombuffer(...).reshape().copy()   :801   [ALLOC+COPY per part]
 │   → LRU dict (≤256 MiB)                   :807–812 [ALLOC]
 │   → torch.from_numpy(...).to(device)      model.py:772–802 [ALLOC + H2D]
 │     [SYNC: topk_idx.cpu() :863; index_add_ :870]
 │   → Vulkan buffers (hypothetical)
 ├─ PLE n-gram (layer 1)
 │   index mmap → np.frombuffer views         codec.py:523–531 [ZERO-COPY]
 │   pread pool.map (16 workers)              :607–608,652–656 [SYNC barrier]
 │   decode → FWHT inverse                    :660–679 [ALLOC float32]
 │   → torch.from_numpy→bf16→device           model.py:1441–1442 [ALLOC+dtype+H2D]
 └─ EMBEDDING
     header pread                             embedding.py:40–44 [tiny]
     per-token pread 4096 B                   :105–107 [SYNC × unique tokens]
     → np.empty float32                       :103 [ALLOC]
     → torch→bf16→device                      model.py:399,425,429 [COPY+H2D]
```

**Minimal PoC storage design [D]:** (1) keep `cold_index` extents and assert 4096 alignment at load; (2) move lock to cache only, use per-key/sharded locks so distinct experts read in parallel; (3) batch all `(layer,eid)` from one decode step, dedup, issue one parallel pread wave (pattern already in `PLETableReader`), then one H2D per layer; (4) reusable pinned/mapped staging buffer sized to largest expert, decode in place; (5) only then consider prefetch/double buffering gated on measured hit rate. Do **not** assume current CUDA/MLX I/O can be reused unchanged.

### 4.6 Traffic and 16 GB feasibility

- README (`README.md:26–31`): `fast` router ≈ **79.0 MB/token** cold reads, `stock` ≈ 1.81×; 12.8 tok/s (M5 Max) / 3.7 (H100). **[V — documented, not measured here]**
- **[D]** 40 layers × 8 experts = 320 visits/token; cold fraction 8284/10240 ≈ 80.9% ⇒ ~259 cold visits/token; 79 MB ÷ 259 ≈ **0.30 MB per cold expert** (consistent with ~3.15 M weights/expert at ~0.8 bpw). Cache reach: 256 MiB ÷ 0.30 MB ≈ **~850 cold experts (~10% of cold set)**; autoregressive reuse is low.
- **[D]** Serialized reads → effective throughput bound ≈ SSD sequential rate ÷ 79 MB/token (≈1 GB/s at 12.8 tok/s), plus ~259 pread syscall latencies and H2D copies. Storage, not GPU, is the dominant limiter.
- **Memory budget [D from manifest + config + host]:**

| Phase | Allocation | Estimate |
|---|---|---|
| Init / decode | hot weights (incl. 4.59 GB hot experts + dense + head + steering) | **4.279 GiB** (4,593,503,416 B) |
| Init / decode | cold LRU | 0.238 GiB (256 MiB) |
| Init / decode | manifest KV+runtime allowance | 0.42 GiB (0.45 GB) |
| Init / decode | **subtotal = manifest peak** | **4.938 GiB (5.2995 GB)** |
| Prefill/decode: GDN state | 30 linear layers × (32×128×128 FP32) | ~60 MiB + conv ~5 MiB |
| Prefill/decode: full KV (10 layers, 2 KV heads × 256) | **bf16 20 KiB/token; q8_0 ≈10.6 KiB/token; q4_0 ≈5.6 KiB/token** | 4K ctx: 80/42/22 MiB; 128K: 2.5/1.3/0.7 GiB; 1M: ~19.5 GiB bf16 — impossible |
| PLE / embedding | 6.71 GB + 1.02 GB **on SSD** (hot pin default 0 MB) | ~0 in RAM by default; page cache grows |
| Staging/decoded intermediates | Vulkan buffers + packed decode | **[U]** — must be measured |

- Reported Vulkan heap = **7.662 GiB**; resident pack 4.938 GiB leaves **~2.7 GiB** headroom. **[D]** Short-context (≤4K–8K) text decode is plausibly compatible; long context consumes headroom (128K q8 ≈1.3 GiB). Oversubscription beyond 7.66 GiB is **[U]** and a hard gate. Unified memory is **not** 16 GB freely allocatable: OS currently uses ~4.9 GiB and driver reports only ~half as GPU heap.
- The `5.3 GB` figure is **not** a simple RAM allocation: it is 4.59 GB resident weights + 256 MB LRU + 0.45 GB KV/runtime, while 9.57 GB cold experts + 6.88 GB PLE + 1.02 GB embedding stay on SSD. **[V/D]**

---

## 5. GPU operation inventory (text-only)

| Group | Canonical symbols | Current backends | CPU oracle | Vulkan candidate / risk |
|---|---|---|---|---|
| **Input/output** | `PackedQwen4Embed.lookup`/`lookup_cpu` (`model.py:345–429`), `StreamingEmbedding.lookup` (`embedding.py:96`); `PackedQwen4LMHead` `model.py:432`, `argmax_t1:513`; `_sampling_probs:2473` | host pread + BF16; Triton/Metal GEMV; CUDA-graph argmax | bit-exact row lookups (`tests/...streaming_embeddings.py:63,75`); `_sampling_probs` | low-risk gather; **high-risk** 248K-row head + vocab reassembly (`:459`); sampling tie semantics medium |
| **Packed linear** | `_packed_matvec_or_matmul model.py:174`, `FusedPackedStage:286`, `inkling/gemv.py:650/687/881`, `inkling/triton_kernels.py:128` | Triton split-K / Metal simdgroup | `formats.py` decode + float64 matmul; `atol=1e-4` | **High**: reduction-order parity, FP16 hi/lo emulation; input/output RHT (`rht.py:264`) |
| **RHT / norms / activations** | `_fast_rht_in/out model.py:79`, `qwen4_rms_norm:112`, `qwen4_rms_norm_gated:116`, `fused_swiglu_split triton_kernels.py:1221`, HC `1169/1197` | warp-shuffle CUDA / Metal `@mx.compile` | `fwht_pow2_np`, `formats._rht_in/out`; masked RHT bit-exact test `:640` | subgroup FWHT; note RMSNorm uses `(1+w)` but gated uses `w` after rounding — correctness trap |
| **MoE** | `PackedQwen4MoE` `model.py:560`, router `:804–821`, `_run_one_expert:735`, `SplitRouters codec.py:300`, shard `expert_slab_formats:263` | FP32 topk + Triton `MoESideGEMV` or host pread loop; MLX `UnifiedMoESide` | independent NumPy FWHT+SwiGLU oracle in `tests/test_qwen4_runtime.py:810–823`, `test_qwen4_mlx_moe_memory.py:83`; exact router near-ties `1+1/1024` | **High**: router determinism, resident/cold dispatch, weighted reduction; optional fast path disabled for split |
| **GDN (30 layers)** | `Qwen4DecoderLayer._run_gdn model.py:1492`, `triton_kernels.py:908/975/1238`, `Qwen4Cache` state `:1024–1049`, MLX Metal `:251–350` | 3 fused Triton kernels (conv→delta rule→norm gate) / Metal | Python recurrence loop `:1585–1610`; new independent NumPy re-derivation recommended | **Very high**: state layout differs CUDA `[DK,DV]` vs MLX `[DV,DK]`; in-place mutation + verify history/rollback `:1110–1155`; conv k=4, softplus/sigmoid gates, `S*=decay; v_pred=S·k; δ=(v−v_pred)β; S+=k⊗δ; out=S·q` |
| **Full attention + QSA (10 layers)** | `_run_full_attn_common model.py:1620`, `attention.py`: `select_qsa_groups:36`, `quantize_kv:14`, `qsa_attention_torch:88`, `HostKVStaging:167`, `attend:241`; Triton QSA `:1365/:1522` | compressed-group ring + sparse gather + quantized KV; MLX `_qsa_attention:1377` | **bit-exact** group ranking (`tests/...runtime.py:1100–1126`) and dense-mask NumPy oracle (`:1392–1441`) | **Very high**: NOT dense attention — mean-pooled compressed groups, ReLU indexer scores, tie-break by packed FP32 bits, incomplete causal tail, q8/q4 dequant, budget=2048 groups of 4 → ~2048 keys/query, host_q8 staging barriers |
| **PLE / HC / final** | `compute_qwen4_ngram_ids_np codec.py:684`, `PLETableReader.lookup_rows:590`, `_run_ple_from_emb model.py:1444`, `Qwen4GatedResidual:893`, `fused_hc_combine triton_kernels.py:1197`, `final_mixer model.py:1854` | host n-gram + pread; Triton/Metal HC | host hash + bit-exact PLE pinning tests `:1626–1707` | medium (I/O + elementwise); low for final mixer |

**Per-layer order [V]:** `PLE (layer 1) → attn_hc → {GDN|full QSA} → hc combine → mlp_hc → MoE → hc combine`; then `final_mixer → lm_head` (`model.py:1749–1783`, `_run_core_body:1964–2008`).

**Optional paths:** MTP/speculative decoding and vision are **not required** for core text; `forward(..., drafter=None, draft_steps=0)` and `prefill` work without them (`model.py:2662–2678, 2171–2263`); vision only scatters image embeddings into embedding rows (`:1898–1908`). **[V]** Verify-ring/history buffers exist solely for speculation (`model.py:1110–1155`).

### 5.1 CPU correctness strategy

| Comparison | Procedure | Tolerance / basis |
|---|---|---|
| Decoded weights | `decode_trellis_np` vs `formats.decode_trellis`; LM vs `lm_indices`; NVFP4 vs NumPy E2M1/E4M3 | **bit-exact** first; else `atol=1e-6` (`test_formats.py:216,260`) |
| RHT | `fwht_pow2_np`/`_rht_in/out` vs CUDA/Metal; masked path vs `torch.where` viewed as int32 | bit-exact for ±1/powers-of-two (`tests/...runtime.py:640`); general `atol≤2e-6·max|x|`, MLX `1e-4` |
| Quantized GEMV | decode+rotate, float64 `x@Wᵀ` vs `packed_gemv`/`DenseStageGEMV` | exact-synthetic: bitwise (`test_qwen4_mlx_moe_memory.py:147`); ordinary `atol=1e-4` (`runtime.py:705`) |
| Routing + MoE | FP32 logits/topk, NumPy FWHT+SwiGLU weighted sum | indices exact; output `atol=1e-4`; near-tie fixtures mandatory |
| GDN state | independent NumPy recurrence at every token vs `cache.gdn_rec/gdn_conv`; logits prefill vs decode/rollback | state `array_equal` where same path; cross-path `<2e-2` (`runtime.py:1560,1744`), `<1e-3` identical rounding (`:1500`) |
| QSA | bit-exact group IDs; dense-mask NumPy attention | IDs `rtol=atol=0` (`:1115`); output `<1e-4` fp32, `<2e-3` bf16 (`:1441`) |
| KV cache | independent 32-channel quantizer; codes/scales bit-exact; snapshot round-trip | codes bit-exact; logits cosine `>0.999` q8 / `>0.99` q4 (`:1292`); untouched ring `array_equal` (`:1492`) |
| Final logits/greedy | whole vs split; CPU vs MLX; prefill vs cached; `ple_ram_mb=0|64` | CPU whole/split `atol=1e-5` (`:908,1061`); prefill/cached `<2e-2`; PT/MLX `<2.5e-2` (`:1597`); RAM pinning max diff 0 (`:1679`); **argmax exact** everywhere |

**Oracle independence caveat [V/D]:** `Qwen4CUDAModel(device="cpu")` is usable, but it reuses the same `formats.py` decoders as CUDA non-GEMV paths (`model.py:224–228,416–420`) — it is a pure-PyTorch reference of the packed runtime, **not** an independent upstream Qwen4 oracle (no vendored `transformers` reference; `runtime_cuda/test_model_oracle.py` targets Inkling only). Tests compare prefill/cached/split behavior and validate residency/router/LRU, not arithmetic independence. Strong genuinely independent oracles are: NumPy decoders, `fwht_pow2_np`, the 1-ULP QSA ranking tests, the dense-mask attention oracle, and the committed MTP `oracle.npz` fixtures.

---

## 6. Vulkan / driver compatibility analysis

**Category 1 — Generic mandatory:** compute queue (✅), storage buffers + `maxStorageBufferRange` 4 GiB (✅), 8/16-bit storage (✅), FP16/INT8 shader (✅), subgroup basic/arith/ballot/shuffle (✅), `minStorageBufferOffsetAlignment=4`/`nonCoherentAtomSize=64` (✅), host-visible coherent device-local memory (✅), ≥5 GiB heap (⚠️ 7.66 GiB, tight), SPIR-V compile+validate path (⚠️ `glslc` max Vulkan 1.2).

**Category 2 — Optional/optimization:** `shaderIntegerDotProduct` (✅), descriptor indexing/BDA (✅), timeline semaphores (✅), cooperative matrix (extension ✅/feature unqueried), subgroup size control (✅), `scalarBlockLayout` (✅). Fallbacks exist for all: FMA-based dot, binding arrays instead of BDA, fence-based sync, FMA instead of MMA.

**Category 3 — Driver-specific unknowns:** non-conformant `conformanceVersion=0.0.0.0`; Borealis/Honeykrisp derived driver with tunables (`HK_SYSMEM`, `hk_compute_timeout_ms`, `hk_compute_kick_ms`, heap-% string); reported heap = ~50% of RAM; only one queue; no native `vulkaninfo`; `glslc` target-env gap. These are **driver-specific**, not generic Vulkan limitations, and must be measured rather than assumed. **[V/D]**

**Apple Silicon memory caveat [D]:** Borealis exposes a single device-local heap that is also host-visible/coherent — it is **not** CUDA pinned/UVA nor Metal unified-memory semantics in API behavior. Do not assume zero-copy, oversubscription, or flush behavior. Staging must be explicit and tested.

---

## 7. Proposed PoC architecture (tests in implementation order)

| Test | Objective | Components / input / CPU ref | Vulkan boundary | Criteria & metrics | Failure → result |
|---|---|---|---|---|---|
| **T0 Host/toolchain** | Prove device, compute dispatch, memory, SPIR-V path, ~5 GiB allocation | No repo code; ctypes/Vulkan queries; `glslangValidator`+`spirv-val --target-env vulkan1.4` | minimal compute pipeline, trivial shader | ✅ queue, ✅ shader compile/validate, ✅ allocate 5 GiB, ✅ simple dispatch result; **PASS** only if all four hold | Any fail → **NO-GO** (driver/runtime gate) |
| **T1 CPU golden fixtures** | Establish reproducible oracles without full model | `_make_mini_qwen4_fixture` (`tests/test_qwen4_runtime.py:122`), `tests/fixtures/qwen4_mtp/{rtr3,rtr4}.zip`, committed `oracle.npz` | none | bit-exact decode/RHT/group-ID outputs recorded; no downloads | Missing oracle → **NO-GO** (correctness gate) |
| **T2 Quantization decoder** | Decode each **actual** target format | `codec.py::decode_trellis_np/unpack_lm_codes_np/decode_bf16_bytes_np`, `formats.py::decode_nvfp4` | standalone shader per format, packed SSBO in | bit-exact indices; `atol=1e-6..1e-4` values; validate all 13 weight formats + PLE `lm4` + `nvfp4r` | >1e-4 error or word-order mismatch → **FAIL** |
| **T3 Quantized GEMV + RHT** | Validate packed dot product and rotations | float64 NumPy oracle; `_fast_rht_in/out`; `tests/...runtime.py:675` | subgroup GEMV + FWHT, FP32 accumulate | `atol=1e-4` (exact-input bitwise); latency/throughput/memory traffic recorded; RHT added only after decode passes | accuracy fail → stop; perf <10% CPU-equivalent → reassess |
| **T4 Expert storage/staging** | Indexing, 4096-aligned reads, LRU, batched staging, dispatch/reduction | mini split fixture; `ColdExpertBlobStore`; `tests/...runtime.py:1000` | pread→pinned staging→Vulkan buffers→MoE shader | hit/miss counters, identical reduction output, H2D time; measure overlap of I/O and compute | cannot overlap or serial reads dominate → redesign or **NO-GO** on throughput |
| **T5 GDN** | Single-token + short prefill state transitions | Python loop `model.py:1585`; `triton_kernels.py:908`; state shapes from config | persistent SSBO `[HV,DK,DV]`, conv ring, rollback history | state `array_equal` to oracle; logits `<2e-2` | state divergence → **FAIL** |
| **T6 QSA / attention / KV** | Group ranking, sparse attention, RoPE, quant KV, cache updates | bit-exact ranking test `:1100`; dense-mask oracle `:1392`; `attention.py:14–33` | ring + compressed-group SSBO, score/top-K, gather+online softmax, dequant inline | IDs exact; output `<1e-4`/`<2e-3`; cache slots exact | any ranking drift → **FAIL** |
| **T7 Minimal end-to-end** | Short text-only generation | small local fixture (not full model); greedy path `drafter=None` | full text path: embed→40 layers→head→greedy | logits vs CPU, argmax exact, generated tokens equal; then optionally load split at ≤4K ctx | mismatch → **NO-GO** for that scope |

MTP, vision, speculative verification, and production serving are explicitly out of scope; core text works without them. **[V]**

---

## 8. Risk register

| Risk | Sev | Evidence | Type | Mitigation | Confirming test |
|---|---|---|---|---|---|
| Non-conformant / immature Borealis driver | **Critical** | `conformanceVersion=[0,0,0,0]`; driverInfo devel build; no native `vulkaninfo` | Driver | pin driver version, avoid exotic features, keep fallbacks | T0 |
| GPU heap only 7.66 GiB vs 4.94 GiB resident | **Critical** | `VkMemoryHeap.size=8,227,127,296`; manifest peak 5.2995 GB | Memory | short context, avoid oversubscription, measure allocation | T0/T7 |
| Oversubscription/coherency ≠ CUDA UVA/Metal | High | single device-local host-visible heap; no UVA probe | Runtime | explicit staging, no zero-copy assumption | T4 |
| `glslc` max Vulkan 1.2 target; SPIR-V 1.4 validation | High | tool `--help` | Toolchain | use `glslangValidator`/`spirv-val vulkan1.4` | T0 |
| 13 packed formats + reversed 12-bit state/LUT | High | `codec.py:241,360`; `format_metadata.py:11` | Correctness | bit-exact decoder tests, shared golden fixtures | T2 |
| RHT subgroup reduction-order parity | High | `rht.py:1–9`; sign order pre/post | Correctness/perf | FP32, fixed butterfly, bit-exact oracle | T2/T3 |
| Quantized GEMV throughput | High | split-K/TF32 design in Triton (`gemv.py:650+`) | Runtime | subgroup reduction, measure traffic | T3 |
| Cold-expert I/O (~79 MB/token, serial lock) | **Critical** | `codec.py:778`; README `:26–31` | Storage | batched parallel pread, pinned staging, per-key locks | T4 |
| GDN state layout + in-place/rollback | High | CUDA `[DK,DV]` vs MLX `[DV,DK]`; `model.py:1110–1155` | Correctness | fixed `[HV,DK,DV]`, history double buffer | T5 |
| QSA ranking/hi-lo precision + host KV sync | **Critical** | `attention.py:71–77,167–238`; `triton_kernels.py:1522` | Correctness | bit-exact ranking oracle, explicit barriers | T6 |
| 248K-row LM head + vocab permutation | High | `model.py:432–557` | Correctness/perf | bucketed shader + inverse scatter | T7 |
| Python/pread orchestration overhead | Medium | per-token pread loops `embedding.py:105`; host MoE loop `model.py:861–871` | Runtime | batching, worker pool | T4/T7 |
| Cross-backend numerical parity | High | PT/MLX tolerances `1e-5…2.5e-2` (`tests/...runtime.py:908,1597`) | Correctness | adopt suite tolerances, argmax exact | T1–T7 |
| Licensing/attribution | Low | MIT © 2026 Shin Megami Boson, `LICENSE` + `runtime_cuda/LICENSE` | Compliance | retain notices in any derived code | audit-only |

---

## 9. Final recommendation

**CONDITIONAL GO** — for a *minimal, text-only experimental* Vulkan compute backend on this M2 Pro, gated on T0–T6. It is **not** a GO for full inference or production serving, and **not** a NO-GO, because the actual host provides the mandatory generic Vulkan capability surface (compute queue, 8/16-bit storage, FP16/INT8 shaders, subgroup size 32 with full arithmetic/ballot/shuffle ops, descriptor indexing, BDA, timeline semaphores, 4 GiB storage-buffer range) and the host tooling can compile and validate SPIR-V. The shared portable layer (`codec.py`, `format_metadata.py`, `embedding.py`, vision constants) plus CPU oracles let the Vulkan boundary stay small: **rewrite compute kernels only, not the model**.

The split model's `5.3 GB` is **not** a simple allocation: 4.59 GB hot weights + 256 MB LRU + 0.45 GB KV/runtime = 4.94 GiB resident, with 9.57 GB cold experts, 6.88 GB PLE and 1.02 GB embedding streamed from SSD. This fits the driver's **7.66 GiB** reported heap with ~2.7 GiB headroom at short context, but that headroom is consumed by long-context KV (≈20 KiB/token bf16 vs ≈10.6 KiB/token q8) and unverified driver allocation/coherency behavior.

**Decision gates (explicit):**
1. **T0 pass** — compute dispatch, SPIR-V validation, ~5 GiB allocation → else **NO-GO**.
2. **T1/T2 pass** — golden oracles and bit-exact decoding for the 13 actual weight formats + PLE `lm4` → else **NO-GO**.
3. **T3/T5/T6 pass** — GEMV/RHT, GDN state, QSA ranking within stated tolerances → else **NO-GO** on correctness.
4. **T4 pass** — batched cold-expert I/O demonstrably overlaps or at least does not serialize to below an agreed throughput floor → else **CONDITIONAL** limited to fixtures/small packs, not the 5.3 GB split.
5. **T7 pass** — short greedy generation matches CPU logits/argmax on a small fixture; only then try the split at ≤4K context → else stop.

**What can be reused unchanged:** `codec.py` decoders/indexing, `format_metadata.py` constants, `embedding.py` streaming, config/manifest parsing, tests/fixtures, tokenizer/chat template, `vision_common.py` constants. **What needs adaptation:** storage/I/O (batching, staging, locking), CPU reference decoders as oracles. **What must be rewritten:** packed GEMV/GEMM, RHT, RMSNorm/SwiGLU/HC, MoE dispatch, GDN recurrence+cache, QSA/quantized-KV attention, bucketed LM head, sampling. **Do not assume** MLX ops, CUDA/Triton kernels, or Metal unified-memory semantics transfer mechanically. **Do not** touch Ollama, install tools, download the model, or modify this repository.

**Direct answer:** Yes — a minimal experimental text-only Vulkan runtime is *plausibly* feasible on this machine with 16 GB unified memory, provided it targets short context and reuses the shared portable layer; the smallest proof sequence is **T0 → T1 → T2 → T3 → T4 → T5 → T6 → T7**, with T0/T2/T6 as the hard technical gates. The most likely causes of failure are the non-conformant Borealis driver's real behavior, the 7.66 GiB heap ceiling, serialized ~79 MB/token cold-expert reads, and exact QSA/GDN state semantics — not the mathematical definitions of the formats.
