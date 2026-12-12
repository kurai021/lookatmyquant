# LookAtMyQuant — Vulkan backend engineering log

**HEAD:** `42cd33945fe88e9908b16f2dfe5f41d025f16cb0` (el trabajo Vulkan vive sin commitear en `runtime_vulkan/`, `tests/test_vulkan_*.py` y este log)
**Status:** active development, **Fase G completada y medida**. Previous T0/T1 readiness reports are historical only and are no longer gates.
**Host:** Apple M2 Pro (G14S B1), Borealis / Honeykrisp-derived Vulkan 1.4.363, ARM64 Linux, 16 GB unified memory.
**Environment:** isolated `.venv-vulkan/` (numpy 2.5.5, pytest 9.2.0, torch 2.15.0+cpu, safetensors 0.8.0); no system packages modified. Sin cambios de driver/sistema/Ollama; checkpoint real en `.real_model/` (excluido de git).

## 0. Estado actual (resumen ejecutivo al cierre de Fase G)

**Qué se hizo, por fase:**

| Fase | Resultado medido |
|---|---|
| A — motor persistente | Buffers/descriptores/command buffers creados una vez: **10–14×** por GEMV frente a crear recursos por llamada. Hallazgo driver: un solo mapping activo por `VkDeviceMemory`. |
| B — cobertura de kernels | Dense FP16/BF16, RHT bloque-16, NVFP4 y paso recurrente GDN implementados y validados contra referencias NumPy. |
| C — primer recorrido | Fixture sintético end-to-end con linears + head Vulkan: greedy idéntico a CPU. |
| D — atención real | QSA ranking **bit-exacto**, sparse attention y KV cache cuantizada en Vulkan; greedy con caché idéntico en prompts 1/3/8/20. |
| E — escala/contexto | Fixture escalado + contexto largo con wrap/crecimiento de KV; caracterización de rendimiento/memoria. GDN Vulkan solo reproducible con `head_vulkan=True`. |
| F — checkpoint real | `Qwen4-35B-A3B-LookAtMyQuant-5.3-17.5GB` (20.6 GiB) cargado; **412 linears densos parcheados, 0 sin soporte**. Demo visible: 100 tokens coherentes (`17 × 23 = 391` con desglose correcto), **0.104 tok/s**. Fixes de persistencia (dense linear y descriptor sets KV) tras OOMs en los pasos 7 y 83. |
| G — rendimiento | Experts routed a Vulkan + packing LM verdadero + head/densos persistentes: **0.331 tok/s** sostenido (40 tokens, IDs idénticos a Fase F en ese tramo), **3.2×** sobre Fase F. **Objetivo 1 tok/s NO alcanzado.** |
| H — throughput GEMV | Split-K (LM+trellis) con heurística por forma, batching de experts por capa (1 submission GU + 1 DN), stages fusionados y rotaciones densas en GPU: **0.65 tok/s** sostenido (100 tokens, texto coherente; primera divergencia BF16 vs Fase F en el token 56, sin degradación). **Objetivo 1 tok/s aún NO alcanzado (~1.5×).** |
| I — layout + overhead CPU | Layout de códigos transpuesto/coalescido en densos/head persistentes y experts GU: **0.757 tok/s** sostenido (100 tokens, primeros 40 IDs idénticos). Desglose CPU medido; rotaciones DN en GPU y fetch frío paralelo probados y revertidos (empeoraban el sostenido). **Objetivo 1 tok/s aún NO alcanzado (~1.3×).** |
| J — exhaustivo de restantes | P1 shared-memory `x`: negativo (eliminado). P2 copias frías: neutro en sostenido (bench aislado −6% en miss; codec compartido revertido por seguridad, copia local Vulkan conservada). P3 GDN persistente sin readback: neutro (0.721 vs 0.712–0.757 CPU). Final consolidado: **0.675 tok/s** en la corrida de cierre (banda entre corridas 0.68–0.76 según temperatura). Sin mejora demostrable sobre Fase I. |
| Auditoría integrada (post-J) | Correctitud QSA sin truncado (bitset SSBO + softmax online), atención residente sin readback de KV, writes KV agrupados, lifecycle de command buffers corregido, caché de pipelines y stats, posiciones explícitas, aislamiento multi-bridge, test de crecimiento real: **0.931 tok/s mediana (×3)** frente a 0.781 del baseline pre-auditoría (+19%, sin solape de rangos). IDs 100/100 idénticos al baseline. |

**Cobertura Vulkan actual (checkpoint real):** linears densos (412) ✅, LM head ✅ (persistente por bucket), experts routed ✅ con `moe_vulkan=True` (hot+cold, formatos `rtr*`), QSA ranking ✅, sparse attention ✅, KV cache q8_0 ✅. **Siguen en CPU por defecto:** recurrencia GDN (la variante Vulkan medida fue más lenta: 7.5 s/paso), router/top-k, PLE, embedding streaming, normas y el resto del control del modelo. Flags nuevos (`moe_vulkan`, `persistent_dense`) están **desactivados por defecto**; el packing LM verdadero y las correcciones de persistencia sí están siempre activos (sin cambio numérico).

**Rendimiento medido (decode, mismo prompt de la demo):**

| Ruta | s/token | tok/s | Nota |
|---|---:|---:|---|
| CPU (referencia, `kv_mode=q8_0`) | ~18.4 | ~0.054 | Fase F, 8 pasos |
| Vulkan Fase F (dense+head+attn, MoE en CPU) | 9.59 | 0.104 | 100 tokens sostenidos |
| Vulkan Fase G (`+moe_vulkan+persistent_dense`) | 3.02 | 0.331 | 40 tokens sostenidos |
| Vulkan Fase H (`+split-K+batch experts`) | 1.54 | 0.650 | 100 tokens sostenidos |
| Vulkan Fase I (`+layout transpuesto`) | 1.32 | 0.757 | 100 tokens sostenidos |
| Vulkan Fase J (consolidado final) | 1.48 | 0.675 | 100 tokens; banda J: 0.68–0.76 según temperatura |
| Vulkan auditoría integrada (mediana ×3) | 1.074 | **0.931** | 100 tokens; baseline pre-auditoría mediana 1.280 s (0.781 tok/s) |

Perfil de un paso tras Fase G (3.28 s): MoE total 2.02 s (routed 1.74), GEMV Vulkan 2.05 s (solapado; ~1,042 llamadas, cómputo del shader fila-por-hilo en Borealis), GDN CPU 0.30 s, atención 0.31 s, head 0.07 s. Las lecturas cold de experts no son el cuello (0.14–0.29 s).

**Corrección:** en fixture, greedy idéntico a CPU en todas las configuraciones probadas. En el checkpoint real, la igualdad token a token **no** está garantizada a largo plazo: Fase F midió divergencia en el token 4 de una generación sostenida sintética (también con atención en CPU), atribuida a sensibilidad de desempates BF16 tras 40 capas; la demo con prompt natural coincide en los primeros 40 tokens entre configuraciones F/G. **No se declara paridad completa ni compatibilidad total con el modelo objetivo.**

**Tests:** `tests/test_vulkan_backend.py` (16) + `tests/test_vulkan_integration.py` (8, incluye `test_vulkan_moe_and_persistent_dense_match_cpu`) + `Qwen4GroupRankingTest` (2) = **26 passed, 6 subtests passed**.

**Bloqueos:** ninguno que requiera intervención del usuario. Quirks Borealis conocidos y rodeados: un solo mapping por asignación, segfault en `vkUnmapMemory` de asignaciones grandes, heap de 7.66 GiB sin subasignación con mappings simultáneos.

**Siguiente decisión (pendiente, sin cambios en curso):** elegir la estrategia para perfilar a fondo el runtime antes de seguir optimizando. El cuello medido es el cómputo de los shaders GEMV; las palancas candidatas se listan en la sección 12.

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
| Sparse attention (q8 KV) | `runtime_vulkan/shaders/qsa_attn.comp`, `runtime_vulkan/attention.py::VulkanQSAAttention` | **Executed and validated** | 1.79e-7 vs `qsa_attention_torch` |
| Quantized KV cache | `runtime_vulkan/shaders/kv_write.comp`, `runtime_vulkan/kvcache.py::VulkanKVCache` | **Executed and validated** | incremental prefill/decode writes, bit-exact codes |
| Attention bridge | `runtime_vulkan/attn_flow.py` | **Executed and validated** | cached greedy identical to CPU for prompt lengths 1/3/8/20 and 40/60/100 with KV wrap/growth |
| RMSNorm Vulkan | `runtime_vulkan/shaders/rmsnorm.comp`, `runtime_vulkan/norm.py::VulkanRMSNorm` | **Executed and validated** | matches `(1+weight)` CPU form to <=4.8e-7; indexer migration candidate |
| GDN recurrent step | `runtime_vulkan/shaders/gdn_step.comp`, `runtime_vulkan/gdn.py::VulkanGDNStep` | **Executed and validated** (standalone); experimental in full flow | delta rule over persistent `[HV,DK,DV]` state; conv/norm/out-proj still pending |
| Committed validation tests | `tests/test_vulkan_backend.py` | **Executed and validated** | 16 tests, all passing |

Generated SPIR-V (`*.spv`) is a build artifact and is excluded via `.git/info/exclude`.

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
2. **Cold experts con staging serie.** Con `moe_vulkan=True`, cada expert frío se lee con `ColdExpertBlobStore` (LRU 256 MB, router `stock` por defecto) y se staginga en el GEMV Vulkan por llamada. No hay pread paralelo ni prefetch; el coste de lectura medido es pequeño (0.14–0.50 s/paso) frente al cómputo, pero la ruta es serie y está ceñida por el lock de la cache.
3. **GDN is partial:** the delta-rule step has a Vulkan shader and a real-flow wrapper (`gdn_vulkan=True`), but conv and gated norm remain CPU; `out_proj` uses the patched packed linear. GDN is not enabled by default because it flips a BF16 near-tie in greedy decoding. QSA ranking, sparse attention and quantized KV cache are now on Vulkan and validated in the cached flow.
4. **T=1 only.** FWHT shader supports n ≤ 4096 power-of-two; the 248,320-row LM head cannot use the current RHT-out path.
5. **No output rotation for large m** without extending FWHT to arbitrary lengths (Paley/Kronecker path).
6. **Synchronization partially optimized.** The persistent linear records three dispatches with explicit compute→compute barriers and waits once per call; other paths still use one wait per dispatch. No timeline semaphores or cross-call overlap yet.
7. **CPU router/reduction** are still host-side in `VulkanMoE`.

---

## 6. Fase A — consolidación del motor (nueva medición)

Driver finding: Borealis permite **un solo mapping activo por `VkDeviceMemory`**. Un probe con dos buffers subasignados a offsets 0 y 1 MiB sobre un mismo bloque devolvió `VK_ERROR_MEMORY_MAP_FAILED (-5)` para el segundo `vkMapMemory`. Por tanto no se usa subasignación con mappings simultáneos; se usa **persistencia de recursos** (un `VkDeviceMemory` por buffer, asignado una sola vez).

Implementado en `runtime_vulkan/persistent.py::PersistentPackedLinear`:
- buffers, descriptores y command buffer creados **una vez**;
- `x`/`y` mapeados persistentemente (buffers pequeños);
- tres dispatches en un único command buffer con barreras explícitas de compute→compute;
- un solo `vkQueueWaitIdle` por llamada, en vez de uno por operación;
- sin `vkAllocateMemory`, `vkCreateDescriptorSet` ni `vkBeginCommandBuffer` por llamada.

Resultados (30 llamadas seguridad, mismos pesos y entradas que la referencia NumPy):

| Formato | n | m | Persistente vs NumPy | Antes (por llamada) | Persistente | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| rtr2 | 2048 | 64 | 1.07e-6 | 4.61 ms | 0.322 ms | **14.3×** |
| rtr2p25 | 512 | 64 | 7.82e-7 | 3.48 ms | 0.343 ms | 10.2× |
| rtr5 | 2048 | 64 | 1.19e-6 | 5.09 ms | 0.363 ms | 14.0× |
| lm8 | 2048 | 64 | 5.25e-6 | 4.04 ms | 0.279 ms | 14.5× |
| lm6 | 512 | 64 | 1.07e-6 | 3.11 ms | 0.255 ms | 12.2× |

Conclusión: la mayor parte del coste medido anteriormente era creación/destrucción de recursos, no cómputo. El objetivo de Fase A está cumplido.

## 7. Fase B — cobertura de operaciones (nueva medición)

| Kernel | Referencia | Error máx | Resultado |
|---|---|---:|---|
| Dense GEMV (m=128, n=2048) | `x @ W.T` NumPy | 6.44e-6 | PASS |
| Block-16 RHT (n=2048) | `fwht_pow2_np` por bloques de 16 | **0** | PASS |
| NVFP4 GEMV (m=64, n=2048) | `formats.decode_nvfp4` (PyTorch CPU) + `xr @ W.T` | 6.20e-6 (rel 1.2e-6) | PASS |
| GDN step (HV=32, DK=DV=128, 3 tokens) | bucle CPU delta-rule | salida 3.05e-5, estado 9.54e-6 | PASS |

Nota: el estado GDN es un SSBO persistente de 2 MiB; se mantiene mapeado tras la creación porque un segundo `vkMapMemory` sobre la misma asignación falla en Borealis (`VK_ERROR_MEMORY_MAP_FAILED`). El shader implementa exactamente `S*=decay; v_pred=Σ_dk S·k; δ=(v−v_pred)·β; S+=k⊗δ; out=Σ_dk S·q`. La convolución causal, normalización gates, `out_proj` y el prefill multi-token siguen pendientes.

## 8. Fase C — primer recorrido real de inferencia

Fixture: `_make_mini_qwen4_fixture` generado localmente en `/tmp` (V=256, H=64, 4 capas, 8 expertos). **No se descargaron pesos.** Dos instancias independientes de `Qwen4CUDAModel(device="cpu")`: una referencia, otra puenteada a Vulkan.

`VulkanModelBridge` (`runtime_vulkan/integration.py`) parchea 43 `PackedQwen4Linear` reales con `PersistentPackedLinear` (rotaciones en orden Kronecker de CPU, GEMV en Vulkan). Opcionalmente:
- `head_vulkan=True`: `VulkanLMHeadStaged` por buckets (error 4.47e-8 vs head CPU, fixture real);
- `gdn_vulkan=True`: `make_vulkan_gdn` con `VulkanGDNStep` en el flujo real.

Resultados ejecutados:

| Configuración | Logits (prompt 5 tokens) | Greedy 5 tokens vs CPU |
|---|---:|---|
| Linears Vulkan | 8.79e-3 | **idéntico** `[187,140,190,35,181]` |
| Linears + LM head Vulkan | 8.79e-3 | **idéntico** |
| + GDN Vulkan (experimental) | 7.81e-3 | diverge en el primer token (empate BF16: 187=1=0.32422) |

El GDN integrado coincide con CPU como submódulo (6.1e-5) y en logits (7.8e-3), pero el desempate greedy es sensible a ~2e-3; por eso **no está activado por defecto**. La ruta reproducible por defecto mantiene la recurrencia en CPU y ejecuta en Vulkan todos los linears empaquetados y el LM head.

Embeddings: `VulkanEmbedding` (gather de tabla densa) verificado **bit-exacto** contra NumPy. Integrable para el embedding denso fp16 del modelo objetivo; en el fixture mini el embedding es bucketado y sigue en CPU.

**No se declara integración end-to-end completa:** la atención/QSA y su KV cache siguen en CPU (el fixture usa atención dense en la capa 4), y no hay generación con cache real ni prefixes largos. Lo demostrado es una generación greedy reproducible sobre el fixture con línea real de modelo y comparación numérica de logits.

## 9. Fase D — QSA + KV cache y generación con caché real

Componentes nuevos:
- `VulkanQSARank` (`shaders/qsa_rank.comp`): ranking con bits FP32 exactos y `-inf` para grupos no elegibles; **bit-exacto** contra `select_qsa_groups` en los tres dtypes y en los casos de 1-ULP, prefijo incompleto, ancho vacío y ancho completo.
- `VulkanQSAAttention` (`shaders/qsa_attn.comp`): sparse attention sobre KV q8, con dequant en shader; comparado contra `qsa_attention_torch`: error máx **1.79e-7**.
- `VulkanKVCache` (`shaders/kv_write.comp`): escritura incremental q8_0 con códigos int8 y escalas fp16 en buffers persistentes. Prefill `[0,1,2,3]`, decode incremental `[8,9,10,11]` y wrap `[31,0]`: códigos **bit-exactos**, escalas a 1 ULP fp16 (1.53e-5).
- `attn_flow.py`: puente real que redirige `attend` y `Qwen4Cache.write_kv` al backend Vulkan, manteniendo la ruta CPU como fallback.

Generación con caché real (fixture mini, `kv_mode=q8_0`, 40 layers→4, budget 16):
- prompt lengths 1, 3, 8 y 20 (el último activa la ruta sparse porque `end > budget`) → **greedy idéntico a CPU en los cuatro casos**.
- errores máximos de logits: 0.0222, 0.0344, 0.0038, 0.0027.
- El fallo inicial de 0.45 en logits se debió a que la cache Vulkan se asignó con L=4 capas pero `attend` leía la capa 0 en vez de la capa 3; corregido con `_LAST_LAYER`.

### GDN — investigación del desempate
- Bajo `gdn_vulkan=True` el submódulo coincide con CPU (6.1e-5) y los logits con prompt largo 7.8e-3, pero el primer token greedy se invierte por un empate BF16 (187 y 1 empatan en 0.32422). Causa: reducción/acumulación no idéntica al sumar pequeñas diferencias de los linears puenteados sobre la recurrencia; no es un error del shader de estado (validado 9e-12 en 3 tokens).
- Se probó igualar el orden RHT a Kronecker (`formats.rht_in/out` en CPU, GEMV en Vulkan), sin eliminar el vuelco.
- **GDN sigue desactivado por defecto**; la recurrencia CPU es la ruta greedy reproducible.

## 10. Fase E — escalado, contexto largo y caracterización

Todos los resultados de esta sección son **medidos** en el host (no estimaciones). Fixture pequeño = `H=64`; fixture escalado = `periodic=True` (`H=256`, `I=256`, mismas 4 capas), generado localmente.

### Escalado del modelo
| Config | Capas | H | Linears puenteados | Greedy con caché vs CPU | Error máx logits |
|---|---:|---:|---:|---|---:|
| small | 4 | 64 | 43 | idéntico | 0.021–0.034 |
| periodic | 4 | 256 | 43 | idéntico | 0.0212 |

No se escalaron capas/vocabulario simultáneamente: el fixture builder fija 4 capas y V=256, por lo que el único eje cambiado fue `H` (y el ancho de expertos). Ninguna configuración requirió fallback; las dos ejecutaron completamente.

### Contexto largo y KV cache
| cap | prompt | pasos | max_pos | Greedy idéntico | Error máx logits |
|---:|---:|---:|---:|---|---:|
| 32 | 40 | 10 | 50 | sí | 0.00318 |
| 64 | 60 | 20 | 80 | sí | 0.00310 |
| 128 | 100 | 10 | 110 | sí | 0.00306 |

Hallazgos y correcciones:
-La atención Vulkan necesitaba indexar la cache por `tok % N`; sin eso fallaba al hacer wrap.
- `VulkanKVCache.grow()` copia los buffers antiguos a una nueva capacidad usando `vkCmdCopyBuffer`; sin crecimiento, la configuración cap=64/max_pos=80 divergía (0.88 de error).
- El pool de descriptores se amplió a 4096 sets; con 256 agotaba al escribir ~110 posiciones.
- Se validaron escrituras en el layer 3 (full-attention) y ausencia de mezcla entre capas (comparación directa de buffers CPU vs Vulkan: códigos bit-exactos).

### Rendimiento (warm-up + 10–20 repeticiones, media/mediana/desviación)
| Config | Prefill CPU | Prefill Vulkan | Decode CPU | Decode Vulkan |
|---|---:|---:|---:|---:|
| small | 50.9 ms (σ 14.9) | 60.4 ms (σ 9.0) | 62.0 ms (σ 14.8) | 70.8 ms (σ 6.4) |
| periodic | 150.7 ms (σ 30.5) | **114.3 ms (σ 9.9)** | 143.1 ms (σ 28.6) | **101.7 ms (σ 12.4)** |

- GEMV con un `vkQueueWaitIdle` por llamada: small 2.02 ms, periodic 3.11 ms (media). El camino persistente Agrupa 3 dispatches con barreras y **un solo wait** por linear; la siguiente optimización es reducir ese wait mediante fences/timeline semaphores, conservando la ruta validada.
- En `small`, el bridge Vulkan es más lento que CPU (overhead de Python + sincronización); en `periodic`, ya es más rápido. El resultado no se generaliza al modelo objetivo.

### Memoria Vulkan instrumentada
| Config | Buffers persistentes Vulkan | KV cache (4 capas × 2 heads × 128 × D) |
|---|---:|---:|
| small | 16,659,456 B (15.9 MiB) | 1,048,576 B (1 MiB) |
| periodic | 15,423,440 B (14.7 MiB) | 1,048,576 B (1 MiB) |

Incluye pesos de linears, staging, buffers de atención y cache. No incluye el heap del driver ni page cache. El límite práctico no se alcanzó en estas configuraciones.

### Dependencia CPU del indexer/compression
Coste medido por operación en el layer full-attention del fixture (media de 30 llamadas): `F.linear(idx_qk)` **0.575 ms**, `qwen4_rms_norm(iq)` 0.024 ms, compress `mean + rms_norm` 0.019 ms, `write_kv` CPU 0.055 ms. El proyecto depende aún de: `idx_qk` (GEMM denso bf16), `_apply_partial_rope`, `mean` de grupos, `qsa_k_raw/cmp` y el estado de compress en CPU. Se implementó y validó `VulkanRMSNorm` (error ≤ 4.8e-7 para D=64/128/256, forma `(1+weight)`), candidato a migrar `idx_q_norm`/`idx_k_norm`. La ruta integrada mantiene compression/indexer en CPU para no perder equivalencia del ranking; el movimiento de `idx_qk` a `VulkanDenseGEMV` queda pendiente.

### GDN (actualización)
Con el bridge actual (`head_vulkan=True`) y las correcciones de orden RHT, GDN pasa greedy en: sin caché `[187,140,190,35,181]`, con caché en prompt 1/3/8/20, y en el fixture escalado. Error máx logits sin GDN 0.0088, con GDN 0.0080; margen top1-top2 CPU 0.00586 → con GDN 0.00099. **Pero** con `head_vulkan=False` el mismo GDN vuelve a invertir el primer token (`[1,89,15,33]`). Por tanto **no se activa por defecto**: la paridad no es independiente de la configuración del head. Se mantiene CPU como ruta por defecto y `gdn_vulkan=True` como opción validada solo con head Vulkan.

### Regresiones y límites
- Regresión detectada y corregida: indexación absoluta vs circular en atención; crecimiento de cache; agotamiento del pool de descriptores.
- Límite encontrado: sin `head_vulkan=True`, GDN no es reproducible.
- Alternativa probada: RHT Kronecker en CPU + GEMV Vulkan (parcial); el vuelco desaparece solo con head Vulkan.
- No se escalaron capas ni vocabulario: el generador de fixture los fija. Requiere un fixture constructor parametrizado nuevo (pendiente).

## 11. Fase F — checkpoint real (medido, no estimado)

**Checkpoint:** `shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-5.3-17.5GB`, descargado íntegramente en `.real_model/` (21 GB, excluido de git). Incluye 40 `layer_XX_packed.safetensors`, 40 `layer_XX_cold.bin`, `embed_packed.safetensors`, `head_packed.safetensors`, `luts.safetensors`, `steering.safetensors`, `ple_ngram.bin` y todo el tokenizer/metadata. `git status` no muestra el checkpoint.

**Carga CPU:** `Qwen4CUDAModel(.real_model, device="cpu", kv_mode="q8_0")` carga en ~0.5–0.8 s. Referencia con prompt `[100,200,300]`, 3 pasos: tokens `[220,16,16]`.

**Bridge progresivo:** 412 `PackedQwen4Linear` reales puenteados, 0 unsupported; se cambió de un buffer por linear a **motores por `(fmt,n,wpr)` con buffers reutilizables** y `update_weights()` para no agotar el heap; LM head usa staging por bloques de 8192 filas y LUT globales del checkpoint. Con esto el bridge se construye en ~1.5 s y el heap Vulkan queda en **1.88 GiB**.

**Primera generación real (parcialmente Vulkan):** mismos 3 tokens que CPU `[220,16,16]`, con linears + LM head + QSA ranking + sparse attention + KV cache Vulkan. Logits: error máx 1.30 sobre escala de logits ~10. Tiempo CPU 112 s vs Vulkan 64 s para la misma generación.

**Aislamiento de divergencias (medido):**
- Un solo token con caché fresca: linears+head 0.095, + atención/KV 0.112 (argmax idéntico).
- Tras prompt de 3 tokens: linears+head 1.39, + atención/KV 1.04; aquí la atención Vulkan cambia el argmax (80→126) en ese punto, aunque la generación completa de 3 pasos vuelve a coincidir.
- Error por linear real: ≤3.1e-5 (rtr4, m=8192); head real: 0.028. Kahan summation en GEMV no cambió los resultados, descartando la acumulación del shader como causa principal.
- **Generación sostenida (6 tokens):** divergencia en el token 4 (`15` CPU vs `19` Vulkan). Ocurre **también con atención/KV en CPU**, por lo que no es atribuible a QSA/KV: es sensibilidad a desempates BF16 tras 40 capas.

**Rendimiento real (8 pasos, media):** CPU 18.4 s/paso, Vulkan 10.8 s/paso → **1.7×**. Vulkan heap instrumentado 1,971,548,368 B (1880 MiB). Sin modificar driver ni sistema.

**GDN con pesos reales:** configuración experimental `gdn_vulkan=True` + `head_vulkan=True`, prompt `[100,200]`, 2 pasos → tokens `[220,220]` idénticos a CPU (logits errs 2.75 y 1.02). Se mantiene como experimental; la dependencia con `head_vulkan` documentada en Fase E sigue vigente.

**Estado honesto:** checkpoint cargado ✅; inferencia parcialmente Vulkan ✅; generación con atención y KV cache Vulkan ✅ para 3 pasos; **generación completa reproducible ❌** (divergencia en el paso 4); rendimiento medido con pesos reales ✅. **No se declara compatibilidad completa con el modelo objetivo.**

### Corrección añadida para la demo de texto visible (posterior a la medición Fase F)

Al extender la generación a 100 tokens con chat template real apareció `VK_ERROR_OUT_OF_DEVICE_MEMORY` en el paso 7: `VulkanDenseLinear` (usado por linears densos reales y por el bucket `fp16` del LM head) creaba buffers y descriptor set **en cada llamada**. Se hizo persistente en `runtime_vulkan/integration.py` (buffers de peso/x/y/params, descriptor y command buffer creados una vez, `write_buffer` reutilizado) y se adaptó el bucket `fp16` de `runtime_vulkan/head.py` para usar esa instancia persistente. No camb kernels ni pesos; la regeneración de la suite da **25 passed, 6 subtests passed**. Apareció además `VK_ERROR_OUT_OF_POOL_MEMORY` en el paso 83: `VulkanKVCache.write` creaba dos descriptor sets y tres buffers por cabeza KV en **cada escritura**, agotando el pool de 4096 sets. Se hicieron persistentes por `(layer, kv_head)` en `runtime_vulkan/kvcache.py`, con reconstrucción tras `grow()`; prueba de estrés de 2000 escrituras sin error. Los resultados numéricos de Fase F anteriores a estas correcciones se conservan como medición histórica; la demo visible usa ya el código corregido.

### Demo de texto visible (checkpoint real, después de las correcciones)

Harness: `/tmp/opencode/dev_real_text.py`. Reutiliza exactamente el recorrido greedy de Fase F: `Qwen4CUDAModel(.real_model, device="cpu", kv_mode="q8_0")`, `VulkanModelBridge(head_vulkan=True, gdn_vulkan=False)`, `bind_cache(max_seq=256)` + `install_attention_bridge`, prefill token a token del prompt del chat template y decode incremental con `argmax`; sin sampling/temperature/top-p. Prompt: `What is 17 times 23?` codificado con `apply_chat_template(add_generation_prompt=True)` → 32 IDs (`<|im_start|>system ... <|im_start|>assistant<think>`). EOS de `generation_config.json`: `{248046, 248044}`.

**Resultado Vulkan:** 100 tokens nuevos, 9.59 s/paso, 959 s total, **sin EOS** (terminó por límite de `MAX_NEW=100`). Texto decodificado:

```
17 × 23 = 391.

Let me verify: 17 × 23 = 17 × 20 + 17 × 3 = 340 + 51 = 391.</think>**17 × 23 = 391**

Here's the breakdown:
- 17 × 20 = 340
- 17 × 3 = 51
```

Evaluación: lenguaje reconocible, gramática correcta, aritmética correcta (17×23=391), cierre explícito de `</think>` y formato Markdown coherente. No hay gibberish ni tokens especiales inválidos. Sí se observa repetición parcial del cálculo (`17 × 23` reaparece varias veces), esperable en una respuesta de razonamiento greedy, pero no patológica en este tramo. La comparación CPU se ejecuta por separado con el mismo harness (`/tmp/opencode/dev_real_text_cpu.py 100`).

### Fase G — rendimiento: MoE en Vulkan, packing LM verdadero y persistencia

Objetivo aprobado por el usuario: acercarse a **1 tok/s** (0.104 tok/s en Fase F). Perfil de un paso T=1 antes de optimizar: MoE routed CPU **5.67 s** (320 experts; lecturas cold solo 0.50 s), GDN CPU 1.88 s, copia de pesos `update_weights` **2.22 s**. Es decir, el cuello no era el SSD sino decodificar experts en CPU y re-copiar pesos densos por token.

Cambios (flags nuevos, desactivados por defecto salvo el packing LM):

1. **Experts routed en Vulkan** (`runtime_vulkan/moe.py::VulkanMoEExperts`, flag `moe_vulkan=True`): replica `_run_one_expert` para formatos `rtr*` (hot y cold) con GEMV trellis persistentes compartidos por `(fmt,m,n)`; rotaciones RHT en CPU como en el bridge denso. Error por experto vs CPU ≈ 1–4e-3 (1 ULP BF16). Paso completo: 9.65 s → 5.97 s.
2. **Packing LM verdadero** (`pack_lm_for_vulkan` + `lm_gemv.comp`): lm8/lm6/lm4 ahora se empaquetan a ancho de bit real en `uint32` (antes cada byte almacenado ocupaba un `uint32` completo). Bytes copiados por token ≈4× menos en lm6/lm8; `update_weights` 1.44 s → 0.62 s. Sin cambio numérico (suite verde; tokens idénticos).
3. **Head persistente por bucket** (`head.py`): un engine por bucket con pesos subidos una vez (~0.46 GiB en el checkpoint real), sin staging por bloques por token. Head: 0.72 s → 0.07 s por paso.
4. **Densos persistentes por linear** (flag `persistent_dense=True`): cada `PackedQwen4Linear` sube sus pesos una vez; viable en heap gracias al packing verdadero (~1.3 GiB). `update_weights` residual (solo experts) 0.15 s.

Medido con generación sostenida (mismo prompt de la demo, configuración `head_vulkan+moe_vulkan+persistent_dense`, atención/KV Vulkan, GDN CPU): **40 tokens, 3.02 s/token = 0.331 tok/s** (Fase F: 9.59 s/token = 0.104 tok/s; **3.2×**). IDs generados **idénticos** a la demo Fase F en los primeros 40 tokens; texto coherente (`17 × 23 = 391...`). GDN Vulkan probado en esta configuración: más lento (7.5 s/paso), se mantiene desactivado. El batching de GEMVs por submission apenas ahorró ~13% en microbench (el cuello es cómputo del shader fila-por-hilo en Borealis, no el submit), por lo que no se adoptó.

**Objetivo 1 tok/s NO alcanzado** (quedamos a ~3×). Bloqueo principal identificado: throughput de cómputo de los GEMV trellis/LM bajo Borealis (~1,000 GEMV/token a ~2 ms). Siguiente palanca técnica: GEMV split-K (varias threads por fila) y/o fusión por stages. Suite: **26 passed, 6 subtests passed** (incluye `test_vulkan_moe_and_persistent_dense_match_cpu`).

### Fase H — throughput del GEMV: split-K, batching por capa y rotaciones GPU

**Perfil por formato (paso real, antes de H):** el coste por llamada crece con `n` (pasos secuenciales por hilo) y apenas con `m`. Extremes: `rtr5 m=256,n=8192` a 7.14 ms/llamada (40 llamadas, 0.29 s); experts GU `m=1024,n=2048` a ~2.5 ms; DN `m=2048,n=512` a ~1.0–1.2 ms. Suma GEMV ≈2.14 s de 3.73 s.

**Clave de diseño (sin aproximaciones):** en los formatos `rtr*` periódicos el estado de cada columna se extrae directamente del stream (`bit_off[j]`, offsets independientes de los datos; ver `decode_trellis_np`). No hay recurrencia al decodificar, así que split-K aplica igual que en LM: cada hilo procesa un chunk de columnas y escribe una suma parcial; una segunda pasada reduce en orden fijo. El kernel anterior queda como fallback (`splitk=1`).

**Implementación:**
- Shaders nuevos `lm_gemv_splitk.comp`, `trellis_gemv_splitk.comp`, `splitk_reduce.comp` (parámetro `LS` para tamaño de workgroup; compilación vía `gemv.py`). `PersistentPackedLinear(splitk=..., local_size=...)` con buffers de parciales y doble dispatch en el mismo command buffer; reducción determinista.
- Heurística `splitk_for(fmt,m,n)` desde microbenchmarks en el dispositivo real: objetivo ~16k hilos, chunk ≥32. Medido: `rtr5 256×8192` 4.49→0.75 ms (sk16, **6×**), experts GU ~2.1×, DN ~1.5×; en `m=8192` satura y se mantiene sk1–2. Workgroup 256 probado y **descartado** (sostenido 0.442 vs 0.463 tok/s con 64).
- **Batching de experts por capa** (`VulkanMoEExperts.call_batched`, parchea `PackedQwen4MoE.__call__` solo para `N=1`): los 8 experts de un token comparten una submission GU y otra DN con lane-engines compartidos globalmente; lecturas cold en serie (el fetch paralelo propio midió peor: 0.598 vs 0.640 tok/s, revertido). Caché cold 2048 MB tampoco ayudó (0.449).
- **Stages fusionados** (`FusedPackedStage` con engines propios): una submission por stage; efecto medido ~+1% (neutro, se conserva).
- **Rotaciones RHT densas en GPU** dentro del mismo submission para engines persistentes con `n,m` potencia de dos ≤4096 (FWHT); el resto sigue en CPU. +5.6% sostenido.

**Medición decisiva (sostenido, mismo prompt `What is 17 times 23?`, config Fase G + H):**

| Etapa | s/token | tok/s |
|---|---:|---:|
| Fase F | 9.59 | 0.104 |
| Fase G | 3.02 | 0.331 |
| Fase H (40 tokens) | 1.47 | 0.681 |
| **Fase H (100 tokens)** | **1.54** | **0.650** |

Texto a 100 tokens íntegro y correcto (`17 × 23 = 391` con desglose; cierre `</think>`; sin gibberish). Primera divergencia de IDs frente a la demo Fase F en el token 56 (redacción equivalente, sin degradación; sensibilidad BF16 ya documentada). Errores split-K vs referencia NumPy ≤3.1e-5 absolutos en microbench; suite **29 passed, 6 subtests** (3 tests split-K nuevos).

**Objetivo 1 tok/s NO alcanzado** (0.65; faltan ~1.5×). El cuello restante es el cómputo/latencia de los GEMV traducidos por Borealis (~650 GEMV-equivalentes/token tras batching) más ~0.5 s de CPU (GDN, rotaciones de experts, normas, Python). Siguientes arquitecturas candidatas (no implementadas): layout de códigos coalescido/transpuesto por columnas, staging de `x` en memoria compartida del workgroup, GEMM por bloques para verificación especulativa (MTP), y recorte del overhead Python del modelo.

### Fase I — layout coalescido/transpuesto + desglose de overhead CPU

Orden aprobado por el usuario: (1) layout transpuesto, (2) overhead CPU; MTP como línea separada posterior. Regla: toda integración se confirma con generación real de 100 tokens, mismo prompt y configuración.

**Línea 1 — layout transpuesto (integrado).** Kernels nuevos `trellis_gemv_t.comp`/`lm_gemv_t.comp`: códigos en orden `[palabra][fila]` e `id = k·m + fila`, de modo que hilos consecutivos del workgroup leen direcciones consecutivas en el mismo paso de columna. Soporte en `PersistentPackedLinear(transposed=True)` (transposición una vez en persistentes; transposición al staging en `update_weights`). Microbench vs split-K actual (errores idénticos ≤3.1e-5):

| Forma | Persistente | Staged (con transposición) |
|---|---:|---:|
| rtr3 GU 1024×2048 | 0.91 → **0.36 ms** (2.5×) | 1.41 → **0.70 ms** (2.0×) |
| rtr3 DN 2048×512 | 0.44 → 0.37 ms | 0.64 → 0.79 ms ✗ |
| rtr5 256×8192 | 0.96 → 0.57 ms | 0.86 → 1.00 ms ✗ |
| lm6 256×8192 | 0.52 → 0.37 ms | 0.67 → 1.10 ms ✗ |
| lm8 2048×4096 | 1.10 → 0.42 ms (2.6×) | 2.80 → 4.67 ms ✗ |
| lm6 4096×2048 | 1.12 → 0.43 ms (2.6×) | 2.47 → 4.11 ms ✗ |

Integración quirúrgica: densos persistentes y buckets del head transpuestos (transposición única); experts solo lado GU (staged gana pese a transponer); DN y rutas staged compartidas sin cambios. Sostenido 100 tokens: 0.650 → **0.757 tok/s** (1.32 s/token), primeros 40 IDs idénticos a Fase G, texto coherente.

**Línea 2 — desglose CPU medido (un paso, configuración Fase H):** rotaciones densas restantes 0.036 s (el resto ya en GPU); rotaciones de experts 0.062 s (las `s_out` de experts son `None` en este checkpoint); normas RMS+gated **0.009 s (descartadas como palanca)**; GDN total 0.254 s de los cuales GEMV 0.056 s → recurrencia+conv+GEMMs `a/b` en CPU ≈0.20 s; cProfile: `pread`+parseo frío 0.31 s por token (270 experts, casi siempre miss — la caché mayor no ayudó), residual atención/PLE/HC/Python ~0.24 s. Probado y **revertido** por empeorar el sostenido (puerta de 100 tokens): rotaciones `s_in` DN en GPU vía FWHT-in en el batch (0.714 vs 0.757 tok/s; los dispatches extra cuestan más que el CPU ahorrado). El fetch frío paralelo ya se había revertido en Fase H.

**Estado:** 0.757 tok/s sostenidos; objetivo 1 tok/s **no alcanzado** (faltan ~1.3×, ≈0.32 s/token). Restan: GEMV ~0.75 s, frío `pread`+parseo ~0.25–0.30 s, GDN+atención+Python ~0.35 s. Siguiente palanca sin implementar: `x` en memoria compartida del workgroup sobre los kernels transpuestos, parseo frío sin copia, y fusión GPU de conv+recurrencia GDN sin readback de estado. Suite: **31 passed, 6 subtests** (2 tests transpuestos nuevos).

### Fase J — agotamiento de las tres oportunidades restantes

**P1 — `x` en memoria compartida (negativo, eliminado).** Variantes `trellis_gemv_ts`/`lm_gemv_ts`: carga cooperativa de `x[chunk]` a shared + barrera, solo cuando `chunk ≤ 2048` y `m % LS == 0` (sin exits pre-barrier). Microbench vs transpuesto: igual o peor en 5/6 formas (GU 0.35→0.52 ms, lm8 0.39→0.73 ms; solo rtr5 256×8192 −7% dentro de ruido), correcto en todas. La barrera cuesta más que el broadcast que ahorra bajo Borealis. **Sin puerta de sostenido** (el microbench ya era negativo de forma consistente); código y shaders `_ts` eliminados.

**P2 — copias en carga fría (neutro).** Trazado: `pread`→`bytes`→parseo (copia por parte en `ColdExpertBlobStore._get`)→staging Vulkan (`tobytes` + `memmove`). Bench aislado de miss (280 experts): 75–79 → 70 ms al quitar la copia de parseo (−6–8%). Sostenido 100 tok: 0.712/0.729 vs 0.757 de Fase I — dentro de la varianza térmica entre corridas (±5%). Decisiones: el parseo zero-copy en el codec **compartido** se revirtió por seguridad (arrays read-only en rutas CPU/CUDA/MLX sin beneficio demostrable); se conserva la eliminación local a Vulkan (`write_buffer` con `memmove` directo desde el ndarray y `update_weights` sin `tobytes` intermedio), ejercitada por la suite.

**P3 — GDN fusionado/persistente (neutro, experimental).** El step Vulkan creaba 5 buffers + descriptor por llamada y el wrapper releía el estado (2 MB) a CPU por capa/token. Ahora `VulkanGDNStep` es persistente (buffers/descriptor/command buffer únicos) y el wrapper solo resetea al cambiar de caché y solo relee estado con `record_hist=True`. Sostenido con `gdn_vulkan=True`: 0.721 tok/s, primeros 40 IDs idénticos a CPU-GDN, texto coherente — sin beneficio neto demostrable frente a la recurrencia CPU (conv y GEMMs `a/b` siguen en CPU en ambas rutas; fusionar la conv en el kernel se estimó ≤0.05 s, no justificado). Se conserva como ruta experimental **desactivada por defecto**.

**Consolidación final:** mejor implementación conocida = Fase I (transpuesto) + copia local Vulkan de P2 + step GDN persistente (flag off). Eliminado el código abandonado de P1 (`*_ts`). Suite: **32 passed (incl. test de concurrencia cold), 1 skipped, 6 subtests**. Benchmark final mismo prompt/config: **100 tokens, 1.481 s/token = 0.675 tok/s** (148.1 s de generación; banda de corridas J: 0.675–0.757 según temperatura tras cargas sostenidas repetidas). Mejora sobre la línea base Fase I: **ninguna demostrable** (las tres palancas agotadas: negativa/neutra/neutra). Texto final íntegro y correcto (`17 × 23 = 391` con desglose y cierre `</think>`).

### Auditoría integrada post-Fase J — correctitud, lifecycle y atención residente

Rama `vulkan-runtime-audit` desde `0b5aa0f`. Baseline pre-cambios (×3, mismo prompt/config): 1280.0 / 1225.3 / 1305.0 ms → **mediana 1280 ms = 0.781 tok/s** (NAND 41.9→45.9 °C). Sin capa de validación KHRONOS en el host (solo `MESA_device_select`); lifecycle verificado por stress de reutilización ×10k.

**Bugs silenciosos confirmados y reparados:**
1. **Ranking QSA:** `bool used[256]` indexado por `g < G` con G hasta 512+ → acceso fuera de bounds. Ahora bitset SSBO por query (`used[q·W + g/32]`), mismo algoritmo y desempate exacto por bits FP32. Test: IDs exactos vs CPU con G=512 y G=300.
2. **Atención QSA:** arrays `tokens[520]`/`scores[520]` con tope `nt < 512` truncaban el presupuesto (512 grupos = 2048 tokens) en silencio. Ahora softmax online por streaming (sin arrays acotados; `acc[256]` con validación host `D ≤ 256`), replicando la máscara CPU por grupo válido + cola. Test: presupuesto completo (512 grupos, 2048 tokens, pos 2047 y 2002 con cola) vs `qsa_attention_torch` dentro de 2e-3 rel.
3. **Posiciones KV:** el bridge ignoraba `pos` explícito y usaba `arange(start_pos,…)`. Ahora espeja las posiciones exactas (y crece la caché si `max(pos)+1` lo exige). Test con posiciones no contiguas [5,9,13] vs caché CPU.
4. **Command pool:** creado con `flags=0` pero se usaba `vkResetCommandBuffer` (exige `VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT`). Flag corregido, reset explícito tras `end` en `dispatch()`/`begin_record()`, lock único `RLock` para queue/pools, contadores en `ctx.stats()`.
5. **Readback de mappings grandes:** `read_buffer` no recordaba mappings >1 MiB y el segundo `vkMapMemory` fallaba (descubierto en prefill largo T=256). Ahora se recuerda el puntero, igual que en `write_buffer`.

**Arquitectura KV/atención (§3–§4):** `VulkanQSAEngine` residente por caché: rank y atención consumen los buffers persistentes de `VulkanKVCache` con offset por capa en params; ranking→barrera→atención en **una** submission; scratch grow-only con recreación/binding de descriptor sets solo al crecer o al cambiar los buffers tras `grow()`. `read_numpy()` queda para tests/diagnóstico, fuera del camino normal: por token se eliminan ~22 MB/capa de readback completo ×10 capas y la re-sobada K/V por capa. Writes KV: heads K+V de la capa en una sola submission (antes 2 submits/head con wait). Guardas: `ring`/`host`/`mode_id != 1`/denso más allá del presupuesto → fallback CPU exacto.

**Recursos (§6):** caché de pipelines por contexto `(sha1(shader), bindings, local_size)` — 16 pipelines para todo el proceso en la corrida larga; FWHT solo cuando hay signos (con validación pow2 ≤4096 y rechazo explícito), sin buffers/sets huérfanos. Stats: buffers/descriptor sets/pools/submissions/waits/resets/scratch resizes.

**Aislamiento (§8):** atención resuelta por identidad del tensor K (`_BUF_CACHE`), no por «primer caché registrado»; `restore()` retira solo entradas propias y desinstala patches solo cuando no quedan registries vivos. Test con dos modelos/cachés intercalados + restore parcial.

**Tests (§9):** `test_long_context_ring_wrap…` renombrado a `test_long_context_growth_matches_cpu` (cap 64 real, 70 posiciones, cruza capacidad y ejercita `grow()`); nuevo test de fallback de ring por delegación a CPU. El ring `host_q8` es CUDA/UVA-only: en CPU el bridge delega siempre que `ring is not None`.

**Medición final (misma config):**

| Métrica | Baseline (pre-auditoría) | Auditoría integrada |
|---|---:|---:|
| Ordinario 100 tok (mediana ×3) | 0.781 tok/s (1.280 s/tok) | **0.931 tok/s (1.074 s/tok)** |
| Rango ×3 | 0.766–0.816 tok/s | 0.883–0.931 tok/s |
| IDs vs baseline | — | 100/100 idénticos (×3) |
| Contexto largo 1401 tok prefill + decode | no medible correcto (truncaba a 512 tokens) | prefill 1172 s; decode 2.742 s/tok a ~1400 ctx, texto coherente |
| Readback KV en atención normal | ~22 MB/capa ×10 | **0** |
| Upload K/V por capa | ~264 KB ×10 | **0** (buffers residentes) |
| Pipelines creadas (proceso largo) | cientos (1 por instancia) | 16 |
| Descriptor sets en régimen | allocs por llamada (rank/attn) | 0 por token (solo al crecer) |

Temperatura: baseline NAND 41.9→45.9 °C; finales 44.9→46.9 °C (más caliente y aun así más rápido; rangos sin solape). Suite: **38 passed, 1 skipped, 6 subtests** (backend 22 + integración 13 + ranking/cold). Mejora mediana de tiempo: **−16%** (tok/s +19%), sobre el umbral del 5% de ruido.

**Cierre de dos revisiones posteriores (misma rama):** (1) *Visibilidad de memoria* — las barreras de los recorders ahora tienen destino `HOST` (`dstStageMask` incluye HOST, `dstAccessMask` incluye `HOST_READ`), `dispatch()` registra una barrera equivalente antes de `end`, y si el tipo de memoria elegido no fuera coherente se aplican `vkFlushMappedMemoryRanges`/`vkInvalidateMappedMemoryRanges` en writes/reads (en este host el tipo elegido es coherente: no-op). Test de regresión: `test_read_buffer_large_repeated`. (2) *Oracle de la ruta residente* — `test_resident_engine_full_budget_oracle`: escribe una KV cache real de 2048 posiciones en 2 capas, ejecuta `VulkanQSAEngine` (rank+atención en una submission, offsets por capa) en pos 2002/2047 con `read_numpy` prohibido por espía, y compara contra `qsa_attention_torch`. Sostenido tras los fixes: 0.919 tok/s (corrida única), IDs 100/100 idénticos al baseline. Revisión externa posterior detectó y se corrigieron tres constantes de portabilidad en esa misma ruta: la máscara debe ser `HOST_READ` (`0x2000`, no `0x4000` que es `HOST_WRITE`; la etapa HOST `0x4000` sí era correcta), `VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE` vale 6 (no 5), y los rangos flush/invalidate usan offset 0 + `VK_WHOLE_SIZE` (alineación `nonCoherentAtomSize` satisfecha por construcción). Cubierto por `test_noncoherent_flush_invalidate_path` (fuerza el camino no-coherente y ejercita las llamadas reales); sostenido tras la corrección: 0.903 tok/s, IDs idénticos. Coherencia mapping/rango: `create_buffer` conserva `alloc_size` (`mr.size`), los tres caminos de mapeo (`write_buffer`/`read_buffer`/`map_buffer`) mapean la asignación completa desde offset 0 con `VK_WHOLE_SIZE` y registran `mapped_size == alloc_size`, de modo que el rango flush/invalidate (`WHOLE_SIZE` desde 0) alcanza exactamente el final de la asignación; la política de no-unmap de mappings grandes en Borealis no cambia. Cubierto por `test_mapping_covers_allocation`; sostenido tras el ajuste: 0.878 tok/s (corrida única), IDs idénticos.

### Comandos Fase F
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

Estado tras la auditoría integrada (mediana 0.931 tok/s; objetivo 1 tok/s aún abierto). Cerrado por la auditoría: límites QSA sin truncado, atención residente sin readback, writes KV agrupados, lifecycle de command buffers, caché de pipelines/FWHT, posiciones explícitas, aislamiento multi-bridge y test de crecimiento real (ver sección de auditoría).

1. **Profiling**: hecho en Fases H–J (por componente, por formato, cProfile, microbenchmarks). El techo autoregresivo T=1 con shaders actuales está caracterizado: cómputo/latencia GEMV en Borealis + ~0.5 s de CPU (frío, GDN, Python).
2. **Agotado con resultado negativo** (no reabrir sin evidencia nueva): `x` en memoria compartida sobre kernels transpuestos (Fase J P1, peor en 5/6 formas); batching de submissions sin más (medido ~13% en microbench de experts, ya aplicado donde importaba); fetch frío paralelo y caché cold mayor (Fases H/J, sin mejora sostenida); rotaciones DN en GPU (Fase I, peor); workgroup 256 (Fase H, peor en sostenido).
3. **Agotado con resultado neutro**: copias en carga fría (bench aislado −6% en miss, sostenido dentro de varianza; zero-copy en codec compartido revertido por seguridad); GDN Vulkan persistente sin readback (0.721 tok/s, flag off por defecto; conv sigue en CPU en ambas rutas).
4. **Abierto — siguiente arquitectura fuera de este carril**: verificación especulativa/MTP con GEMM por bloques (varios tokens por iteración). Es una línea separada por decisión del usuario; no mezclar con mediciones autoregresivas.
5. **Abierto — medición**: cuantificar paridad numérica a largo plazo vs CPU en el checkpoint real (prompts largos, >100 tokens) y varianza térmica entre corridas sostenidas (dejar enfriar entre benchmarks de 100 tokens).
6. **Abierto — GPU GDN completa solo si se mide antes**: fusión conv+delta en un kernel se estimó ≤0.05 s/token; únicamente reconsiderar con una medición aislada que lo justifique.

Hecho y cerrado en fases anteriores (no reabrir salvo regresión): persistencia de recursos (A), kernels dense/block-16/NVFP4/GDN-step (B), recorrido fixture (C), QSA+KV (D), persistencia de descriptor sets KV y de `VulkanDenseLinear` (correcciones Fase F), experts routed + packing LM verdadero + head/densos persistentes (G), split-K + batching por capa + rotaciones densas GPU (H), layout transpuesto (I), paso GDN persistente sin readback y copias locales Vulkan eliminadas (J).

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
