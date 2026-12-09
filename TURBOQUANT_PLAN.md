# TurboQuant KV cache plan

Goal: shrink the KV cache of Inkling 2 Mini (and the other archs of the fork) with TurboQuant-style quantization: a random rotation followed by a fixed Lloyd-Max codebook. This adds a 3.5-bit and a 2.5-bit KV type next to today's smallest usable type (q4_0, 4.5 bits). With LongHaul the KV cache sits outside the `-lhc` budget, so on a 24 GB Mac every byte saved goes to longer context or a bigger expert cache.

Status: Phases 0-3 plus MLA, pooled indexer rotation, per-layer 32/64-wide FWHT, Metal `kv_rows` gather-dequant, and CPU/Metal `indexed_bias` FA are implemented (see section 11a). Phase 4 (CUDA) is deferred. Model facts below come from the Hugging Face `config.json` of `thinkingmachines/Inkling-2-Mini` and from the GGUF header (first 24 MiB) of `AtomicChat/Inkling-2-Mini-GGUF/Inkling-2-Mini-AD-Q4_K.gguf`.

Reference: Zandieh, Daliri, Hadian, Mirrokni, "TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate" (arXiv 2504.19874).

---

## 1. Design decisions

| # | Decision | Why |
|---|---|---|
| T1 | Implement **TurboQuant-MSE only**: rotation + Lloyd-Max scalar codebook. **No QJL residual** (the "prod" variant). | QJL spends one of the bits on a 1-bit sketch of the residual and needs an extra Q-side projection inside every flash-attention kernel. It makes dot products unbiased but adds variance, and softmax over thousands of keys rewards low MSE more than unbiasedness. People who ported TurboQuant to llama.cpp forks report the MSE-only variant does better; we check it in Phase 0, not by trusting that. |
| T2 | Two new ggml types: **`GGML_TYPE_TBQ3_0` = 44** (3.5 bits/value) and **`GGML_TYPE_TBQ2_0` = 45** (2.5 bits/value), type names `tbq3_0` and `tbq2_0`. The `TQ` prefix is taken (`TQ1_0`/`TQ2_0` are ternary weight types). | Appended at the end of the enum, as `ggml.h` requires. |
| T3 | **32-value blocks with one fp16 scale**, not one norm per 128-value head as in the paper. | Every existing kernel template (Metal `kernel_set_rows_q32`, FA `nl = 2` / `nl = 8`, CUDA `dequantize_block<32, ...>`) assumes 32-value blocks. A per-head norm would save 0.375 bits/value (3.125 vs 3.5) but needs new block-size plumbing in every backend. Not planned; revisit only if Phase 5 shows the 11% matters. |
| T4 | **No new 4-bit type.** The 4-bit tier is **`IQ4_NL`**, which already is "fp16 scale + 16-entry int8 codebook per 32 values". It gets the missing flash-attention kernels (Metal and CUDA) in this work. A `TBQ4_0` with a Gaussian Lloyd-Max table is added only if Phase 0 shows it beats IQ4_NL's table by at least 5% MSE on rotated data. | Reuse first (AGENTS.md). IQ4_NL is already in `kv_cache_types` and has CPU FA, Metal SET_ROWS and CUDA SET_ROWS, but no Metal or CUDA FA kernel, so today it silently runs FA on the CPU. |
| T5 | **int8 codebooks** shared by all backends through `GGML_TABLE_BEGIN` in `ggml-common.h`, symmetric, ascending. Fitted values from Phase 0: `tbq3 = {-127, -80, -45, -14, 14, 45, 80, 127}`, `tbq2 = {-127, -37, 37, 127}` (start values were `-79`/`-38`). | int8 values let the CPU use the q8_0 dot product (like IQ4_NL) and CUDA use `dp4a`. Rounding the centroids to int8 costs under 1% extra MSE. |
| T6 | **Quantizer** (identical algorithm in the C reference, Metal and CUDA): `d = rms(x) / sigma` (`TBQ3_SIGMA = 59.07`, `TBQ2_SIGMA = 83.85`), then twice: pick the nearest codebook entry, refit `d = sum(x*c) / sum(c*c)`. An all-zero block stores `d = 0`. | Least-squares refit is what IQ4_NL does. Two rounds confirmed in Phase 0. |
| T7 | **Block layout, planar**: `block_tbq2_0 { ggml_half d; uint8_t qs[8]; }` (10 bytes), `block_tbq3_0 { ggml_half d; uint8_t qs[8]; uint8_t qh[4]; }` (14 bytes). Element `j` has low bits `(qs[j/4] >> 2*(j%4)) & 3` and, for tbq3, high bit `(qh[j/8] >> (j%8)) & 1`. Values are in natural order (no j / j+16 split). | One byte of `qs` plus one nibble of `qh` gives 4 values, which is exactly what the Metal `_t4` dequant and the CUDA V dequant read. Natural order makes CUDA's generic dequant `qr = 1`. Blocks are only 2-byte aligned, so all loads are byte or `uint16` loads. |
| T8 | **Rotation**: reuse the attention rotation (`src/llama-kv-cache.cpp`, upstream PR #21038). Non-TBQ quant types keep uniform `% 64` rotation (bit-identical to master). For **TBQ caches only**, add fixed random +-1 signs before the transform and after the inverse, and allow per-layer 32/64-wide rotation (plus MLA and pooled indexer rotation). | TurboQuant needs a *random* rotation. A plain Walsh-Hadamard transform maps a constant vector onto a single coordinate; with per-32 scales that spike wrecks the precision of its block. Random signs fix this at the cost of one `ggml_mul` per Q/K/V. The signs cannot be folded into the matrix: every backend runs a fast Walsh-Hadamard transform for a `GGML_HINT_SRC0_IS_HADAMARD` matmul and ignores the matrix contents (`ggml-cpu.c:1294`, `ggml-metal-common.cpp:32`, `fwht.cu:219`). |
| T9 | TBQ types **require the rotation**. Context creation throws if a TBQ type is asked for a cache whose rotation cannot be built (head size not a multiple of 32; for MLA, `kv_lora_rank` must also be a multiple of 32; indexers without rotation fall back to `q8_0`/`f16` with a warning). If rotation is turned off by `LLAMA_ATTN_ROT_DISABLE` or `llama_model_set_attn_rot`, it only warns (useful for experiments). | The codebook assumes rotated, near-Gaussian coordinates. Unrotated TBQ would silently lose quality. |
| T10 | **Metal kernels: vec + non-vec quantized flash attention, no `kv_f16` path** for `tbq3_0`, `tbq2_0` and `iq4_nl`. Head sizes >= 512 without `kv_rows` route through `fa_vec` (with `dk512_dv512` and `dk576_dv512` instantiations). **And** the Metal FA extra buffer stops reserving the F16 K/V copy for types that have no `kv_f16` kernel (or when `kv_rows` uses fused gather-dequant). | `ggml_metal_op_flash_attn_ext_extra_kv_f16` (`ggml-metal-ops.cpp`) previously reserved an F16 copy of the whole K and V view, for every type. The reserve graph has `n_kv = n_ctx`, so for Inkling that's 4 KiB x `n_ctx` per full-attention layer: 512 MiB at 128K, 4 GiB at 1M. That is more than half of a TBQ3 KV cache. Skipping the dequant-to-F16 path keeps memory flat; prefill attention is slower, but LongHaul prefill is bound by SSD expert reads anyway. |
| T11 | **CUDA is in scope** (the fork supports it since `LONGHAUL_PLAN.md` section 17): SET_ROWS, CPY, GET_ROWS, F16 conversion (contiguous and `_nc`), FA support through the F16 conversion, and native vec kernels for same-type pairs. | Without it, a TBQ cache on CUDA would push FA to the CPU. |
| T12 | **Separate types for the sliding-window cache**: new `type_k_swa` / `type_v_swa` in `llama_context_params` (`GGML_TYPE_COUNT` = same as `type_k`/`type_v`, the default), CLI `-ctks/--cache-type-k-swa` and `-ctvs/--cache-type-v-swa`. | In Mini, 40 of the 48 attention passes are sliding-window layers whose cache is fixed (about 240 MiB at f16). Only the 8 full-attention passes grow with context. Putting the SWA layers at 3 bits saves under 200 MiB but adds quantization error in 40 passes. The recommended long-context setting becomes `-ctk tbq3_0 -ctv tbq3_0 -ctks q8_0 -ctvs q8_0`. The default keeps today's behavior. |
| T13 | **Mixed K/V types are not added.** Metal FA requires K type == V type (`ggml-metal-device.m:2005`), CUDA builds only same-type vec pairs by default. | Docs say to use the same type for K and V (within the full cache and within the SWA cache). |
| T14 | Phase 0 runs as a **one-off C++ program in the scratchpad**, linked against ggml, not committed. Its results go into section 11 of this file. Committed tests encode the bounds it finds. | The system python has no numpy, and a study program does not belong in the tree. |
| T15 | Commits follow AGENTS.md: `Assisted-by: Claude` trailer, each commit needs your approval, nothing is pushed. | AGENTS.md rule, same as `LONGHAUL_PLAN.md` D14. |

---

## 2. Model facts (from the HF headers)

- Arch `inkling2_loop`, 24 physical layers, loop core `[6, 18)` run 3 times: **48 cache slots** (`src/models/inkling2-loop.cpp:24-30`, every loop pass has its own KV slot).
- Attention: 24 Q heads, **8 KV heads, head dim 128** (K and V, full and SWA layers alike). No RoPE (`rope.dimension_count = 0`): positions come from a relative bias table, so a context shift never requantizes K.
- Full-attention layers: 5, 11, 17, 23 (`sliding_window_pattern`). 11 and 17 are in the loop core, so there are **8 full-attention slots and 40 SWA slots**. Sliding window 1024. Trained context 1,048,576.
- K is L2-clipped to a norm of at most `qk_clip = 22.63` (`src/models/inkling2.cpp:447`). V is RMS-normed without gamma (`:448`), so every V head vector has norm sqrt(128) = 11.3. Both are near-sphere vectors, the case TurboQuant's analysis covers.
- Values per token for the full-attention part: 8 slots x 8 heads x 128 x 2 (K and V) = 16,384 values.

| KV type | bits/value | full-attn KV per token | 32K | 128K | 1M |
|---|---|---|---|---|---|
| f16 | 16 | 32 KiB | 1 GiB | 4 GiB | 32 GiB |
| q8_0 | 8.5 | 17 KiB | 544 MiB | 2.1 GiB | 17 GiB |
| q4_0 / iq4_nl | 4.5 | 9 KiB | 288 MiB | 1.1 GiB | 9 GiB |
| **tbq3_0** | 3.5 | 7 KiB | 224 MiB | 896 MiB | 7 GiB |
| **tbq2_0** | 2.5 | 5 KiB | 160 MiB | 640 MiB | 5 GiB |

The SWA cache is `GGML_PAD(min(n_ctx, 1024 + n_ubatch), 256)` cells (`llama-kv-cache-iswa.cpp:73`), so about 1536 cells x 40 slots: 240 MiB at f16, 128 MiB at q8_0, whatever the context.

---

## 3. Current state

- **Rotation** (`src/llama-kv-cache.cpp:21-60, 299-418`): per cache, `n_rot_k`/`n_rot_v` are set when the type is quantized and the head is a multiple of 64. Walsh-Hadamard matrices are built on the host (`ggml_gen_hadamard`, comment "res^2 == I") and uploaded per layer into a "rotation matrices" buffer. The graph rotates Q and K with `k_rot`, V with `v_rot`, and the attention output back with `v_rot` (`src/llama-graph.cpp:2636-2685` for `build_attn`, `:2896-2956` for the iswa path), through `llama_mul_mat_hadamard` (`src/llama-impl.h:57`), which sets the FWHT hint. The K-shift path undoes and redoes the rotation (`llama-kv-cache.cpp:2190-2233`). `dflash.cpp` and `qwen4exp.cpp` call `llama_mul_mat_hadamard` too (4 sites each).
- **Inkling attention** passes its relative bias as `kq_b`. `build_attn` for `llm_graph_input_mem_hybrid_iswa_rel` (`src/llama-graph.cpp:3282-3324`) folds it into a per-head F16 mask, so **flash attention is used** and V can be quantized.
- **KV types**: `common/arg.cpp:270` lists f32, f16, bf16, f8_e4m3, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1. Metal FA accepts f32, f16, bf16, q8_0, q4_0, q4_1, q5_0, q5_1 (`ggml-metal-device.m:1991-2007`); CUDA FA the same plus f8_e4m3 (`fattn.cu:562`). IQ4_NL has neither.
- **Quantized V needs flash attention** (`src/llama-context.cpp:543-547`): unchanged, TBQ follows it.
- **CPU FA** (`ggml/src/ggml-cpu/ops.cpp:9049-9155`) uses the K type's `vec_dot` against Q converted to its `vec_dot_type`, and `to_float` for V. A new type with `vec_dot` + `to_float` works there without changes.
- **RPC** is in the tree. A server checks `type < GGML_TYPE_COUNT` (`ggml-rpc.cpp:2262`), so an older server rejects TBQ tensors cleanly.
- **Tests with KV types**: `tests/test-llama-archs.cpp:5050` (`get_ctx(..., type_kv, ...)`) and the variant list at `:5104` already run models with a chosen KV type.

---

## 4. Phase 0 - offline study (scratchpad, not committed)

A C++ program linked against the built `ggml` (CPU only, in memory):

1. **Codebook fit.** Lloyd iterations on 10^7 RMS-normalized 32-value blocks of N(0,1) samples for 4, 8 and 16 levels. Round to int8 with the outer level at 127. Compare with the classical Lloyd-Max values in T5.
2. **Refit rounds.** MSE of the T6 quantizer after 0, 1, 2, 3 rounds.
3. **Type comparison** at equal rotation, per-coordinate MSE relative to the signal variance, on these inputs:
   - (a) i.i.d. Gaussian;
   - (b) Gaussian plus a shared mean vector (a "DC" component, 3 sigma);
   - (c) Gaussian with 4 outlier channels at 10 sigma;
   - (d) Inkling-like: (a)-(c) passed through the Inkling K clip (`l2_norm` at 22.63) and V RMS norm.

   Types: q8_0, q4_0, iq4_nl, Lloyd-Max-16 (TBQ4 candidate), uniform 3-bit, tbq3, tbq2. Each with no rotation, plain WHT (sizes 64 and 128) and WHT with random signs.
4. **Attention error.** For random queries and 4K keys from (d), the relative error of `softmax(q.K) V` for each type, which is closer to what the model sees than MSE.
5. **Go/no-go**:
   - TBQ3 per-coordinate MSE on (a) is at most 0.040 and TBQ2 at most 0.130 (Lloyd-Max theory: 0.0345 and 0.1175; the per-block scale costs a little).
   - Random signs must not lose to plain WHT on (a), and must win on (b). If they don't win on (b), T8's signs are dropped (that saves the rotation plumbing of 6.2).
   - TBQ4 (T4): add only with >= 5% lower MSE than iq4_nl on (a) and (d).

Output: the final int8 tables, the round count, the bounds for the tests, and the T4/T8 verdicts, written into section 11.

---

## 5. Phase 1 - ggml types and CPU reference

### 5.1 Core (`ggml/include/ggml.h`, `ggml/src/ggml-common.h`, `ggml/src/ggml.c`, `ggml/src/ggml-quants.{h,c}`)

- `ggml.h:262`: `GGML_TYPE_TBQ3_0 = 44`, `GGML_TYPE_TBQ2_0 = 45`, `GGML_TYPE_COUNT = 46`.
- `ggml-common.h` (next to `block_iq4_nl`, ~452): `QK_TBQ = 32`, the two block structs from T7 with `static_assert` on their size (14 and 10 bytes). In the CUDA section (~165): `QR_TBQ3_0 = QR_TBQ2_0 = 1`, `QI_* = QK_TBQ/4`. Tables (~1122): `GGML_TABLE_BEGIN(int8_t, kvalues_tbq3, 8)` and `kvalues_tbq2, 4`.
- `ggml-quants.c/.h`:
  - `quantize_row_tbq{3,2}_0_ref(const float *, block *, int64_t k)`, the T6 algorithm.
  - `dequantize_row_tbq{3,2}_0(const block *, float *, int64_t k)`.
  - `quantize_tbq{3,2}_0(src, dst, nrows, n_per_row, imatrix)`; `imatrix` is ignored (the KV path has none).
  - `ggml_validate_row_data` (~5753): `VALIDATE_ROW_DATA_D_F16_IMPL` cases.
- `ggml.c`:
  - `type_traits` (~881): `type_name`, `blck_size = 32`, `type_size`, `is_quantized = true`, `to_float`, `from_float_ref`.
  - `ggml_quantize_chunk` (~8209): two cases.

### 5.2 CPU backend (`ggml/src/ggml-cpu/`)

- `ggml-cpu.c` `type_traits_cpu` (~385): `from_float = quantize_row_tbq*_0` (calls the reference), `vec_dot = ggml_vec_dot_tbq*_0_q8_0`, `vec_dot_type = GGML_TYPE_Q8_0`, `nrows = 1`.
- `quants.c`: `ggml_vec_dot_tbq{3,2}_0_q8_0_generic` (codebook lookup, int sum per block, times `d_x*d_y`). `quants.h`: prototypes. `arch-fallback.h`: map the generic name to the public name in every arch section (no NEON/AVX version in this work; GPU builds don't use the CPU FA path).
- No change in `ops.cpp`: SET_ROWS, CPY, GET_ROWS and FA all go through the type traits.

### 5.3 Other users of the type list

- `gguf-py/gguf/constants.py`: `GGMLQuantizationType.TBQ3_0 = 44`, `TBQ2_0 = 45`, and `GGML_QUANT_SIZES` entries `(32, 2 + 12)` and `(32, 2 + 8)`. No numpy (de)quantizer: these types never appear in model files. Check that `gguf-py/tests/test_quants.py` skips types without a python implementation.
- `src/llama-quant.cpp`: reject TBQ types as weight types (the `--tensor-type` / `--output-tensor-type` parse), with "tbq types are for the KV cache only". They have no `MUL_MAT` kernels.

### 5.4 Tests

- `tests/test-quantize-fns.cpp`: thresholds for the two types (start from `MAX_QUANTIZATION_TOTAL_ERROR_3BITS`/`_2BITS`, adjust to what the reference reaches on the test's synthetic data), plus a TBQ block that quantizes rotated Gaussian data and checks the Phase 0 MSE bounds.
- `tests/test-backend-ops.cpp`: add both types to `all_types` (~11440, drives GET_ROWS / SET_ROWS / CPY), to the SET_ROWS (~2823) and CPY (~3524) NMSE tolerance lists, and to the FA K/V type lists (~14096, ~14258). With only the CPU backend this checks that the cases build and run.

---

## 6. Phase 2 - Metal

All paths relative to `ggml/src/ggml-metal/`.

### 6.1 Types and kernels

1. `kernels/common.h:42`: `kvalues_tbq3_f[8]` and `kvalues_tbq2_f[4]`, the float copies of the int8 tables (ascending, so `best_index_int8` works).
2. `kernels/dequantize.h` (after `dequantize_iq4_nl_t4`, ~739): `dequantize_tbq{3,2}_0<type4x4>(xb, il /*0..1*/, reg)` and `dequantize_tbq{3,2}_0_t4<type4>(xb, il /*0..7*/, reg)`. Reads are `uchar`/`ushort` only (2-byte aligned blocks). For 4- and 8-entry tables, compare a `select` chain against the `constant` table lookup in the vec kernel and keep the faster.
3. `kernels/quantize.h` (after `quantize_iq4_nl`, ~235): `quantize_tbq{3,2}_0(device const float * src, device block & dst)`, T6, with `#pragma METAL fp math_mode(safe)` as `quantize_iq4_nl` has.
4. `kernels/quantize.metal`: `kernel_cpy_f32_tbq*` (~110), `kernel_cpy_tbq*_f32` and `_f16` (~157, ~168), `kernel_get_rows_tbq*` (~435), `kernel_set_rows_f32_{i64,i32}_tbq*` (~562). Also the missing `kernel_cpy_iq4_nl_f32`/`_f16`.
5. New `kernels/fa_tbq3_0.metal`, `fa_tbq2_0.metal`, `fa_iq4_nl.metal`: copies of `fa_q4_0.metal` with the block type and dequant function swapped (`nl = 2`), head sizes 32, 64, 96, 128, 192, 256 and the pairs 96/64, 128/96, 192/128, 320/256. Not 40/48/72/80/112 (not multiples of 32) nor 512/576 (rejected, T10).
6. New `kernels/fa_vec_tbq3_0.metal`, `fa_vec_tbq2_0.metal`, `fa_vec_iq4_nl.metal`: copies of `fa_vec_q4_0.metal` (`nl = 8`, `_t4` dequant), only the 12 baseline instantiations (untuned types always get the baseline, `ggml-metal-tuning.cpp:1140-1173`). Fewer instantiations keep startup compile time down (the embedded library is compiled at load, `ggml-metal-device.m:354`).
7. `CMakeLists.txt:37-53`: add the 6 files to `METALLIB_KERNEL_SOURCES`. `ggml-metal-device.m:112-149`: `X(FA_TBQ3_0, fa_tbq3_0)` etc. in `GGML_METAL_LIBS`.

### 6.2 Support checks and dispatch

- `ggml-metal-device.m` `supports_op`:
  - FLASH_ATTN_EXT type switch (~1991): add the three types, and return false for them when `src[1]->ne[0] >= 512`.
  - CPY f32->X (~2134) and X->f32/f16 (~2164): tbq3_0, tbq2_0 (both ways), iq4_nl (X->f32/f16).
  - SET_ROWS (~2201): tbq3_0, tbq2_0.
  - The kv_rows switch (~1946) stays as is: these types then fall back for row-list FA, which Inkling does not use.
- `ggml-metal-ops.cpp`:
  - `use_kv_f16` (~3468) unchanged: the new types are not in its switch, so they never take that path.
  - **`ggml_metal_op_flash_attn_ext_extra_kv_f16` (~3749)**: return 0 when the K type has no `kernel_flash_attn_ext_kv_*_f16` kernel (anything outside q4_0, q4_1, q5_0, q5_1, q8_0). Keep "always reserve" for those five types. Check before changing it that F16/BF16 and the row-list path never touch this scratch (the pad kernel reads it only when `use_kv_f16`; the row gather has its own `extra_rows`).
- Pipeline names come from `ggml_type_name()` (`ggml-metal-device.cpp:1993-2172`), so no host change beyond the above.

### 6.3 Tests (Metal, in memory)

- `test-backend-ops -b MTL0 -o SET_ROWS`, `-o CPY`, `-o GET_ROWS`, `-o FLASH_ATTN_EXT` for the three types: Metal against the CPU reference within the NMSE lists. FA covers the vec (batch < 20) and non-vec (batch >= 20) kernels at head sizes 64, 128 and 256.
- Full `test-backend-ops -b MTL0 -o FLASH_ATTN_EXT` for all types, to show the `extra_kv_f16` change breaks nothing.
- A unit check of `ggml_backend_buft_get_alloc_size` for an FA node: F16 and TBQ K/V no longer include the F16 copy; q4_0 still does.

---

## 7. Phase 3 - llama integration

### 7.1 Types and CLI (`common/arg.cpp`, `tools/llama-bench/llama-bench.cpp`)

- `kv_cache_types` (`arg.cpp:270`): add `GGML_TYPE_TBQ3_0`, `GGML_TYPE_TBQ2_0` after IQ4_NL. `-ctk/-ctv`, the draft variants (`-ctkd/-ctvd`) and the help text pick them up.
- `llama-bench.cpp:523` `ggml_type_from_name`: add `tbq3_0`, `tbq2_0`.

### 7.2 Rotation with random signs (T8) (`src/llama-impl.h`, `src/llama-kv-cache.{h,cpp}`, `src/llama-graph.{h,cpp}`, `src/models/dflash.cpp`, `src/models/qwen4exp.cpp`)

- `llama-impl.h`: `struct llama_rot { ggml_tensor * mat = nullptr; ggml_tensor * sign = nullptr; }` and two helpers:
  - `llama_rot_fwd(ctx, x, rot)`: `mul(x, sign)` (when `sign` is set) then `llama_mul_mat_hadamard`.
  - `llama_rot_inv(ctx, x, rot)`: `llama_mul_mat_hadamard` then `mul(x, sign)`.

  With `sign == nullptr` both are exactly today's call, so existing types stay bit-identical. The sign vector `[n_rot]` broadcasts over the `[n_rot, N]` reshape. The FWHT hint stays on the pure Hadamard matmul.
- `llama-kv-cache`:
  - For a TBQ K (or V) cache, build a sign vector per rotation size from a fixed seed (splitmix64, seed derived only from `n_rot`, documented as never to change, since saved session files hold rotated data). Upload it into the rotation buffer next to the matrices (`init_rotation`, ~373).
  - The layer struct (`llama-kv-cache.h:290`) gets `k_rot_sign`, `v_rot_sign`. `get_k_rot()`/`get_v_rot()` return `std::vector<llama_rot>`.
  - K-shift (~2207): `llama_rot_inv` before RoPE, `llama_rot_fwd` after.
  - T9 check in the constructor (~311): TBQ type with no K (or V) rotation -> throw with the reason; rotation disabled by env/model -> warn.
- `llama-graph`: the `self_k_rot`/`self_v_rot` (+ `_swa`) inputs become `std::vector<llama_rot>` (16 sites). Q and K use `llama_rot_fwd(k_rot)`, V uses `llama_rot_fwd(v_rot)`, the attention output uses `llama_rot_inv(v_rot)` (`:2636-2685`, `:2896-2956`). `dflash.cpp` and `qwen4exp.cpp`: the same replacement at their 4 sites each.

### 7.3 SWA cache types (T12) (`include/llama.h`, `src/llama-context.cpp`, `src/llama-memory.h`, `src/llama-model.cpp`, `src/llama-kv-cache-iswa.{h,cpp}`, `src/llama-memory-hybrid-iswa.{h,cpp}`, `common/{common.h,common.cpp,arg.cpp}`, `tools/llama-bench`)

- `llama.h:418`: `enum ggml_type type_k_swa; enum ggml_type type_v_swa; // GGML_TYPE_COUNT: same as type_k/type_v`. Default `GGML_TYPE_COUNT` in `llama_context_default_params()`.
- `llama_memory_params` (`llama-memory.h:18`): the two fields, resolved in the context (COUNT -> `type_k`/`type_v`).
- `llama_kv_cache_iswa` and `llama_memory_hybrid_iswa` constructors take the SWA types and pass them to the SWA `llama_kv_cache`. Every iswa/hybrid-iswa creation in `llama-model.cpp` passes them.
- The quantized-V check (`llama-context.cpp:543`) and the auto flash-attention enable (~4208) also look at `type_v_swa`.
- common: `cache_type_k_swa`/`cache_type_v_swa` (`common.h:352`, and the draft block ~597), copied in `common.cpp`. `arg.cpp`: `-ctks/--cache-type-k-swa`, `-ctvs/--cache-type-v-swa` (env `LLAMA_ARG_CACHE_TYPE_K_SWA`/`_V_SWA`), same type list. llama-bench: `-ctks/-ctvs` columns.
- For archs without a SWA cache the fields are ignored.

### 7.4 Tests

- `tests/test-llama-archs.cpp`, new KV cases for random `inkling2` and `inkling2_loop` models (round-tripped through a temp GGUF as the LongHaul cases are), on the GPU:
  - KV types f16 (reference), q4_0, iq4_nl, tbq3_0, tbq2_0, and tbq3_0 with q8_0 SWA.
  - Each runs a prompt larger than `n_ubatch` (non-vec FA) and single-token decodes (vec FA), and checks logits NMSE against the f16 reference within a per-type bound. The bounds are set once from measured values with a 2x margin, and must keep the order f16 < q8_0 < q4_0 ~ iq4_nl < tbq3 < tbq2.
  - A state round trip (`llama_state_seq_get_data` / `set_data`) with a TBQ cache gives identical logits.
  - Error cases: a TBQ type on a model with head size 80 throws (T9); `type_v_swa` quantized without flash attention throws.
- `tests/test-arg-parser.cpp`: `-ctk tbq3_0`, `-ctks q8_0`, and an unknown type rejected.
- Rotation: a test-only graph check that `llama_rot_inv(llama_rot_fwd(x))` returns `x` (to 1e-6) with and without signs, on CPU and Metal.

### 7.5 Docs

- `docs/longhaul.md`: a "KV cache types" section with the table from section 2, the recommended long-context setting (T12), the K == V type rule (T13), and what is not fixed (section 10).
- `llama-gen-docs` to refresh `tools/{cli,completion,server}/README.md`.

---

## 8. Phase 4 - CUDA

All paths relative to `ggml/src/ggml-cuda/`. Built and tested on the CUDA machine (RTX PRO 4500), not on the Mac.

1. `dequantize.cuh`: `dequantize_tbq{3,2}_0(vx, ib, iqs, float2 & v)` returning elements `iqs` and `iqs + 1` (`qr = 1`).
2. `convert.cu`: all six converters (to bf16/fp16/fp32, contiguous and `_nc`) through `dequantize_block_cont_cuda` / `dequantize_block_cuda<32, 1, ...>`. Add IQ4_NL to the three `_nc` converters with a generic 32-value dequant (FA on a KV view needs `_nc`).
3. `cpy-utils.cuh`: `quantize_f32_tbq{3,2}_0_block` (T6) and `cpy_blck_f32_tbq*`. `set-rows.cu` (~341): two branches. `cpy.cu` (~545): f32 <-> tbq wrappers and dispatch. `getrows.cu` (~331): `get_rows_cuda_q<32, 1, dequantize_tbq*>`.
4. `ggml-cuda.cu` `supports_op`: GET_ROWS (~6536), SET_ROWS (~6571), CPY f32 <-> tbq (~6613).
5. `fattn.cu:562`: add tbq3_0, tbq2_0, iq4_nl to `ggml_cuda_fattn_kv_type_supported`. With step 2 this already gives FA through the F16 conversion (TILE/MMA).
6. Native vec kernels (decode speed):
   - `fattn-common.cuh`: `vec_dot_fattn_vec_KQ_{tbq3_0,tbq2_0,iq4_nl}` on the q8_1 Q path: build 4 int8 codebook values per int with `__byte_perm` table lookups, `dp4a`, `sum += d_K * Q_ds.x * sumi` (no offset term). `dequantize_V_*<T, ne>` for `ne` = 2 and 4. Branches in `get_vec_dot_KQ` / `get_dequantize_V`.
   - `fattn-vec.cuh:603-638`: declarations. `fattn.cu:458-528`: `FATTN_VEC_CASES_ALL_D` for the three same-type pairs.
   - `template-instances/generate_cu_files.py`: add the types to `TYPES_KV` and regenerate (review the diff: the script rewrites the folder).
   - `ggml/cmake/common.cmake:61`: add `tbq3_0 tbq2_0 iq4_nl` to `FA_TYPES`. `ggml/CMakeLists.txt:198`: append `tbq3_0-tbq3_0;tbq2_0-tbq2_0;iq4_nl-iq4_nl` to the default `GGML_CUDA_FA_QUANTS` (36 more kernels per arch).
7. Tests: `test-backend-ops -b CUDA0` for SET_ROWS, CPY, GET_ROWS, FLASH_ATTN_EXT with the three types; `test-llama-archs` KV cases from 7.4.

---

## 9. Phase 5 - measurements on the real model (run by you)

Nothing here runs without your OK; the commands are for you. Speed numbers need interleaved runs (thermal drift on this Mac is about +-25%).

1. Quality, `llama-perplexity` on a long text with `--kl-divergence` against f16-KV base logits, at `-c 8192` and `-c 32768`, for f16, q8_0, q4_0, iq4_nl, tbq3_0, tbq2_0, and tbq3_0/tbq2_0 with `-ctks q8_0 -ctvs q8_0`. Repeat tbq3_0 with `LLAMA_ATTN_ROT_DISABLE=1` (expect it to be much worse) to confirm the rotation is doing its job.
2. Retrieval: a needle-in-a-haystack prompt at 32K and 128K (through `llama-cli` with a fixed seed), tbq3_0 vs f16.
3. Speed: `llama-bench -fa 1 -ctk X -ctv X -d 0,8192,32768 -n 64 -p 512` for the same types.
4. Memory: the memory breakdown at `-c 131072` for f16, q4_0 and tbq3_0, before and after the T10 scratch change.
5. Then set the recommendation in `docs/longhaul.md` from the data. Candidates still open: the V rotation size for TBQ (64 vs 128), and whether tbq2_0 is usable for K, V or neither.

---

## 10. Risks and open items

- **Pre-existing, not fixed here: Inkling's per-head bias mask is dense.** `build_attn` for the relative bias materializes `kq_b` and the mask as `n_kv x n_ubatch x n_head` (`llama-graph.cpp:3302-3322`), F32 then F16. At `-c 131072 -ub 512` that is about 9 GiB of compute buffer, more than any KV saving. Until FA takes the bias as an indexed table (`ggml_flash_attn_ext_add_indexed_bias` exists in ggml; Metal and CUDA reject it), long context needs a small `-ub`. Worth its own plan.
- **CUDA prefill still converts quantized K/V to F16** (TILE/MMA kernels, `fattn.cu:805-809`), so on CUDA the F16 scratch of one layer's K/V remains during prefill. TBQ still shrinks the stored cache. A chunked conversion is a follow-up.
- **Codebook mismatch.** The codebook assumes rotated coordinates are near Gaussian at 32-value granularity. Phase 0 (d) and Phase 5 test this on Inkling-like and real data. If K turns out far from Gaussian after rotation, tbq2 for K may be unusable; the SWA split (T12) and K/V choice limit the damage.
- **Metal non-vec quantized FA is slower** than the F16 path (its quantized branch is marked "not optimized yet"). That's accepted for memory (T10); measured in Phase 5.
- **Startup time**: 6 more embedded kernel files compile at load. Measure the time to first context before and after.
- **Saved sessions**: TBQ data is stored rotated with fixed signs. Changing the seed or the codebook later makes old TBQ session files load as garbage; they carry the type but no version. Treat both as frozen once committed.
- **RPC**: both ends must run a build with the new types. An old server rejects them at tensor creation (clean error, no corruption).
- **Upstream merges**: the new enum values 44/45 may collide with types upstream adds later. If that happens, renumber (KV types are never in model files, so only RPC peers and session files care).

---

## 11. Phase 0 results

Study program: 10^6 blocks of 32 values per input (`scratchpad/study/study.cpp`, not committed). MSE is per coordinate and relative to the signal variance.

**Codebooks.** Lloyd fit on RMS-normalized 32-value blocks with the T6 quantizer (2 refit rounds), rounded to int8 with the outer level at 127:

| Table | int8 levels | sigma (int8 size of 1 std) |
|---|---|---|
| tbq3 (8 levels) | -127 -80 -45 -14 14 45 80 127 | 59.07 |
| tbq2 (4 levels) | -127 -37 37 127 | 83.85 |

The fit is within 0.1% MSE of the classical Lloyd-Max tables (T5 start values), so the fitted tables are used. `TBQ3_SIGMA = 59.07`, `TBQ2_SIGMA = 83.85`.

**Refit rounds** (Gaussian input, tbq3 / tbq2 MSE): 0 rounds 0.0325 / 0.1117, 1 round 0.0308 / 0.1085, **2 rounds 0.0291 / 0.1065**, 3 rounds 0.0284 / 0.1059. Kept at 2: a third round gains 2.5% for 50% more quantizer work in SET_ROWS.

**Gates** (all passed):

- tbq3 MSE on Gaussian input 0.0291 (gate 0.040), tbq2 0.1065 (gate 0.130).
- Random signs vs plain WHT. Gaussian: equal (tbq3 0.0291 vs 0.0291). DC input: signs win, tbq3 0.0291 vs 0.0899 (WHT 64) and 0.0805 (WHT 128). Inkling-like K: signs win, 0.0290 vs 0.0394 (WHT 64). **T8 kept.**
- TBQ4 (T4): the 16-level Lloyd-Max table loses to iq4_nl (Gaussian 0.00778 vs 0.00619, Inkling-like K 0.00775 vs 0.00618). **No TBQ4**, iq4_nl is the 4-bit tier.

**Type comparison** with WHT 128 + signs (Gaussian / DC / outliers / Inkling-like K):

| Type | Gaussian | DC | outliers | ink-K | attention error (ink K/V) |
|---|---|---|---|---|---|
| q8_0 | 0.00003 | 0.00003 | 0.00002 | 0.00003 | 0.007 |
| q4_0 | 0.0074 | 0.0076 | 0.0059 | 0.0074 | 0.105 |
| iq4_nl | 0.0062 | 0.0063 | 0.0055 | 0.0062 | 0.083 |
| tbq3_0 | 0.0291 | 0.0296 | 0.0269 | 0.0292 | 0.185 |
| tbq2_0 | 0.1066 | 0.1086 | 0.0900 | 0.1064 | 0.356 |

Attention error: relative error of `softmax(q.K) V` over 4096 keys and 32 queries. Side finding, not acted on: the random signs also help the existing types on Inkling-like K (q4_0 0.0098 with WHT 64 vs 0.0073 with signs), a possible follow-up for q4_0/q8_0 caches (it would change their saved-session format).

**Rotation sizes**: kept as upstream (K 128, V 64 for Inkling). With signs, WHT 64 and WHT 128 give the same MSE within 1%.

---

## 11a. Implementation status

- Phases 0-3 done on this Mac (types, CPU, Metal, rotation signs, SWA types, tests, docs). Phase 4 (CUDA) deferred to the CUDA machine. Phase 5 is for you to run.
- Deviations from the plan:
  - 7.3: `-ctks/-ctvs` exist for the main model only, not for the draft model (`-ctkd/-ctvd` still set both of its caches). `llama_kv_cache_dsa_iswa` (hy_v4_flash) also takes the SWA types, so the option is not silently ignored there.
  - 7.3: in `llama_init_from_model` the SWA types fall back to `type_k/type_v` when unset or when the model has no sliding-window layers, so the flash attention and block size checks see the types each layer really uses.
  - 7.4: the KV type tests use in-memory models (not a temp GGUF): the KV path does not depend on LongHaul. The K-shift test uses `bailingmoe2` (RoPE, 128-wide heads, plain KV cache) since this fork has no plain llama arch, and compares the raw attention scores (flash attention off), because the logits of the random models do not depend on the K positions. A K-shift that misses the signs measured a score NMSE of 1.5-2.5 against 0.06-0.09 for the correct one.
  - The test bounds are about 2x the worst of 8 seeds on both Inkling archs, CPU and Metal (the test picks a random seed by default).
  - MLA and sparse attention are now supported on CPU and Metal: MLA TBQ caches (`bailingmoe3`, `glm5-next`, `hy_v4_flash`) use a 64-wide (or 32-wide) signed Hadamard rotation that respects the `kv_lora_rank` boundary (so V stays a zero-copy view of K) and is undone right before `wv_b`. Metal routes quantized `dk >= 512` without an F16 dequant pass through `fa_vec` (`nwg = 1` for `ne01 > 32`), adds `dk512_dv512` and `dk576_dv512` to `fa_vec_{tbq3_0,tbq2_0,iq4_nl}.metal`, and enables `tbq3_0`/`tbq2_0`/`iq4_nl` in Metal sparse FA (`n_kv_max_sparse`). Pooled indexer key caches (`qwen4exp`, `glm5-next`, `hy_v4_flash`) also use a 64-wide (or 32-wide) signed Hadamard rotation when `indexer_head_size` is a multiple of 32 (rotating stored keys/gates/values and pooled keys, unrotating before pooling/norm/RoPE, and rotating indexer queries to match pooled keys), and only fall back to `q8_0` (or `f16` if not divisible by 32) with a warning when `indexer_head_size % 32 != 0`. MLA quantized K also triggers the quantized-V flash-attention requirement in `llama-context.cpp`.
  - Per-layer `n_rot` + 32-wide FWHT: `llama_kv_cache` now chooses `n_rot_k` and `n_rot_v` per layer (with backwards-compatible state headers, storing per-layer values only when layers differ), and Metal adds `kernel_fwht_{f32,f16}_32` so 32-wide and other multiple-of-32 head sizes (32, 96, 160, ...) and mixed head sizes across layers rotate cleanly without changing existing 64/128/... sizes.
  - Metal `kv_rows` fused gather-dequant and `indexed_bias` FA: `fa_aux.metal` adds `kernel_flash_attn_ext_rows_<type>` for all 8 quantized KV types (`q4_0..q8_0`, `iq4_nl`, `tbq3_0`, `tbq2_0`), removing the full-cache `extra_kv_f16` scratch buffer when `kv_rows` is active. Metal `fa_tensor`, `fa_common`, and `fa_vec` (plus CPU `supports_op`) implement `ggml_flash_attn_ext_add_indexed_bias`, and Inkling 2 (`inkling2` / `inkling2_loop`) uses it automatically via `resolve_fused_ops` (`LLM_FUSED_OP_FLASH_ATTN_INDEXED_BIAS`), falling back to the dense mask on backends without support (CUDA / `-sm tensor`).
- `tools/{cli,completion,server}/README.md`: only the KV type lines were regenerated; `llama-gen-docs` also produces older drift from other features (`--rpc`, `-es`, `--tp-attn`, ...), left out of this change.

---

## 12. Files touched (summary)

| File | Change | Phase |
|---|---|---|
| `ggml/include/ggml.h` | two enum values | 1 |
| `ggml/src/ggml-common.h` | block structs, CUDA QR/QI, int8 codebooks | 1 |
| `ggml/src/ggml.c` | type traits, `ggml_quantize_chunk` | 1 |
| `ggml/src/ggml-quants.{h,c}` | reference quantize/dequantize, validation | 1 |
| `ggml/src/ggml-cpu/{ggml-cpu.c,ops.cpp,quants.c,quants.h}` | CPU traits, vec_dot, op type switches | 1 |
| `gguf-py/gguf/constants.py` | enum and sizes | 1 |
| `src/llama-quant.cpp` | reject TBQ as weight type | 1 |
| `tests/test-quantize-fns.cpp`, `tests/test-backend-ops.cpp` | type lists, tolerances, MSE bounds | 1-2 |
| `ggml/src/ggml-metal/kernels/{common.h,dequantize.h,quantize.h,quantize.metal}` | codebooks, dequant, quant, copy/get/set kernels | 2 |
| `ggml/src/ggml-metal/kernels/fa_{tbq3_0,tbq2_0,iq4_nl}.metal`, `fa_vec_*.metal` | new FA instantiations | 2 |
| `ggml/src/ggml-metal/{CMakeLists.txt,ggml-metal-device.m,ggml-metal-ops.cpp}` | kernel list, libs, supports_op, `extra_kv_f16` | 2 |
| `common/arg.cpp`, `common/common.{h,cpp}` | KV type list, SWA type flags | 3 |
| `include/llama.h`, `src/llama-context.cpp`, `src/llama-memory.h`, `src/llama-model.cpp` | SWA types | 3 |
| `src/llama-kv-cache-iswa.{h,cpp}`, `src/llama-memory-hybrid-iswa.{h,cpp}`, `src/llama-kv-cache-dsa-iswa.{h,cpp}` | SWA types | 3 |
| `src/llama-impl.h`, `src/llama-kv-cache.{h,cpp}`, `src/llama-graph.{h,cpp}`, `src/models/{dflash,qwen4exp}.cpp` | `llama_rot` with signs, TBQ checks | 3 |
| `tools/llama-bench/llama-bench.cpp` | type names, `-ctks/-ctvs` | 3 |
| `tests/test-llama-archs.cpp`, `tests/test-arg-parser.cpp` | Inkling KV cases, flags | 3 |
| `docs/longhaul.md`, `tools/*/README.md` | KV types section, regenerated help | 3 |
| `ggml/src/ggml-cuda/{dequantize.cuh,convert.cu,cpy-utils.cuh,set-rows.cu,cpy.cu,getrows.cu,ggml-cuda.cu,fattn.cu,fattn-common.cuh,fattn-vec.cuh}` | CUDA support, vec kernels | 4 |
| `ggml/src/ggml-cuda/template-instances/*`, `ggml/cmake/common.cmake`, `ggml/CMakeLists.txt` | FA instances | 4 |
