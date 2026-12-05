# Flint 1.1 on LongHaul: plan

Goal: run [unsloth/flint-v1.1-GGUF](https://huggingface.co/unsloth/flint-v1.1-GGUF) (base model [RecursiveSI/flint-v1.1](https://huggingface.co/RecursiveSI/flint-v1.1)) in this fork, with its routed experts on disk behind the LongHaul cache, the same way Inkling 2, Qwen 3.5 / 3.6, Ling-3.2-air and Kolibri run today.

Constraints: the model is not downloaded or run. GGUF headers are read with HTTP range requests (metadata and tensor list only, no weights). All checks are code-level tests that run in memory (random tiny models, synthetic conversions). Commits follow AGENTS.md (`Assisted-by:` trailer, each one approved by you, nothing pushed).

Status: approved with the recommended answers to D1-D4 (2026-12-04), implemented, not committed. See section 14.

---

## 1. Facts (checked 2026-12-04)

### 1.1 Upstream status

- **Upstream llama.cpp supports Flint** as arch `flint` since #30928 (merged 2026-10-21, commit `a37cc46`). It adds the converter, the `flint` pre-tokenizer, the EOG tokens and `src/models/flint.cpp`. It depends on the per-expert-token amax scaling of the MoE down projection (#30861, `[TAG_MOE_AMAX_SCALE]`), which this fork still has (`src/llama-graph.cpp`, `build_amax_src1_f16`).
- **Our fork base `f8c75f8` has Flint**, and **commit `9906149` has Flint and LongHaul together**. The prune `3453f63` removed the arch. `9906149` is the restore source.
- Since our base, upstream changed `flint.cpp` only in #28898 (it removed the `*_s` scale arguments; this fork still has them, so `9906149` matches our signatures).
- **Upstream #33403 (merged 2026-11-30, after our base) fixes `\p{Lu}` and `\p{Ll}` in the `std::regex` fallback.** The Flint pre-tokenizer has no custom splitter and uses these classes, so without the fix every camelCase word is one piece. Checked on HEAD: `getUserByID HTTPServer` splits as `[getUserByID][ HTTPServer]`; with #33403 cherry-picked it is `[get][User][By][ID][ HTTPServer]`, as HF.
- Open upstream PRs, **not** part of this plan:
  - #33222: non-backtracking splitters for the Flint regexes. It fixes a stack overflow of the libstdc++ `std::regex` on musl. On this Mac (libc++), 100k-character runs of spaces, newlines, dashes and letters split fine on a 512 KiB thread stack (30-40 ms), so it is not needed here.
  - #32107: a dedicated Flint tool grammar with llguidance (about 1300 lines). Not needed: our autoparser handles the format (1.4).
  - #32091: read `tokenizer.ggml.eog_token_ids` from the GGUF. See D3.

### 1.2 The model

- **Flint 1.1 = Flint 1.0 with new weights.** `config.json`, `tokenizer.json`, `tokenizer_config.json` and `chat_template.jinja` are byte-identical in `RecursiveSI/flint` and `RecursiveSI/flint-v1.1` (same git blob ids). So upstream's tokenizer hash `d5420e60...` applies unchanged.
- **Size:** 39.8B parameters in total, about 2.5B active per token. 2048 hidden, vocab 150144, context 262144.
- **49 layers:**
  - 14 full-attention layers with no positional encoding (0, 1, 5, 9, ..., 45, 48);
  - 35 sliding-window layers with NeoX RoPE (theta 10000), window 513 including the current token.
- **Attention:** 32 query heads, 4 KV heads, head dim 128, per-head QK RMSNorm before RoPE, learned per-head sinks (`softmax_offset`), scale `1/sqrt(128)`.
- **FFN:**
  - layers 0-1: dense SwiGLU (6144);
  - layers 2-48: 256 routed experts (512 wide, separate gate/up/down), 6 per token, plus one ungated shared expert (1024 wide).
- **Router:** sigmoid scores, top-6, weights renormalized to sum 1, no expert bias in this checkpoint, no groups.
- **Reference implementation:** the SGLang plugin in the HF repo (`sglang/flint_sglang-0.1.4-py3-none-any.whl`, `model.py`, read but not run). It confirms each item above and matches `9906149:src/models/flint.cpp` (sliding window semantics: llama.cpp `LLAMA_SWA_TYPE_STANDARD` with `n_swa = 513` masks `p1 - p0 >= 513`, which is "the current token and the 512 before it", as the config defines).

### 1.3 The unsloth GGUF (header of `flint-v1.1-UD-Q4_K_XL.gguf`)

- `general.architecture = flint`, `block_count = 49`, `leading_dense_block_count = 2`, `expert_count = 256`, `expert_used_count = 6`, `expert_gating_func = 2` (sigmoid), `expert_weights_norm = true`, `expert_weights_scale = 1.0`, `expert_shared_count = 2` (1024/512, informational), `sliding_window = 513`, `sliding_window_pattern` and `rope_pattern` as in 1.2.
- `tokenizer.ggml.pre = flint`, `clean_spaces = false`, BOS 150000 (not added), EOS 150001.
- `tokenizer.ggml.eog_token_ids = [150001, 150003, 150005, 150018]` (`<|end_of_text|>`, `<|user|>`, `<|observation|>`, `<|developer|>`), as in `generation_config.json`. No llama.cpp version reads this key (upstream #32091 is open).
- `general.sampling.top_k/top_p/temp = 20 / 0.95 / 1.0`. The fork already reads these.
- 779 tensors, single file, no `exp_probs_b`. Every tensor name is one that `9906149:flint.cpp` creates.
- **Expert layouts:** 46 MoE layers with Q4_K gate/up + Q5_K down, 1 layer with Q5_K gate/up + Q6_K down. That is 2 LongHaul cache groups (the reserve-then-share split from the Ling work handles it).
- The other unsloth files (IQ1_M ... Q8_0, 10.6 to 39.4 GiB) use the same arch and keys; their layouts differ (IQ types included).

### 1.4 Chat template and parsing

- The template uses `<|system|>`, `<|developer|>`, `<|user|>`, `<|assistant|>`, `<|observation|><tool_response>...`, an optional `<think>...</think>` per assistant turn (no thinking switch, the generation prompt is just `<|assistant|>`), and GLM-4.7 style calls: `<tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>`. It needs `\x00` escapes, which our Jinja lexer has.
- **The fork's autoparser handles it with no dedicated parser.** Checked (scratch test, kept in the tree for now): content, `<think>` + content, a tool call, and `<think>` + a tool call all parse and reconstruct (`test-chat --template RecursiveSI-flint`). Format: `peg-native`.
- `common/chat.cpp` maps the `developer` role to `system` for every template except gpt-oss (upstream does the same). Flint's template renders `<|developer|>` natively. See D4.

### 1.5 What the prune removed that Flint needs

Still in HEAD (no change needed): `LLM_KV_ATTENTION_ROPE_PATTERN`, `LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN`, `LEADING_DENSE_BLOCK_COUNT`, `EXPERT_SHARED_*`, `EXPERT_WEIGHTS_NORM/SCALE`, `EXPERT_GATING_FUNC`, the `ATTN_SINKS`, `FFN_*_SHEXP` and `FFN_EXP_PROBS_B` tensors, `hparams.has_rope()`, the K-shift `has_rope` guard in `llama-kv-cache.cpp`, the iSWA cache, sinks in `build_attn`, the amax helper, the model saver keys, gguf-py tensor names/writer methods and the `softmax_offset` mapping, `Qwen2MoeModel` in `conversion/qwen.py`, and the `router_score_function` hparam name in `conversion/base.py`.

Gone:

| Area | Missing in HEAD |
|---|---|
| `src/llama-arch.{h,cpp}` | `LLM_ARCH_FLINT` / `"flint"`; `FLINT` in `llm_arch_mmid_down_bf16` (enables the amax scaling, D2) |
| `src/llama-model.cpp` | the factory case; `LLAMA_ROPE_TYPE_NEOX` for `FLINT` |
| `src/models/` | `flint.cpp` and its `models.h` struct |
| `src/llama-vocab.{h,cpp}` | `LLAMA_VOCAB_PRE_TYPE_FLINT` (3 regexes), `"flint"` -> it with `clean_spaces = false`, the EOG names |
| `src/unicode*.cpp/h` | #33403 (`\p{Lu}` / `\p{Ll}`) |
| Python | `MODEL_ARCH.FLINT` and its tensor list, `conversion/flint.py`, the `TEXT_MODEL_MAP` entry, the `d5420e60...` chkhsh line, the `convert_hf_to_gguf_update.py` entry |
| Chat | the template file and test-chat cases |
| Tests | the `flint` fixture keys in `test-llama-archs.cpp`; `tests/fusion/MTL.csv` still has the 4 `flint` rows |

### 1.6 LongHaul numbers (computed from the Q4_K_XL header, not measured)

- **Experts:** 47 layers x 256 experts = 12032 experts, 21.39 GiB (about 91% of the file). An expert is 1.81 MiB (gate + up + down).
- **Resident part:** 1.98 GiB (attention, router, shared experts, dense FFN, embeddings and output, mostly Q8_0).
- **Disk read per token with no hits:** 47 x 6 x 1.81 MiB, about 540 MB. That is half of Ling-3.2-air (1.1 GB) and about a quarter less than Inkling 2 Mini.
- **Slots:** 512 MiB holds about 280 experts, 4 GiB about 2250, 16 GiB about 9000, about 22 GiB all of them.
- **KV cache:** 14 full layers x 4 KV heads x 128 x (K + V) x 2 bytes = 28 KiB per token, so 262144 tokens take 7 GiB in F16. The 35 sliding layers hold only about 513 + n_ubatch cells each.

---

## 2. Decisions (my recommendation first; I need your answer on each)

| # | Question | Recommendation | Why |
|---|---|---|---|
| D1 | Reference splits for the Flint pre-tokenizer test | **Install `tokenizers` (only) into a venv in the scratchpad**, download only `tokenizer.json` (10 MB) to `.cache/flint-tokenizer/` (gitignored), and record the HF pre-tokenizer splits of about 20 strings (camelCase, digits, CJK, kana, code, whitespace runs, contractions) as data for `tests/test-unicode.cpp`. | The Flint regexes go through the `std::regex` fallback with collapsed categories. Only a comparison with HF shows they split the same way. Without it, the test can only check the upstream #33403 case. The Ling plan used the same approach. |
| D2 | Amax scaling of the MoE down projection | **Keep it on for Flint, as upstream** (`FLINT` in `llm_arch_mmid_down_bf16`). `LLAMA_MOE_AMAX_SKIP=1` turns it off. | It keeps the expert activations within F16 range in the down projection (Metal multiplies with F16 inputs). Upstream measured a 10-30% slowdown of the compute. Under LongHaul the SSD reads usually set the speed, so the cost is smaller. Turning it off risks inf/NaN on some tokens, which no test here can rule out. |
| D3 | End-of-generation tokens | **Add `<|developer|>` to upstream's Flint list** (`<|user|>`, `<|observation|>`, plus the generic `<|end_of_text|>`), matched by name and only for the `flint` pre-tokenizer. | That gives exactly the 4 ids of `generation_config.json` and of the GGUF's `eog_token_ids`. Upstream lists only 3 names, so a generated `<|developer|>` would not stop generation there. Reading `tokenizer.ggml.eog_token_ids` in general (upstream #32091, open) would be a wider change to the vocab loader for every model. |
| D4 | The `developer` role | **Keep it for templates that render `<|developer|>`**: `common/chat.cpp` skips `map_developer_role_to_system` when the template source contains `<|developer|>` (today only Flint's template in `models/templates/`). | Flint was trained with a separate developer role (Codex and similar clients send `developer` messages). Mapped to `system`, the message is rendered as `<|system|>` and also moves the tool preamble after it. It is a one-line change. The alternative is to keep upstream behaviour (developer becomes system), which is what upstream llama.cpp does for Flint today. |

Not a decision, but say so if you disagree: the converter is restored too (as for Ling and Kolibri), so `RecursiveSI/flint-v1.1` can be converted with this fork. It is about 40 lines plus gguf-py entries, and it is tested with a synthetic checkpoint.

---

## 3. Phase 0 - Last facts (no weights)

1. (D1) The venv, `tokenizer.json` and the HF splits, saved in `.cache/flint-tokenizer/`.
2. Save `chat_template.jinja` (Apache-2.0) as `models/templates/RecursiveSI-flint.jinja` (the name the open upstream PR #32107 uses). Done as part of the scratch check in 1.4.

## 4. Phase 1 - Tokenizer

### 4.1 Cherry-pick #33403 (`1f1e6cb`)

- `src/unicode.{h,cpp}`, `src/unicode-data.cpp` (regenerated data with the Lu/Ll flags), `scripts/gen-unicode-data.py`: as upstream.
- `tests/test-unicode.cpp`: add upstream's case test. The cherry-pick conflicts only here, because our file has the Ling (`bailingmoe2`) cases at the same spot. Resolved by inserting upstream's block before them (done as part of the scratch check, `test-unicode` passes, Ling cases included).
- Effect on other models: `is_lowercase` / `is_uppercase` were set from the case maps and are now set from the Lu / Ll categories. No other code reads them. Of our pre-tokenizers, only Flint uses `\p{Lu}` / `\p{Ll}` in the fallback (GPT4O / Inkling uses a custom splitter, Qwen and Ling use `\p{L}` only). So no other tokenization changes.

### 4.2 `src/llama-vocab.{h,cpp}`

- `LLAMA_VOCAB_PRE_TYPE_FLINT = 5` (our enum is renumbered: 0-4 are used).
- The 3 regexes from `9906149:src/llama-vocab.cpp:286-292`.
- `tokenizer_pre == "flint"` -> `LLAMA_VOCAB_PRE_TYPE_FLINT`, `clean_spaces = false`.
- EOG: `pre_type == LLAMA_VOCAB_PRE_TYPE_FLINT && (<|user|> || <|observation|> || <|developer|>)` (D3).
- `tests/test-unicode.cpp`: the Flint regexes on the D1 strings, compared with the HF splits.

## 5. Phase 2 - Runtime

### 5.1 `src/llama-arch.{h,cpp}`

- `LLM_ARCH_FLINT` / `"flint"`.
- `FLINT` in `llm_arch_mmid_down_bf16` (D2). Not in `llm_arch_supports_sm_tensor`: the amax op cannot be split across devices (upstream denies `-sm tensor` for it too).

### 5.2 `src/llama-model.cpp`

- Factory: `case LLM_ARCH_FLINT: return new llama_model_flint(params);`.
- `llama_model_rope_type`: `LLM_ARCH_FLINT` -> `LLAMA_ROPE_TYPE_NEOX` (Qwen3-MoE rotary, as SGLang uses it).
- `print_info`: add `FLINT` to the bailing block condition (dense lead, n_ff_exp, shared FF, weights scale/norm, gating). One condition change.
- `create_memory`: no change, the generic iSWA branch (`swa_type != NONE`) covers it.

### 5.3 `src/models/flint.cpp` and `models.h`

Restore `9906149:src/models/flint.cpp`, adapted to the fork:
- `graph(const llm_graph_params &)` with `model` from the context, as `kolibri1.cpp` does.
- Drop `build_cvec` (control vectors were removed).
- Experts `TENSOR_LONGHAUL`: `ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`. The router, `exp_probs_b` (optional), the shared expert and the dense layers stay resident.
- Keep the `*_s` scale arguments (our `build_attn`, `build_ffn`, `build_moe_ffn` and `build_lora_mm` still take them).
- `load_arch_hparams`: as upstream, plus checks that throw on a broken file: `n_swa > 0`, `n_layer_dense_lead < n_layer`, `n_ff_shexp > 0`. Set `rope_freq_base_train_swa = rope_freq_base_train` (the sliding layers use the same theta; Kolibri does the same).
- `type`: `LLM_TYPE_UNKNOWN` as upstream (no 40B-A2.5B entry exists; `general.size_label` names the model).

### 5.4 Nothing else

- K-shift: the NoPE layers are skipped by the existing `has_rope` guards. `llama-kv-cache.cpp` keeps the shift only if some layer has RoPE.
- Context shift / `--swa-full` / state save: generic iSWA paths, covered by the tests below.

## 6. Phase 3 - LongHaul

- No cache code changes. Separate gate/up/down, dense lead layers and mixed layouts are already supported (Ling, Kolibri).
- The amax scaling runs on the expert activations before the down projection. It does not touch the slot lookup: `build_experts` takes the slots for every matmul, and the amax ops act on `cur`.
- `docs/longhaul.md`: a Flint section with the numbers from 1.6, the 2 groups of the unsloth Q4_K_XL file, and a recommended `-lhc` (4-8 GiB on a 24 GiB Mac; 22 GiB holds every Q4_K_XL expert).

## 7. Phase 4 - Conversion (Python)

- `gguf-py/gguf/constants.py`: `MODEL_ARCH.FLINT`, its name and tensor list (from `9906149`).
- `conversion/flint.py`: restore it (identical to upstream; derives from our `Qwen2MoeModel`).
- `conversion/__init__.py`: `"FlintForCausalLM": "flint"`.
- `conversion/base.py`: the `d5420e60...` -> `flint` chkhsh line.
- `convert_hf_to_gguf_update.py`: the `flint` entry (`RecursiveSI/flint`).
- `tests/test_conversion_flint.py` (new, in memory): a tiny synthetic `FlintForCausalLM` checkpoint (4 layers: 1 dense, 3 MoE; 4 experts; mixed `layer_types` and `no_rope_layer_indices`; `softmax_offset`), converted with the harness pattern of `tests/test_conversion_qwen35.py`. Checks: tensor names and shapes match what `flint.cpp` creates, the KVs of 1.3 (patterns, dense count, shared count, norm, gating, sliding window), the merged expert tensors, `attn_sinks.weight`. The tokenizer part is skipped (no vocab in the synthetic checkpoint), as in the existing conversion tests.
- flake8 and ty on the touched files.

## 8. Phase 5 - Chat

- `models/templates/RecursiveSI-flint.jinja` (1.4).
- `common/chat.cpp`: the D4 condition.
- `tests/test-chat.cpp`, a Flint block (autoparser, `peg-native`):
  - content; `<think>` + content; `reasoning_format NONE` keeps `<think>` in content;
  - one tool call; `<think>` + tool call; two parallel calls with a non-string argument (`<arg_value>` holds JSON for non-strings); a call with no arguments;
  - a `json_schema` response;
  - the rendered prompt: a developer message renders as `<|developer|>` (D4), a tool result as `<|observation|><tool_response>...`, the generation prompt is `<|assistant|>`;
  - template capability check (no thinking switch, reasoning in history kept).
- `tests/test-chat-analysis.cpp`: add the template path to its list.

## 9. Phase 6 - Tests (`tests/test-llama-archs.cpp`)

**Fixture:** `flint` keys as in `9906149` (sliding pattern `il % 2`, the same `rope_pattern`, weights norm on, sigmoid gating) plus `n_head = 4`, `n_head_kv = 2` (GQA as the model), 1 dense lead layer, 4 layers, a shared expert. Add `FLINT` to `moe_mandatory`.

**Generic arch tests:** `test_backends` (CPU vs Metal NMSE, roundtrip, mixed batch), `--kv-shift` (the NoPE layers must not be shifted). Not in the `-sm tensor` list.

**LongHaul (`test_longhaul_flint`, after `test_longhaul_kolibri1`):**
- n_expert 16, n_expert_used 2, a 400-token prompt with a sliding window of 32, so masking, sinks and the iSWA cache all run, then steps of 1-3 tokens (`get_logits_steps`).
- Variants: F32 experts; Q8_0 experts with the last layer F32 (2 groups, as unsloth); NVFP4 experts + F32; Q8_0 KV cache.
- Caches: `reserve(1)`, 5 slots, 512 MiB, each compared with the in-memory model (NMSE <= 1e-4) and the expected `n_ubatch`.
- Errors: a cache below `reserve(1)` fails with the "use at least N MiB" message.
- Amax: one case with `LLAMA_MOE_AMAX_SKIP=1` must give the same logits within NMSE 1e-4 (the scale is a power of two, so it is exact up to F16 rounding).

**Tokenizer:** a loader check that a vocab with `tokenizer.ggml.pre = flint` gets `LLAMA_VOCAB_PRE_TYPE_FLINT` and the 4 EOG ids (built in memory with the gguf API, as the saver tests do).

**Fusion:** run `test-fusion --check tests/fusion/MTL.csv` for `flint` and update the 4 rows if the counts changed (the amax ops and the LongHaul graph may change them).

## 10. Phase 7 - Docs

- `docs/longhaul.md`: the Flint section (6).
- `README.md`: a quick start for Flint 1.1 next to the other models, and the fork notice lists it.
- `docs/development/HOWTO-add-model.md`: one line that `flint` is supported.
- `docs/function-calling.md`: Flint in the list of native formats (autoparser).
- This file: a status section per phase.

## 11. Tests run before each commit (code-level only)

- Build: Metal build on this Mac, the touched targets.
- C++: `test-llama-archs` (all existing cases plus the Flint cases), `test-llama-archs --kv-shift`, `test-unicode`, `test-chat`, `test-chat-auto-parser`, `test-fusion --check`, `ctest -L main`, `ctest -L behavior -LE 'model|python'` (known failures in memory `ctest-known-failures` stay as they are).
- Python: `tests/test_conversion_flint.py`, flake8 and ty.
- CUDA: not built or run here. Flint uses no new op; the CUDA amax path (POOL_1D) is upstream code.

## 12. Risks

- **The math is checked against the reference code, not against real outputs.** No model is run. A future run should compare a few tokens against SGLang or HF.
- **#33403 changes shared tokenizer code.** Only Flint's regexes are affected (4.1), and the Ling and Inkling tokenizer tests must keep passing unchanged.
- **D4 diverges from upstream** for templates that render `<|developer|>`.
- **Speed:** about 540 MB read per token with no hits, plus the amax ops (D2). Measure on your Mac.
- **IQ quants (IQ1_M, IQ2_XXS, IQ3_XXS):** the cache copies raw blocks and Metal `mul_mat_id` supports these types, but no test here uses IQ experts. I can add an IQ2_XXS variant to the LongHaul test if you want.
- **Fork maintenance:** about 250 lines of C++ come back, plus the unicode data. Upstream fixes to `flint` need manual porting.

## 13. Files touched (summary)

| File | Change |
|---|---|
| `src/unicode.{h,cpp}`, `src/unicode-data.cpp`, `scripts/gen-unicode-data.py` | #33403 |
| `src/llama-vocab.{h,cpp}` | `flint` pre-tokenizer, EOG names |
| `src/llama-arch.{h,cpp}` | arch, amax list |
| `src/llama-model.cpp` | factory, rope type, print_info |
| `src/models/flint.cpp`, `src/models/models.h` | restored, experts `TENSOR_LONGHAUL` |
| `common/chat.cpp` | D4 |
| `models/templates/RecursiveSI-flint.jinja` | new |
| `gguf-py/gguf/constants.py`, `conversion/{flint,__init__,base}.py`, `convert_hf_to_gguf_update.py` | converter |
| `tests/test-llama-archs.cpp`, `tests/test-unicode.cpp`, `tests/test-chat.cpp`, `tests/test-chat-analysis.cpp`, `tests/test_conversion_flint.py`, `tests/fusion/MTL.csv` | tests |
| `docs/longhaul.md`, `README.md`, `docs/development/HOWTO-add-model.md`, `docs/function-calling.md` | docs |

## 14. Status (2026-12-04)

All phases are implemented. Nothing is committed.

| Phase | Status |
|---|---|
| 0 - Facts | Done. Only `tokenizer.json` was downloaded (to `.cache/flint-tokenizer/`, D1), plus the GGUF header with range requests. No weights. |
| 1 - Tokenizer | Done. #33403 cherry-picked (unstaged), `flint` pre-tokenizer and EOG names (D3). The 24 HF splits match in `test-unicode`. A vocab-only GGUF built from the real header gives the HF token ids on 27 texts and the EOG ids 150001, 150003, 150005, 150018 (scratch check, not in the repo). |
| 2 - Runtime | Done. `src/models/flint.cpp`, arch, rope type NEOX, amax on (D2). |
| 3 - LongHaul | Done. The routed experts are `TENSOR_LONGHAUL`. |
| 4 - Conversion | Done. `tests/test_conversion_flint.py` passes (3 tests), flake8 and ty are clean. |
| 5 - Chat | Done. D4 in `common/chat.cpp`: the developer role is kept when the template contains `<|developer|>` (only the Flint template does). `test-chat` has 7 parser cases and `test_flint_template` (rendered prompt), the template is in `test-chat-analysis`. |
| 6 - Tests | Done, see below. |
| 7 - Docs | Done: `docs/longhaul.md` (Sizing for Flint v1.1, tests), `README.md`, `docs/development/HOWTO-add-model.md`, `docs/function-calling.md`. |

Test results on this Mac (Metal, M5):

- `test-llama-archs -a flint`: test_backends OK on Metal, BLAS and CPU (Meta SKIP: no `-sm tensor`, as upstream). `--kv-shift` OK (shift 2e-12, control 0.6).
- `test_longhaul_flint`: F32, Q8_0 + F32 and NVFP4 + F32 experts, Q8_0 KV; caches reserve(1), 5 slots, 512 MiB; the error below reserve(1); `LLAMA_MOE_AMAX_SKIP=1`. All OK on seeds 1, 2, 3, 7, 42 (NMSE at most 1.3e-6).
- `test_vocab_flint`: OK (the case split and the 4 EOG tokens with `flint`, neither with `qwen2`).
- Full `test-llama-archs -s 42`: all OK.
- `test-unicode`, `test-chat`, `test-chat-analysis`, `test-chat-auto-parser`: OK. `test-fusion --check` for `flint`: OK after the update of its 4 rows.
- All 37 Python conversion tests: OK.
- `ctest -L main`: 23 of 24 pass. `ctest -L behavior -LE 'model|python'`: 41 of 43 pass. The failures are known and not caused by this change: `test-tokenizer-0-qwen35` (the vocab file is gitignored) and `test-llama-context` (the abort in `case_state_restore_failure` under `GGML_SCHED_DEBUG_REALLOC=1`). `flint-moe.gguf` alone passes every `test-llama-context` case with that flag.

Deviations from the plan:

- `flint.cpp` uses `build_rope` (not raw `ggml_rope_ext`), so the graph matches the K-shift path. It passes `nullptr` for the output bias (`llama_layer` has no `wo_b` in this fork).
- The test fixture has 4 layers (1 dense, 3 MoE) with 4 query and 2 KV heads, where upstream had 2 layers. So the 4 `flint` rows in `tests/fusion/MTL.csv` scale by 3 (17 for RMS_NORM+MUL). No fused pattern was added or lost.
- With stdev 0.1 the amax scale is always 1, so `test_longhaul_flint` multiplies the up experts by 1e5 (`g_up_exps_scale`) for the F32 and Q8_0 variants. A temporary mutation that drops the multiply-back made the cache cases fail (NMSE 1e-3), so the test sees the scaling. NVFP4 keeps the scale of 1: with the experts dominating the logits its NMSE reached 3e-5, too close to the limit of 1e-4.
- `test-fusion` cannot build its CPU reference for LongHaul models (known, the same for `kolibri1`), so its `nmse_dev` is 0 for `flint`.
- The Python tests ran with the venv of another worktree (torch 2.11). numpy was also installed into the scratch venv of D1, beyond the `tokenizers` package you approved.
- The new `test-chat` cases reuse the CJK argument values of the Spark2.5 cases (UTF-8 in `<arg_value>`).
