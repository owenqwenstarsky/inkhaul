# Ling 2.0 / Ring 2.0 (`bailingmoe2`) on LongHaul: plan

Goal: run the Ling 2.0 and Ring 2.0 models (HF class `BailingMoeV2ForCausalLM`, GGUF arch `bailingmoe2`) in this fork, with their routed experts on disk behind the LongHaul cache, the same way Ling-3.2-air (`bailingmoe3`) runs today.

Constraints: no real model is downloaded or run. All checks are code-level tests that run in memory (random tiny models, synthetic conversions). HF `config.json` / `tokenizer_config.json` files may be read over HTTP (no weights). Commits follow AGENTS.md (`Assisted-by:` trailer, each one approved by you, nothing pushed).

Status: implemented (2026-11-29), not committed. No real model was run. See section 11, and section 12 for Sarvam-30B.

---

## 1. Facts (checked 2026-11-29)

### 1.1 Upstream

- Upstream llama.cpp supports `bailingmoe2` (Ling 2.0, added in 2025). `src/models/bailingmoe2.cpp` on upstream master differs from the copy in our history (`3453f63~1`) only by upstream API changes (the `*_s` scale arguments). `conversion/bailingmoe.py` (`BailingMoeV2Model`) is byte-identical.
- Upstream also maps Sarvam-MoE (`SarvamMoEForCausalLM`) to `bailingmoe2`, with full rotary, a zero-mean expert bias and BYTE tokens.
- Open upstream PR #33298 adds `bailingmoe2_loop` (looped BailingMoeV2). Not in scope.
- Upstream issue #22280: the Ring 2.0 repos ship a stub chat template (no tools, no system handling). The fix there is to use the Ling 2.0 template.
- **In our history:** the prune commit `3453f63` removed `bailingmoe2`. `3453f63~1` is the restore source.

### 1.2 The models (from `config.json`)

| Model | Layers | Dense lead | Hidden | Heads / KV | Experts (used) | Expert FFN | Shared FFN | Params |
|---|---|---|---|---|---|---|---|---|
| Ling-mini-2.0, Ring-mini-2.0 | 20 | 1 | 2048 | 16 / 4 | 256 (8) | 512 | 512 | 16.3B, A1.4B |
| Ling-flash-2.0, Ring-flash-2.0 | 32 | 1 | 4096 | 32 / 4 | 256 (8) | 1024 | 1024 | 103B, A6.1B |
| Ling-1T, Ring-1T | 80 | 4 | 8192 | 64 / 8 | 256 (8) | 2048 | 2048 | 1T, A50B |

Shared by all of them:
- Head dim 128, partial rotary 0.5 (64 rope dims, NEOX pairing: HF `rotate_half` on the first 64 dims), rope theta 600000, context 32768.
- Fused `attention.query_key_value`, RMS q/k norm per head before the rope, no biases.
- One shared expert. Routing: sigmoid scores plus an expert bias, 8 groups with 4 used (top-2 sum per group), normalized top-k weights scaled by 2.5. llama.cpp's `build_moe_ffn` already does this (DeepSeek V3 style).
- vocab 157184, `tokenizer.ggml.pre = bailingmoe2`. The hash in `conversion/base.py` is the one for Ling-mini-base-2.0.
- `num_nextn_predict_layers` is 0 or missing in every released config. The loader still accepts NextN layers (upstream does too).

### 1.3 What HEAD already has

The bailingmoe3 work brought back most of what `bailingmoe2` needs:
- In `src/`: the `bailingmoe2` pre-tokenizer, expert groups, sigmoid gating with `exp_probs_b`, the shared expert tensors, `n_layer_dense_lead` / `n_ff_shexp` / `expert_weights_norm`, NextN skipping, and the saver keys.
- In Python: the `bailingmoe2` tokenizer hash, n_group / topk_group / score_function in `TextModel`, and most tensor mappings.
- The LongHaul cache: `TENSOR_LONGHAUL`, merged or separate gate/up experts (`create_tensor_gate_up_exps`), and the reserve-then-share budget for files with several expert layouts.

What is missing:
- `LLM_ARCH_BAILINGMOE2`, the model class, the factory case, the rope type (NEOX), the `llm_type` values and the `print_info` lines.
- The converter and the gguf-py arch / tensor list. The `ATTN_QKV` mapping `model.layers.{bid}.attention.query_key_value` was also removed.
- Tests and docs.

### 1.4 LongHaul numbers (estimates from the config, not measured; Q4_K is 4.5 bits per weight)

| Model | Experts on disk | Resident part | One expert at Q4_K | Read per token with no hits |
|---|---|---|---|---|
| Ling-mini-2.0 | 19 x 256 x 3.1M = 15.3B (8.0 GiB) | ~1.0B | 1.7 MiB | 19 x 8 experts, ~257 MiB |
| Ling-flash-2.0 | 31 x 256 x 12.6M = 99.9B (52.3 GiB) | ~3.0B | 6.75 MiB | 31 x 8 experts, ~1.6 GiB |
| Ling-1T | 76 x 256 x 50.3M = 979B (513 GiB) | ~20B | 27 MiB | 76 x 8 experts, ~16 GiB |

- Ling-flash-2.0 is the main target. Its resident part is about 2 GiB at Q4_K_M, which fits a 24 GB Mac. Its per-token read is heavier than Ling-3.2-air's (~1 GiB), so the docs recommend a 4+ GiB cache.
- Ling-mini-2.0 fits in memory on most machines. LongHaul still works for it, but it gains little.
- Ling-1T loads, but its resident part (~12 GB at Q4) and its per-token read make it impractical on a laptop. The docs say so.

---

## 2. Decisions (made by me with the defaults below; override any of them)

| # | Question | Choice | Why |
|---|---|---|---|
| B1 | Which models? | **Ling 2.0 and Ring 2.0 (`BailingMoeV2ForCausalLM`).** Changed on 2026-11-29: Sarvam-30B GGUFs with a SentencePiece vocab load too (section 12). The converter does not take Sarvam. | Sarvam GGUFs from the upstream converter need the `sarvam-moe` BPE pre-tokenizer, which is not in this fork. |
| B2 | MTP / NextN layers | **Accept them and skip them on load**, as `bailingmoe3` does (`TENSOR_SKIP`, `n_layer()` excludes them). The converter writes them like upstream, and honors `--no-mtp`. | No released config has one, but upstream's loader accepts them. Supporting them costs a few lines. |
| B3 | Expert tensors | **Separate gate/up (upstream files) or merged `ffn_gate_up_exps`**, both behind LongHaul, through `create_tensor_gate_up_exps`. | Same helper as qwen35moe. Community GGUFs have separate tensors. Accepting the merged form costs nothing. |
| B4 | Chat | **Add the Ling 2.0 template (MIT) as `models/templates/inclusionai-Ling-mini-2.0.jinja` with test-chat cases (content, Hermes-style JSON tool calls).** No new parser: the autoparser handles `<tool_call>{json}</tool_call>`. Ring 2.0's stub template is not fixed in code. The docs point to `--chat-template-file` with the Ling 2.0 template. | Same as upstream. A dedicated parser is only worth writing if the autoparser fails the tests. |
| B5 | `-sm tensor` | **Not supported** (`llm_arch_supports_sm_tensor` stays false). | Splitting a fused QKV over devices needs new split rules. `bailingmoe3`, `qwen4exp` and `kolibri1` don't support it either. |
| B6 | Graph | **Upstream graph, unchanged**, plus the LongHaul flags and the merged gate/up argument. No layer-input taps (`t_layer_inp`), because no DSpark drafter exists for Ling 2.0. | Smallest change that matches upstream numerics. |

---

## 3. Phase 1 - Runtime (`src/`)

1. `src/llama-arch.{h,cpp}`: add `LLM_ARCH_BAILINGMOE2` / `"bailingmoe2"`. All the tensors it uses (`ATTN_QKV`, `ATTN_Q_NORM`, `ATTN_K_NORM`, `FFN_*_SHEXP`, `FFN_EXP_PROBS_B`, `NEXTN_*`, `LAYER_OUT_NORM`) are already in `LLM_TENSOR_NAMES` and `LLM_TENSOR_INFOS`. It is not hybrid, not recurrent and needs no rs rollback.
2. `src/models/models.h`: `struct llama_model_bailingmoe2` with its `graph`, as in `3453f63~1`.
3. `src/models/bailingmoe2.cpp`: restore it from `3453f63~1`, with these changes:
   - The routed experts get `TENSOR_LONGHAUL`. Gate/up go through `create_tensor_gate_up_exps`, and `build_moe_ffn` gets `ffn_gate_up_exps`.
   - The NextN layers use the bailingmoe3 pattern: `TENSOR_SKIP | TENSOR_SKIP_IF_VIRTUAL | TENSOR_NOT_REQUIRED`, without `llama_layer` fields (the fork has no `layer.nextn`).
   - Q rows are `n_head * n_embd_head_k`, not `n_embd`. This is the same for every released model, and it does not depend on `n_head * head_dim == n_embd`.
   - The shared expert width defaults to `n_ff_exp * n_expert_shared` at load, as in bailingmoe3.
4. `src/CMakeLists.txt`: add `models/bailingmoe2.cpp`.
5. `src/llama-model.{h,cpp}`:
   - The factory case.
   - `LLM_TYPE_16B_A1B` ("16B.A1B") and `LLM_TYPE_100B_A6B` ("100B.A6B"), as upstream. Ling-1T stays `UNKNOWN`, as upstream.
   - Allow `n_layer_nextn > 0` for `bailingmoe2`.
   - Extend the `print_info` block of `bailingmoe3` to `bailingmoe2`.
   - `llama_model_rope_type`: `LLAMA_ROPE_TYPE_NEOX`.
   - `create_memory` falls through to the plain `llama_kv_cache`. Nothing to add.

## 4. Phase 2 - Tests (`tests/test-llama-archs.cpp`)

- Fixture (`get_gguf_ctx`): `bailingmoe2` gets 3 layers (1 dense lead, 2 MoE), `n_embd` 256, 2 heads of 128 with 1 KV head (GQA), rope dim 64 (partial), 8 experts in 4 groups with 2 used, weights scale 2.5, normalized weights. `moe_mandatory` includes it.
- `test_backends` (CPU vs Metal, the saver round trip, mixed batch) then covers it with no further changes.
- `test_longhaul`: add `bailingmoe2` with the variants `split` (as in upstream files), `base` (merged), `split_down` (two expert layouts) and `mtp`. MTP: `write_longhaul_variant` already adds a NextN block. For `bailingmoe2` the extra block is a full attention MoE layer, which the generic fixture already gives.
- `test_rope_type`: also check that `bailingmoe2` reports NEOX.
- `--kv-shift` (CPU) runs for every arch. It checks the K-shift of the partial NEOX rope.
- The `--rpc` LongHaul list: add `bailingmoe2` next to `bailingmoe3`.

## 5. Phase 3 - Conversion and gguf-py

- `gguf-py/gguf/constants.py`: `MODEL_ARCH.BAILINGMOE2`, its name and its tensor list (as in `3453f63~1`).
- `gguf-py/gguf/tensor_mapping.py`: add back `model.layers.{bid}.attention.query_key_value` under `ATTN_QKV`. The other Ling 2.0 names are still mapped.
- `conversion/bailingmoe.py` -> `conversion/bailingmoe2.py`: `BailingMoeV2Model` from `3453f63~1`, minus Sarvam (B1). The MTP layer count goes through the fork's `supports_mtp_export` / `--no-mtp`, as in `bailingmoe3.py`.
- `conversion/__init__.py`: `"BailingMoeV2ForCausalLM": "bailingmoe2"`.
- `tests/test_conversion_bailingmoe2.py` (+ CTest entry), modeled on `test_conversion_qwen4exp.py`. It builds a tiny random BF16 checkpoint and converts it, then checks:
  - the KV keys (rope dim = head_dim/2, groups, gating, scale, norm, dense lead, shared FFN);
  - the tensor names and shapes;
  - that the per-expert weights are stacked in expert order;
  - the expert bias rename;
  - `--no-mtp` with a NextN layer.

## 6. Phase 4 - Chat

- `models/templates/inclusionai-Ling-mini-2.0.jinja` (the Ling-mini-2.0 `chat_template`, MIT).
- `tests/test-chat.cpp`: content only, a tool call, and content plus a tool call.
- Check that the ling3 detection (`<arg_key>`) and the "Bailing V3" autoparser patch do not fire for it.

## 7. Phase 5 - Docs

- `README.md`, `docs/longhaul.md` (a Ling 2.0 section with the numbers in 1.4, the cache advice and the Ring template note), `docs/development/HOWTO-add-model.md` (the list of kept archs), `docs/function-calling.md` if it lists models.

## 8. Tests run (code-level only)

- `test-llama-archs -a bailingmoe` (CPU + Metal, LongHaul), plus `--kv-shift`. Also the full `test-llama-archs` run, to catch fixture changes that affect other archs.
- `test-chat`, `test-chat-auto-parser`.
- `test_conversion_bailingmoe2.py`, `test_conversion_fp8.py`, `test_conversion_qwen4exp.py`, using the Homebrew `python3.11` that has torch.
- `ctest -LE rpc`, compared against the known failures (memory note).

## 9. Out of scope

- Converting Sarvam-MoE, and Sarvam GGUFs with the `gpt2` / `sarvam-moe` vocab (section 12). Ring/Ling linear (`BailingMoeLinearV2`, hybrid attention), `bailingmoe2_loop`, LLaDA 2.0 (diffusion), MTP drafting, `-sm tensor`.

## 10. Risks

- No real weights are run, so numerics are checked only against upstream's graph. The graph is upstream's, and the tests check backends and LongHaul against each other.
- Community GGUFs may mix expert quant types per layer. The reserve-then-share cache split (Ling 3.2 work) covers this, and the `split_down` variant tests it.

## 11. Status (2026-11-29)

Implemented as planned, with all decisions as in section 2. Nothing is committed.

### What changed from the plan

- `src/CMakeLists.txt` needs no change: it globs `models/*.cpp`.
- The upstream graph's `build_cvec` (control vectors) and `wo_b` are gone in this fork, so they are dropped. They were no-ops for Ling 2.0.
- The gguf-py tensor list has no `NEXTN_EMBED_TOKENS` / `NEXTN_SHARED_HEAD_*`: this fork's gguf-py dropped them, and no Ling 2.0 checkpoint has them. The C++ loader still accepts them, skipped, as upstream does.
- The gguf-py list includes `FFN_GATE_UP_EXP`, so `--fuse-gate-up-exps` works for `bailingmoe2` (B3).
- `--mtp` (export only the MTP layer) is rejected for `bailingmoe2`. `--no-mtp` works.
- The ATTN_QKV mapping and the Hermes-style chat cases needed nothing beyond the plan. The autoparser handles the Ling 2.0 template.
- `test_longhaul` got an `n_layer_min` per arch entry, used for a 41-layer `bailingmoe2` file. It passes with the default graph budget (8 nodes per tensor).
- `test-conversion-bailingmoe2` is registered in CTest, like `test-conversion-qwen35`.
- The Ling 2.0 tokenizer hash was checked: Ling-mini-2.0, Ling-flash-2.0, Ring-flash-2.0 and Ling-1T all give `9b1be57e...`, the existing `bailingmoe2` entry. Only the tokenizer files were downloaded, to the scratchpad.

### Tests run

- `test-llama-archs -a bailingmoe2`: 45 OK, 0 FAIL. It covers:
  - CPU vs Metal vs BLAS, the saver round trip and the mixed batch;
  - the rope type;
  - LongHaul with split, merged, two-layout and MTP files, Q8_0 experts and 41 layers.
- `GGML_METAL_DEVICES=2 test-llama-archs -a bailingmoe2`: two GPUs and the expert split, no FAIL.
- `test-llama-archs -a bailingmoe2 --kv-shift`: OK. `--rpc` (KV remote): OK.
- Full `test-llama-archs`: no FAIL in any arch.
- `test-chat`, `test-chat-auto-parser`: pass.
- `test_conversion_bailingmoe2.py` (10 tests), `test_conversion_fp8.py`, `test_conversion_qwen35.py`, `test_conversion_qwen4exp.py`: pass with Homebrew `python3.11`.
- `ctest -LE rpc`: the failures are the known ones (system python without numpy, `test-tokenizer-0-qwen35`, `test-llama-context`). `test-llama-context` with `GGML_SCHED_DEBUG_REALLOC=1` aborts on `bailingmoe2` in `case_state_restore_failure`, the same case and the same way as `bailingmoe3`. Both pass without the flag. The two archs share the expert-group routing. The other LongHaul archs pass with the flag.

### Left open

- `test-fusion` (not in CTest) cannot build its CPU reference for any LongHaul model, and reports the group top-k fusion as unmatched for `bailingmoe2` and `bailingmoe3`. The `tests/fusion/MTL.csv` rows are unchanged.
- The `case_state_restore_failure` realloc above, shared with `bailingmoe3`.

## 12. Sarvam-30B (2026-11-29)

`sarvam-30b-Q4_K_M.gguf` (arch `bailingmoe2`) failed with `unknown tokenizer: 'llama'`. The prune commit `3453f63` removed the SentencePiece (SPM) tokenizer. Only the metadata of the file was read. No weights were loaded or run.

### The file

- 19 layers (1 dense lead), hidden 4096, 64 heads / 4 KV heads, head dim 64, full rotary (64 dims), rope base 8e6.
- 128 experts, 6 used, 1 routing group, sigmoid gating with a bias, scale 2.5, normalized top-k, 1 shared expert.
- Separate gate and up experts. Gate and up are Q4_K. The down tensor is Q4_K in 10 layers and Q6_K in 8, so LongHaul makes two expert groups.
- Vocab: tokenizer model `llama`, 262144 tokens with scores, 256 `<0xXX>` byte tokens, `add_space_prefix` false, no BOS added, EOS `<|end_of_turn|>`.
- A GLM-style chat template: `<think>` blocks, then `<tool_call>name` with `<arg_key>` / `<arg_value>` pairs.

### What changed

- `src/llama-vocab.cpp`: the SPM tokenizer is back from `3453f63~1`. This covers the session (the bigram merge by score with byte fallback), load (tokenizer model `llama`, its default special tokens, `add_space_prefix`), the newline token, `byte_to_token`, `token_to_byte`, `token_to_piece` and tokenize. The other removed vocab types (WPM, UGM, RWKV, PLaMo) stay removed. One change from upstream: the session returns early for empty text.
- `tests/test-tokenizer-spm.cpp` (CTest, label `behavior`): a vocab of control tokens, 256 byte tokens and scored pieces, built in memory as a vocab-only `bailingmoe2` model. It checks the merges, the space prefix, byte fallback, detokenize, the newline token, and the Sarvam keys (no prefix, no BOS, EOS from the file, parsed control tokens).
- `tests/test-llama-archs.cpp`: `set_sarvam_shape` gives the `bailingmoe2` fixture head dim 64, full rotary and one routing group. It runs as a third config (`Sarvam`) in the backend table, and as a LongHaul entry with split gate/up and with an F16 down tensor.
- `models/templates/sarvamai-sarvam-30b.jinja`: the template from the file (Apache-2.0), byte for byte. `tests/test-chat.cpp` checks the format, the generation prompt, `<|nothink|>` with thinking off, reasoning, content, a tool call with reasoning, content plus a tool call, parallel calls and a string argument. The autoparser handles it. The Ling 3 handler does not fire, because the template has no `<role>` sections.
- Docs: `README.md`, `docs/longhaul.md` (sizing for Sarvam-30B, the tests sentence), `docs/development/HOWTO-add-model.md`, `docs/function-calling.md`.

### Tests run

- `test-tokenizer-spm`: 17 checks OK.
- `test-llama-archs -a bailingmoe2`: 62 OK, 0 FAIL, with the `Sarvam` config on Metal, BLAS and CPU, and 14 Sarvam LongHaul cases.
- `GGML_METAL_DEVICES=2 test-llama-archs -a bailingmoe2`: no FAIL, 42 Sarvam cases OK. Full `test-llama-archs`: no FAIL.
- `test-chat`, `test-chat-auto-parser`, `test-chat-template`: pass. `test_conversion_bailingmoe2.py`: 10 tests pass.
- `ctest -LE rpc`: only the known failures (`test-tokenizer-0-qwen35`, `test-llama-context` with the realloc flag, the python tests under the system python).

### Not done

- The converter does not take `SarvamMoEForCausalLM`. Upstream writes Sarvam as `gpt2` with the `sarvam-moe` pre-tokenizer: BPE on `U+2581`-escaped text with byte fallback and no GPT-2 byte encoding. This fork does not have that pre-tokenizer, so those files fail with `unknown pre-tokenizer type: 'sarvam-moe'`. Porting the pre-tokenizer and `SarvamMoEModel` is a separate change.
