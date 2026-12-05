# Qwen4-35B-A3B on LongHaul: plan

Goal: run [ggml-org/Qwen4-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) (source: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)) in this fork, with its routed experts on disk behind the LongHaul cache and its 20B-parameter n-gram table read from disk on demand, the same way Qwen3.8-Flash-Next runs today.

Constraints: the model is not downloaded or run. All checks are code-level tests that run in memory (random tiny models, synthetic conversions) plus the existing Metal test binaries. GGUF headers and HF config / tokenizer / template files may be read over HTTP (no weights). Commits follow AGENTS.md (`Assisted-by:` trailer, each one approved by you, nothing pushed).

Status: implemented (2026-12-04) in `4ce3ae330`. The PLE conv port (D6, section 13.6) came later and is not committed. No model was downloaded or run. See section 13 for what changed from the plan and the test results.

Reference trees:
- Fork: `HEAD` (`8b926f5`). It has full `qwen4exp` support from QWEN38_PLAN.md (runtime, LongHaul, converter, chat, vision).
- Upstream: `74e7f4465` "model: qwen4 (#33626)" (2026-12-03) adds Qwen4 to upstream's existing `qwen4exp`. Its diff is 668 lines, of which about 240 are the template file and about 200 are tests. Section 2 maps each hunk to the fork.

---

## 1. Facts (checked 2026-12-04)

### 1.1 The main point

Qwen4-35B-A3B is **the same architecture as Qwen3.8-Flash-Next**. The GGUFs use `general.architecture = qwen4exp` and the same tensor set as the ggml-org Qwen3.8 Q8_0 file: merged `attn_qkv_gate`, `ssm_beta_alpha` and `hc_*_down_inject`, separate `ffn_gate_exps` / `ffn_up_exps`, `per_layer_token_embd`, `output_hc_*`, indexer tensors on the QSA layers. HF calls it `Qwen4MoeForConditionalGeneration` (`model_type = qwen4_moe`), but every config key the converter reads is the same as Qwen3.8's. Only the values change.

The one hard blocker: the GGUF has `tokenizer.ggml.pre = "qwen4"`. The fork does not know that name, so `llama_vocab::load` throws `unknown pre-tokenizer type: 'qwen4'` and the model does not load. Everything else in this plan makes it correct, tested and documented.

### 1.2 The model (from `config.json` and the GGUF headers)

| | Qwen4-35B-A3B | Qwen3.8-Flash-Next |
|---|---|---|
| Layers | 40: 10 x (3 GDN + 1 QSA). QSA layers are 3, 7, ..., 39 | 48 |
| Hidden | 2048 | 2560 |
| Attention (QSA) | 16 Q heads, 2 KV heads, head dim 256, rope dim 64, IMROPE [11, 11, 10], freq base 1e7 | 24 Q heads, same rest |
| Indexer | 4 heads, head dim 128, top-k 2048, compress ratio 4 | same |
| GDN | 16 QK heads, 32 V heads, head dim 128, conv 4 (inner 4096) | 48 V heads |
| MoE | 256 experts, 8 used, expert FFN 512, shared expert 512 | 512 / 10 / 640 |
| HC | 4 streams, low rank 256 (`hc_*_down_inject` is `[8192, 260]`) | 4, 320 |
| PLE | layer 1 (0-based; HF `ple_layer_ids = [2]`), ngram 3, 8 heads per ngram (16 heads), conv kernel 4, row width 128 | same layer and heads, row width 160 |
| PLE table | `[128, 160003584]`, head vocab ~10M | `[160, 320001536]`, head vocab ~20M |
| Context | 1048576 native (no YaRN) | 262144 |
| MTP | 1 QSA block, shipped only in `mtp-*.gguf` | same |
| Vision | Qwen3-VL ViT, 27 blocks, 1152 wide, out 2048, no deepstack | out 2560 |
| Total | 35B trunk (3B active) + 20B n-gram table | 125B + 51B |

Shape checks that matter for the existing code: `16 PLE heads x 128 = 2048 = n_embd` (Qwen3.8: `16 x 160 = 2560`), so the PLE gather and `ple_key` / `ple_value` shapes follow the same rule. All hparams are read from GGUF keys; nothing in `src/models/qwen4exp.cpp` hard-codes the Qwen3.8 numbers (checked: only `full_attn_interval` and the arrays from the file).

### 1.3 Tokenizer

- The vocab and merges are **identical** to Qwen3.8 (248044 BPE tokens + 33 added, compared from both `tokenizer.json` files). The pre-tokenizer regex is identical to `qwen35`.
- Two differences: Qwen4's `tokenizer-compat/tokenizer.json` has **no NFC normalizer**, and its BPE model has `ignore_merges: true` (the reference tokenizer is tiktoken, which looks up the whole pre-token first).
- The fork never applies NFC on the BPE path (`unicode_cpts_normalize_nfc` has no caller in `src/llama-vocab.cpp`), so "no NFC" needs no code.
- Upstream maps `"qwen4"` to `LLAMA_VOCAB_PRE_TYPE_QWEN35` + `ignore_merges = true` + `clean_spaces = false`. The fork already supports `ignore_merges` (Inkling 2 uses it).
- The HF repo has no root `tokenizer.json`: it ships `tiktoken.model` + remote code, and the HF-format files are in `tokenizer-compat/`. The converter must read that folder.

### 1.4 Chat template

The template (`tokenizer-compat/chat_template.jinja`, also embedded in the GGUFs) is new. It is not the Qwen3.8 template:

- `reasoning_effort` is `xhigh`, `high` (default), `low` or `off`; anything else raises. `enable_thinking=false` means `off`; `enable_thinking=false` with another effort raises.
- The system turn is always emitted: `Reasoning effort is set to <effort>.`, then the tools block if any.
- **Compact thinking:** `<think>` + reasoning + `</think>` + content, with no newlines. Thinking off renders `<think></think>`. Qwen 3.5 / 3.8 write `<think>\n...\n</think>\n\n`.
- **Tool results are their own role:** `<|im_start|>tool\n...\n<|im_end|>`, not `<|im_start|>user\n<tool_response>`.
- Tool calls use the same `<tool_call>\n<function=...>\n<parameter=...>` XML, so the existing `qwen3-coder` detection rule (`common/chat.cpp:1063`) picks it.
- `preserve_thinking` (default true), `{% generation %}` blocks, `developer` role mapped to `system`, tool-result reordering by `tool_call_id`, and `audio` content parts (rendered as `<|audio_start|><|audio_pad|><|audio_end|>`; there is no audio encoder in the release).

### 1.5 Files in the ggml-org repo

| File | Size | Notes |
|---|---|---|
| `Qwen4-35B-A3B-Q4_K_M.gguf` | 36.0 GB | imatrix. Experts: gate/up Q4_K; down Q6_K in 20 layers, Q4_K in 20 (**2 layouts**). PLE table Q5_0 |
| `Qwen4-35B-A3B-Q6_K.gguf` | 51.0 GB | experts all Q6_K (1 layout). PLE table Q8_0 |
| `Qwen4-35B-A3B-Q8_0.gguf` | 59.4 GB | experts all Q8_0 (1 layout). PLE table Q8_0 |
| `Qwen4-35B-A3B-BF16.gguf` | 111.1 GB | experts BF16. PLE table BF16 |
| `mmproj-Qwen4-35B-A3B-BF16.gguf` | 903 MB | `qwen3vl_merger`, projection dim 2048, deepstack all false |
| `mtp-Qwen4-35B-A3B-{BF16,Q8_0,Q4_K_M}.gguf` | 3.8 / 2.0 / 1.3 GB | `block_count = 41`, only `blk.40.*` + `token_embd` / `output`, `nextn_predict_layers = 1` |
| `imatrix-Qwen4-35B-A3B.gguf` | | not a model |

In every quant `hc_*`, `ssm_beta_alpha`, `ple_conv1d` and the indexer projections are BF16, HC norms are F32. The fork already handles these types: the HC down/up weights go through `build_lora_mm` (BF16 mul_mat), the fused `DSV4_HC_PRE/POST` ops only take F32 activations, and `build_ple` casts a non-F32 `ple_conv1d` tap to F32 (`src/models/qwen4exp.cpp:1392`; after 13.6 the BF16 kernel is a matmul weight and there is no cast). Each file is one shard (no split).

`-hf` resolution already skips `imatrix*` and `mtp-*` files and picks the `mmproj-` file (`common/download.cpp:746,773`).

### 1.6 Sizes for LongHaul (from the headers)

| File | Experts on disk | PLE table (lazy) | Resident weights | Bytes per expert | No-hit read per token | Minimum cache | Cache with no `n_ubatch` limit |
|---|---|---|---|---|---|---|---|
| Q4_K_M | 19.5 GB | 14.1 GB | 2.4 GB | 1.69 / 1.95 MiB (2 groups) | 581 MiB | 33 MiB | 934 MiB |
| Q6_K | 26.4 GB | 21.8 GB | 2.8 GB | 2.46 MiB | 788 MiB | 23 MiB | 633 MiB |
| Q8_0 | 34.2 GB | 21.8 GB | 3.4 GB | 3.19 MiB | 1020 MiB | 29 MiB | 820 MiB |
| BF16 | 64.4 GB | 41.0 GB | 5.7 GB | 6.00 MiB | 1920 MiB | 54 MiB | 1542 MiB |

"Minimum cache" is `n_expert_used = 8` slots per group, plus the one extra slot that `alloc_size` adds. "No `n_ubatch` limit" is 256 slots per group (all experts of a layer). The last two columns are exact (Phase 4, section 13). The first estimate of the minimum left out the extra slot and was 3 to 6 MiB too low.

Other memory:
- **KV cache:** 10 QSA layers x 2 KiB per token (F16 K and V) = 20 KiB per token: 640 MiB at 32k, 1.25 GiB at 64k, 5 GiB at 256k, **20 GiB at the 1M train context**. The indexer cache adds about 5 KiB per token (320 MiB at 64k).
- **Recurrent state:** about 64 MiB per sequence (30 GDN layers x 2 MiB, conv states, PLE conv row 288 KiB).
- **PLE reads:** 16 rows per token, 88 bytes each in Q5_0. Tiny random reads through the page cache.

With LongHaul the Q4_K_M file needs about 2.4 GB resident + the cache + KV, so it fits a 16 GB Mac with `-lhc 2G -c 32768`. With 8 of 256 experts per token and only 40 layers, hit rates at a given cache size will be much higher than Qwen3.8's.

---

## 2. Current state (HEAD) vs upstream `74e7f4465`

| Upstream hunk | Fork state | Work |
|---|---|---|
| `src/llama-vocab.cpp`: `"qwen4"` -> `QWEN35` + `ignore_merges` | missing | **port** (the blocker) |
| `src/models/qwen4exp.cpp`: `case 40: type = LLM_TYPE_35B_A3B` | fork has no type switch for `qwen4exp` (dropped with `LLM_TYPE_A3B`, Q12 of QWEN35_PLAN.md) and no `LLM_TYPE_35B_A3B` | skip (D5) |
| `src/models/qwen4exp.cpp`: `n_ff / max(n_expert_used, 1)` and the dense FFN path (`n_expert == 0` -> `ffn_gate/up/down`, `build_ffn`) | missing; `build_layer_ffn` asserts `ffn_gate_inp` (`:1116`) | port (D3) |
| `gguf-py/gguf/constants.py`: `FFN_GATE/UP/DOWN` in `MODEL_TENSORS[QWEN4EXP]` | missing | port with D3 |
| `conversion/__init__.py`, `conversion/qwen4exp.py`: register `Qwen4Moe*` / `Qwen4*`, `set_vocab` from `tokenizer-compat/`, `get_vocab_base_pre` -> `qwen4`, compress ratios keyed on `linear_attention`, `ple_layer_ids` optional | missing (fork converter is the MTP-less port) | **port**, minus the MTP lines |
| `common/parsers/qwen3-coder.cpp`: compact-think probe, `<|im_start|>tool\n` delimiter | missing | **port** |
| `tools/server/server-common.cpp`: `reasoning_effort = "off"` disables thinking | missing (`:1646` checks only `"none"`) | **port** |
| `models/templates/Qwen4-35B-A3B.jinja` | missing | **add** |
| `tests/test-chat.cpp`: peg tests, generation prompt, `test_qwen4_chat_session`, effort caps | missing; the fork has the same test helpers (`peg_tester`, `test_template_generation_prompt`, `common_chat_session`, `test_reasoning_effort_caps`) | **port** + fork extras |

Already there and needing no change: the `qwen4exp` arch, hybrid-idx memory, PLE lazy reads, LongHaul for `qwen4exp` (including 2 expert groups), the fused HC and top-k-mask ops, the `qwen3vl_merger` projector, `ple.image_token_id`, and the `qwen3-coder` detection rule.

Not in `74e7f4465` but upstream since the fork's `qwen4exp` port: `7dca4a8da` "qwen4exp : simplify the PLE conv graph" (im2col + mul_mat instead of 4 taps, `ple_conv1d` loaded as 3D). It is a speedup, not a fix. See D6.

---

## 3. Decisions (made by me, override any of them)

| # | Decision | Why |
|---|---|---|
| D1 | **No new arch.** Qwen4 runs as `qwen4exp`. All runtime changes go into the existing files. | The GGUFs say `qwen4exp`, and upstream did the same. |
| D2 | **`"qwen4"` pre-tokenizer = `QWEN35` regex + `ignore_merges = true` + `clean_spaces = false`**, as upstream. No new `LLAMA_VOCAB_PRE_TYPE_*` value. | Same regex. `ignore_merges` matches tiktoken. NFC is not applied on the BPE path anyway (1.3). |
| D3 | **Port the dense FFN path** (`n_expert == 0`) and the `max(n_expert_used, 1)` guard, with `FFN_GATE/UP/DOWN` in gguf-py. LongHaul does not apply to a dense file (it has no experts). | About 20 lines, keeps `qwen4exp.cpp` close to upstream, and a dense Qwen4 (`Qwen4ForConditionalGeneration` is registered upstream) would load. Not needed for 35B-A3B. Drop it if you want the minimal change. |
| D4 | **MTP stays out of scope.** (Superseded: MTP drafting from `mtp-*.gguf` with `--spec-type draft-mtp` is added by [MTP_PLAN.md](MTP_PLAN.md).) `mtp-*.gguf` and `--spec-type draft-mtp` are not supported. `-hf` already skips the sidecar. The converter keeps dropping `mtp.*`. | Same as D5 / D7 of QWEN38_PLAN.md: the fork removed MTP drafting on purpose. The README of the repo advertises MTP, so docs must say it is not supported here. |
| D5 | **No `LLM_TYPE_35B_A3B`.** `print_info` shows the unknown type, as for Qwen3.8. | The fork removed per-model `LLM_TYPE_*` entries for these archs (Q12 of QWEN35_PLAN.md). Cosmetic only. |
| D6 | **Do not port `7dca4a8da` (PLE conv simplification) in this work.** List it as a follow-up. | The fork's 4-tap conv is tested (chunked = single-shot, replay, CPU = Metal) and handles BF16. The rewrite changes the tensor's load shape and buffer-type op and needs its own tests. It runs once per token on one layer, so the gain is small. **Changed later on request: ported, see 13.6.** |
| D7 | **Chat: port the upstream `qwen3-coder` change as is** (compact-think probe, `tool` role delimiter) and the server `"off"` mapping. No new parser. | The probe renders the template with thinking off and checks for a trailing `<think></think>`, so Qwen 3.5 / 3.8 behavior does not change. |
| D8 | **Template file:** `models/templates/Qwen4-35B-A3B.jinja` = upstream's file, checked byte for byte against HF `tokenizer-compat/chat_template.jinja` and the GGUF's `tokenizer.chat_template`. | Same name as upstream, so later test ports apply. |
| D9 | **Vision needs no C++ work.** Register the vision class names in the converter. The existing `test-mtmd-impl` case uses projection dim 2560; add a 2048 case. | The mmproj header is the Qwen3.8 layout with a smaller output. |
| D10 | **Docs:** README quick start uses Q4_K_M with `-lhc 2G -c 65536` (exact numbers from Phase 4) and warns that the default context is the 1M train context. | `-c 0` means 1M = 20 GiB of KV. `--fit` reduces it, but an explicit `-c` is clearer. |
| D11 | **Order: Phase 0 facts -> 1 tokenizer + runtime -> 2 chat -> 3 conversion -> 4 LongHaul sizing + tests -> 5 docs.** Each phase builds and passes its tests before the next. | Phase 1 is the blocker. The others are independent. |
| D12 | Commits follow AGENTS.md: `Assisted-by: Claude` trailer, not `Co-authored-by`. Each commit needs your approval. Nothing is pushed. | AGENTS.md rule, same as earlier plans. |

---

## 4. Phase 0 - Remaining facts (before code)

Tokenizer and template files only (no weights). Cache them in `.cache/qwen4/` at the workspace root (hidden, already in `.gitignore`).

1. **Template bytes:** download `tokenizer-compat/chat_template.jinja`. Compare it with the GGUF's `tokenizer.chat_template` (already read: 11670 chars) and upstream `models/templates/Qwen4-35B-A3B.jinja`. They must be equal. If HF and upstream differ, use the GGUF's copy (that is what runs) and note it.
2. **Converter hash:** run `get_vocab_base_pre` on `tokenizer-compat/` (with `transformers`) and confirm the chkhsh hits the existing `qwen35` entry, so the `ignore_merges` check turns it into `qwen4`. If not, add a `qwen4` entry in `convert_hf_to_gguf_update.py` / `conversion/base.py`.
3. **Tokenizer parity (one-off, not committed):** write a vocab-only GGUF with `convert_hf_to_gguf.py --vocab-only` from the cached tokenizer files, then compare `test-tokenizer-0` output with HF `tokenizers` (and `tiktoken` with `tiktoken.model`) on `models/ggml-vocab-qwen2.gguf.inp`-style strings plus decomposed Unicode (NFD input) and long words where merges and whole-word lookup differ. Record the result in this file.
4. **Full tensor name set** of the Q4_K_M header (already read) as the fixture for the converter test (Phase 3). It equals the ggml-org Qwen3.8 Q8_0 set; confirm by diff and reuse the existing fixture if equal.

---

## 5. Phase 1 - Tokenizer and runtime (`src/`)

### 5.1 Tokenizer (`src/llama-vocab.cpp`)

After the `qwen35` branch (`:593`):

```cpp
} else if (tokenizer_pre == "qwen4") {
    pre_type = LLAMA_VOCAB_PRE_TYPE_QWEN35;
    ignore_merges = true;
    clean_spaces = false;
```

### 5.2 Model file (`src/models/qwen4exp.cpp`), D3

- `load_block`: `n_ff_exp = hparams.n_ff_exp() ? hparams.n_ff_exp() : n_ff / std::max<int64_t>(n_expert_used, 1)`.
- `load_block`: when `n_expert == 0`, create `ffn_gate`, `ffn_up` (`{n_embd, n_ff(il)}`) and `ffn_down` (`{n_ff(il), n_embd}`) with `flags` (no `TENSOR_LONGHAUL`), then return before the MoE tensors.
- `build_layer_ffn` (`:1116`): replace the assert with the upstream dense branch (`build_ffn(..., LLM_FFN_SILU, LLM_FFN_PAR, il)`).
- Check that `create_memory`, the LongHaul setup and the fused-op probes do not assume experts for `qwen4exp` (the LongHaul code skips models with no `TENSOR_LONGHAUL` tensors; confirm in a test).

### 5.3 Tests

- **New `tests/test-vocab-qwen4.cpp`** (registered in `tests/CMakeLists.txt`), in-memory except for one temp GGUF:
  - Build a tiny gpt2 vocab with `gguf_*` (the helper pattern of `tests/test-synthetic-perf.cpp:335`): bytes, a few merges and a whole-word token whose merge path gives a different split.
  - `tokenizer.ggml.pre = "qwen4"`: loads with `vocab_only`, `llama_vocab_get_ignore_merges`-equivalent behavior (the whole word wins).
  - The same vocab with `"qwen35"`: the merge path wins. This shows the two names differ only in `ignore_merges`.
  - An unknown name still throws.
- **`tests/test-llama-archs.cpp`:**
  - A `qwen4exp` fixture variant with Qwen4's ratios (PLE row width = `n_embd / 16`, HC low rank = `n_embd / 8`, 8 of 16 experts) so the existing CPU vs Metal, `--kv-shift`, save/load, chunked = single-shot and lazy PLE checks run on it.
  - A dense variant (`expert_count = 0`, `ffn_gate/up/down`): loads, runs CPU vs Metal, and has no LongHaul tensors.
- **`tests/test-backend-ops.cpp`:** add the Qwen4 widths next to the Qwen3.8 rows: `test_dsv4_hc_pre(2048, 4, n, true)`, `test_dsv4_hc_post(2048, n, true, true)` (eval and perf lists), `test_get_rows(GGML_TYPE_Q5_0 / Q8_0, 128, ...)` for the n-gram table, and `test_mul_mat` BF16 x F32 at `[8192, 260]` (HC down/inject). Run on Metal.

---

## 6. Phase 2 - Chat

- **`models/templates/Qwen4-35B-A3B.jinja`** (D8).
- **`common/parsers/qwen3-coder.cpp`:** the upstream hunk:
  - `compact_think` probe: render a 1-message prompt with `enable_thinking = false` and test for a trailing `<think></think>` (try/catch keeps the default);
  - with `compact_think`, `thinking_end_tags = { "</think>", "<tool_call>" }`, generation prompt `<think>` + reasoning, and the continuation suffix `</think>`;
  - add `{ COMMON_CHAT_ROLE_TOOL, "<|im_start|>tool\n" }` to the delimiters.
- **`tools/server/server-common.cpp:1646`:** `reasoning_effort == "none" || reasoning_effort == "off"` disables thinking (upstream hunk, comment included).
- **`tests/test-chat.cpp`:**
  - port the upstream blocks: the `peg_tester` block (reasoning, thinking off, tool call after reasoning, parallel calls, JSON schema), the 3 generation-prompt checks, `test_qwen4_chat_session` (+ its call in `main`), `assert_effort_levels(..., { "low", "high", "xhigh" })`;
  - fork extras, next to the Qwen3.8 ones (`:5715-5760`): `assert_supports_effort(..., true)`, `assert_effort_rejected(..., { "minimal", "medium", "max" })`, `preserve_thinking` default (history thinking kept) and `false` (dropped before the last user turn), the system line `Reasoning effort is set to high.` by default, `developer` -> `system`, `{% generation %}` renders;
  - an `oaicompat_chat_params_parse` case (the helper at `:5655`): `reasoning_effort: "off"` gives `enable_thinking = false` and a prompt that ends with `<think></think>`;
  - the Qwen 3.5 and Qwen3.8 generation prompts and end tags are unchanged (they already have tests; they must still pass).

---

## 7. Phase 3 - Conversion and gguf-py

- **`conversion/__init__.py`:** map `Qwen4MoeForCausalLM`, `Qwen4MoeForConditionalGeneration`, `Qwen4ForCausalLM`, `Qwen4ForConditionalGeneration` -> `qwen4exp` (text), and the two `*ForConditionalGeneration` names in the mmproj map.
- **`conversion/qwen4exp.py`** (upstream hunks, MTP lines removed):
  - the extra names on both `@ModelBase.register` lines;
  - `set_vocab`: use `tokenizer-compat/` when there is no root `tokenizer.json`;
  - `get_vocab_base_pre`: `qwen35` + `ignore_merges` -> `qwen4`;
  - compress ratios: `0 if layer_types[i] == "linear_attention" else ratio` (the fork has no MTP tail, so no `+ [ratio] * ...`);
  - `hp.get("ple_layer_ids") or []`.
  - Update the class docstring to name both models.
- **`gguf-py/gguf/constants.py`:** `FFN_GATE`, `FFN_UP`, `FFN_DOWN` in `MODEL_TENSORS[QWEN4EXP]` (D3).
- **`tests/test_conversion_qwen4exp.py`:**
  - a synthetic Qwen4 checkpoint (`Qwen4MoeForConditionalGeneration`, 4 layers, the Qwen4 `config.json` keys, `tokenizer-compat/` with a tiny `ignore_merges` tokenizer and no root `tokenizer.json`);
  - check: the class is picked, `tokenizer.ggml.pre = qwen4`, compress ratios, `ple.layers` 0-based, every name in the Phase 0 step 4 set, no `mtp.*` / `nextn`;
  - the mmproj path writes `projection_dim = 2048`;
  - a dense config (`num_experts = 0`) writes `ffn_gate/up/down` (D3);
  - Qwen3.8 cases unchanged.
  - flake8 and ty on the touched files.

---

## 8. Phase 4 - LongHaul

No code change is expected (`qwen4exp` blocks already create the experts with `TENSOR_LONGHAUL`, and 2 groups are already tested).

- **`tests/test-llama-archs.cpp` `test_longhaul`:** add the Qwen4-ratio fixture from 5.3 to the `qwen4exp` entry, with the Q4_K_M shape: down experts of half the layers in another type (2 groups), 8 of 16 experts. The usual configs: minimum slots, everything fits, 512 MiB; logits match `LLAMA_LONGHAUL_RESIDENT=1`, for decode, small batches and a prompt longer than the clamped `n_ubatch`.
- **Exact numbers for the docs:** compute the slots per group, `U` and the `n_ubatch` clamp at 512 MiB, 1 GiB and 2 GiB for Q4_K_M (2 groups) and Q8_0 (1 group) from the split rule in `src/llama-moe-cache.cpp`. Expected: Q4_K_M at 512 MiB gives about 140 slots per group (`n_ubatch` about 16), and 1 GiB holds all 256 experts per group (no clamp).

---

## 9. Phase 5 - Docs

- **`README.md`:** the title and fork notice list Qwen4-35B-A3B (arch `qwen4exp`, text and images). Quick start: `llama-server -hf ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M -lhc 2G -c 65536`. A sizing line (581 MiB read per token with no hits for Q4_K_M, resident about 2.4 GB). Note that `--spec-type draft-mtp` from the model card is not supported (D4), and that `-c` should be set (1M default context).
- **`docs/longhaul.md`:** the arch list sentence, a "Sizing for Qwen4-35B-A3B" section with the table of 1.6 and the Phase 4 numbers, and Qwen4 in the test coverage paragraph.
- **`docs/multimodal.md`:** the mmproj line. **`docs/function-calling.md`:** the template, the compact think block and `reasoning_effort` levels.
- This file: status, deviations, follow-ups.

---

## 10. Out of scope

- MTP drafting and `mtp-*.gguf` (D4). Done later, see [MTP_PLAN.md](MTP_PLAN.md).
- Audio input (the template renders audio parts, but there is no audio encoder in the release) and video input.
- Contexts above what is tested: 1M is native (no YaRN), but long-context QSA numerics are only checked on the tiny models.
- `-sm tensor`, FP8 KV cache (rejected for `qwen4exp` already), CUDA runs.
- Exact token-id parity of the template with `encoding_qwen4.py` (`tokenize=True` path). The template header says the flat string does not always re-tokenize to the encoder's ids; llama.cpp only has the template.

---

## 11. Risks and open items

- **Numerics are not checked against real outputs.** No model is run. Same position as Qwen3.8: the tests check self-consistency. A later real run should compare a few tokens with the HF reference.
- **`ignore_merges` parity.** If Phase 0 step 3 finds a mismatch with tiktoken, the fix is in the BPE session, not in this plan's scope; stop and report.
- **BF16 on older Macs.** HC, `ssm_beta_alpha`, `ple_conv1d` and the indexer weights are BF16 in every file. On a GPU without BF16 matmul support those ops fall back to the CPU. Check `has_bfloat` on your Mac before claiming the speed numbers.
- **Default context is 1M.** Without `-c` or `--fit`, the KV cache alone is 20 GiB.
- **Model card mismatch.** The card's `llama serve` and `--spec-type draft-mtp` commands are upstream's. Users copying them will hit the MTP gap; the docs must say so. (MTP_PLAN.md adds `draft-mtp`; the `mtp-*.gguf` file must still be given with `-md`.)
- **Size of the change.** About 60 lines of C++ in `src/` and `common/` + `tools/`, about 40 of Python, about 250 lines of template, and about 400 lines of tests. Small compared with Qwen3.8.

---

## 12. Files touched (summary)

| Phase | Files |
|---|---|
| 0 | none (cached files in `.cache/qwen4/`, notes in this file) |
| 1 | `src/llama-vocab.cpp`, `src/models/qwen4exp.cpp`, `tests/test-vocab-qwen4.cpp` (new), `tests/CMakeLists.txt`, `tests/test-llama-archs.cpp`, `tests/test-backend-ops.cpp` |
| 2 | `models/templates/Qwen4-35B-A3B.jinja` (new), `common/parsers/qwen3-coder.cpp`, `tools/server/server-common.cpp`, `tests/test-chat.cpp` |
| 3 | `conversion/{__init__.py,qwen4exp.py}`, `gguf-py/gguf/constants.py`, `tests/test_conversion_qwen4exp.py`, maybe `convert_hf_to_gguf_update.py` / `conversion/base.py` |
| 4 | `tests/test-llama-archs.cpp`, `tests/test-mtmd-impl.cpp` (D9) |
| 5 | `README.md`, `docs/longhaul.md`, `docs/multimodal.md`, `docs/function-calling.md`, `docs/speculative.md`, `tools/server/README.md`, this file |
| D6 (13.6) | `src/models/qwen4exp.cpp`, `src/llama-arch.cpp`, `tests/test-llama-archs.cpp`, `tests/test-backend-ops.cpp`, this file |

No change was needed in `convert_hf_to_gguf_update.py` or `conversion/base.py` (the hash hits the existing `qwen35` entry).

---

## 13. Implementation notes (2026-12-04)

All phases are done and committed in `4ce3ae330`. D3, D4 and D6 use the recommended options (the questions were not answered). D6 was changed later on request (13.6).

### 13.1 Changes from the plan

- **Template (D8):** the file is the HF `tokenizer-compat/chat_template.jinja`, byte for byte. It is equal to the GGUF's `tokenizer.chat_template` (11670 bytes). Upstream's copy is different in one place only: where `{% generation %}` masks the prefilled `</think>`. The rendered text is the same. We keep the HF / GGUF copy because that is what runs.
- **Converter and transformers 5:** the real `tokenizer-compat/tokenizer_config.json` names `TokenizersBackend`, which exists only in transformers 5. With the pinned transformers 4.57.6, `AutoTokenizer` fails on the real files, so a real Qwen4 conversion needs a transformers 5 environment. Upstream pins 4.57.6 too. The tests use a tiny `PreTrainedTokenizerFast`, so they run with 4.57.6.
- **`--vocab-only` conversion** fails for `qwen4exp`, because `set_gguf_parameters` reads the PLE hash constants from the weights. This was already true for Qwen3.8. For Phase 0 step 3 we used a scratch copy of the config with `ple_layer_ids = []`. Not fixed.
- **`test_longhaul`:** the fixed "5 slots" case is below the minimum with 8 experts used. It is now `n_slots_mid = min(2*n_expert_used + 1, n_expert - 1)`, also in the two-GPU cases.
- **`qwen4exp` is MoE-optional in `test-llama-archs`** (`moe_implemented`, removed from `moe_mandatory`). So the dense variant also runs in `test_backends`, the save / load checks and `--kv-shift`. `--kv-shift` gives SKIP for both variants, as before (the arch has no shift).
- **Dense and LongHaul (5.2):** a dense file gets no LongHaul tensors (`llama_model_has_longhaul` is false), so the context makes no cache. A new `test_qwen4exp` case checks this, and checks that the dense logits with `-lhc 512M` are equal to those with no cache.
- **D9:** `test_qwen3vl_encode_wide_proj` in `tests/test-mtmd-impl.cpp` now runs projection dims 2560 and 2048.
- **Server docs:** `tools/server/README.md` says that `reasoning_effort` `off` also turns thinking off.

### 13.2 Phase 0 results

- Template bytes: see 13.1.
- The chkhsh of the Qwen4 tokenizer (and of the Qwen3.8 one) is `d30d75d9...`, the existing `qwen35` entry. The `ignore_merges` check gives `qwen4`.
- Tokenizer parity: `test-tokenizer-0` with a vocab-only GGUF (`pre = qwen4`, eos 248046, pad 248044) is equal to tiktoken on 74 strings, including NFD input and Hangul jamo. HF `tokenizers` is different from tiktoken only where the text has the literal text of an added token (expected).
- The tensor names of all four quants are equal to the existing `GGUF_NAMES` fixture.

### 13.3 Phase 4 numbers

Computed with a script that does the same split as `src/llama-moe-cache.cpp` (one Metal device, alignment 32). The script gives the published Qwen3.8 Q8_0 numbers in `docs/longhaul.md` exactly (smallest cache 55 MiB; 101 / 204 / 410 / 821 slots).

| Cache | Q4_K_M: slots per group | Q4_K_M: max ubatch | Q6_K | Q8_0 | BF16 |
|---|---|---|---|---|---|
| 512M | 139 / 139 | 17 | 207, 25 | 159, 19 | 84, 10 |
| 1G | 280 / 280 | any | 415, any | 320, any | 169, 21 |
| 2G | 562 / 562 | any | 831, any | 641, any | 340, any |
| 4G | 1126 / 1126 | any | 1663, any | 1284, any | 681, any |

The two Q4_K_M groups (down Q6_K in layers 0-4, 7, 10, ..., 31, 34-39; down Q4_K in the others) both have 20 layers, so they get the same slots.

### 13.4 Tests run

- `test-vocab-qwen4`: all checks pass.
- `test-llama-archs -a qwen4exp`: all OK on MTL0 (dense and MoE CPU vs Metal about 2e-7, all LongHaul variants including the real ratios with 8 used and 2 groups, real ratios steps NMSE 6.6e-14, the dense case above).
- `test-backend-ops` (MTL0): the 13 new cases pass.
- `test-chat`: all pass. Each new Qwen4 test function was broken on purpose once and failed.
- `test-mtmd-impl`: all pass (2048: CPU vs MTL0 max diff 0.0021).
- `test-llama-archs` (all archs): exit 0, no FAIL. The `n_slots_mid` change touches every arch's LongHaul cases.
- Full `ctest`: 61 of 68 pass. The 7 failures are not caused by this work: `test-tokenizer-0-qwen35` (the vocab file is gitignored in worktrees), the 4 Python tests (system python3 has no torch; they pass in the venv, see the next item), `test-llama-context` (the known `GGML_SCHED_DEBUG_REALLOC` abort) and `test-llama-archs-rpc` (two inkling2 "KV remote RPC" cases; a clean build of `8b926f5` in a scratch worktree fails in the same way, with the same numbers).
- Python: `test_conversion_qwen4exp.py` (18 tests, the two new converter methods are mutation-checked), `test_conversion_qwen35.py`, `test_conversion_fp8.py`, `test_kv_cache_scales.py` and the gguf-py tests pass. flake8 and ty are clean on the touched files.

### 13.5 Follow-ups

- Compare a few tokens with the HF reference when a real run is allowed (11, first item).
- MTP drafting (D4). Done, see [MTP_PLAN.md](MTP_PLAN.md).
- Make `--vocab-only` work for `qwen4exp` (skip the PLE constants when there are no weights).
- Document or relax the transformers 5 need for real Qwen4 conversions.

### 13.6 PLE conv port (D6 changed, 2026-12-04)

Upstream `7dca4a8da` "qwen4exp : simplify the PLE conv graph" is ported. Not committed.

- **Graph:** `build_ple` does the depthwise conv with one `ggml_im2col` (each channel is one 1D input, dilation = n-gram size) and one batched `ggml_mul_mat` against the `[kern, 1, hc_dim]` kernel. Before, it used kern passes of view + transpose copy + kernel column copy + cast + mul + add. The `ggml_cont` before the final reshape is also gone (the tensor is contiguous after the permute copy).
- **Load:** `ple_conv1d` loads as `[kern, 1, hc_dim]` with `TENSOR_ALLOW_RESHAPE`. Files keep `[kern, hc_dim]`, so the converter and the GGUFs do not change. The BF16 kernel goes to the matmul as is, with no cast.
- **Buffer type:** the `LLM_TENSOR_PLE_CONV1D` op in `src/llama-arch.cpp` is `GGML_OP_MUL_MAT` (was `GGML_OP_SSM_CONV`), so the loader puts the kernel where the device supports that matmul. `qwen4exp` does not support `-sm tensor`, so the op affects only the buffer choice.
- **Difference from upstream:** the same code, with comments that tell the layouts. Upstream keeps the old "sum of shifted copies" comment.

Checks (no real model run):

- **Old vs new, one-off.** A scratch harness loaded the tiny `qwen4exp` models (MoE, dense, and copies with a 2D BF16 or F16 kernel, as in the real files) with the old and the new `libllama`. It compared the logits of 128 tokens in 6 batch layouts: one ubatch, ubatch 7, one token at a time, replay (`n_rs_seq = 2`) with ubatch 7 and per token, and two sequences in ubatches of 16.
  - CPU, F32 and F16 kernels: equal (difference 0).
  - Metal, all kernel types: NMSE at most 6e-15.
  - CPU, BF16 kernel: NMSE 4.2e-9. The CPU BF16 matmul rounds the activations to BF16, and the old code multiplied in F32.
- **`test-llama-archs -a qwen4exp`:** two new cases load the model from a file with the kernel in the converter layout `[kern, hc_dim]`, in F32 (NMSE 0) and BF16 (NMSE 5.7e-8 on MTL0, 2.2e-8 on CPU). They fail ("failed to create llama model") when `TENSOR_ALLOW_RESHAPE` is removed. All other cases stay OK on MTL0 and CPU.
- **`test-backend-ops` (MTL0):** new cases with the real shapes (8192 channels, kernel 4, dilation 3, 9 history tokens): `IM2COL` for 1, 64 and 512 tokens and for 2 sequences of 16, and the `[4, 1]` per-channel `MUL_MAT` in BF16, F16 and F32. All pass, as does the full `MUL_MAT` set.
- **`test-llama-context`** on the `qwen4exp` models: 2 of 2 pass. With `GGML_SCHED_DEBUG_REALLOC=1` it still aborts in `case_multi_seq_split_replay`, the known failure from before.
- **Not checked:** speed (no real model). The math is checked against the old code, not against the HF reference.
