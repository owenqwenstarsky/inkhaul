# MTP drafting for qwen4exp: plan

Goal: `--spec-type draft-mtp --model-draft mtp-Qwen4-35B-A3B-*.gguf` works with a `qwen4exp` target (Qwen4-35B-A3B, Qwen3.8-Flash-Next), on LongHaul.

Constraints: no real model is run. All checks are code-level tests on random tiny models (CPU and Metal). Commits need approval (AGENTS.md).

Status: done (2026-12-05), not committed. No real model was run.

## 1. Facts

- The fork removed MTP in `3453f63ab` (2026-11-24). The parent tree has a working MTP path for `qwen4exp` (graph, loader, memory, driver). This plan restores that path, reduced to what `qwen4exp` with a separate MTP file needs.
- What is still at HEAD: `llama_set_embeddings_nextn`, `llama_get_embeddings_nextn[_ith]`, the `embd_nextn` host buffer and its copy in decode, `t_h_nextn` in the graph result, `crop_before_nextn` / `crop_after_nextn`, `LLM_TENSOR_NEXTN_*`, `hparams.n_layer_nextn`, the `ctx_type` field (DEFAULT only), the speculative framework (`process`, `draft`, `accept`, `get_state`, `set_state`) and its server hooks.
- MTP file (`mtp-Qwen4-35B-A3B-Q8_0.gguf`, unsloth, 2.0 GB): arch `qwen4exp`, `block_count = 41`, `nextn_predict_layers = 1`, no `ple.*` keys. Tensors: `token_embd`, `output`, and `blk.40.*`: a full-attention QSA layer (gated `attn_q`, `attn_k`, `attn_v`, `attn_output`, q/k norms, indexer), MoE (256 experts, separate gate / up / down, shared expert), HC mixers (`hc_*_down_inject` merged), and `nextn.{eh_proj, enorm, hnorm, hc_head_norm, hc_head_down, hc_head_up}`.
- The ggml-org main files have 40 layers and no MTP block. MTP comes only as `mtp-*.gguf`.
- Hidden state passed from target to draft: the hc-wide residual after the last trunk layer, before the final HC head mixer, `hc * n_embd` = 8192 floats per token.

## 2. Decisions

| # | Decision | Why |
|---|---|---|
| M1 | `qwen4exp` only. Qwen 3.5 / 3.6 (`qwen35`, `qwen35moe`) and `bailingmoe3` MTP stay removed. | The request is Qwen4. The others need their own graphs and memory types. |
| M2 | The draft is a separate MTP-only file loaded with `-md`. No MTP context on the target model. A main file that has the MTP block loads and skips it, as now. No `load_mtp` model parameter: the loader loads the MTP block when the file has no trunk. | The MTP block ships only as `mtp-*.gguf`. |
| M3 | Hidden rows go through host memory (`llama_get_embeddings_nextn` -> `llama_batch_ext_set_embd_state`). The device-row path of the old code is not restored. | 32 KiB per token is small next to a LongHaul token. Less code to test. |
| M4 | One MTP head (`n_layer_nextn == 1`), drafted autoregressively up to `--spec-draft-n-max`. No chained heads, no shared memory mode. | The file has one head. |
| M5 | The MTP block's experts use LongHaul, with the draft context's own cache (`-lhc`). The cache never takes more slots than the draft has experts (816 MiB for Q8_0). | The fork keeps MoE experts on disk. A draft model already gets its own cache. |
| M6 | `--spec-type draft-mtp` must be given. A default context on an MTP-only file fails with a clear message. No `-hf` download of the `mtp-*` sidecar. | Fewer argument-parser changes. The model card command already names the type. |
| M7 | The target keeps `n_rs_seq = n_max` for draft-mtp (recurrent rollback of rejected tokens), as for DSpark. | `qwen4exp` has recurrent layers. |

## 3. Changes

As done (some names differ from the first draft of this plan):

- `include/llama.h`: `LLAMA_CONTEXT_TYPE_MTP`; `llama_get_context_type`; `llama_model_n_layer_nextn`; `llama_model_n_embd_nextn` (the width of a hidden state row, `hc * n_embd` for `qwen4exp`); `llama_batch_ext_set_embd_state`.
- `src/llama-hparams.{h,cpp}`: `n_embd_nextn()`. The embedding output width (`n_embd_out`) stays `n_embd`, so `--embeddings` does not change.
- `src/llama-batch.{h,cpp}`: per-entry state embedding, gathered into `ubatch.embd_state`. A batch has the state on all entries or on none. A batch without the state on an MTP context fails with an error (not an assert in the graph).
- `src/llama-graph.{h,cpp}`: `LLM_GRAPH_TYPE_DECODER_MTP`, `llm_graph_input_embd_h`, `build_inp_embd_state`, graph reuse key.
- `src/llama-context.cpp`: MTP context type -> MTP graph; NextN buffers sized by `n_embd_nextn()`; checks: an MTP context needs a `qwen4exp` model with the MTP block loaded, a default context on an MTP-only file fails with a message that names `--spec-type draft-mtp`.
- `src/llama-model.{h,cpp}`: `llama_layer::nextn_*`, `llama_model::nextn_only`, MTP memory filters for `qwen4exp` (the MTP context has only the attention and indexer cache of the MTP layer).
- `src/models/qwen4exp.cpp`, `src/models/models.h`: `t_h_nextn` export (the hc-wide residual before the head mixer), MTP tensors (loaded only when the file has no trunk, then with LongHaul experts), `graph_mtp`. A model made in memory is never taken for an MTP-only file.
- `common/common.{h,cpp}`: `COMMON_SPECULATIVE_TYPE_DRAFT_MTP`, `common_batch::set_embd_state`, zero state rows for the probe decode of `common_context_can_seq_rm` on an MTP context, `need_n_rs_seq`, MTP context type for the draft in `common_fit_apply`.
- `common/speculative.cpp`: `common_speculative_impl_draft_mtp` (host rows, one head), name `draft-mtp`, MTP context type for the draft context. Checks at start: MTP context with one nextn layer, same arch and hidden state width as the target, compatible vocab. `draft-mtp` cannot be combined with `draft-simple`, `draft-dflash` or `draft-dspark` (they share the draft context).
- Docs: README, `docs/speculative.md` (new MTP section, type table, help text), `docs/longhaul.md`, `tools/server/README.md`, `tools/cli/README.md`, `QWEN4_PLAN.md` (D4 superseded). The `--spec-type` help text comes from the type list, so `common/arg.cpp` has no change.

## 4. Tests

- `test-llama-archs` (`test_qwen4exp_mtp`): a tiny `qwen4exp` with an MTP block, written as a trunk file and an MTP-only file.
  - The target logits are the same with and without the MTP block in the file.
  - MTP context: CPU = Metal; one batch = chunked = token by token.
  - Greedy generation with draft-mtp gives the same tokens as without speculation (CPU and Metal), and some drafts are made and checked.
  - Errors: a default context on the MTP-only file, an MTP context on a model without the MTP block.

## 5. Results

`test-llama-archs -a qwen4exp` (seeds 1, 2, 3), tiny random `qwen4exp` with 2 trunk layers and an MTP block (16 experts on disk), CPU and Metal (MTL0, MTP experts in a 512 MiB LongHaul cache):

| Check | Result |
|---|---|
| Main file with the block vs. the trunk alone (CPU) | NMSE 0 |
| Errors: default context on the MTP file, MTP context on the main file and on an in-memory trunk, MTP batch without state, `draft-mtp` with a default draft context, `draft-mtp` with a `qwen35moe` target | all refused |
| MTP context, one batch vs. ubatch 16 / chunks of 5 / single tokens | CPU <= 3e-13, Metal <= 2.3e-7 (logits), Metal vs. CPU 2.3e-7 |
| Other state rows for the same tokens | logits NMSE about 1 (the state input is used) |
| Greedy generation with `draft-mtp` (n_max 3, 32 tokens), with and without backend sampling | same tokens as without drafts, 90-93 tokens drafted, CPU and Metal |
| Every draft token vs. the MTP block recomputed from the final sequence | 0 differ, also with forced acceptance of 1, 2, 3 tokens (accept() with n_accepted > 0) |
| One step on the draft context after a run vs. a catch-up in one batch | CPU <= 2e-13, Metal <= 2e-9 |
| Two sequences in one batch vs. each alone | same drafts |

Mutation checks of the driver (each made the test fail, then reverted): the catch-up pairs token k with row k instead of row k - 1 (catch-up NMSE 6e-6 on CPU, 8 checks fail); `accept()` ignores `n_accepted` (65 draft tokens differ); draft steps reuse the target row instead of the MTP row (52 differ).

The whole `test-llama-archs` passes (seed 1). `ctest`: the failures are the known ones (tokenizer vocab, Python dependencies, `test-llama-context` abort, `test-llama-archs-rpc` Inkling 2 KV) and `test-rpc-multi-server`, which passes when run alone (a port clash with `-j 6`).

The header of `mtp-Qwen4-35B-A3B-Q8_0.gguf` (read only, the model was not loaded) matches the loader: 32 tensors, the names and shapes of section 1, `recurrent_layers[40] = false`, `compress_ratios[40] = 4`, the tokenizer is in the file, no `ple.*` keys.

Not done:

- No real model was run, so the acceptance rate and the speed are not known. The MTP graph is the pre-removal fork graph with the new tensor fields; it was not compared with the HF reference.
- `draft-mtp` next to an n-gram type, and the server with several slots, are not tested end to end (the driver handles several sequences in one batch, see the table).
- No `mtp-*.gguf` of Qwen3.8-Flash-Next was checked.
