# DeepSeek-V4.1-Flash-1214 on LongHaul: plan

Goal: run [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (arch `deepseek41`) in this fork, text and vision, with its routed experts on disk behind the LongHaul cache, as the other models here run today. Both paths must work: converting the checkpoint with `convert_hf_to_gguf.py`, and loading the GGUF files already published for this architecture.

Constraints: the weights are not downloaded and the model is not run. All checks are code-level tests that run in memory (random tiny models, header checks, chat template vectors). Nothing is committed or pushed without your approval.

Status: see section 6.

---

## 1. Facts (checked 2026-12-25)

### 1.1 What is new in 1214

- The architecture is the same as DeepSeek-V4.1-Flash and DeepSeek-V4.1-Flash-1017. `config.json`, the tokenizer, `inference/model.py`, `engram.py`, `vision.py` and `convert.py` are byte-identical.
- What changed is the prompt side: `chat_template.jinja`, `encoding/encoding.py`, and a small tokenization change in `inference/image_processor.py` (control tokens in structured prompts are encoded apart from user text).
- So one implementation covers all three releases. The template needs its own check, because the handler must follow the 1214 version.

### 1.2 The model

- 40 layers, hidden 5120, vocab 129280, context 1048576.
- **Attention:** 64 heads, head dim 512 (64 with rope, 448 without), one KV head that all heads share. Q goes through a rank 1280 projection, the output through a grouped one (8 groups, rank 1024).
  - Every layer reads a raw window of the last 128 tokens.
  - `compress_ratios` = `[0, 0, 2 x18, 1 x20]` (plus 3 entries for DSpark). Layers with a ratio also read compressed rows of the whole history: one row per 2 tokens (ratio 2) or per token (ratio 1).
  - Compressed rows are shared. Only layers 2, 8, 14 and 20 write them, and the layers after each one read them.
  - An indexer (32 heads x 128) picks the best 512 rows per query. Only layers 2, 8, 14, 20, 24, 28, 32 and 36 compute that choice, the others reuse it. From layer 20 on, the choice is made inside a candidate set (2048 blocks of 8 rows) picked at layer 20.
  - Rope: base 1e4 without YaRN for the first two layers and base 160000 with YaRN (factor 16, original context 65536) for the others.
- **MoE:** 384 routed experts, 6 per token, 1 shared expert, 2304 wide, SwiGLU clamped at 10. Router: sqrt(softplus), selection bias, normalized weights times 1.5. Image tokens use a second selection bias (`bias_vl`).
- **Hyper-connections (mHC):** 4 residual streams, 20 Sinkhorn steps.
- **Engram** (hashed n-gram embeddings) at layers 1 and 14: 4-grams, 8 heads per n-gram, so 24 lookups of width 256 per layer and token. Image tokens are left out.
- **Vision:** 32-layer ViT (1024 wide, patch 14, 2D rope), 3x3 merge, an MLP to 5120, learned start, end and newline embeddings. At most 1024 tokens per image. Image spans use the normal causal masks in the reference code.

### 1.3 Published files (headers only, read with HTTP range requests)

- `general.architecture = deepseek41`, `tokenizer.ggml.pre = joyai-llm`, 1043 tensors. The mmproj has `clip.projector_type = deepseek41v`, 298 tensors.
- unsloth writes `embedding_length_out = 20480` (the 4 streams). The loader has to override it. The ISTA files do not have the key.

| File | Routed experts | Per expert | Engram tables | Everything else |
| --- | --- | --- | --- | --- |
| unsloth UD-Q4_K_XL | 269.0 GiB (MXFP4) | 17.93 MiB | 194.6 GiB (Q8_0) | 8.54 GiB |
| ISTA IQ1_S | 91.0 GiB (mixed) | about 6.06 MiB | 103.0 GiB (IQ4_NL) | 5.74 GiB |

- One token uses 40 x 6 = 240 experts. With nothing cached that is 4.2 GiB of reads for the first file and 1.4 GiB for the second.
- The Engram tables are far too big for RAM too, so they must also be read from disk by row.

### 1.4 What HEAD has and what is missing

The prune removed all of this model's code. The commit before it (`da38a274f`) has a complete implementation, and upstream has a few later fixes. HEAD has moved on since (cache rotation, new cache constructor, new tensor flags), so the code is ported, not copied back.

Already in HEAD: all ggml ops (`ggml_dsv4_hc_pre/post`, `ggml_lightning_indexer`, `ggml_top_k_mask`, `ggml_swiglu_clamp`), lazy row reads with prefetch, Engram hparams, `build_attn_mha`, and LongHaul for separate gate/up/down experts.

Missing: the arch, 7 metadata keys, 8 tensor types, the compressed KV cache, its graph inputs, the graph, the tokenizer entry, the converters, the vision graph, and the chat handler.

## 2. Decisions

| # | Question | Decision |
| --- | --- | --- |
| D1 | Which archs come back? | Only `deepseek41`. The V4 helpers it needs move into its own file. |
| D2 | KV cache | Port `llama_kv_cache_dsv4`, without the parts only V4 used (lightning index rows, ratio 4/128 slots, overlap compressor). File and class names stay, so upstream fixes still apply. |
| D3 | Routed experts | `TENSOR_LONGHAUL`, as every other model here. |
| D4 | Engram tables | Host, `TENSOR_READ_LAZY`, prefetched by row, as Hy4-flash. |
| D5 | Images | Causal, as in the reference. Text and image tokens never share a ubatch, so the right router bias is chosen per ubatch. |
| D6 | Quantized KV | `q8_0` and `f16`. TurboQuant types need rotated rows, which this cache does not store, so they fall back to `q8_0` with a warning. FP8 types are refused. |
| D7 | Chat | Port the handler for V4.1 only, on the current parser API, and check it against the reference encoder of the 1214 repo. Message keys outside the OpenAI format (`task`, `wo_eos`, `latest_reminder`, namespace objects) are not passed through. |

Not in scope: DSpark drafting (the 3 extra layers), `-sm tensor`, upstream's lossy prompt pruning for this model, context shift, and converting the Engram tables without downloading them.

## 3. Work

### Phase 1: metadata

- `src/llama-arch.{h,cpp}`: arch, keys, tensors, predicates (`hybrid` and `rs_rollback` true, `mixed_batch` false).
- `src/llama-hparams.h`, `src/llama-model.h`: hparams and layer fields.
- `src/llama-vocab.cpp`: `joyai-llm` pre-tokenizer.
- `src/llama-model-saver.cpp`, `src/llama-quant.cpp`: write the new keys, keep small mixing tensors unquantized.

### Phase 2: cache and graph

- `src/llama-kv-cache-dsv4.{h,cpp}`: the cache.
- `src/llama-graph.{h,cpp}`: masks, compressor inputs, `build_inp_dsv4`, the SwiGLU clamp.
- `src/models/deepseek41.cpp`, `src/models/models.h`: loader and graph.
- `src/models/mhc-base.cpp`: the hyper-connection helpers, moved out of `glm5-next.cpp` so that both models use them.
- `src/llama-model.cpp`, `src/llama-context.cpp`, `src/CMakeLists.txt`: factory, rope type, cache creation, context checks.

### Phase 3: conversion

- `gguf-py/gguf/{constants,gguf_writer,tensor_mapping}.py`, `conversion/deepseek41.py`, `conversion/__init__.py`, `conversion/base.py`.

### Phase 4: vision

- `tools/mtmd`: `deepseek41v` projector (loader, graph, preprocessing, start/end/newline embeddings).

### Phase 5: chat

- `common/parsers/deepseek.cpp`, `common/chat.cpp`, `models/templates/deepseek-ai-DeepSeek-V4.1-Flash-1214.jinja`.

- `common/jinja/value.cpp`: `join` keeps the marks that tell user text from template text. This template joins the parts of a message with it, and lost them.
- `common/jinja/caps.cpp`: the list of effort levels keeps its order when a template has aliases.

### Phase 6: docs

- `docs/longhaul.md`, `README.md`, `docs/multimodal.md`, `docs/function-calling.md`, `docs/development/HOWTO-add-model.md`.

## 4. Tests

On the CPU first. A Metal run needs your approval (an earlier one crashed the Mac), one short run at a time.

- `test-llama-archs`: a tiny random model with all layer kinds. Save/load roundtrip, batch splits, several sequences, state save/load, rollback, quantized KV, LongHaul against in-memory experts.
- A header check: every tensor name, shape and required key of the published files against the loader.
- `test-chat`: template output against the reference vectors, tool call and reasoning parsing.
- Python: converter tests on a tiny random checkpoint.
- mtmd: projector tests with random weights.
- `test-llama-context` on a tiny `deepseek41` file. The harness keeps the experts resident when `LLAMA_LONGHAUL_RESIDENT` is set, so it runs without a GPU.

## 5. Risks

- Output quality on the real weights is not checked, since the model is not run.
- CUDA is not tested here, and Metal only with tiny models.
- Speed depends on the SSD. The numbers in 1.3 are sizes, not measurements.

## 6. Status

Phases 1 to 6 are done. Nothing is committed. All checks used small random weights, on the CPU and, where noted, on Metal (Apple M5, 2026-12-25).

| Check | Result |
| --- | --- |
| Text graph against `inference/model.py`, 4 seeds, with and without an image span (F32 experts and KV, no flash attention) | logits NMSE 4e-12 to 1e-10, same top token at every position |
| Same with MXFP4 experts, the type of the unsloth UD-Q4_K_XL file | NMSE 0.09 to 0.27, see below |
| Vision against `vision.py` and `image_processor.py` | same resize for 300,013 sizes, same pixels for 10 images, embeddings NMSE about 1e-10 or less (1e-7 with flash attention) |
| Prompts against `encoding.py` | 5 of 5 vectors and 6,000 random conversations equal, with the HF, unsloth and ISTA templates |
| Parsed replies against `encoding.py` | all equal (2,597 and 2,577 replies, two seeds) |
| Tokenizer against `tokenizer.json` | 60,156 texts equal |
| Converter layout against the published GGUF headers | 1043 of 1043 text and 298 of 298 vision tensors equal |
| `test-llama-archs -a deepseek41`, 3 seeds | pass on the CPU; the LongHaul part needs a GPU |
| Same on Metal, seeds 1234 and 5 | pass. LongHaul against in-memory experts: NMSE 3e-8 to 5e-7 with caches from the minimum to 512 MiB. The image check first failed on seed 1234, because the shared test mixed text and image in one batch, which this arch refuses. The test now decodes them apart and passes on seed 5 |
| Metal against `inference/model.py`, through the LongHaul cache | every row and expert selected (2 seeds): NMSE 8e-6 to 2e-5 with F32 experts, 1e-5 to 4e-5 with MXFP4. With top-k (1 seed): 2e-2 and 4e-2, from flipped choices. A cache with 25 slots for 80 experts gives the same NMSE as one that holds all |
| `test-llama-context` on a tiny file | 18 of 18, on the CPU and on Metal |
| `test-chat`, `test-jinja`, `test-mtmd-impl`, `test-kv-cache`, converter tests | pass |
| Other archs in `test-llama-archs` | pass, except KV type checks of `hy_v4_flash` that fail the same way without these changes |

The MXFP4 difference comes from the CPU kernel, which rounds the input of each expert to Q8_0, not from the weights (bit-identical) or the graph:

- With the same rounding added to the reference, the NMSE falls to about 8e-5 (2 seeds), 8e-4 and 1e-2.
- With every row and expert selected, so that no top-k choice can flip, it is 1e-4 to 6e-3 against the plain reference and 2e-6 to 2e-5 against the rounded one.
- The tiny random model amplifies small errors: 0.1% noise on the expert inputs of the reference alone gives an NMSE of 0.03 to 0.13. Trained weights should be less sensitive, but that was not measured.

Flash attention keeps the KV in F16 and differs from the reference by an NMSE of 6e-4 to 2e-2 on the same models. The comparison uses 32 index heads, as the real model has. With the 4 heads of the test checkpoint many scores are exactly 0, and ties are broken in another order.

Upstream reports that were checked here:

- Wrong tokens after a cached prompt is reused (#30944, open upstream): not seen. A restored checkpoint gives bit-identical logits on the tiny model.
- Abort on CPUs with AMX (#32197): the input of the grouped output projection is made contiguous. Not run on such a CPU.
- FP8 checkpoints refused by the converter (#33508): covered by the converter tests.

Not checked:

- The real weights, so also the output quality and the speed.
- CUDA.
- The vision encoder on Metal.
- The other archs on Metal after these changes. `glm5-next` shares the moved hyper-connection code and was only rerun on the CPU.
