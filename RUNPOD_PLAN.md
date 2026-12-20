# Runpod serverless plan

Goal: host InkHaul's `llama-server` on Runpod serverless, on 24-32 GB NVIDIA cards, running large MoE models through LongHaul. The model is never downloaded by the worker at run time, and every server flag (KV cache types, LongHaul cache size, context, slots, ...) is set from the endpoint's environment variables without rebuilding the image.

Status: phases 0-3 are implemented in `runpod/` (worker, diagnostics, image, CI, slim-repo script, presets, docs) and tested without a GPU. Nothing is deployed yet: phase 0 measurements and phase 4 are run by you on Runpod. See section 9 for what changed during implementation.

Out of scope: TurboQuant on CUDA (`TURBOQUANT_PLAN.md` phase 4). It will be done later. The worker passes KV cache types through unchanged, so it needs no change when those kernels land.

References:
- Runpod cached models: https://docs.runpod.io/serverless/endpoints/model-caching
- Loading cached HF models in a worker: https://docs.runpod.io/serverless/development/huggingface-models
- Load balancing vs queue endpoints: https://docs.runpod.io/serverless/load-balancing/overview
- Runpod's own LLM worker (same subprocess + proxy pattern): https://github.com/runpod-workers/worker-vllm

---

## 1. Decisions

| # | Decision | Why |
|---|---|---|
| R1 | **Queue-based endpoint**, Python `runpod` handler in front of `llama-server`. | No 5.5 min per-request cap (load balancer endpoints have one, and slow LongHaul generations on big models can pass it). Jobs are queued and retried instead of dropped. Runpod's OpenAI route (`https://api.runpod.ai/v2/<id>/openai/v1/...`) works with queue endpoints, as in worker-vllm. |
| R2 | **Model files come from Runpod cached models**, pointed at a **slim HF repo** that holds only the files one deployment needs (main GGUF or its split files, and optional `mmproj-*.gguf` / `mtp-*.gguf`). | Cached models are Runpod's recommended way to avoid downloads: the model sits on the host, workers are placed on hosts that already have it, and download time is not billed. A cache entry is a whole repo (no file selection yet), so an upstream GGUF repo would pull every quant. One cached model per endpoint, so one slim repo per endpoint. |
| R3 | **No model in the image, no network volume, no `-hf`.** The worker passes a local path with `-m` and runs with `HF_HUB_OFFLINE=1`. | Big images make cold starts slow and need a rebuild per model. A network volume ties the endpoint to one datacenter and is likely slow for LongHaul, which reads experts from the file on every cache miss. `-hf` would download at run time. |
| R4 | **Server flags are set with llama.cpp's own `LLAMA_ARG_*` env vars**, passed through to `llama-server` unchanged. The handler only puts `-m`, `--host 127.0.0.1` and `--port` on the command line. Flags without an env var go in `INKHAUL_SERVER_ARGS`. | `-ctk`, `-ctv`, `-ctks`, `-ctvs`, `-lhc`, `-c`, `-np`, `-ub`, `-fa`, `--alias`, `--spec-type`, `-md` already have env vars (`common/arg.cpp`). A CLI argument overrides its env var, so keeping the command line minimal means env vars are never silently ignored. No new config format to learn or maintain. |
| R5 | `llama-server` starts **once per worker, at import time, before `runpod.serverless.start`**. The worker joins the pool only after `/health` returns 200. | Model load happens once per worker, not per job. `llama-server` answers 503 while loading, so polling `/health` before starting the Runpod loop is the clean readiness signal. |
| R6 | One worker serves **`LLAMA_ARG_N_PARALLEL` jobs at once** (`concurrency_modifier`). Default 1. | One context, one LongHaul cache, `-np` slots. Runpod sends more jobs to a worker only when it has a free slot. |
| R7 | If `llama-server` exits, the jobs in flight get an error and the worker restarts it (`INKHAUL_MAX_RESTARTS`, default 2). After that the worker process exits and Runpod replaces it. | A streaming (generator) handler cannot set `refresh_worker` per job in the `runpod` SDK, only a plain handler can. A restart is fast because LongHaul loads only the resident weights. |
| R8 | **Image built by GitHub Actions and pushed to GHCR** (`ghcr.io/owenqwenstarsky/inkhaul-runpod`), tagged with the git SHA and `latest`. | No Docker on the dev machine. Actions gives a controlled build with a layer cache for the long CUDA compile. A private package needs registry credentials in Runpod. |
| R9 | **CUDA 12.8.1 base, `CMAKE_CUDA_ARCHITECTURES=86;89;120`** (RTX 3090 / A5000 / A40, RTX 4090 / L4 / L40S, RTX 5090). Endpoint restricted to hosts with CUDA >= 12.8. | Covers the 24-32 GB cards Runpod sells. 12.8 is the first toolkit with sm_120. Fewer archs give a faster build and a smaller image than the default list. |
| R10 | **`GGML_CUDA_FA_QUANTS` set to a curated list** (build arg `FA_QUANTS`): all same-type pairs, `q8_0` K with `q4_0`/`q4_1`/`q5_0`/`q5_1` V, `f16` K with `q8_0`/`q4_0` V. `all` is one build arg away. | The default build has only 5 pairs, so other `-ctk`/`-ctv` mixes would run attention on the CPU. `all` is 64 pairs x 3 archs, which risks the 6 h Actions limit. |
| R11 | **The storage speed of the cached-model mount is measured first (phase 0)**, before the rest is built on it. | Runpod does not document what disk backs `/runpod-volume/huggingface-cache`. LongHaul tokens per second are bound by `disk read speed / bytes missed per token`, so this number decides whether R2 holds. |
| R12 | Worker code lives in **`runpod/`**, one directory, not mixed into `tools/` or `.devops/`. **One image** serves the phase 0 probe and inference: diagnostics are jobs of the normal worker and work even when the server fails to start. | Easy to find and to keep out of the upstream-style tree. No second image to build and keep in sync. |
| R13 | Commits follow AGENTS.md: you write or approve every commit (`Assisted-by:` trailer), nothing is pushed without your approval. | AGENTS.md rule, same as the other plans. |

---

## 2. Facts that shape the design

- LongHaul keeps routed experts in the GGUF and reads misses with `pread` (4 I/O threads, 8 MiB staging each, pinned host memory on CUDA, `POSIX_FADV_DONTNEED` so the page cache keeps no copy). Only the resident weights (a few GB) are loaded at start, so **a cold start is short even for 200B+ models**, but every miss is a disk read.
- `llama-server` `/health` returns 503 `Loading model` until ready (`tools/server/server-http.cpp:404`).
- Cached model path: `/runpod-volume/huggingface-cache/hub/models--<org>--<name>/snapshots/<hash>/`, with the hash in `refs/main`. The revision is pinned when the endpoint's Model field is set.
- The cache mount and a network volume both use `/runpod-volume`. An endpoint cannot have both.
- LongHaul knobs that are env vars of the process, not flags: `LLAMA_LONGHAUL_IO_THREADS`, `LLAMA_LONGHAUL_PREFETCH` (Mac only today). They reach `llama-server` through the same env passthrough.

---

## 3. Configuration surface

All set as endpoint (or template) env vars.

| Variable | Default | Meaning |
|---|---|---|
| `INKHAUL_MODEL_REPO` | the only repo in the HF cache dir | `org/name` of the cached model. Needed only if the cache holds more than one repo. |
| `INKHAUL_MODEL_FILE` | the only main GGUF in the snapshot | Glob inside the snapshot (for example `*Q4_K_M*.gguf`). For split files the worker picks `-00001-of-`. Files named `mmproj-*` and `mtp-*` are never picked as the main model. |
| `INKHAUL_MODEL_PATH` | unset | Absolute path. Skips the cache lookup (local tests, or a network volume fallback). |
| `INKHAUL_MMPROJ` | `auto` | `auto` uses `mmproj-*.gguf` if present, `none` disables it, else a glob. Sets `LLAMA_ARG_MMPROJ`. |
| `INKHAUL_DRAFT` | `none` | Glob for an `mtp-*.gguf` draft. Sets `LLAMA_ARG_SPEC_DRAFT_MODEL`. `LLAMA_ARG_SPEC_TYPE=draft-mtp` is set by you. |
| `INKHAUL_SERVER_ARGS` | empty | Extra `llama-server` args, split with `shlex`. Escape hatch for flags with no env var. |
| `INKHAUL_STARTUP_TIMEOUT` | `900` | Seconds to wait for `/health` 200 before the worker fails. |
| `INKHAUL_REQUEST_TIMEOUT` | `3600` | Seconds per proxied request. |
| `LLAMA_ARG_*` | llama.cpp defaults | Passed through: `LLAMA_ARG_CACHE_TYPE_K`, `LLAMA_ARG_CACHE_TYPE_V`, `LLAMA_ARG_CACHE_TYPE_K_SWA`, `LLAMA_ARG_CACHE_TYPE_V_SWA`, `LLAMA_ARG_LONGHAUL_CACHE`, `LLAMA_ARG_CTX_SIZE`, `LLAMA_ARG_N_PARALLEL`, `LLAMA_ARG_UBATCH`, `LLAMA_ARG_FLASH_ATTN`, `LLAMA_ARG_KV_UNIFIED`, `LLAMA_ARG_ALIAS`, ... |

Example, Qwen4-35B-A3B on a 24 GB card:

```
INKHAUL_MODEL_FILE=*Q4_K_M*.gguf
LLAMA_ARG_LONGHAUL_CACHE=12G
LLAMA_ARG_CTX_SIZE=65536
LLAMA_ARG_CACHE_TYPE_K=q8_0
LLAMA_ARG_CACHE_TYPE_V=q8_0
LLAMA_ARG_N_PARALLEL=2
LLAMA_ARG_ALIAS=qwen4-35b-a3b
```

The worker logs the resolved files and the full effective config (flags plus `LLAMA_ARG_*`) at start, so a wrong setting shows in the worker log.

---

## 4. Request handling

Job input forms, same as worker-vllm, so the OpenAI clients and Runpod's OpenAI route work unchanged:

1. `{"openai_route": "/v1/chat/completions", "openai_input": {...}}`: what Runpod sends for `.../openai/v1/...` calls. POST to that route.
2. `{"openai_route": "/v1/models"}` with no body: GET.
3. `{"route": "/completion", "method": "POST", "body": {...}}`: any `llama-server` route (native `/completion`, `/tokenize`, `/props`, ...).
4. `{"messages": [...], ...}` or `{"prompt": "...", ...}`: shorthand for chat or completions.
5. `{"inkhaul_diag": "io" | "gpu" | "config"}`: diagnostics (phase 0), returns JSON.

- `"stream": true` in the body: the handler is an async generator that yields SSE chunks as they arrive (incremental UTF-8 decode). `return_aggregate_stream=True` so `/runsync` also gets the full output.
- Bodies without `"model"` get `LLAMA_ARG_ALIAS` (or the file name).
- HTTP errors from `llama-server` come back as OpenAI-style `{"error": {...}}`.
- `llama-server` stdout/stderr go to the worker log, including the LongHaul stats lines.

---

## 5. Phases

### Phase 0 - probe the cached-model storage (go/no-go for R2)

1. Make a slim test repo with one mid-size LongHaul model (for example Qwen4-35B-A3B Q4_K_M, about 20 GB).
2. The normal worker image, with the `inkhaul_diag` jobs (`runpod/diag.py`, Python only, no `fio`):
   - `config`: mount table for `/runpod-volume`, filesystem type, read-only or not, snapshot listing, sizes.
   - `io`: sequential read speed and random 8 MiB `pread` speed with 1, 4 and 8 threads on the model file, with the page cache dropped (`POSIX_FADV_DONTNEED`) as LongHaul does. Same shape as LongHaul misses.
   - `gpu`: `nvidia-smi`, driver and CUDA versions, PCIe link width and speed.
3. Run on a 24 GB pool and a 32 GB pool, in two datacenters, and on a host where the model was not cached yet.
4. Write the results into section 7.

Go: random 8 MiB reads at least about 1.5 GB/s with 4 threads (local-NVMe class). Then R2 stands.
No-go: set `INKHAUL_LOCAL_COPY=1` (already implemented): the worker copies the GGUF to the container disk at start and logs the copy speed. `io` also measures the container disk, so one diag job shows whether that helps. Baking the model into the image stays the last resort.

### Phase 1 - image and CI

- `runpod/Dockerfile`: build stage from `.devops/cuda.Dockerfile` (CUDA 12.8.1 devel, `-DGGML_CUDA=ON -DGGML_NATIVE=OFF -DCMAKE_CUDA_ARCHITECTURES="86;89;120" -DGGML_CUDA_FA_ALL_QUANTS=ON -DLLAMA_BUILD_TESTS=OFF`, target `llama-server` only, no web UI stage). Runtime stage on CUDA 12.8.1 runtime with `python3`, the worker's pinned requirements, `llama-server` + its `.so` files, and `runpod/handler.py`. `CMD ["python3", "-u", "/app/handler.py"]`.
- `.github/workflows/runpod-image.yml`: on push to `master` touching `src/`, `ggml/`, `common/`, `tools/server/`, `runpod/` (and manual dispatch). Buildx with the GHA layer cache, push `:sha-<short>` and `:latest` to GHCR. Fail the job if the image is over a size limit (start at 6 GB).
- Check: build time fits the runner limit with `FA_ALL_QUANTS` (if not, drop to a list of the pairs we actually use with `GGML_CUDA_FA_QUANTS`).

### Phase 2 - handler

- `runpod/handler.py` (one file, stdlib + `runpod` + `aiohttp`):
  - model resolution (section 3), with clear startup errors ("no GGUF matches `*Q5*` in <snapshot>, found: ...").
  - start `llama-server`, stream its log, wait for `/health`, then `runpod.serverless.start({"handler": ..., "concurrency_modifier": ..., "return_aggregate_stream": True})`.
  - proxy (section 4), R7 on a dead server.
- `runpod/test_handler.py`: tests that run on the dev machine with no GPU: model resolution against fake snapshot trees (single file, split files, mmproj/mtp, several quants plus a glob, empty cache), the input normalization, and the proxy and streaming against a stub HTTP server. Runs in CI next to the image build.
- An end-to-end test starts `handler.py --rp_serve_api` (the SDK's local API server) and calls `/runsync`. The SDK's `--test_input` mode cannot run generator handlers, so it is not used.

### Phase 3 - slim repos, presets, docs

- `runpod/make_slim_repo.py`: `--src org/name --include "*Q4_K_M*" --include "mmproj-*" --dst you/name-q4km`. Uses `huggingface_hub`: lists the files, downloads only the matches, creates the target repo (private by default), uploads them, and writes a short README with the source repo and revision. Downloading needs local disk, so for 100+ GB models run it on a cheap cloud CPU box near HF, not on a laptop.
- `runpod/presets/*.env`: tested env sets per model and card size (24 GB, 32 GB), with the LongHaul cache size, context and KV types from `docs/longhaul.md` sizing and from phase 4 measurements.
- `runpod/README.md`: create the slim repo, create the endpoint (image, Model field = slim repo, HF token for private repos, GHCR credentials, GPU pools, CUDA >= 12.8, execution timeout, idle timeout, FlashBoot), env vars, how to call it (Runpod OpenAI route with the OpenAI SDK, `/run` + `/stream`, `/runsync`), how to read the LongHaul stats in the worker log.

### Phase 4 - deploy and measure (run by you, with me reading the logs)

For each preset: cold start time (first job delay), load time, tokens per second for prompt and generation at 1 and N parallel slots, LongHaul hit rate and read MiB/s, VRAM use. Results go into section 7 and the presets are adjusted.

---

## 6. Risks and open items

- **Storage speed is unknown** until phase 0 (R11). Everything after depends on it.
- **Cached models are best effort.** If no host with the model is free, the worker waits for the download (not billed, but added to the first job's delay). With big models, keep `min workers >= 1` or accept slow first starts after scale-to-zero.
- **First cache in each datacenter** takes as long as the full download. Limit the endpoint to a few datacenters so the cache stays warm.
- **Page cache vs `POSIX_FADV_DONTNEED`.** Serverless hosts may have a lot of RAM. A mode that lets the page cache keep the experts could turn disk misses into RAM copies. That is a LongHaul change, not part of this plan. Decide after phase 4 numbers.
- **Inkling 2 on CUDA** builds a dense relative-bias mask (about 9 GiB at `-c 131072 -ub 512`, `docs/longhaul.md:216`). Its presets need a small `-ub`.
- **Revision pinning.** The slim repo revision is fixed when the Model field is set. Updating the model means updating the field.
- **Runpod OpenAI route details** (which job input keys it sends, stream format) come from worker-vllm, not from a spec. Check with a real call in phase 2 and log the raw input of the first job.
- **GHCR private image** needs a Runpod registry credential with a token that has `read:packages`.

---

## 7. Measurements

(empty until phase 0)

---

## 8. Files

| File | What | Phase |
|---|---|---|
| `runpod/Dockerfile` | CUDA build + runtime image | 1 |
| `.github/workflows/runpod-image.yml` | test, build, push to GHCR | 1 |
| `runpod/handler.py` | worker: job input forms, proxy, streaming, startup | 2 |
| `runpod/resolve.py` | find the model files in the HF cache | 2 |
| `runpod/server.py` | start, watch and restart `llama-server`, local copy | 2 |
| `runpod/diag.py` | `config`, `gpu`, `io` diagnostics | 0 |
| `runpod/requirements.txt` | pinned `runpod`, `aiohttp` | 1 |
| `runpod/tests/test_worker.py`, `runpod/tests/fake_llama_server.py` | tests without GPU, SDK end-to-end test | 2 |
| `ty.toml` | ignore worker-only imports in the repo type check | 1 |
| `runpod/make_slim_repo.py` | build a one-quant HF repo for the cache | 0 (manual), 3 |
| `runpod/presets/*.env` | tested configs per model and card | 3, 4 |
| `runpod/README.md` | deployment guide | 3 |

---

## 9. Changes during implementation

- R7: restart instead of `refresh_worker` (SDK limit for generator handlers).
- R10: curated FA pair list instead of all quants (build time).
- R12: one image, diagnostics in the normal worker, no separate probe image or `fio`.
- `INKHAUL_LOCAL_COPY` (phase 0 fallback) is implemented up front, so a slow cache mount needs only an env change.
- The build stage copies the tree without `runpod/`, `.git` and `*.md`, so worker or doc changes do not rebuild `llama-server`. The server reports build number 0; the image revision is logged by the worker (`INKHAUL_IMAGE_REVISION`) and set as an OCI label.
- The image is built without the web UI and without OpenSSL (the worker never downloads, the UI is not reachable).
- `--test_input` of the SDK cannot run generator handlers; tests use `--rp_serve_api`.

Verified here (no GPU, no Docker): 17 worker tests (model resolution, input forms, streaming with a split multibyte char, restart after a crash, startup errors, diag `io`, SDK end-to-end), flake8 with `flake8-no-print`, `ty`, `actionlint`, `hadolint`, a CPU build of `llama-server` with the image's CMake options, and `make_slim_repo.py --dry-run` against `ggml-org/Qwen4-35B-A3B-GGUF`. Not verified: the CUDA image build (first run of the workflow) and everything on Runpod.
