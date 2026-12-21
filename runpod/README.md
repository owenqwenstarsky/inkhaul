# InkHaul on Runpod serverless

A Runpod queue worker that runs `llama-server` (with LongHaul) and forwards jobs to it. The model comes from a Runpod cached model, so workers never download it. Every server option is an endpoint environment variable. Design and open items: [RUNPOD_PLAN.md](../RUNPOD_PLAN.md).

## 1. Image

`.github/workflows/runpod-image.yml` builds `runpod/Dockerfile` and pushes `ghcr.io/owenqwenstarsky/inkhaul-runpod:latest` (on `master`) and `:sha-<commit>` (every build). Run it by hand from the Actions tab (it also builds from other branches, tagged by commit only). The first push creates the package as private: in GitHub, open the package, Package settings, and set the visibility to public, so Runpod can pull it without credentials.

Build options (workflow inputs or `--build-arg`):

| Arg | Default | Meaning |
|---|---|---|
| `CUDA_ARCHS` | `86-real;89-real;120a-real` | RTX 3090 / A5000 / A40, RTX 4090 / L4 / L40S, RTX 5090. Add `80-real` for A100, `90-real` for H100. |
| `FA_QUANTS` | same-type pairs, `q8_0` K with 4/5-bit V, `f16` K with `q8_0` / `q4_0` V | CUDA flash attention K-V pairs. A pair that is not built runs on the CPU. `all` builds every pair (much longer build). |

The image is CUDA 12.8: limit the endpoint to CUDA 12.8 or newer (driver 570+).

## 2. Model repo

Runpod caches a whole HF repo, so a repo with ten quants would cache all ten. Make a repo with only the files one endpoint needs:

```sh
pip install huggingface_hub
export HF_TOKEN=...   # write token
python3 runpod/make_slim_repo.py --src ggml-org/Qwen4-35B-A3B-GGUF \
    --include "*Q4_K_M-*" --include "mmproj-*" --include "mtp-*Q8_0*" \
    --dst <you>/Qwen4-35B-A3B-Q4_K_M-inkhaul
```

`--dry-run` lists the files first. It downloads one file at a time and deletes it after the upload, so it needs free disk for the largest file only. For big models run it on a cloud machine with a fast link, a laptop takes hours. It refuses incomplete split sets, and it is safe to run again (files already in the target are skipped). Add `--private` for a private repo (then set an HF token on the endpoint).

## 3. Endpoint

In the Runpod console: Serverless, New Endpoint, Docker image.

- Image: `ghcr.io/owenqwenstarsky/inkhaul-runpod:latest` (better: a `:sha-...` tag, so a new build does not change running endpoints).
- Endpoint type: **Queue**.
- Model (cached model): the slim repo, for example `<you>/Qwen4-35B-A3B-Q4_K_M-inkhaul`. Setting only an env var does not cache it, the Model field does.
- GPU: 24 GB or 32 GB pools. CUDA version: 12.8 and newer.
- Environment variables: paste a file from [presets/](presets/) and adjust.
- Container disk: 10 GB, or the model size plus 10 GB with `INKHAUL_LOCAL_COPY=1`.
- Execution timeout: long enough for your longest generation (LongHaul with many misses can be slow).
- Idle timeout and FlashBoot: a worker loads the resident weights at start (a few GB, not the whole model), and the LongHaul cache starts empty. A longer idle timeout keeps a warm cache.
- Keep the endpoint in few datacenters: each one downloads the model once before its first worker starts (not billed).

## 4. Settings

The worker passes `-m <model> --host 127.0.0.1 --port 8081` and nothing else, so all llama.cpp env vars work: a command-line flag would override its env var.

| Variable | Default | Meaning |
|---|---|---|
| `LLAMA_ARG_LONGHAUL_CACHE` | `512M` | `-lhc`, the expert cache in VRAM. The main setting: as large as VRAM allows. |
| `LLAMA_ARG_LONGHAUL_RAM` | | `-lhr`, `1` keeps all experts in pinned RAM, misses are uploaded from it instead of read from disk. The load fails if the pod's RAM (its memory limit) cannot hold all experts plus 4 GiB or 10%. See `docs/longhaul.md`. |
| `LLAMA_ARG_CTX_SIZE` | model's train context | `-c`. Set it, some models default to 1M. |
| `LLAMA_ARG_CACHE_TYPE_K`, `LLAMA_ARG_CACHE_TYPE_V` | `f16` | `-ctk`, `-ctv` |
| `LLAMA_ARG_CACHE_TYPE_K_SWA`, `LLAMA_ARG_CACHE_TYPE_V_SWA` | same as above | `-ctks`, `-ctvs` |
| `LLAMA_ARG_N_PARALLEL` | auto (4, unified KV) | `-np`. The worker takes this many jobs at once. |
| `LLAMA_ARG_KV_UNIFIED` | on if `-np` is auto | `-kvu`, one KV buffer shared by all slots |
| `LLAMA_ARG_UBATCH`, `LLAMA_ARG_FLASH_ATTN`, `LLAMA_ARG_SPEC_TYPE`, ... | | any `llama-server --help` option with an env var |
| `LLAMA_LONGHAUL_IO_THREADS` | `4` | threads that read expert misses |
| `INKHAUL_SERVER_ARGS` | | more `llama-server` flags, for options without an env var |
| `INKHAUL_MODEL_FILE` | the only main GGUF | glob for the main file when the repo has several (`*Q4_K_M-*`). Split files: all parts are checked, the first is passed. |
| `INKHAUL_MMPROJ` | `auto` | `auto` (use `mmproj-*.gguf` if there is one), `none`, or a glob |
| `INKHAUL_DRAFT` | `none` | glob for an `mtp-*.gguf` draft (also set `LLAMA_ARG_SPEC_TYPE=draft-mtp`) |
| `INKHAUL_MODEL_REPO` | the only cached repo | `org/name`, when the cache holds more than one |
| `INKHAUL_MODEL_PATH` | | a GGUF file or a directory, instead of the HF cache (for example a network volume) |
| `INKHAUL_LOCAL_COPY` | `0` | `1` copies the model to the container disk before start (`INKHAUL_LOCAL_DIR`, default `/tmp/inkhaul-model`), for hosts where the cache mount is slow |
| `INKHAUL_CONCURRENCY` | the server's slots | jobs per worker |
| `INKHAUL_STARTUP_TIMEOUT` | `900` | seconds to wait for the server |
| `INKHAUL_REQUEST_TIMEOUT` | `3600` | seconds per request |
| `INKHAUL_MAX_RESTARTS` | `2` | server restarts after a crash, then the worker exits and Runpod replaces it |

`LLAMA_API_KEY` is not passed to the server: it only listens inside the container, and the Runpod API key protects the endpoint.

At start the worker logs the image revision, the resolved files and every `LLAMA_*` setting. The `llama-server` log (with the LongHaul stats) is in the same worker log.

## 5. Calling it

OpenAI SDK, through Runpod's OpenAI route. The model name is `LLAMA_ARG_ALIAS`:

```python
from openai import OpenAI

client = OpenAI(base_url=f"https://api.runpod.ai/v2/{ENDPOINT_ID}/openai/v1", api_key=RUNPOD_API_KEY)
for chunk in client.chat.completions.create(
    model="qwen4-35b-a3b", messages=[{"role": "user", "content": "Hello"}], stream=True,
):
    print(chunk.choices[0].delta.content or "", end="")
```

Plain jobs (`/run` + `/stream/<id>`, or `/runsync`). Job inputs:

```jsonc
{"input": {"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 200}}         // chat
{"input": {"prompt": "Once upon a time", "max_tokens": 200}}                                 // completions
{"input": {"openai_route": "/v1/chat/completions", "openai_input": {"messages": [...]}}}     // any OpenAI route
{"input": {"route": "/completion", "body": {"prompt": "...", "n_predict": 64}}}             // any llama-server route
{"input": {"route": "/slots"}}                                                               // GET without body
```

With `"stream": true` in the body, each stream chunk is one SSE event (`data: {...}\n\n`).

## 6. Diagnostics

Jobs that check the worker. They work even when the server did not start:

```sh
curl -s https://api.runpod.ai/v2/$ENDPOINT_ID/runsync -H "Authorization: Bearer $RUNPOD_API_KEY" \
    -H 'Content-Type: application/json' -d '{"input": {"inkhaul_diag": "all"}}' | jq
```

- `config`: resolved model files, the filesystem of the model mount and of the container disk, RAM and cgroup v2 memory counters, CPUs, the env (secrets hidden), server state.
- `gpu`: `nvidia-smi` and the pinned host-to-GPU copy speed.
- `io`: read speed of the model file with LongHaul's read pattern (8 MiB `pread`, page cache dropped, 1 / 4 / 8 threads, plus one sequential run), and of the container disk. Options in `inkhaul_diag_opts`: `threads`, `block_mib`, `seconds`, `max_gib`, `container_disk`, `scratch_gib`, `keep_cache` (skip `POSIX_FADV_RANDOM`/`DONTNEED` to match `LLAMA_LONGHAUL_KEEP_CACHE=1`).

The `io` numbers decide the settings: generated tokens per second are at most `random read MiB/s / MiB missed per token`. If the container disk reads much faster than the cache mount, set `INKHAUL_LOCAL_COPY=1`.

For prefill tuning on RTX 5090 / 32 GB cards, measure isolated single-request runs (`LLAMA_ARG_N_PARALLEL=1`, `INKHAUL_CONCURRENCY=1`) with `scripts/runpod_prefill_bench.py`, sweep `LLAMA_ARG_BATCH`/`LLAMA_ARG_UBATCH` (`512`, `1024`, `2048`) and `LLAMA_ARG_THREADS_BATCH`, and test opt-in RAM/CUDA controls (`LLAMA_LONGHAUL_KEEP_CACHE=1`, `LLAMA_LONGHAUL_ASYNC_UPLOAD=1|0`, `LLAMA_LONGHAUL_MMAP_READ=1` on stable RAM-backed files only).

## 7. Tests

```sh
pip install -r runpod/requirements.txt
python3 -m unittest discover -s runpod/tests -v
```

They need no GPU: a fake `llama-server` stands in for the real one. CI runs them before the image build.
