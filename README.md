# llama.cpp (Inkling 2 Mini, Qwen 3.5 / 3.6, Qwen3.8-Flash-Next, Qwen4-35B-A3B, Ling 2.0, Ling-3.2-air, Kolibri 1.1, Flint v1.1, GLM-5.3-Flash, Hy4-flash and DeepSeek-V4.1-Flash + LongHaul fork)

> [!NOTE]
> This is a fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) trimmed to run [Inkling 2 Mini](https://huggingface.co/AtomicChat/Inkling-2-Mini-GGUF) (arch `inkling2_loop`), Qwen 3.5 / 3.6 (archs `qwen35` and `qwen35moe`, text and images), [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) and [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (arch `qwen4exp`, text and images), Ling 2.0 / Ring 2.0 such as [Ling-flash-2.0](https://huggingface.co/inclusionAI/Ling-flash-2.0) and [Sarvam-30B](https://huggingface.co/sarvamai/sarvam-30b) (arch `bailingmoe2`), [Ling-3.2-air](https://huggingface.co/inclusionAI/Ling-3.2-air) (arch `bailingmoe3`, text only), [Kolibri 1.1](https://huggingface.co/Aleph-Alpha/Kolibri-1.1) (arch `kolibri1`, also Kolibri 1, text only), [Flint v1.1](https://huggingface.co/unsloth/flint-v1.1-GGUF) (arch `flint`, text only), [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) (arch `glm5-next`, text only), [Hy4-flash](https://huggingface.co/AtomicChat/Hy4-flash-GGUF) (arch `hy_v4_flash`, text and images) and [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (arch `deepseek41`, also the earlier V4.1-Flash releases, text and images) with LongHaul on Apple Silicon Macs (Metal) and on NVIDIA GPUs (CUDA, Linux and Windows on x86_64).
> LongHaul keeps the MoE experts on disk and holds the recently used ones in a fixed-size GPU memory cache, so the model runs with less memory than the model file needs.
> For single-sequence Qwen4, Qwen3.8-Flash-Next and Ling-3.2-air prompts limited by the expert cache, see [experimental expert streaming](docs/longhaul.md#experimental-expert-streaming).
> Set the cache size with `-lhc, --longhaul-cache` (default: `512M`). See [docs/longhaul.md](docs/longhaul.md) for how it works and how to size the cache.
>
> Other model architectures and the backends other than Metal, CUDA, CPU, BLAS (Accelerate) and RPC are removed. LongHaul can split a model over several GPUs, or over several Macs connected with Thunderbolt cables (see [docs/longhaul.md](docs/longhaul.md#several-laptops)). With `-es 60` the remote Mac computes about 60% of the experts of every layer, at the same time as the main Mac (see [Expert split](docs/longhaul.md#expert-split)).

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)

## Description

`llama.cpp` runs LLM (and MLLM) inference in C/C++ with minimal setup. It is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

Build from source on an Apple Silicon Mac (Metal is enabled by default):

```bash
cmake -B build
cmake --build build --config Release -j
```

The binaries are in `build/bin`. Then:

```bash
# Download Inkling-2-Mini-AD-Q4_K.gguf from Hugging Face and chat with it, with a 1 GiB expert cache
./build/bin/llama-cli -hf AtomicChat/Inkling-2-Mini-GGUF:Q4_K -lhc 1G

# Or use a local GGUF file
./build/bin/llama-cli -m Inkling-2-Mini-AD-Q4_K.gguf -lhc 1G

# Launch an OpenAI-compatible API server
./build/bin/llama-server -hf AtomicChat/Inkling-2-Mini-GGUF:Q4_K -lhc 1G

# Qwen 3.6 35B-A3B, with its experts on disk and the vision projector (mmproj) downloaded with it
./build/bin/llama-server -hf ggml-org/Qwen3.6-35B-A3B-GGUF:Q4_K_M -lhc 1G

# Qwen 3.5 122B-A10B (2 split files, 65 GiB of experts on disk) with a 4 GiB expert cache and a 32k context
./build/bin/llama-server -hf lmstudio-community/Qwen3.5-122B-A10B-GGUF:Q4_K_M -lhc 4G -c 32768

# Ling-3.2-air (124B, 512 experts per layer) with a 4 GiB expert cache
./build/bin/llama-cli -hf bartowski/Ling-3.2-air-GGUF:Q4_K_M -lhc 4G

# Kolibri 1.1 (78B, 384 experts per layer, sparse attention) with a 2 GiB expert cache
./build/bin/llama-cli -hf Aleph-Alpha/Kolibri-1.1-GGUF:Q4_K_M -lhc 2G

# Flint v1.1 (40B, 256 experts per layer, sliding-window attention) with a 4 GiB expert cache
./build/bin/llama-server -hf unsloth/flint-v1.1-GGUF:UD-Q4_K_XL -lhc 4G

# Qwen3.8-Flash-Next (180B, 512 experts per layer, a 29 GB n-gram table read on demand) with a 4 GiB expert cache and a 64k context
./build/bin/llama-server -hf unsloth/Qwen3.8-Flash-Next-GGUF:UD-Q4_K_XL -lhc 4G -c 65536

# Qwen4-35B-A3B (256 experts per layer, a 13 GiB n-gram table read on demand) with a 2 GiB expert cache and a 64k context
./build/bin/llama-server -hf ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M -lhc 2G -c 65536

# GLM-5.3-Flash (320B, 288 experts per layer) with an 8 GiB expert cache and a 128K context
./build/bin/llama-cli -hf unsloth/GLM-5.3-Flash-GGUF:UD-Q4_K_XL -lhc 8G -c 131072

# Hy4-flash (219B, 512 experts per layer, sparse attention, images) with a 2 GiB expert cache
./build/bin/llama-server -hf AtomicChat/Hy4-flash-GGUF:IQ2_XXS -lhc 2G

# DeepSeek-V4.1-Flash-1214 (384 experts per layer, sparse attention, images) with an 8 GiB expert cache and a 64k context
./build/bin/llama-server -m DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-00001-of-00009.gguf -lhc 8G -c 65536
```

The Qwen MTP (multi-token prediction) block drafts tokens only for `qwen4exp` models (Qwen4-35B-A3B, Qwen3.8-Flash-Next), from a separate `mtp-*.gguf` file given with `-md` and `--spec-type draft-mtp`, see [MTP](docs/speculative.md#mtp-draft-mtp). `-hf` does not download that file. Main GGUF files with the block (also Qwen 3.5 / 3.6) load and skip it.

Ling-3.2-air reads about 1 GB from disk per generated token when no expert is cached, so a fast SSD and a larger cache help more than for Inkling. See [docs/longhaul.md](docs/longhaul.md#sizing-for-ling-32-air) for the cache sizes.

Kolibri 1.1 reads about 650 MiB per generated token when no expert is cached. Its IQ1 / IQ2 files have many expert layouts, which makes prompt processing slow with LongHaul, so prefer the Q4_K_M file. With several parallel sequences, pass `--kv-unified`. See [docs/longhaul.md](docs/longhaul.md#sizing-for-kolibri-11) for the cache sizes.

Flint v1.1 reads about 540 MB per generated token when no expert is cached. Its tool calls (`<tool_call>name<arg_key>...</arg_key><arg_value>...</arg_value></tool_call>`) and `<think>` blocks are parsed, and a `developer` message keeps its own `<|developer|>` turn. See [docs/longhaul.md](docs/longhaul.md#sizing-for-flint-v11) for the cache sizes.

Qwen3.8-Flash-Next reads about 1.4 GiB (unsloth UD-Q4_K_XL) to 2.3 GiB (ggml-org Q8_0) from disk per generated token when no expert is cached. Its n-gram embedding table stays in the file and is read on demand (`-lzm, --lazy-mode auto`, the default). On a 24 GB Mac, the resident weights (about 5.5 GB), a 4 GiB cache and a 64k context (about 2 GiB of KV and indexer cache) leave the rest of the memory to the page cache. Use `-c 32768` or a smaller cache if memory is tight. See [docs/longhaul.md](docs/longhaul.md#sizing-for-qwen38-flash-next) for the cache sizes.

Qwen4-35B-A3B reads about 581 MiB (ggml-org Q4_K_M) to 1020 MiB (Q8_0) from disk per generated token when no expert is cached. With Q4_K_M the resident weights are about 2.3 GiB, and from 1 GiB the cache holds all experts of a layer, so it does not limit `n_ubatch`. Its train context is 1M tokens, which is the default when `-c` is not set: the KV cache needs 20 KiB per token (1.25 GiB at 64k, 20 GiB at 1M), so set `-c`. On a 16 GB Mac, start with `-lhc 2G -c 32768`. For MTP drafting, download `mtp-Qwen4-35B-A3B-Q8_0.gguf` and add `-md mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-type draft-mtp` (see the MTP note above). The draft has its own expert cache of `-lhc`, at most the 256 experts of the MTP block (816 MiB in Q8_0). See [docs/longhaul.md](docs/longhaul.md#sizing-for-qwen4-35b-a3b) for the cache sizes.

Qwen3.5-122B-A10B reads about 2 GiB (lmstudio Q4_K_M) to 3.6 GiB (Q8_0) from disk per generated token when no expert is cached. With Q4_K_M the resident weights are about 3.7 GiB, and from 4 GiB the cache does not limit `n_ubatch` (5 at the default 512M). Its train context is 262144 tokens, the default when `-c` is not set: the KV cache needs 24 KiB per token (0.75 GiB at 32k, 6 GiB at 262144). See [docs/longhaul.md](docs/longhaul.md#sizing-for-qwen-35--36) for the cache sizes.

GLM-5.3-Flash reads about 4.8 GiB per generated token at UD-Q4_K_XL (2.4 GiB at UD-IQ2_XXS) when no expert is cached, the most of the models here. Use at least `-lhc 8G` (`-lhc 4G` for UD-IQ2_XXS), and set `-c`: the default 1M context needs about 19 GiB for the cache. See [docs/longhaul.md](docs/longhaul.md#sizing-for-glm-53-flash) for the cache sizes and limits.

Hy4-flash reads about 1.2 GiB per generated token when no expert is cached. Its Engram table (33 GiB) stays in the file and is read on demand through the OS page cache. For images, pass `-b` and `-ub` of at least the image tokens + 512. To turn thinking off, use `--reasoning-effort no_think`. See [docs/longhaul.md](docs/longhaul.md#sizing-for-hy4-flash) for the cache sizes.

DeepSeek-V4.1-Flash-1214 reads about 4.2 GiB per generated token at UD-Q4_K_XL (1.4 GiB at IQ1_S) when no expert is cached. The files are large (472 GiB and 200 GiB), because of their Engram tables (195 GiB and 103 GiB), which are read on demand. The resident weights are 8.5 GiB (5.7 GiB at IQ1_S). Use at least `-lhc 7G` with UD-Q4_K_XL, so that the cache does not limit `n_ubatch`. The implementation was checked against the reference code with small random weights only, not with the real model. See [docs/longhaul.md](docs/longhaul.md#sizing-for-deepseek-v41-flash) for the cache sizes and limits.

On Linux or Windows with an NVIDIA GPU, build with CUDA (needs the [CUDA toolkit](https://developer.nvidia.com/cuda-toolkit)) and run the same commands:

```bash
cmake -B build -DGGML_CUDA=ON
cmake --build build --config Release -j
```

A larger cache gives faster generation and prompt processing; with enough VRAM, `-lhc 16G` holds all of Mini's experts. See [docs/build.md](docs/build.md) for the build options.

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [quantize](tools/quantize/README.md)
- [perplexity](tools/perplexity/README.md)
- [llama-bench](tools/llama-bench/README.md)
- [rpc](tools/rpc/README.md)
- [gguf-py](gguf-py/README.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [LongHaul](docs/longhaul.md)
- [How to build](docs/build.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information
- Changes that are not specific to this fork belong in [upstream llama.cpp](https://github.com/ggml-org/llama.cpp)

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [nothings/stb](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
