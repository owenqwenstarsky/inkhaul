# LongHaul

LongHaul runs Inkling 2, Qwen 3.5 / 3.6 MoE (`qwen35moe`), Qwen3.8-Flash-Next and Qwen4-35B-A3B (`qwen4exp`), Ling 2.0 / Ring 2.0 and Sarvam-30B (`bailingmoe2`), Ling-3.2-air (`bailingmoe3`), Kolibri 1 / 1.1 (`kolibri1`), Flint v1.1 (`flint`), GLM-5.3-Flash (`glm5-next`), Hy4-flash (`hy_v4_flash`) and DeepSeek-V4.1-Flash (`deepseek41`) MoE models on a Mac or an NVIDIA GPU with less memory than the model needs. The MoE experts stay in the GGUF file on disk. A fixed-size cache in GPU memory (unified memory on a Mac, VRAM with CUDA) keeps the experts that were used recently and often. Everything else (attention, router, norms, embeddings, output) is loaded as usual.

LongHaul is always on for models with experts on disk. These options control it:

| Argument | |
|---|---|
| `-lhc, --longhaul-cache SIZE` | cache size: a number in MiB, or with a K, M or G suffix, e.g. `512M`, `1G`, `2G` (default: `512M`). With several devices, the total of the devices that `-lhcd` does not name. |
| `-lhcd, --longhaul-cache-device DEV=SIZE,...` | cache size of a device, e.g. `RPC0=12G,MTL0=4G` |
| `-lhr, --longhaul-ram` | keep a copy of all experts in RAM and fill the misses from it instead of the disk, see [RAM store](#ram-store) |
| `-es, --expert-share SHARE` | split the experts of every MoE layer over the devices, see [Expert split](#expert-split) |
| `-kvd, --kv-device DEV` | with `-es`: the device of the layers and the KV cache (default: the local GPU) |

`DEV` is a device name as `--list-devices` prints it (`MTL0`, `RPC0`, ...), a unique prefix of it, or the address of an RPC server (`10.0.0.2:50052`). The same options can be set with the env vars `LLAMA_ARG_LONGHAUL_CACHE`, `LLAMA_ARG_LONGHAUL_CACHE_DEVICE`, `LLAMA_ARG_EXPERT_SHARE`, `LLAMA_ARG_KV_DEVICE` and `LLAMA_ARG_LONGHAUL_RAM` (`1` to enable).

`llama-bench` takes `-lhc` as a list (`-lhc 512M,1G,2G`) to compare sizes. It also takes `-sm expert` with `-ts` and `-mg` in place of `-es` and `-kvd`, `-lhcd 12G/4G` (sizes in the order of the devices, 0 = from `-lhc`) and `-lhr` (for all runs).

## How it works

- The expert tensors are memory mapped but never read through the mapping, so they use address space, not RAM.
- Each MoE layer looks up its selected experts in the cache. A miss is read from the file with `pread`, so that the OS file cache does not keep a second copy: on macOS the file is opened with `F_NOCACHE`, on Linux each read is dropped from the page cache with `POSIX_FADV_DONTNEED` (and readahead is off). On Windows the reads go through the file cache. The misses of a layer are read by 4 threads at once, each through its own 8 MiB staging buffer, into the cache, which is a Metal or CUDA buffer. `LLAMA_LONGHAUL_IO_THREADS` sets the number of threads (1 to 64; 1 reads on the compute thread only).
- With CUDA the staging buffers are pinned host memory, so the uploads to the GPU run at full PCIe speed. On a Mac the misses are read straight into the cache, which is shared memory.
- While the GPU computes a layer of a ubatch of up to 8 tokens, the cache guesses which experts the next layer selects and reads up to 3 that it does not hold into host memory in the background. The guess runs the router of the next layer on the CPU (an int8 copy of it) on the hidden state of this layer, and it learns how the logits drift from one layer to the next. A good guess turns a miss into a memory copy, a wrong one costs a read, the cache does not change. It needs a Mac (shared memory), more than 1 I/O thread and no expert split. `LLAMA_LONGHAUL_PREFETCH` sets the most experts read ahead per layer (0 turns it off, at most 8), `LLAMA_LONGHAUL_PREFETCH_MARGIN` how much (in router logits) a guess must beat the first expert that is not selected (default 0.10, 0.02 once it has learned the drift).
- The cache keeps experts by recency and frequency (`src/llama-moe-cache.cpp`). In `inkling2_loop` models the passes of the loop core share the slots of their physical layer, so an expert used in several passes is cached once.
- Layers whose experts have the same types and shapes share one group of slots. When a file gives the experts of some layers other types (common in community quants), each layout is its own group. The budget is then split in two steps: first every group gets the slots for the largest ubatch `U` (`U * n_expert_used` slots, at most all its experts) that fits in half the budget, then the rest is split by the size of each group's experts. The startup log shows the slots of each group and `U`. A file with one layout gets the whole budget, as before. The smallest working cache is the one that gives every group `n_expert_used` slots; a smaller `-lhc` fails with an error that names it.
- The shared experts of Qwen, Ling, Kolibri, Flint, GLM, Hy4-flash and DeepSeek-V4.1-Flash are small and stay in memory. The experts of an MTP block or layer in a main file are not loaded, and the block is not run. The `mtp-*.gguf` draft of a `qwen4exp` model (`--spec-type draft-mtp`) keeps its experts on disk with its own cache, see [MTP](speculative.md#mtp-draft-mtp).
- The n-gram embedding table of Qwen3.8 and Qwen4 and the Engram tables of Hy4-flash and DeepSeek-V4.1-Flash (`per_layer_token_embd`) do not go through the cache. They are read on demand from the mapped file, see [Sizing for Qwen3.8-Flash-Next](#sizing-for-qwen38-flash-next) , [Sizing for Hy4-flash](#sizing-for-hy4-flash) and [Sizing for DeepSeek-V4.1-Flash](#sizing-for-deepseek-v41-flash).
- By default, prompt processing also reads through the cache in batches that fit one layer. If the cache cannot hold the experts that one ubatch selects in a layer, `n_ubatch` is reduced at startup (logged as a warning). A larger cache gives larger ubatches and faster prompt processing.
- A Metal or CUDA GPU is required, with all layers on GPUs (the default `-ngl`). The layers can be split over several GPUs, or over several laptops with RPC (see [Several laptops](#several-laptops)): each device caches the experts of its own layers in its own memory.
- `--fit` reduces the context size if needed, but it does not offload fewer layers or move experts to the CPU. If the model does not fit, use a smaller `-lhc` or context.

The budget covers the expert cache only. The resident weights, the KV cache, the compute buffers and the staging buffers (32 MiB) come on top.

## Experimental expert streaming

Add `--longhaul-stream-prefill` to an existing single-GPU command, for example with `-np 1 -lhc 512M -ub 512`. The flag is off by default. It targets disk-backed `qwen4exp` and `bailingmoe3` contexts where the startup log would otherwise reduce `n_ubatch`. With Qwen4-35B-A3B Q4_K_M and a 512 MiB cache the ordinary limit is 17 tokens. At 1 GiB the cache already fits a layer and the flag has no effect.

The router runs once for the microbatch. Layers that could exceed their bank gather the input rows for a subset of experts, run their feed-forward network and scatter results back to the original token and rank positions. Each wave finishes before the next one can reuse a slot. The original weights and reduction order apply after the scatter. Single-token generation and batches that fit keep the ordinary path.

The expert cache stays within `-lhc`. Larger prompt batches can require much larger compute buffers. An additional reusable workspace holds the gathered activations, projections and indices. The startup log reports its size. The row limit is the smaller of the total route count and the larger of 1024 and the token count. Lower `-ub` if activation memory is tight. A larger batch can displace useful generation experts, and wave synchronization adds overhead. GPU performance and model-level parity still need validation.

Use one local Metal or CUDA device and one sequence. RAM store, split experts, multiple devices, RPC, evaluation callbacks, recurrent rollback, scaled expert weights and unsupported operations keep the ordinary limit. The common CLI disables streaming with LoRA. Applying an adapter to a streaming context returns an error. Recreate the context without the flag to use adapters. Rebuild API clients against the updated `llama_context_params` and initialize with `llama_context_default_params()`.

For an offline comparison, supply an MCT1 trace of exactly one known prompt with complete, unpruned layer sweeps. For example, `python3 scripts/longhaul_trace_replay.py prompt.mct --prompt-tokens 512 --ubatch 512 --sizes-mib 512 1024`. MCT1 does not identify request boundaries. Exclude warmup, decode, looped owners and mixed requests. Replay counts cache fills and coalesced jobs from a cold start. These counts do not measure physical disk traffic or elapsed time.

## CUDA

On a discrete GPU the expert cache, the resident weights and the KV cache are in VRAM; the experts on disk use no RAM. A GPU with enough VRAM can hold every expert: set `-lhc` to the size of the experts (about 16 GiB for Mini Q4_K) and after the first reads every expert is a hit. Below that, the hit rate and the SSD speed set the generation speed as on a Mac.

## RAM store

With `-lhr` all experts on disk are read once into RAM at load (the store). The expert cache in VRAM works as before, but a miss is an upload from RAM instead of a read from the disk. After the load the experts are not read from the disk again. This is for a CUDA machine whose RAM can hold all experts while its VRAM cannot: an upload from pinned memory over PCIe is several times faster than an NVMe read.

```sh
# layers, KV cache and a 4 GiB expert cache on the GPU, all experts in RAM
llama-server -m Qwen3.6-35B-A3B-Q4_K_M.gguf -lhr -lhc 4G
```

- At load, every expert tensor on disk is read from the file straight into the store, with the I/O threads of the cache (`LLAMA_LONGHAUL_IO_THREADS`). The log shows the progress, the time and the disk speed.
- With CUDA the store is pinned memory (`cudaMallocHost`, in buffers of up to 4 GiB), so the uploads are DMA copies. If the pinning fails (e.g. `GGML_CUDA_NO_PINNED`, or the driver refuses), that part of the store is plain memory and a warning gives how much is pinned; it still works, with slower uploads. Metal has no pinned memory type and uses plain memory, which the GPU shares.
- The misses of a layer are queued as one upload per run of consecutive experts, then waited for once. On a GPU whose cache is host memory (Metal) they are plain memory copies on the I/O threads. The prefetch of experts is off, since a copy from RAM is fast.
- The store is part of the model, so the contexts of one model (server slots, `llama-bench` runs, a draft context) share it, and so do the GPUs of a layer split. A `--spec-type draft-mtp` file with its experts on disk gets its own store. A draft model without experts on disk ignores `-lhr`.
- An RPC server that reads its own copies of the model files keeps doing so. Other RPC devices get their misses uploaded from the store.
- `-lhc` still sets the cache in VRAM, which the expert matmuls read. A larger cache gives fewer uploads and larger ubatches, as without the store.

Checks:

- The whole store or nothing: the store needs the size of all experts on disk plus a headroom of 4 GiB or 10% of the RAM, whichever is larger. If the available RAM is less, the load fails with the sizes. There is no partial store, since a store that holds some experts would still read from the disk. `LLAMA_LONGHAUL_RAM_HEADROOM` sets the headroom in MiB.
- The available RAM is `MemAvailable` on Linux (capped by the memory limit of a container, cgroup v1 or v2), the free and inactive pages on macOS and the available physical memory on Windows. The check runs before the expert cache and the KV cache of the contexts are made; with unified memory (Mac) those come out of the same RAM later, so leave room for them.
- After the load, an upload of 64 MiB to each GPU of the model measures the link, and the log shows it. If the uploads are slower than the disk reads of the load, a warning says that the store does not help. Check the PCIe link of the GPU (`nvidia-smi -q`, section `GPU Link Info`) and that the store is pinned.
- `-lhr` cannot be given with `--expert-share` or `-sm tensor`.
- The exit stats show the bytes copied from RAM (`from RAM ... MiB`, see [Reading the stats](#reading-the-stats)). The memory breakdown shows the store under its host buffer type (`CUDA_Host` or `CPU`). `--fit` does not count it.

The speed is not measured on a CUDA machine yet. The tests run the store with one and two emulated Metal devices.

## Several laptops

The layers of one model can run on several Macs connected with Thunderbolt cables. The main laptop runs `llama-cli` or `llama-server` with `--rpc`. Each other laptop runs `ggml-rpc-server` (see [tools/rpc](../tools/rpc/README.md#this-fork-several-macs-over-thunderbolt) for the cable and network setup). All laptops must run a build of the same commit.

- Each device (the GPU of a laptop) holds a contiguous slice of the layers and caches the experts of those layers in its own memory, so the memory of all laptops caches experts.
- `-lhc` is the total for all devices. It is split across the devices like the layers: by `-ts` if given, otherwise by free memory. `-lhcd RPC0=12G` gives a device its own size, and `-lhc` is then the total of the other devices.
- The RPC devices come first and the main laptop's GPU last, so the output layer and sampling run on the main laptop.
- In `inkling2_loop` models `-ngl` and `-ts` count the layers that hold weights (25 for Mini: 24 layers and the output), not the 49 layer passes. Each pass of the loop core runs on the device that holds its layer, so a token crosses the link several times (6 times for Mini on two laptops with an even split).
- Pipeline parallelism stays off: the cache needs the experts that a layer selects before the layer runs.
- A remote MoE layer costs about one round trip on the link even when every expert hits: the main laptop reads the selected expert ids before it fills the cache.

A miss of a remote layer is read in one of two ways:

- **By the remote laptop**, when its `ggml-rpc-server` was started with `--model-dir DIR` and DIR holds the same GGUF file (the same size, the same first 4 MiB and the same 64 blocks of 4 KiB at evenly spaced offsets). Only activations, expert ids and slot maps cross the link. The startup log of the cache ends with `read by the server`.
- **By the main laptop**, which reads the experts from its own file and sends them over the link. This needs no setup on the remote laptop, but the link is likely slower than the SSD. The main laptop logs `RPC0[...] has no copy of <file> (see ggml-rpc-server --model-dir), the experts are sent from this host`.

The file check is not a full hash: two files that differ only outside the sampled blocks would give wrong output. Copy the GGUF file to the other laptops as is, do not re-quantize it there.

Keep a draft model (`-md`) on the main laptop with `-devd MTL0`: a draft on a remote laptop would pay a round trip for every draft token.

```sh
# on the remote laptop
ggml-rpc-server -H 10.0.0.2 -p 50052 --model-dir ~/models

# on the main laptop
llama-cli -m ~/models/Inkling-2-Mini-AD-Q4_K.gguf --rpc 10.0.0.2:50052 -lhc 16G
```

### Inkling 2 Mini on two laptops

With an even split, the remote laptop (first) holds layers 0-11 and the main laptop holds layers 12-23 and the output. A token runs the prefix 0-5 and the core 6-11 on the remote laptop, the core 12-17 on the main laptop, then passes 2 and 3 go remote, main, remote, main, then the suffix 18-23 runs on the main laptop. Each laptop runs 24 of the 48 layer passes.

The experts of Mini Q4_K are about 15.5 GB, so `-lhc 16G` split over two laptops (about 8 GiB each) holds every expert: after the first reads no expert is read from disk, and the round trips on the link set the speed. With a smaller cache each laptop reads about half of the misses. These numbers are computed from the model card, not measured: measure the speed of your own link and SSDs.

## Expert split

With `-es` the laptops do not take turns on the layers. Every MoE layer runs on all of them at the same time, each laptop on its own part of the experts:

```sh
# the remote laptop computes about 60% of the routed experts, the main laptop 40%
llama-cli -m ~/models/Inkling-2-Mini-AD-Q4_K.gguf --rpc 10.0.0.2:50052 -es 60 -lhc 16G
```

- The layers (attention, router, norms, shared experts, dense FFN layers) and the KV cache are on one device, the main laptop's GPU by default. The output layer is on the last device, which is the main laptop's GPU.
- The routed experts of every MoE layer are split over the devices: each device owns a fixed set of experts of each layer, about its share of them, spread over the expert ids. A device caches and reads only the experts it owns, so the caches of all laptops add up with no copies.
- For each MoE layer, each device computes the selected experts that it owns for all tokens of the batch, and the main laptop adds the results. The main laptop first queues the remote laptop's work, then reads its own misses and computes its own experts, and only then waits for the remote result. So the remote laptop reads its misses from its own SSD (with `--model-dir`) and computes while the main laptop does the same. This applies to generation and to prompt processing.
- At the start each device owns its share of the experts. Routing is not even, so the share of the selected experts that a device computes can differ from its target. While the model runs, the cache counts how often each expert is selected (old counts fade after about 4096 selections per layer) and, between two graphs, moves experts from the device furthest above its target to the device furthest below, until each device is within 2 points of its target. A layer is checked after every 512 selections, with at most 2 moves per check. A moved expert is dropped from the cache of its old device and read by the new device at its next use. A device never owns more experts than its cache has slots, or than it owned at the start if that is more; at that limit, two experts swap devices instead. The exit log shows the target and the measured share (see [Reading the stats](#reading-the-stats)). `LLAMA_EXPERT_SHARE_REBALANCE=0` keeps the experts where they started.
- The share is of the routed experts only. The attention, the router and the shared experts run on the device of the KV cache, the shared experts after the wait for the remote result. For Inkling 2 Mini the routed experts are about two thirds of the weights that a token reads (1.9 GB of experts against about 1 GB resident); for Qwen 3.5 / 3.6 and Ling-3.2-air they are a smaller part, about a third to a half (estimates from the sizes below, not measured).

The forms of `-es`:

| `-es` | |
|---|---|
| `60` | the RPC devices together get 60% (split evenly if there are several), the local GPU 40% |
| `RPC0=60,MTL0=40` | per device; the devices not named split the rest evenly (`RPC0=60` alone is the same as `60` with one server) |
| `60,40` | per device, in the order of the devices (the RPC devices come first, or the order of `-dev`) |

The shares must not add up to more than 100%, and to exactly 100% when every device has one. A share of 0 is allowed: that device then computes no experts. `-es` cannot be given with `-ts` or `-sm`, since all of them set the split. The startup log prints the result, e.g. `expert split: RPC0 60.0%, MTL0 40.0%, layers and KV cache on MTL0`.

Cache sizes: `-lhc` is split over the devices by share, so with `-es 60 -lhc 10G` the remote gets 6 GiB and the main laptop 4 GiB. A device caches only its own experts, so it needs less memory to hold all of them: for Mini at 60/40, about 9.3 GB on the remote and 6.2 GB on the main laptop hold every expert. To give a device more or less memory than its share, name it with `-lhcd`, e.g. `-es 50 -lhcd RPC0=12G,MTL0=4G`.

`-kvd RPC0` puts the layers and the KV cache on the remote laptop instead, for a context that does not fit in the main laptop's memory. This is slower: the main laptop's part of each MoE layer then needs the activations from the remote, which costs about two round trips per MoE layer pass instead of one.

Limits:

- Only for models with experts on disk (LongHaul), with all layers on the GPUs (the default `-ngl`) and no `-ot`.
- Only Metal and RPC devices, and the RPC servers must run on Macs. CUDA does not skip the experts that another device owns, so it is not supported, also not behind an RPC server (which this host cannot detect: the output would be wrong).
- A draft model (`-md`) does not use the expert split. Without `-devd`, it goes on the device of the KV cache.

### Layer split or expert split

Neither always wins, so measure both on your laptops:

- The expert split wins when the expert reads or the expert compute set the speed: both SSDs and both GPUs work at the same time instead of in turns.
- The layer split can win when every expert hits and the link latency sets the speed. For Inkling 2 Mini the expert split costs about one round trip per MoE layer pass (48 per token), the layer split with an even split about 24 (one per remote MoE layer pass) plus 6 hops.
- The share applies on average. One token can select most of its 8 experts on one laptop, and each layer waits for the slower laptop, so find the best share by measuring, not from the GPU speeds.

To compare, run `llama-bench` with the layer split and with a sweep of the expert share. The RPC device comes first, so the first number of `-ts` is the remote's share:

```sh
llama-bench -m M --rpc 10.0.0.2:50052 -lhc 16G -sm layer,expert -ts 40/60,50/50,60/40
```

### The tokenizer

The tokenizer is not split. It runs once per prompt on the CPU of the main laptop at millions of tokens per second (a 100k-token prompt takes tens of milliseconds), and the token ids are needed there. A round trip to the remote laptop takes longer than that. To check on your own prompts: `time llama-tokenize -m MODEL -f prompt.txt --show-count`. The prompt processing (the model work on the prompt) is split, as above. Only `--kv-remote` (below) moves the tokenizer to the remote laptop.

## KV cache on the remote

With `--kv-remote DEV` the remote laptop does no model work. It only holds the KV cache, runs the attention over it, and tokenizes the prompts. The main laptop keeps every weight and runs everything else: the matmuls, the experts (LongHaul or in memory), the norms, the recurrent and convolution state, the output and the sampling. Use it when the context does not fit next to the weights and the LongHaul cache on the main laptop.

```sh
# on the remote laptop: --model-dir is required, it must hold the same GGUF file
ggml-rpc-server -H 10.0.0.2 -p 50052 --model-dir ~/models

# on the main laptop
llama-cli -m ~/models/Inkling-2-Mini-AD-Q4_K.gguf --rpc 10.0.0.2:50052 --kv-remote 10.0.0.2:50052 -lhc 16G
```

`DEV` is read like `-kvd`: a device name (`RPC0`), a unique prefix of one, or the address of an RPC server of `--rpc`. The env variable is `LLAMA_ARG_KV_REMOTE`.

- **Which caches move:** the KV cache of the full-attention layers. The caches of the sliding-window layers are small (they hold at most the window), so they stay on the main laptop with their attention. The recurrent and convolution state also stays there.
- **What runs on the remote:** for each full-attention layer, the copy of the new K and V into the cache and the attention over it (`Q*K`, the soft max, `*V`, or the flash-attention op). For Inkling 2 also the relative-position bias, which is as large as the attention scores, so the remote builds it from small inputs and holds the small `attn_rel_bias` weight of those layers. No other weight is on the remote.
- **The layers:** the remote device gets no layers. The other devices split the layers as usual (`-ts` counts them only). `-lhc` and `-lhcd` apply to the devices with layers, so the whole LongHaul cache is on the main laptop.
- **The tokenizer:** `llama_tokenize` sends the text to the server, which loads the vocabulary of its copy of the file (found by size and fingerprint, as for the experts) and returns the token ids. The load fails if the server was started without `--model-dir`, has no copy of the file, or tokenizes a test text differently. Turning token ids back into text (once per generated token), the chat template and the grammar stay on the main laptop.
- **`--fit`:** the layers cannot move, so only the context is lowered, until every device keeps its free memory target, as with `-sm tensor`.
- **Keep awake:** each GPU waits for the other at every full-attention layer, and an Apple GPU that waits more than about 50 us goes to sleep and starts again 100-200 us late. So before each graph both GPUs are kept awake for 100 ms. `LLAMA_KV_REMOTE_KEEP_AWAKE_MS` sets the time, 0 turns it off.

Limits:

- Only with `-sm layer` (the default) or `-sm none`. Not with `-sm tensor`, `-sm row`, `-es` or `-kvd`, and not with `-nkvo`.
- `DEV` must be an RPC device, and another device must hold the layers.
- Pipeline parallelism stays off.
- A draft model (`-md`) does not use the remote: without `-devd` it goes on the devices with layers, with its own cache.
- Both laptops must run a build of this commit: an older server has no tokenizer (protocol 10.5), and the load fails.

Costs (estimates, not measured; measure on your own laptops):

- **Generation:** one round trip per full-attention layer pass. Each costs a GPU sync, the link and a GPU launch on the remote, about 200-400 us with both GPUs kept awake. The sliding-window passes add nothing. This is slower than one laptop, so use it for the context, not for speed.
- **Prompt processing:** Q, K and V of a 512-token batch are a few MB per full-attention layer, and the attention output comes back. The link speed matters here.
- **Per graph:** the masks and the KV row indices (and for Inkling 2 the relative positions) are sent once per graph, not per layer. They grow with the context.
- **Tokenizing:** one round trip per call, queued behind a graph that is running.

To compare with and without it:

```sh
llama-bench -m M --rpc 10.0.0.2:50052 -lhc 16G -kvr none,RPC0 -d 0,32768
```

## Sizing for Inkling 2 Mini

Inkling 2 Mini has 24 layers with 128 experts each, 8 used per token. The 12 core layers run 3 times, so a token makes 48 layer passes and up to 384 expert reads. In `Inkling-2-Mini-AD-Q4_K.gguf` the experts are about 94% of the 16.5 GB file, about 5 MB per expert. These are estimates from the model card, not measurements:

| Cache | Slots (about) | Max ubatch | Note |
|---|---|---|---|
| 512M | 100 | 12 | default |
| 1G | 200 | any | holds the 128 experts of a layer, no ubatch limit |
| 2G | 400 | any | |
| 4G | 800 | any | |

The slots are shared by all layers. Files that give the experts of some layers another type split the budget into groups, see above.

Without any hits a token reads about 384 x 5 MB, about 1.9 GB, from the SSD. Generation speed is therefore bound by the SSD speed and the hit rate. The resident part of the model is about 1 GB.

To estimate for another file or cache size, with `E` = bytes per expert (gate_up + down), `L` = MoE layer passes per token, `k` = experts per token and `h` = hit rate:

- disk read per generated token: about `L * k * (1 - h) * E`
- generated tokens per second: at most `SSD read speed / (L * k * (1 - h) * E)`
- cache slots: about `cache size / E`
- the cache holds all experts of a layer, with no `n_ubatch` limit, from `n_expert` slots (128 for Mini)

For Mini (`L` = 48, `k` = 8, `E` ~ 5 MB) at a hit rate of 50%, a token reads about 0.96 GB. The hit rate depends on the prompt and the routing, so measure it with the stats line below or replay a trace.

## KV cache types

`-ctk` / `-ctv` set the types of the full-attention KV cache, `-ctks` / `-ctvs` the types of the sliding-window cache (default: the same as `-ctk` / `-ctv`; models without sliding-window layers ignore them). `llama-bench` takes the same four options. In Inkling 2 Mini only the 8 full-attention slots (8 KV heads of 128) grow with the context. The 40 sliding-window slots hold about 1536 cells whatever the context, 240 MiB at f16.

| Type | bits/value | full-attention KV per token (Mini) | 128K | 1M |
|---|---|---|---|---|
| f16 | 16 | 32 KiB | 4 GiB | 32 GiB |
| q8_0 | 8.5 | 17 KiB | 2.1 GiB | 17 GiB |
| q4_0, iq4_nl | 4.5 | 9 KiB | 1.1 GiB | 9 GiB |
| tbq3_0 | 3.5 | 7 KiB | 896 MiB | 7 GiB |
| tbq2_0 | 2.5 | 5 KiB | 640 MiB | 5 GiB |

`tbq3_0` and `tbq2_0` are TurboQuant-style types for the KV cache only. Each block of 32 values has one fp16 scale and a 3-bit or 2-bit index per value into a fixed codebook fitted to Gaussian values. They rely on the attention rotation: before K and V are stored, they are multiplied by fixed random signs and a Walsh-Hadamard matrix, which makes the values close to Gaussian. Q gets the same rotation as K, and the attention output is rotated back.

- They need the rotation. Rotation sizes are chosen per layer (down to 32 via 32-wide FWHT on CPU and Metal), so context creation fails only if a layer's head size is not a multiple of 32 (and for MLA, `kv_lora_rank` must also be a multiple of 32). MLA caches (`bailingmoe3`, `glm5-next`, `hy_v4_flash`) use a 64-wide (or 32-wide) signed Hadamard rotation that stays inside `kv_lora_rank` and is undone right before `wv_b`. Pooled indexer key caches (`qwen4exp`, `glm5-next`, `hy_v4_flash`) also use a 64-wide (or 32-wide) signed Hadamard rotation when `indexer_head_size` is a multiple of 32, and fall back to `q8_0` (or `f16` if the row size is not a multiple of 32) with a warning otherwise. With `LLAMA_ATTN_ROT_DISABLE=1` TBQ caches only warn; that is for experiments, the quality drops.
- Use the same type for K and V. Metal flash attention needs it.
- A quantized V cache (including a quantized MLA K cache, since MLA V is a view of K) needs flash attention, which `-fa auto` turns on.
- Metal has flash attention kernels for `tbq3_0`, `tbq2_0` and `iq4_nl`, including `dk=512/576` MLA shapes, sparse attention (`n_kv_max`), fused `kv_rows` gather-dequant (no full-cache F16 copy on unified caches) and inline indexed relative-position bias for Inkling 2. CUDA kernels are not written yet (`TURBOQUANT_PLAN.md`, phase 4), so on CUDA use `q8_0` or `q4_0` for now.
- They are not weight types, `llama-quantize` refuses them.
- A saved session with a TBQ cache holds rotated data. It loads only in a build with the same codebooks and signs.

A starting point for long context, until it is measured on the real model: `-ctk tbq3_0 -ctv tbq3_0 -ctks q8_0 -ctvs q8_0`. On the random models of `test-llama-archs`, `tbq3_0` has 3 to 5 times the logit error of `q4_0`, and `tbq2_0` 3 to 5 times that of `tbq3_0`. Most of the error comes from the sliding-window layers: with them at `q8_0`, the error of `tbq3_0` drops 5 to 10 times, for a fixed cost of about 128 MiB.

Not fixed by these types:

- On CUDA, the relative-position bias of Inkling still materializes a dense tensor of `n_kv x n_ubatch x n_head` in the compute buffer (about 9 GiB at `-c 131072 -ub 512`), because CUDA flash attention does not yet support inline indexed bias; use a small `-ub` there. On CPU and Metal, flash attention reads the compact indexed bias table inline automatically.
- The Metal flash attention for quantized K/V is slower than for f16 in prompt processing. It reads the quantized cache directly, so no f16 copy of the cache is reserved.

## Sizing for Qwen 3.5 / 3.6

The MoE models have 256 or 512 experts per layer and a shared expert. All layers are MoE layers, including the linear attention ones. The 35B-A3B numbers are from the GGUF headers of the two common Q4_K_M files of Qwen3.6-35B-A3B, the 122B-A10B numbers from the headers of the [lmstudio-community](https://huggingface.co/lmstudio-community/Qwen3.5-122B-A10B-GGUF) files, the 397B-A17B numbers are estimates for Q4_K experts from the model config:

| Model | `L` | `k` | `E` | Experts on disk | No-hit read per token |
|---|---|---|---|---|---|
| 35B-A3B (3.5 and 3.6), ggml-org Q4_K_M | 40 | 8 | 1.77 MB | 16.9 GiB | 0.57 GB |
| 35B-A3B (3.5 and 3.6), unsloth UD-Q4_K_M | 40 | 8 | 1.90 MB, 2.04 MB in 3 layers | 18.2 GiB | 0.61 GB |
| 122B-A10B, lmstudio Q4_K_M | 48 | 8 | 5.84 MiB in 24 layers, 5.06 MiB in 24 layers | 65.4 GiB | 2.04 GiB |
| 122B-A10B, lmstudio Q6_K | 48 | 8 | 7.38 MiB | 88.6 GiB | 2.77 GiB |
| 122B-A10B, lmstudio Q8_0 | 48 | 8 | 9.56 MiB | 114.8 GiB | 3.59 GiB |
| 397B-A17B, Q4_K | 60 | 10 | 7.1 MB | 202 GiB | 4.3 GB |

The ubatch limit by cache size (the cache holds all experts of a layer from 256 slots, 512 for the 397B):

| Model | 512M | 1G | 2G | 4G |
|---|---|---|---|---|
| 35B-A3B, ggml-org Q4_K_M (300 slots at 512M) | any | any | any | any |
| 35B-A3B, unsloth UD-Q4_K_M | 9 | 18 | any | any |
| 122B-A10B, lmstudio Q4_K_M | 5 | 11 | 23 | any |
| 122B-A10B, lmstudio Q6_K | 8 | 17 | any | any |
| 122B-A10B, lmstudio Q8_0 | 6 | 13 | 26 | any |
| 397B-A17B | 7 | 15 | 30 | any |

The unsloth file gives `ffn_down_exps` Q6_K in 3 of its 40 layers and Q5_K in the others, so the cache builds two groups. Both groups first get the slots of the same ubatch, then the rest is split by the size of the groups, so at 512M the 3-layer group gets about 75 slots and the other about 200, and the 3-layer group sets the ubatch limit. Prefer a file with one expert type in all layers, such as the ggml-org Q4_K_M, or give the cache more memory.

The lmstudio Qwen3.5-122B-A10B files are split in 2 (Q4_K_M), 3 (Q6_K) or 4 (Q8_0) parts; `-m` takes the first part, `-hf` downloads all of them. Their 122B numbers above are from the startup log of the files (`llama-fit-params`), not measured. The Q4_K_M file gives `ffn_down_exps` Q6_K in 24 of its 48 layers, so the cache builds two groups of the same number of slots (45 each at 512M, 186 at 2G). The resident weights are 3.7 GiB (Q4_K_M), 4.8 GiB (Q6_K) and 6.2 GiB (Q8_0), the token embedding of 0.4 GiB stays on the CPU. The 12 attention layers need 24 KiB of KV cache per token (0.75 GiB at 32k, 6 GiB at the default 262144). With Q4_K_M, `-lhc 2G -c 32768` uses about 6.4 GiB of GPU memory.

## Sizing for Qwen3.8-Flash-Next

Qwen3.8-Flash-Next (arch `qwen4exp`) has 48 layers, each with 512 experts, 10 used per token, plus a shared expert. Its attention is hybrid: 36 Gated DeltaNet layers and 12 QSA (sparse attention) layers. Only the routed experts of the 48 layers stay on disk. The router, the shared expert, the attention, the indexer, the hyper-connections, the embeddings and the output are resident, about 5.5 GB.

The model also has a 51B n-gram embedding table (`per_layer_token_embd`, 28.8 GB in both files below). Each token reads 16 small rows of it, so it does not use the expert cache. It is read on demand from the mapped file (`--lazy-mode auto`, the default, does this for any table larger than 4 GiB), and its reads go through the OS file cache. Keep `--lazy-mode auto` or `on`; with `off` the whole table is loaded into memory. A file that holds only the table (such as a separate PLE GGUF) can be given with `--ple FILE`. It replaces the table of the model, and a split of the model that holds only the table is then skipped or may be missing.

The numbers below are computed from the tensor types in the GGUF headers, not measured:

| File | Experts on disk | Bytes per expert | No-hit read per token | Smallest cache |
|---|---|---|---|---|
| unsloth UD-Q4_K_XL | 71.7 GiB | 2.93 MiB (43 layers), 3.42 MiB (4 layers), 3.81 MiB (1 layer) | 1.40 GiB | 112 MiB |
| ggml-org Q8_0 | 119.5 GiB | 4.98 MiB | 2.33 GiB | 55 MiB |
| all Q4_K (requantized) | 63.3 GiB | 2.64 MiB | 1.24 GiB | 29 MiB |

The ubatch limit by cache size (the cache holds all experts of a layer from 512 slots):

| Cache | UD-Q4_K_XL: slots per group | UD-Q4_K_XL: max ubatch | Q8_0: slots | Q8_0: max ubatch | All Q4_K: slots | All Q4_K: max ubatch |
|---|---|---|---|---|---|---|
| 512M | 109 / 28 / 22 | 2 | 101 | 10 | 193 | 19 |
| 1G | 222 / 56 / 44 | 4 | 204 | 20 | 387 | 38 |
| 2G | 426 / 121 / 97 | 9 | 410 | 41 | 775 | any |
| 4G | 815 / 257 / 214 | 21 | 821 | any | 1552 | any |

The unsloth file has 3 expert layouts, so the small groups set the ubatch limit. With 10 of 512 experts per token the hit rate at these sizes is low, so a cache of 2-4 GiB is a better start than the default 512M. Expect generation to be limited by the SSD unless the cache is large. The MTP block is not in these files. An `mtp-*.gguf` file of this model would work with `--spec-type draft-mtp`, but none was checked.

## Sizing for Qwen4-35B-A3B

Qwen4-35B-A3B has the architecture of Qwen3.8-Flash-Next (arch `qwen4exp`) with smaller numbers: 40 layers, each with 256 experts, 8 used per token, plus a shared expert. Its attention is hybrid: 30 Gated DeltaNet layers and 10 QSA layers. Only the routed experts stay on disk. The other weights are resident, 2.3 GiB in Q4_K_M and 3.2 GiB in Q8_0.

Its n-gram embedding table has 20B parameters: 13.1 GiB in Q4_K_M (Q5_0) and 20.3 GiB in Q6_K and Q8_0. It is read on demand like the Qwen3.8 table (see above), 16 small rows per token.

The numbers below are computed from the tensor types in the ggml-org GGUF headers, not measured:

| File | Experts on disk | Bytes per expert | No-hit read per token | Smallest cache | No ubatch limit from |
|---|---|---|---|---|---|
| Q4_K_M | 18.2 GiB | 1.95 MiB (20 layers), 1.69 MiB (20 layers) | 581 MiB | 33 MiB | 934 MiB |
| Q6_K | 24.6 GiB | 2.46 MiB | 788 MiB | 23 MiB | 633 MiB |
| Q8_0 | 31.9 GiB | 3.19 MiB | 1020 MiB | 29 MiB | 820 MiB |
| BF16 | 60.0 GiB | 6.00 MiB | 1.88 GiB | 54 MiB | 1542 MiB |

The ubatch limit by cache size (the cache holds all experts of a layer from 256 slots):

| Cache | Q4_K_M: slots per group | Q4_K_M: max ubatch | Q6_K: slots | Q6_K: max ubatch | Q8_0: slots | Q8_0: max ubatch | BF16: slots | BF16: max ubatch |
|---|---|---|---|---|---|---|---|---|
| 512M | 139 / 139 | 17 | 207 | 25 | 159 | 19 | 84 | 10 |
| 1G | 280 / 280 | any | 415 | any | 320 | any | 169 | 21 |
| 2G | 562 / 562 | any | 831 | any | 641 | any | 340 | any |
| 4G | 1126 / 1126 | any | 1663 | any | 1284 | any | 681 | any |

The Q4_K_M file gives `ffn_down_exps` Q6_K in 20 of its 40 layers and Q4_K in the others, so the cache builds two groups. Both groups have 20 layers, so they get the same number of slots. A 2 GiB cache holds about 11% of the Q4_K_M experts (1124 of 10240). For Qwen3.8 with all Q4_K experts, a 4 GiB cache holds about 6%.

The train context is 1M tokens (no YaRN), and it is the default when `-c` is not set. The KV cache of the 10 QSA layers needs 20 KiB per token in F16 (1.25 GiB at 64k, 20 GiB at 1M), plus the indexer cache, so set `-c`. The MTP block is only in the `mtp-*.gguf` files, for `--spec-type draft-mtp`. The draft has its own expert cache of `-lhc`, at most its 256 experts (816 MiB in Q8_0, 1.5 GiB in BF16), and a KV cache for one more QSA layer (about 2 KiB per token).

On a Mac, `GGML_METAL_LM_HEAD_SKETCH=1` makes the output layer lossy to read less of it per token. It applies to a Q6_K or Q8_0 output weight with at least 65536 rows, when one token is decoded. The first use builds a 1-bit sketch of the weight on the GPU. The sketch is 1.06 bits per weight: 16% of the size of a Q6_K head, 12.5% of a Q8_0 head. It is kept until the weight's buffer is freed, and the startup log shows its size. Each token then scores every row from the sketch and computes exactly only the rows with the top scores: 4096 by default, set with `GGML_METAL_LM_HEAD_SKETCH_TOPK` (128 to 4096). A few more rows can get in when scores tie. The other logits are estimates, so greedy decoding and top-k sampling over fewer than about 4096 tokens are unchanged in practice. Sampling that reads the whole distribution (a high temperature with no top-k, or the perplexity) changes. It is off by default.

## Sizing for Ling 2.0 / Ring 2.0

Ling 2.0 and Ring 2.0 (arch `bailingmoe2`) have standard GQA attention (head dim 128, half of each head roped) and MoE layers with 256 experts, 8 used per token, plus a shared expert. Ring is the reasoning version of Ling, with the same architecture. The numbers below are computed from `config.json` with all experts at Q4_K (6.75 MiB per expert for Ling-flash-2.0), not measured:

| Model | Layers (dense lead) | Experts on disk at Q4_K | One expert | Read per token without hits |
|---|---|---|---|---|
| Ling-mini-2.0, Ring-mini-2.0 | 20 (1) | 8.0 GiB | 1.7 MiB | 19 x 8 experts, about 257 MiB |
| Ling-flash-2.0, Ring-flash-2.0 | 32 (1) | 52.3 GiB | 6.75 MiB | 31 x 8 experts, about 1.6 GiB |
| Ling-1T, Ring-1T | 80 (4) | 513 GiB | 27 MiB | 76 x 8 experts, about 16 GiB |

Ling-flash-2.0 is the main target. Its resident part (attention, shared experts, dense FFN, router, embeddings and output) is about 3B parameters, about 2 GiB at Q4_K_M. With all experts in one type:

| Cache | Ling-flash-2.0: slots | max ubatch |
|---|---|---|
| 512M | 75 | 9 |
| 1G | 151 | 18 |
| 2G | 303 | any |
| 4G | 606 | any |

The ubatch is not limited once the cache holds the 256 experts of a layer. With 7936 experts in all the hit rate at these sizes is low, and a token without hits reads more than with Ling-3.2-air, so a cache of 4 GiB or more is a better start than the default 512M. Ling-mini-2.0 fits in memory on most machines, LongHaul gains little there. Ling-1T loads, but its resident part (about 20B parameters) and its reads per token make it impractical on a laptop. Community quants that give some layers other expert types make more groups, see [How it works](#how-it-works).

The Ring 2.0 repos ship a short chat template without tool calls or a system prompt. Use the Ling 2.0 template with `--chat-template-file models/templates/inclusionai-Ling-mini-2.0.jinja`. No released Ling 2.0 config has an MTP layer. If a file has one, it is not loaded.

## Sizing for Sarvam-30B

Sarvam-30B also uses the arch `bailingmoe2`, with a head dim of 64, full rotary and no routing groups. It has 19 layers (1 dense lead) with 128 experts each, 6 used per token, plus a shared expert. The numbers below are from the tensor sizes of `sarvam-30b-Q4_K_M.gguf` (6 split files), not measured:

- The experts on disk are 16.2 GiB, the resident part is about 2.0 GiB.
- The file has two expert groups: 10 MoE layers have Q4_K experts (6.75 MiB per expert), 8 have a Q6_K down tensor (7.8 MiB per expert).
- A token without hits reads 18 x 6 experts, about 0.76 GiB.
- There are 2304 experts in all. The default 512M cache holds about 70 of them, so a cache of a few GiB is a better start.

The file above uses a SentencePiece vocab (tokenizer model `llama`). Files from the upstream converter use the tokenizer model `gpt2` with the pre-tokenizer `sarvam-moe`. This fork does not load those yet, and its converter does not take `SarvamMoEForCausalLM`. The chat template in the file works without `--chat-template-file`.

## Sizing for Ling-3.2-air

Ling-3.2-air (arch `bailingmoe3`) has 42 layers: layers 0-1 have a dense FFN, layers 2-41 have 512 experts each, 8 used per token, plus a shared expert. Its attention is hybrid: 35 KDA (linear attention) layers and 7 MLA layers. The file also has an MTP layer (block 42), which this fork does not load. Only text input is supported.

The numbers below are computed from the tensor types in the header of bartowski's `Ling-3.2-air-Q4_K_M` (74.9 GiB), not measured. The experts of layers 2-41 are 69.5 GiB, about 3.2 MiB each at Q4_K. The resident part (attention, shared experts, dense FFN, router, embeddings and output) is about 3.7 GiB, and the MTP layer (1.6 GiB) stays on disk. Without any hits a token reads about 40 x 8 x 3.2 MiB, about 1 GiB.

That file has 5 expert layouts (Q4_K/Q6_K/Q6_K in layers 2-10, Q5_K or Q6_K down in 3 layers, Q8_0 in layer 41, Q4_K in the other 27), so the budget is split as described above. Its smallest working cache is about 163 MiB. A file with all experts in one type (Q4_K below) gets larger ubatches from the same cache:

| Cache | Q4_K_M: slots | Q4_K_M: max ubatch | All Q4_K: slots | All Q4_K: max ubatch |
|---|---|---|---|---|
| 512M | 138 | 1 | 161 | 20 |
| 1G | 271 | 3 | 323 | 40 |
| 2G | 546 | 6 | 647 | any |
| 4G | 1094 | 13 | 1294 | any |

With one layout the ubatch is not limited once the cache holds the 512 experts of a layer. The ubatch limit slows prompt processing only. With 512 experts per layer the hit rate at these sizes is low, so a cache of 2-4 GiB is a better start than the default 512M. All experts at Q4_K are about 63 GiB.

To give every expert one type, quantize from a BF16 or F16 GGUF with `llama-quantize --tensor-type 'ffn_(gate|up|down)_exps=q4_k'` (see [tools/quantize](../tools/quantize/README.md)).

## Sizing for Kolibri 1.1

Kolibri 1.1 (arch `kolibri1`, shared with Kolibri 1) has 50 layers: layers 0-1 have a dense FFN, layers 2-49 have 384 experts each, 6 used per token, plus a shared expert. 40 layers use sliding-window attention (513 tokens). The other 10 use sparse attention: each query attends to the 2048 keys an indexer selects, plus the first 8 and the last 128 keys. Only 4 of the sparse layers keep their own K/V, the others read it from an earlier layer, so the KV cache is small: about 8 KiB per token at F16, 2 GiB at the full 262144 context. Kolibri 1 has full attention in these layers. Only text input is supported.

The numbers below are computed from the tensor types in the header of the official `Q4_K_M` (42.4 GiB), not measured. The experts of layers 2-49 are 40.7 GiB: 23 layers have Q4_K/Q4_K/Q6_K experts (2.43 MiB each), 25 layers have Q4_K experts (2.11 MiB each). The resident part is about 1.6 GiB. Without any hits a token reads about 48 x 6 x 2.3 MiB, about 650 MiB.

The two layouts make two groups. The smallest working cache is about 32 MiB. A file with all experts in Q4_K gets larger ubatches from the same cache:

| Cache | Q4_K_M: slots | Q4_K_M: max ubatch | All Q4_K: slots | All Q4_K: max ubatch |
|---|---|---|---|---|
| 512M | 223 | 18 | 241 | 40 |
| 1G | 448 | 36 | 484 | any |
| 2G | 901 | any | 969 | any |
| 4G | 1804 | any | 1940 | any |

The ubatch is not limited once every group holds the 384 experts of a layer. With 18432 experts in all, the hit rate at these sizes is low, so a cache of 2-4 GiB is a better start than the default 512M.

The IQ1 / IQ2 files (for example `IQ2_XXS-GSQ-RCO-2.00bpw`, 17.6 GiB) mix IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS and IQ2_S per tensor, which gives 25 expert layouts. Each layout is its own group, so the smallest working cache is about 161 MiB, and the ubatch stays small: 2 tokens at 512M, 5 at 1G, 11 at 2G and 22 at 4G. Generation works as with the other files, but prompt processing is slow. For LongHaul, use the Q4_K_M file, or give every expert one type as above.

The sparse attention reads one KV stream. With several sequences (`-np` greater than 1) also pass `--kv-unified`, otherwise the context fails to load with an error that says so. `llama-server` with the default (auto) number of slots already uses a unified KV cache.

## Sizing for Flint v1.1

Flint v1.1 (arch `flint`) has 49 layers: layers 0-1 have a dense FFN, layers 2-48 have 256 experts each, 6 used per token, plus a shared expert. 14 layers use full attention without RoPE, the other 35 use sliding-window attention (513 tokens) with RoPE, all with learned attention sinks. The KV cache of the full layers is 28 KiB per token at F16, 7 GiB at the full 262144 context; the sliding layers keep only their window. Only text input is supported.

The numbers below are computed from the tensor types in the header of unsloth's `flint-v1.1-UD-Q4_K_XL` (23.4 GiB), not measured. The experts of layers 2-48 are 21.4 GiB: 46 layers have Q4_K/Q4_K/Q5_K experts (1.81 MiB each), 1 layer has Q5_K/Q5_K/Q6_K experts (2.20 MiB each). The resident part is about 2 GiB. Without any hits a token reads about 47 x 6 x 1.81 MiB, about 540 MB.

The two layouts make two groups. The smallest working cache is about 28 MiB. A file with all experts in Q4_K gets larger ubatches from the same cache:

| Cache | UD-Q4_K_XL: slots | UD-Q4_K_XL: max ubatch | All Q4_K: slots | All Q4_K: max ubatch |
|---|---|---|---|---|
| 512M | 266 | 10 | 302 | any |
| 1G | 534 | 22 | 605 | any |
| 2G | 1063 | any | 1212 | any |
| 4G | 2160 | any | 2426 | any |
| 8G | 4362 | any | 4853 | any |

The ubatch is not limited once every group holds the 256 experts of a layer. With 12032 experts in all, a cache of 4-8 GiB is a good start on a 24 GB Mac, and about 22 GiB holds every expert of the UD-Q4_K_XL file.

Flint scales the inputs of the expert down projection by a power of two before the multiplication and back after it, so that they stay in the F16 range (as upstream llama.cpp does for this model). `LLAMA_MOE_AMAX_SKIP=1` turns this off, which is a little faster but can give inf or NaN on some tokens.

## Sizing for GLM-5.3-Flash

GLM-5.3-Flash (arch `glm5-next`, 320B parameters, 18B active) has 45 layers: layers 0-2 have a dense FFN, layers 3-44 have 288 experts each, 8 used per token, plus a shared expert. Its attention is hybrid: 34 KDA (linear attention) layers and 11 MLA layers with sparse attention, where each query attends to the 2048 keys an indexer selects from pools of 4 keys. There is no RoPE. The residual stream is 4 streams wide (mHC). The file also has an MTP layer (block 45), which this fork does not load. Only text input is supported.

The numbers below are computed from the tensor types in the headers of unsloth's `UD-Q4_K_XL` (186 GiB) and `UD-IQ2_XXS` (95 GiB) files, not measured:

| | UD-Q4_K_XL | UD-IQ2_XXS |
|---|---|---|
| Experts on disk | 176.8 GiB | 88.6 GiB |
| Resident part (with the MTP layer's other weights) | 9.2 GiB | 6.2 GiB |
| One expert (gate, up and down) | 14.5 MiB | 7.2 MiB |
| Expert layouts | 3 | 3 |
| No-hit read per token (42 x 8 experts) | 4.8 GiB | 2.4 GiB |
| Smallest working cache | 381 MiB | 200 MiB |

GLM reads the most per token of the models here, about 4 times Ling-3.2-air, and its experts are 4.4 times larger. Generation speed is bound by the SSD speed and the hit rate. The ubatch limit and the share of the experts that the cache holds:

| Cache | UD-Q4_K_XL: max ubatch | UD-Q4_K_XL: experts cached | UD-IQ2_XXS: max ubatch | UD-IQ2_XXS: experts cached |
|---|---|---|---|---|
| 512M (default) | 1 | 0.3% | 1 | 0.6% |
| 2G | 2 | 1.1% | 5 | 2.3% |
| 4G | 5 | 2.3% | 10 | 4.6% |
| 8G | 10 | 4.5% | 21 | 9.3% |
| 16G | 22 | 9.0% | any | 18% |

The model loads with the default 512M, but prompt processing then runs one token per ubatch and almost nothing is cached. Use at least `-lhc 4G` with the IQ2_XXS file and `-lhc 8G` with the Q4_K_XL file.

The default context is the model's 1M tokens. The MLA latent and the indexer rows take about 19 KiB per token at F16, so 2.4 GiB at 128K and about 19 GiB at 1M. Set the context with `-c`, for example `-c 131072`. Without it, `--fit` lowers the context only if the default does not fit in memory. The KDA state is about 146 MiB per sequence.

Other limits:

- `-sm tensor` is not supported for this arch and fails with an error.
- Speculative decoding with a draft model (`-md`) is not tested with GLM. The model has no recurrent rollback, so the server falls back to state checkpoints.
- The model card recommends `--temp 1.0 --top-p 0.95`. The template turns reasoning on for every turn; `reasoning_effort` (`low`, `high`, default `max`) sets its length.
- Long reasoning can turn into repeated words ("hmm hmm hmm"). This is a model issue, reported at [zai-org/GLM-5 #146](https://github.com/zai-org/GLM-5/issues/146), [#168](https://github.com/zai-org/GLM-5/issues/168) and [llama.cpp #31875](https://github.com/ggml-org/llama.cpp/issues/31875), not a bug in this fork.

## Sizing for Hy4-flash

Hy4-flash (arch `hy_v4_flash`) has 42 layers: layer 0 has a dense FFN, layers 1-41 have 512 experts each, 16 used per token, plus a shared expert. The routed experts run at a latent width of 1536 between a down and an up projection, and only the routed experts are kept on disk. 12 layers use sparse attention (MLA with an indexer that selects pools of 4 keys), the other 30 use sliding-window attention (512 tokens). Engram modules on 4 layers add hashed n-gram embeddings from one large table. Text and images are supported (`--mmproj`).

The numbers below are computed from the header of AtomicChat's `Hy4-flash-AD-IQ2_S-IQ2_XXS` (78.9 GiB in two files), not measured. The routed experts are 38.6 GiB, 1.881 MiB each (IQ2_XXS gate and up, IQ2_S down), in one layout, so the cache has one group. The resident part (attention, shared experts, latent projections, router, embeddings and output) is about 7.1 GiB. Without any hits a token reads about 41 x 16 x 1.881 MiB, about 1.2 GiB.

| Cache | Slots | Max ubatch |
|---|---|---|
| 512M | 272 | 17 |
| 1G | 544 | any |
| 2G | 1088 | any |
| 4G | 2177 | any |

The smallest working cache is about 30 MiB (16 slots). From 963 MiB the cache holds the 512 experts of a layer and the ubatch is not limited. With 20992 experts in all, the hit rate at these sizes is low, so use at least `-lhc 1G`, and 2-4 GiB for a better hit rate.

The Engram table (the second file, 33.2 GiB at Q4_0) is not a LongHaul tensor. It stays in the mapped file and its rows are read on demand: each token reads 64 rows of 54 bytes. The pages it touches stay in the OS page cache, which grows with use and shares the unified memory of a Mac with the LongHaul cache. The KV cache is small: about 19.5 KiB per token for the 12 sparse layers at F16 (624 MiB at 32k), plus about 34 MiB for the sliding layers at `-ub 512`.

```bash
./build/bin/llama-server -hf AtomicChat/Hy4-flash-GGUF:IQ2_XXS -lhc 2G
```

- **Images:** the rows of an image share one position, so the sliding-window cache cannot free a cell while an image is decoded. Use `-b` and `-ub` of at least the image tokens + 512 (up to 4096 + 512 for the largest images, so `-b 4608 -ub 4608` fits every image). The requested `-ub` sets the size of the sliding-window cache, also when LongHaul reduces the ubatch for the expert cache, so the expert cache size does not limit images. A larger `-ub` makes the sliding-window cache larger (about 34 KiB per cell). When an image does not fit, the log names the `-b` and `-ub` that fit.
- **Reasoning:** the chat template takes `reasoning_effort` `high` (default), `max` or `no_think`. To turn thinking off, use `no_think`: `--reasoning-effort no_think`, or `"reasoning_effort": "no_think"` in a request. `--reasoning off` and `"reasoning_effort": "none"` do not turn it off for this template.
- **Several sequences:** the sparse attention reads one KV stream, so with `-np` greater than 1 the context uses a unified KV cache (logged as a warning).
- The files have no `rope.dimension_sections`. The checkpoint's sections [12, 10, 10, 0] are used, so text and images use M-RoPE and context shift is not available.
- The MTP block of other Hy4-flash files is not loaded.

## Sizing for DeepSeek-V4.1-Flash

DeepSeek-V4.1-Flash (arch `deepseek41`) has 40 layers with 384 experts each, 6 used per token, plus a shared expert. The releases DeepSeek-V4.1-Flash, -1017 and -1214 have the same architecture and differ in the prompt format. Every layer reads a window of the last 128 tokens. From layer 2 on, the layers also read compressed rows of the whole history, which 4 layers write and the others share, and an indexer selects 512 of them per token. Engram modules on 2 layers add hashed n-gram embeddings from two large tables. Text and images are supported (`--mmproj`).

The numbers below are computed from the headers of the published files, not measured. The model was only run with small random weights.

| File | Routed experts | Per expert | Engram tables | Resident | Read per token without hits |
|---|---|---|---|---|---|
| unsloth UD-Q4_K_XL | 269.0 GiB (MXFP4) | 17.93 MiB | 194.6 GiB (Q8_0) | 8.5 GiB | 4.2 GiB |
| ISTA IQ1_S | 91.0 GiB (Q1_0 to IQ2_XS) | 4.7 to 9.8 MiB | 103.0 GiB (IQ4_NL) | 5.7 GiB | 1.4 GiB |

The cache of the unsloth file has one group:

| Cache | Slots | Max ubatch |
|---|---|---|
| 512M | 28 | 4 |
| 2G | 114 | 19 |
| 4G | 228 | 38 |
| 8G | 456 | any |
| 16G | 913 | any |

The smallest working cache is about 108 MiB (6 slots). From 6.7 GiB the cache holds the 384 experts of a layer and the ubatch is not limited. The ISTA file has 9 expert layouts, so the cache is split into 9 groups: the smallest working cache is about 380 MiB, and a cache of 8 GiB gives a ubatch of only about 10 tokens, which makes prompt processing slow. There are 15360 experts in all, so the hit rate at these sizes is low and the SSD speed sets the generation speed.

The Engram tables are not LongHaul tensors. They stay in the mapped file and their rows are read on demand (`-lzm, --lazy-mode auto`, the default): each token reads 48 rows of 272 bytes (Q8_0). The pages they touch stay in the OS page cache.

The KV cache is small: about 3.1 KiB per token at F16 (100 MiB at 32k, 3.1 GiB at the full 1M context), plus about 40 KiB for each cell of the window (128 tokens + `-ub`).

```bash
./build/bin/llama-server -m DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-00001-of-00009.gguf -lhc 8G -c 65536
```

- **KV types:** the cache stores plain rows, so `tbq3_0` and `tbq2_0` fall back to `q8_0` with a warning, and FP8 types are refused.
- **Reasoning:** the chat template takes `reasoning_effort` `minimal` and `low` (budget 50), `medium`, `high` and `xhigh` (75, the default), `max` (100), or a number from 1 to 100 (as a number in `chat_template_kwargs`). To turn thinking off, use `--reasoning off`, or `"reasoning_effort": "none"` in a request. Past reasoning is dropped from the prompt, unless the request has tools.
- **Images:** at most 1024 tokens each. An image is decoded with the normal causal mask, so any `-ub` works.
- **Several sequences:** the sequences of a prompt that is shared between them must have the same tokens before the shared part, because of the n-gram hashes.
- **Not supported:** the DSpark draft layers (they are not loaded), `-sm tensor`, and context shift.

## Reading the stats

At exit the cache logs one line per batch class:

```
llama_moe_cache: ubatch <= 8: hits = ..., misses = ..., hit rate = ...%, read = ... MiB, local ... MiB in ... s (... MiB/s), read ahead ... MiB (...%)
```

`read` counts all misses, `local` the ones this host read from its own file (all of them without RPC servers that read for themselves) or copied from the RAM store (`, from RAM ... MiB` at the end of the line with `-lhr`). The time and speed are for the local reads only. `read ahead` is the part of `local` that the prefetch had read before the layer needed it (the line has it only if there is any); its reads of wrong guesses are not counted. If the read time is most of the run time, a larger cache helps. To compare I/O thread counts, run `llama-bench` with `LLAMA_LONGHAUL_IO_THREADS` set to 1, 2, 4 and 8 and compare the MiB/s.

With the expert split it also logs one line per device:

```
llama_moe_cache: RPC0: share target 60.0%, measured ...%, ... of 128 experts per layer, hits = ..., misses = ..., hit rate = ...%, read = ... MiB (by the server), moved in ..., out ...
```

`measured` is the share of the selected experts that the device computed over the whole run, so it includes the time before the moves. The experts per layer are the ones it owns at exit, on average over the layers. `moved in` and `out` count the experts the rebalance moved to and from the device. Many moves on a long run mean that the routing changes a lot; each move costs a read on the new device.

`LLAMA_MOE_CACHE_TRACE=<file>` writes the selected experts of each lookup to a file, to replay the routing offline with `scripts/longhaul_trace_replay.py` (which mirrors the C++ per-group slot allocator and coalesced transfer job sizing).

Additional opt-in / diagnostic environment variables for RAM-backed and CUDA hosts:

- `LLAMA_LONGHAUL_KEEP_CACHE=1`: skip `POSIX_FADV_RANDOM` and per-read `POSIX_FADV_DONTNEED`, keeping the OS page cache warm (and avoiding per-read `fadvise` syscalls on `tmpfs`).
- `LLAMA_LONGHAUL_MMAP_READ=1`: copy directly from the existing file `mmap` into staging buffers instead of `pread` (bounds-checked with `pread` fallback; use only on stable backing files where `SIGBUS` truncation cannot occur).
- `LLAMA_LONGHAUL_ASYNC_UPLOAD=0|1`: double-buffered pinned async CUDA H2D uploads for large prefill batches (`n_tokens > 8`) on verified single-device CUDA setups (default `0`; synchronous uploads everywhere else).

## Tests

`LLAMA_LONGHAUL_RESIDENT=1` with a cache size of 0 keeps the experts in the mapped file without a RAM bound. It exists for tests that compare against the old behavior. `test-llama-archs` checks LongHaul against the same file with its experts in the mapped file, or against the model in memory, for caches from 2 slots to all experts. For `qwen35moe` it also checks files with separate gate and up experts, with two expert groups, and with an MTP block. For `bailingmoe2` it checks files with separate and merged gate and up experts, with two expert groups, with Q8_0 experts, with an MTP layer and with 40 MoE layers, and files with the Sarvam-30B shape (head dim 64, full rotary, one routing group). For `bailingmoe3` it checks files with several expert layouts, split files and a file with an MTP layer. For `qwen4exp` it checks files with separate and merged gate and up experts, with two expert groups and with an MTP block, the n-gram table read on demand, a small indexer top-k so that the sparse attention runs on the ubatches that the cache limits, and a file with the Qwen4-35B-A3B ratios (16 n-gram heads, 8 of 16 experts used, two expert groups). For `qwen35moe` with the Qwen3.5-122B-A10B ratios (4 value heads per key head, 8 of 16 experts used) it checks the expert types of the lmstudio files (Q4_K gate and up with Q4_K and Q6_K down, two expert groups; Q8_0) and split files. For the `qwen4exp` MTP draft (`mtp-*.gguf`) it checks that the main file skips the block, that the MTP context gives the same outputs for any batch split and on the GPU with its expert cache as on the CPU, and that `draft-mtp` drafts the tokens the block makes from the final sequence, with greedy output equal to no drafts. For `kolibri1` it checks F32, Q8_0 and NVFP4 experts, two expert groups, a Q8_0 KV cache and a Kolibri 1 file, with a 400-token prompt and decode steps, so that the sparse attention selects keys from the pool of blocks. For `flint` it checks F32, Q8_0 and NVFP4 experts, two expert groups and a Q8_0 KV cache with a 400-token prompt (past the sliding window) and decode steps, and the same logits with `LLAMA_MOE_AMAX_SKIP=1`. For `glm5-next` it checks files with an MTP layer, several expert layouts, split files and Q8_0 and NVFP4 experts, and the save, restore and copy of a sequence with its indexer cache. For `hy_v4_flash` it checks F32 experts and Q8_0 experts with a second layout, a Q8_0 KV cache, a 400-token prompt with decode steps, that the Engram table stays in a CPU buffer, and an image-sized run of 300 embeddings at one position with a 1-token ubatch. With `GGML_METAL_DEVICES=2` (two emulated Metal devices) it also checks every LongHaul arch with its layers split over the two devices, and with the expert split at several shares, with the KV cache on either device, with cache sizes per device and with the rebalance moving experts at every graph. For every LongHaul arch it checks the RAM store (`-lhr`) for the smallest, a middle and a 512 MiB cache, for prompts and decode steps, that the store is read once, that a headroom larger than the RAM fails the load, and with the second device a layer split that shares one store and that the expert split fails. `test-expert-share` checks the expert ownership and the rebalance rule, and `test-arg-expert-split` checks how `-es`, `-kvd`, `-lhcd` and `-lhr` are read. For the KV cache types it checks `inkling2` and `inkling2_loop` with 128-wide, 32-wide and mixed 128/96-wide heads against an f16 cache (verifying fused indexed bias is enabled), for `q8_0`, `q4_0`, `iq4_nl`, `tbq3_0`, `tbq2_0` and `tbq3_0` with a `q8_0` sliding-window cache, with a prompt longer than the ubatch and decode steps, on the CPU and the GPU; that a TBQ cache restores from a saved state, that TBQ is refused where rotation cannot be built (e.g. MLA `kv_lora_rank` not divisible by 32), that the cache rotation is its own inverse for n = 32 and 128, the K-shift of a `tbq3_0` cache on `bailingmoe2`, and MLA and sparse-attention TBQ/IQ4_NL runs on `bailingmoe3` (with unified `kv_rows`, state save/load, K-shift and FA refusal), `glm5-next`, `hy_v4_flash` (including SWA `q8_0`, 128-wide and 96-wide rotated TBQ indexers and 80-wide `q8_0` fallback) and `qwen4exp` (with rotated TBQ indexer, `indexer_score` NMSE and state save/load). For `deepseek41` it checks bad compression and Engram metadata, files without Engram, the router bias of image tokens, decode in steps, flash attention off, state save/load, a restored checkpoint after another tail, rollback, two sequences in one batch, quantized caches, and an image decoded with a small `-ub`. `test-llama-archs --rpc` (CTest label `rpc`) starts an RPC server on a thread of the test, on `127.0.0.1` only, and checks the experts read by the server and the experts sent from the client against the local GPU.
