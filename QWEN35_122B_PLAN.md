# Qwen3.5-122B-A10B (lmstudio-community GGUF) on LongHaul: plan

Goal: run [lmstudio-community/Qwen3.5-122B-A10B-GGUF](https://huggingface.co/lmstudio-community/Qwen3.5-122B-A10B-GGUF) (base model [Qwen/Qwen3.5-122B-A10B](https://huggingface.co/Qwen/Qwen3.5-122B-A10B)) in this fork, with its routed experts on disk behind the LongHaul cache, as the Qwen 3.5 / 3.6 35B-A3B runs today.

Constraints: the model is not downloaded or run. GGUF headers are read with HTTP range requests (metadata and tensor list only). The HF repo gives `config.json`, `tokenizer.json` and the template (no weights). All checks in the repo are code-level tests that run in memory. Commits follow AGENTS.md (`Assisted-by:` trailer, each one approved by you, nothing pushed).

Status: implemented (2026-12-05), not committed. See section 6.

---

## 1. Facts (checked 2026-12-05)

### 1.1 The main point

The arch is `qwen35moe`, which the fork supports since QWEN35_PLAN.md. **No runtime code change is needed.** The real headers load in the no-alloc path of the loader (`llama-fit-params` on header-only sparse copies of the files, section 1.6): all 879 tensors match what `src/models/qwen35moe.cpp` creates, and the LongHaul cache, KV cache and recurrent state plan without errors for all three quants.

What the 122B has that no test covers today:

| | Qwen3.5/3.6-35B-A3B (tested) | Qwen3.5-122B-A10B | test-llama-archs fixture |
|---|---|---|---|
| GDN key heads : value heads | 16 : 32 (ratio 2) | 16 : 64 (**ratio 4**) | 2 : 2 (ratio 1) |
| Experts used | 8 of 256 | 8 of 256 | 2 of 16 |
| Expert types (lmstudio Q4_K_M) | - | Q4_K gate/up, Q6_K down in 24 layers, Q4_K down in 24 | F32 / F16 |
| Files | 1 | **2 to 4 split files** | 1 (split files tested for `bailingmoe3` only) |

### 1.2 The model (`config.json` and the GGUF header)

- 48 layers: 36 Gated DeltaNet layers, 12 full attention layers (`full_attention_interval = 4`).
- Hidden 3072, vocab 248320, context 262144.
- Attention: 32 Q heads, 2 KV heads, head dim 256, rope dim 64, IMROPE sections [11, 11, 10, 0], freq base 1e7.
- GDN: 16 key heads, 64 value heads, head dim 128, conv kernel 4 (inner 8192, conv dim 12288).
- MoE in every layer: 256 experts (1024 wide, separate gate/up/down), 8 used, plus a shared expert (1024 wide).
- HF has `mtp_num_hidden_layers = 1`, but the lmstudio files have no MTP block (`n_layer_nextn = 0`).

### 1.3 The lmstudio files

| File | Split files | Expert layouts | Experts on disk | Bytes per expert | Resident weights | No-hit read per token |
|---|---|---|---|---|---|---|
| Q4_K_M | 2 (74.2 GB) | 24 layers Q4_K/Q4_K/Q6_K, 24 layers all Q4_K | 65.4 GiB | 5.84 MiB, 5.06 MiB | 3.7 GiB | 2.04 GiB |
| Q6_K | 3 (100.3 GB) | 48 layers all Q6_K | 88.6 GiB | 7.38 MiB | 4.8 GiB | 2.77 GiB |
| Q8_0 | 4 (129.9 GB) | 48 layers all Q8_0 | 114.8 GiB | 9.56 MiB | 6.2 GiB | 3.59 GiB |

Plus `mmproj-Qwen3.5-122B-A10B-BF16.gguf` (`qwen3vl_merger`, 27 blocks, 1152 wide, 16 heads, no deepstack, output 3072).

Header keys: `tokenizer.ggml.pre = qwen35`, EOS 248046 `<|im_end|>`, PAD 248044, `add_bos_token = false`, `general.sampling.top_k/top_p/temp = 20 / 0.95 / 0.6`. The chat template is byte-identical to the HF `chat_template.jinja` and to `models/templates/Qwen3.5-4B.jinja`, which `test-chat` already covers.

### 1.4 V head order

The converter reorders the V heads from grouped to tiled order (`conversion/qwen.py`, `_LinearAttentionVReorderBase`) so that ggml can broadcast the key heads. With ratio 4 a file in the other order would give wrong output without any error. Checked on real data with range requests of 256 bytes each: `blk.0.ssm_a` of the Q4_K_M file equals `-exp(A_log)` of HF layer 0 in tiled order (max error 5e-6; 135 in grouped order), and `blk.0.ssm_dt.bias` equals `dt_bias` in tiled order exactly (7.7 in grouped order). So the lmstudio files use the order the runtime expects.

### 1.5 Tokenizer

The fork's `test-tokenizer-0-qwen35` vocab is an older 152k vocab (and is gitignored, see `ctest-known-failures`). So the real 248k vocab was checked here: `llama-tokenize` on the Q4_K_M header (vocab only) gives the same ids as HF `tokenizers` 0.22.2 (`tokenizer.json` from the HF repo, kept in `.cache/qwen35-122b-tokenizer/`) on 27 texts: ASCII, digits, contractions, whitespace runs, CJK, Korean, Cyrillic, Arabic, Devanagari, emoji with ZWJ, code, the chat special tokens, a tool call, URLs, NBSP, full-width text, CR/LF. 27 of 27 match.

### 1.6 LongHaul (no-alloc loads of the real headers, `-c 32768`)

The slots are per group and shared by the layers of the group. The ubatch limit is the slots of the smallest group / 8.

| Cache | Q4_K_M: slots per group | Q4_K_M: max ubatch | Q6_K: slots | Q6_K: max ubatch | Q8_0: slots | Q8_0: max ubatch |
|---|---|---|---|---|---|---|
| 512M | 45 / 45 | 5 | 68 | 8 | 52 | 6 |
| 1G | 92 / 92 | 11 | 137 | 17 | 106 | 13 |
| 2G | 186 / 186 | 23 | 276 | any | 213 | 26 |
| 4G | 374 / 374 | any | 553 | any | 427 | any |
| 8G | 750 / 750 | any | 1108 | any | 855 | any |

Q4_K_M with `-lhc 2G -c 32768` on an M5 with 24 GB: 6.4 GiB of GPU memory (3.4 GiB weights, 0.75 GiB KV, 0.15 GiB recurrent state, 2 GiB cache, 0.1 GiB compute). The token embedding (0.4 GiB) stays on the CPU. Without `-c` the context is 262144 and the KV cache needs 6 GiB.

### 1.7 Download

`-hf lmstudio-community/Qwen3.5-122B-A10B-GGUF[:Q4_K_M]` resolves the split files and the mmproj with the generic code in `common/download.cpp`. Not covered by `test-model-resolution` yet.

---

## 2. Decisions (made by me, override any of them)

| # | Decision | Why |
|---|---|---|
| D1 | No runtime change. | 1.1, 1.4, 1.5 and 1.6 show the files load and plan as they are. |
| D2 | Cover the 122B shapes with tests instead: a `qwen35moe` LongHaul case with the real ratios (GDN ratio 4 at head dim 128, 8 experts used), the lmstudio Q4_K_M and Q8_0 expert layouts, and 2 split files. | These are the parts of the 122B that differ from what is tested (1.1). LongHaul compares the cache with the same file read from the mapping, so the K-quant blocks and the split offsets are checked byte for byte. |
| D3 | GDN ops at the exact 122B shape in `test-backend-ops` (16 key heads, head dim 128, ratio 4): decode, the 5-token ubatch of a 512M cache, and the replay. | Prefill at this shape exists, decode and replay do not. This is the CPU vs Metal check of the ratio. |
| D4 | The scratch checks of 1.4 to 1.6 stay out of the repo. | They need the network or the real header (11 MB). The results are recorded here and in `docs/longhaul.md`. |

---

## 3. Changes

- `tests/test-llama-archs.cpp`:
  - `set_qwen35moe_real_ratios()`: 2 key heads, 8 value heads of 128 (ratio 4), expert width 256 (K-quant rows need multiples of 256).
  - `longhaul_variant` gets the types of the gate/up and down experts (default F32, and F16 for the mixed layer as before). The variant writer quantizes them with `ggml_quantize_chunk`.
  - `test_longhaul`: a `qwen35moe` entry with the real ratios and 8 of 16 experts used, variants `Q4_K_M layout` (Q4_K gate/up and down, Q6_K down in layer 1, two groups) and `Q8_0`. The `Q4_K_M layout` variant also runs as 2 split files.
  - The split-file check of `test_longhaul_bailingmoe3` moves to a helper used by both.
- `tests/test-backend-ops.cpp`: D3.
- `tests/test-model-resolution.cpp`: the repo listing (1.7).
- `docs/longhaul.md`: the 122B rows from 1.3 and 1.6 instead of the estimates.
- `README.md`: the 122B in the fork notice and a quick start line.

---

## 4. Tests run (code-level only)

`test-llama-archs` (full run and `-a qwen35moe`), `test-backend-ops -o GATED_DELTA_NET` on Metal, `test-model-resolution`, `test-chat`.

---

## 5. Risks

- **Speed.** About 2 GiB read per token at Q4_K_M with no hits; 8 of 256 experts in 48 layers gives low hit rates at small caches. Start with `-lhc 4G` (no ubatch limit) on a 24 GB Mac. Not measured.
- **Images.** The mmproj loads by its header (1.3), but no image was run.
- **Not covered:** the output on real weights. The tiled V order (1.4) and the tokenizer (1.5) were the parts a random test cannot check.

---

## 6. Status

All of section 3 is implemented. Nothing is committed. No weights were downloaded or run: only the GGUF headers (about 11 MB per first split file, written into sparse files in the scratchpad for the no-alloc loads, then deleted), two 256-byte tensors per side for 1.4, and the HF `config.json`, `tokenizer.json`, `tokenizer_config.json` and `chat_template.jinja`.

Test results on this Mac (Metal, M5):

- `test-backend-ops -o GATED_DELTA_NET -b MTL0`: 94/94 OK, the new 122B shapes included (decode, 5-token ubatch, replay with keep on and off, 257-token prefill with replay).
- `test-llama-archs -a qwen35moe`: OK. The new entry (`real ratios, 8 used`): Q4_K_M layout at 8, 15 and 16 slots and 512 MiB, 1 and 16 I/O threads, 2 split files, the three error cases; Q8_0 at the same four caches. NMSE at most 2.2e-7.
- Full `test-llama-archs`: exit 0, no FAIL. The Ling split check runs through the new helper and passes.
- `test-model-resolution`, `test-chat`: OK.
