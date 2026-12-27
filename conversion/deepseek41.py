from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Callable, Iterable, TYPE_CHECKING, cast

import numpy as np
import torch

if TYPE_CHECKING:
    from torch import Tensor

from .base import LazyTorchTensor, MmprojModel, ModelBase, TextModel, gguf


# The Engram hash constants of inference/engram.py. They are stored in the GGUF, because the runtime has
# neither the normalizers of the HF tokenizer nor the random generator of numpy.

def _is_prime(n: int) -> bool:
    if n < 2 or n % 2 == 0:
        return n == 2
    return all(n % d for d in range(3, math.isqrt(n) + 1, 2))


def engram_primes(n_layers: int, max_ngram_size: int, n_heads: int, vocab_size: int) -> list[list[int]]:
    """Bucket counts per Engram layer, flat in [n-gram size][head] order. A prime is never used twice."""
    seen: set[int] = set()
    layers = []
    for _ in range(n_layers):
        sizes = []
        for _ in range(max_ngram_size - 1):
            cur = vocab_size - 1
            for _ in range(n_heads):
                cur += 1
                while cur in seen or not _is_prime(cur):
                    cur += 1
                seen.add(cur)
                sizes.append(cur)
        layers.append(sizes)
    return layers


def engram_multipliers(layer_ids: list[int], max_ngram_size: int, compressed_vocab_size: int) -> list[int]:
    """Odd hash multipliers, flat in [layer][lookback] order. token * multiplier always fits in int64."""
    bound = max(1, (np.iinfo(np.int64).max // compressed_vocab_size) // 2)
    out: list[int] = []
    for layer_id in layer_ids:
        values = np.random.default_rng(10007 * layer_id).integers(low=0, high=bound, size=(max_ngram_size,), dtype=np.int64)
        out += [int(v) * 2 + 1 for v in values]
    return out


def engram_token_map(dir_tokenizer: Path) -> tuple[list[int], int]:
    """Token id -> compressed id, tokens that normalize to the same text share one. Also returns the compressed vocab size."""
    from tokenizers import Regex, normalizers
    from transformers import AutoTokenizer

    tokenizer = cast(Any, AutoTokenizer.from_pretrained(dir_tokenizer))
    # a private-use char, so that a token of one space is not stripped to an empty string
    sentinel = "\ue000"
    normalizer = normalizers.Sequence([
        normalizers.NFKC(),
        normalizers.NFD(),
        normalizers.StripAccents(),
        normalizers.Lowercase(),
        normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
        normalizers.Replace(Regex(r"^ $"), sentinel),
        normalizers.Strip(),
        normalizers.Replace(sentinel, " "),
    ])
    backend = tokenizer.backend_tokenizer
    ids: dict[str, int] = {}
    token_map = []
    for token_id in range(len(tokenizer)):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            # a part of a UTF-8 sequence has no text to normalize
            key = backend.id_to_token(token_id)
        else:
            key = normalizer.normalize_str(text) or text
        token_map.append(ids.setdefault(key, len(ids)))
    return token_map, len(ids)


def _e8m0_to_float(scale: Tensor) -> Tensor:
    # older torch versions have no E8M0 type, there the scales are raw bytes
    if scale.dtype != torch.uint8:
        scale = scale.view(torch.uint8)
    return torch.exp2(scale.float() - 127.0)


def _check_e8m0(scale: Tensor, name: str) -> None:
    # an E4M3 value (2^-9 to 448) times 2^(e - 127) is exact in BF16 for e in [3, 246]
    raw = scale.view(torch.uint8)
    if raw.numel() and (int(raw.min()) < 3 or int(raw.max()) > 246):
        raise ValueError(f"{name}: E8M0 exponents out of [3, 246], the weights do not fit in BF16")


@ModelBase.register("DeepseekV41ForCausalLM")
@ModelBase.example("deepseek-ai/DeepSeek-V4.1-Flash-1214", "deepseek-ai/DeepSeek-V4.1-Flash-1017")
class DeepseekV41Model(TextModel):
    """DeepSeek-V4.1 text model.

    The routed experts keep their MXFP4 bits. The FP8 weights (E4M3 with one E8M0 scale per block) and the
    Engram tables are written as BF16, which holds them exactly, or as the type of --outtype f32 / q8_0.

    The Engram tables of all layers are one per_layer_token_embd tensor, with the PLE keys of hy_v4_flash.
    The DSpark draft layers (mtp.*) are not exported, the vision tower goes to the mmproj file.
    """

    model_arch = gguf.MODEL_ARCH.DEEPSEEK41

    # rows per chunk when the Engram table is written, 256 MiB as F32
    _ENGRAM_CHUNK_ROWS = 1 << 18

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._fp8_block = (32, 32)
        self._dense: set[str] = {"embed.weight", "head.weight"}
        self._engram_tables: dict[int, str] = {}
        self._source_dtypes = {name: gen().dtype for name, gen in self.model_tensors.items()}

        qc = self.hparams.get("quantization_config") or {}
        if qc.get("quant_method") != "fp8" or qc.get("scale_fmt") != "ue8m0" or qc.get("expert_dtype") != "fp4":
            raise ValueError("only the released FP8 checkpoint with FP4 experts is supported")
        self._fp8_block = tuple(qc["weight_block_size"])
        if self.hparams.get("gate_temp", 1.0) != 1.0:
            raise ValueError("gate_temp != 1 is not supported")
        if self.hparams.get("num_hash_layers", 0) != 0:
            raise ValueError("hash routed layers are not supported")

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, gen = item
        if name.startswith(("mtp.", "aligner.", "image_")):
            return None
        # these have no .weight or .bias suffix in the checkpoint
        if re.search(r"\.(hc_(attn|ffn)_(fn|base|scale)|attn_sink)$", name):
            name += ".weight"
        name = name.replace(".ffn.gate.bias_vl", ".ffn.gate.expert_bias_vl.bias")
        if name.endswith(".ffn.gate.bias"):
            name = name.removesuffix(".bias") + ".expert_bias.bias"
        return super().filter_tensors((name, gen))

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        hp = self.hparams
        w = self.gguf_writer

        w.add_rope_dimension_count(hp["qk_rope_head_dim"])
        w.add_q_lora_rank(hp["q_lora_rank"])
        w.add_sliding_window(hp["sliding_window"])
        w.add_attention_output_group_count(hp["o_groups"])
        w.add_attention_output_lora_rank(hp["o_lora_rank"])

        w.add_expert_feed_forward_length(hp["moe_intermediate_size"])
        w.add_expert_shared_count(hp["n_shared_experts"])
        w.add_expert_weights_scale(hp["routed_scaling_factor"])
        w.add_expert_weights_norm(hp["norm_topk_prob"])
        w.add_hash_layer_count(0)  # upstream llama.cpp reads this key
        w.add_swiglu_clamp_exp([hp["swiglu_limit"]] * self.block_count)
        w.add_swiglu_clamp_shexp([hp["swiglu_limit"]] * self.block_count)

        w.add_hyper_connection_count(hp["hc_mult"])
        w.add_hyper_connection_sinkhorn_iterations(hp["hc_sinkhorn_iters"])
        w.add_hyper_connection_epsilon(hp["hc_eps"])

        w.add_indexer_head_count(hp["index_n_heads"])
        w.add_indexer_key_length(hp["index_head_dim"])
        w.add_indexer_top_k(hp["index_topk"])
        w.add_attention_compress_ratios(hp["compress_ratios"])
        w.add_attention_compress_rope_freq_base(hp["compress_rope_theta"])
        w.add_attention_kv_source_layers(hp["kv_source_layer_ids"])
        w.add_indexer_source_layers(hp["index_source_layer_ids"])
        if hp.get("candidate_source_layer_id", -1) >= 0:
            w.add_indexer_candidate_source_layer(hp["candidate_source_layer_id"])
            w.add_indexer_candidate_top_k_blocks(hp["candidate_topk_blocks"])
            w.add_indexer_candidate_block_size(hp["candidate_block_size"])

        # GGUF has no empty arrays, so a model without Engram layers has no Engram keys
        if hp.get("engram_layer_ids"):
            self._set_engram_parameters()

    def _set_engram_parameters(self):
        hp = self.hparams
        w = self.gguf_writer
        layer_ids, max_ngram = hp["engram_layer_ids"], hp["engram_max_ngram_size"]

        primes = engram_primes(len(layer_ids), max_ngram, hp["engram_n_heads"], hp["engram_vocab_size"])
        if [sum(sizes) for sizes in primes] != hp["engram_num_embeddings"]:
            raise ValueError("the Engram bucket counts do not match engram_num_embeddings")
        # every multiplier depends on the compressed vocab size, so a wrong tokenizer would rehash the whole table
        token_map, n_compressed = engram_token_map(self.dir_model)
        if n_compressed != hp["engram_compressed_vocab_size"] or len(token_map) != hp["vocab_size"]:
            raise ValueError(f"the Engram token map ({len(token_map)} -> {n_compressed}) does not match the config")

        sizes = [size for layer in primes for size in layer]
        w.add_ple_layers(layer_ids)
        w.add_ple_ngram_size(max_ngram)
        w.add_ple_heads_per_ngram(hp["engram_n_heads"])
        w.add_embedding_length_per_layer_input(hp["engram_head_dim"])
        w.add_ple_layer_multipliers(engram_multipliers(layer_ids, max_ngram, n_compressed))
        # row offsets into the one table of all layers
        w.add_ple_head_offsets([sum(sizes[:i]) for i in range(len(sizes))])
        w.add_ple_head_vocab_sizes(sizes)
        w.add_engram_pad_token_id(hp["engram_pad_token_id"])
        w.add_engram_token_map(token_map)

    # replaces the generic pass, which does not know this scale layout
    def dequant_model(self):
        rows, cols = self._fp8_block

        def dequant(weight: Tensor, scale: Tensor) -> Tensor:
            n_out, n_in = weight.shape
            s = _e8m0_to_float(scale).repeat_interleave(rows, 0)[:n_out].repeat_interleave(cols, 1)[:, :n_in]
            return weight.float() * s

        for scale_name in [name for name in self.model_tensors if name.endswith(".scale")]:
            if ".experts." in scale_name or ".engram.embed." in scale_name:
                continue
            name = scale_name.removesuffix(".scale") + ".weight"
            if self._source_dtypes.get(name) != torch.float8_e4m3fn:
                raise ValueError(f"{scale_name} has no FP8 weight")
            weight, scale = self.model_tensors[name], self.model_tensors.pop(scale_name)
            n_out, n_in = weight().shape
            if tuple(scale().shape) != (math.ceil(n_out / rows), math.ceil(n_in / cols)):
                raise ValueError(f"{scale_name}: shape {list(scale().shape)} does not match the weight {[n_out, n_in]}")
            _check_e8m0(LazyTorchTensor.to_eager(scale()), scale_name)
            self.model_tensors[name] = lambda w=weight, s=scale: dequant(w(), s())
            self._dense.add(name)

        missing = [name for name in self.model_tensors if self._source_dtypes.get(name) == torch.float8_e4m3fn
                   and name not in self._dense and ".engram.embed." not in name]
        if missing:
            raise ValueError(f"FP8 weights without a scale: {missing[:4]}")

    def generate_extra_tensors(self) -> Iterable[tuple[str, Tensor]]:
        # the experts are only repacked, so they do not go through the generic type conversion
        for bid in range(self.block_count):
            for proj, key in (("w1", gguf.MODEL_TENSOR.FFN_GATE_EXP), ("w2", gguf.MODEL_TENSOR.FFN_DOWN_EXP), ("w3", gguf.MODEL_TENSOR.FFN_UP_EXP)):
                names = [f"layers.{bid}.ffn.experts.{e}.{proj}" for e in range(self.hparams["n_routed_experts"])]
                loaders = [(self.model_tensors.pop(name + ".weight"), self.model_tensors.pop(name + ".scale")) for name in names]
                self.gguf_writer.add_tensor(
                    self.format_tensor_name(key, bid), cast(np.ndarray, self._mxfp4_expert_tensor(loaders)),
                    raw_dtype=gguf.GGMLQuantizationType.MXFP4)
        return super().generate_extra_tensors()

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        if name.endswith((".engram.k_weight", ".engram.embed.scale")):
            return  # written together with q_weight and embed.weight

        if name.endswith(".engram.q_weight"):
            # the reference multiplies the two gates, the product of two BF16 values is exact in F32
            k = self.model_tensors[name.replace("q_weight", "k_weight")]()
            yield from super().modify_tensors(data_torch.float() * k.float(), name.replace("q_weight", "gate.weight"), bid)
            return

        if name.endswith(".engram.embed.weight"):
            assert bid is not None
            yield from self._place_engram_table(name, bid)
            return

        yield from super().modify_tensors(data_torch, name, bid)

    # the tables take almost 200 GB as Q8_0, so they are read and written in chunks of rows
    def _place_engram_table(self, name: str, bid: int) -> Iterable[tuple[str, Tensor]]:
        layer_ids = self.hparams["engram_layer_ids"]
        if bid not in layer_ids:
            raise ValueError(f"{name}: layer {bid} is not in engram_layer_ids")
        self._engram_tables[bid] = name
        if len(self._engram_tables) < len(layer_ids):
            return []
        if self.remote_hf_model_id is not None:
            raise ValueError("the Engram tables cannot be read in chunks from a remote model, download it first")

        n_cols = self.hparams["engram_head_dim"]
        chunks = []
        for il, n_rows in zip(layer_ids, self.hparams["engram_num_embeddings"]):
            weight_name = self._engram_tables[il]
            scale_name = weight_name.removesuffix(".weight") + ".scale"
            weight, scale = self.model_tensors[weight_name], self.model_tensors[scale_name]
            if tuple(weight().shape) != (n_rows, n_cols) or tuple(scale().shape) != (n_rows, n_cols // 32) or n_cols % 32 != 0:
                raise ValueError(f"{weight_name}: unexpected shape {list(weight().shape)}, scale {list(scale().shape)}")
            if weight().dtype != torch.float8_e4m3fn:
                raise ValueError(f"{weight_name}: expected FP8, got {weight().dtype}")
            chunks += [self._load_engram_rows(weight_name, scale_name, r, min(r + self._ENGRAM_CHUNK_ROWS, n_rows))
                       for r in range(0, n_rows, self._ENGRAM_CHUNK_ROWS)]

        table = gguf.LazyChunkedTensor(chunks, shape=(sum(self.hparams["engram_num_embeddings"]), n_cols), dtype=np.float32)
        return [(self.format_tensor_name(gguf.MODEL_TENSOR.PER_LAYER_TOKEN_EMBD), cast("Tensor", table))]

    def _load_engram_rows(self, weight_name: str, scale_name: str, first: int, last: int) -> Callable[[], np.ndarray]:
        def load() -> np.ndarray:
            # a local tensor is a view of the mapped file, so this only reads the rows of the chunk
            weight = LazyTorchTensor.to_eager(self.model_tensors[weight_name]())[first:last]
            scale = LazyTorchTensor.to_eager(self.model_tensors[scale_name]())[first:last]
            _check_e8m0(scale, scale_name)
            return (weight.float() * _e8m0_to_float(scale).repeat_interleave(32, 1)).contiguous().numpy()
        return load

    def tensor_force_quant(self, name: str, new_name: str, bid: int | None, n_dims: int) -> gguf.GGMLQuantizationType | bool:
        del bid  # unused
        is_f32 = self.ftype == gguf.LlamaFileType.ALL_F32
        if n_dims < 2 or is_f32 or new_name.endswith((".engram_gate.weight", ".ffn_gate_inp.weight")):
            return gguf.GGMLQuantizationType.F32
        # the big matrices follow --outtype, but F16 cannot hold the FP8 range
        # keep this list in sync with tensor_allows_quantization in src/llama-quant.cpp
        can_quantize = (name in self._dense or name.endswith(".engram.embed.weight")) and ".indexer." not in name
        if can_quantize and self.ftype not in (gguf.LlamaFileType.MOSTLY_F16, gguf.LlamaFileType.MOSTLY_BF16):
            return False
        if name not in self._dense and self._source_dtypes.get(name) == torch.float32:
            return gguf.GGMLQuantizationType.F32
        return gguf.GGMLQuantizationType.BF16

    def prepare_tensors(self):
        super().prepare_tensors()
        n_engram = len(self.hparams.get("engram_layer_ids") or [])
        if len(self._engram_tables) != n_engram:
            raise ValueError(f"got {len(self._engram_tables)} Engram tables, expected {n_engram}")
        # sets the file type, like for a checkpoint that declares MXFP4
        self._is_mxfp4 = True


@ModelBase.register("DeepseekV41ForCausalLM")
@ModelBase.example("deepseek-ai/DeepSeek-V4.1-Flash-1214", "deepseek-ai/DeepSeek-V4.1-Flash-1017")
class DeepseekV41VisionModel(MmprojModel):
    """The ViT and the 3x3 aligner, ref: inference/vision.py and inference/image_processor.py"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # the repo has no preprocessor_config.json, the image processor maps [0, 255] to [-1, 1]
        self.preprocessor_config = {
            "image_mean": [0.5, 0.5, 0.5],
            "image_std":  [0.5, 0.5, 0.5],
            **self.preprocessor_config,
        }

    def get_vision_config(self) -> dict[str, Any] | None:
        vc = self.global_config.get("vision_config")
        if not vc:
            raise ValueError("the config has no vision_config")
        # the image size is dynamic, this one is only for the warmup
        return {**vc, "image_size": vc["patch_size"] * vc["downsample_ratio"] * 16}

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        vc = self.hparams_vision
        assert vc is not None
        w = self.gguf_writer
        w.add_clip_projector_type(gguf.VisionProjectorType.DEEPSEEK41V)
        # the default of vision.py, not the rms_norm_eps of the text model
        w.add_vision_attention_layernorm_eps(1e-6)
        w.add_vision_use_silu(True)
        w.add_vision_projector_scale_factor(vc["downsample_ratio"])
        w.add_vision_min_pixels(vc["min_pixels"])
        # these are constants in tools/mtmd
        for key, expected in (("max_image_tokens", 1024), ("max_wh_ratio", None), ("rope_theta", 10000)):
            if vc.get(key) != expected:
                raise ValueError(f"vision_config.{key} is {vc.get(key)}, only {expected} is supported")

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        if not item[0].startswith(("vision.", "aligner.", "image_")):
            return None
        return super().filter_tensors(item)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        if name == "vision.patch_embed.proj.weight":
            # a linear layer over flattened patches, the same as a conv2d with stride = patch size
            assert self.hparams_vision is not None
            p = self.hparams_vision["patch_size"]
            data_torch = data_torch.reshape(data_torch.shape[0], 3, p, p)

        if ".mlp.w1." in name:
            # one matrix for the gate and the up projection
            gate, up = data_torch.chunk(2, dim=0)
            yield from super().modify_tensors(gate, name.replace("w1", "w1_gate"), bid)
            yield from super().modify_tensors(up, name.replace("w1", "w1_up"), bid)
            return

        yield from super().modify_tensors(data_torch, name, bid)
