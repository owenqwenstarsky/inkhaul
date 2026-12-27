"""Test DeepSeek-V4.1 (deepseek41) conversion with a small synthetic checkpoint; no GPU or model downloads required.

Install dependencies and run from the repository root:
    python -m pip install -r requirements/requirements-convert_hf_to_gguf.txt
    python -m unittest discover -s tests -p 'test_conversion_deepseek41.py' -v

Use unittest discovery so the repository root is available for imports.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import tempfile
from typing import Any
import unittest

import numpy as np
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from conversion import get_model_class
from conversion.base import gguf
from conversion.deepseek41 import DeepseekV41Model, DeepseekV41VisionModel, engram_multipliers, engram_primes


QT = gguf.GGMLQuantizationType

# tokens with the same text after normalization share one Engram id: the case and the spaces around a word do not count
VOCAB = ["<s>", "</s>", "<pad>", "a", "b", "A", "B", "ab", "Ab", "aB", "\u0120", "\u0120a", "c", "\u010a", "<img>", "\u00e2"]

TEXT_CONFIG: dict[str, Any] = {
    "vocab_size": len(VOCAB), "hidden_size": 64, "moe_intermediate_size": 96, "num_hidden_layers": 10,
    "num_attention_heads": 4, "num_key_value_heads": 1, "head_dim": 64, "qk_rope_head_dim": 16,
    "q_lora_rank": 32, "o_lora_rank": 48, "o_groups": 2, "swiglu_limit": 10.0, "rms_norm_eps": 1e-20,
    "tie_word_embeddings": False, "max_position_embeddings": 1048576, "rope_theta": 10000,
    "rope_scaling": {"rope_type": "yarn", "factor": 16, "beta_fast": 32, "beta_slow": 1, "original_max_position_embeddings": 65536},
    "n_routed_experts": 8, "n_shared_experts": 1, "num_experts_per_tok": 2, "scoring_func": "sqrtsoftplus",
    "norm_topk_prob": True, "routed_scaling_factor": 1.5, "sliding_window": 16,
    # the last entry belongs to the draft layer
    "compress_ratios": [0, 0, 2, 2, 2, 2, 1, 1, 1, 1, 0], "compress_rope_theta": 160000,
    "kv_source_layer_ids": [2, 4, 6], "index_source_layer_ids": [2, 4, 6, 8],
    "index_n_heads": 4, "index_head_dim": 32, "index_topk": 8,
    "candidate_source_layer_id": 6, "candidate_topk_blocks": 6, "candidate_block_size": 4,
    "hc_mult": 4, "hc_sinkhorn_iters": 20, "hc_eps": 1e-06,
    "engram_layer_ids": [1, 4], "engram_num_embeddings": [0, 0], "engram_max_ngram_size": 4, "engram_vocab_size": 1000,
    "engram_n_heads": 2, "engram_head_dim": 32, "engram_pad_token_id": 2, "engram_compressed_vocab_size": 10,
    "num_nextn_predict_layers": 1,
}

VISION_CONFIG: dict[str, Any] = {
    "num_hidden_layers": 3, "hidden_size": 32, "num_attention_heads": 2, "intermediate_size": 48, "patch_size": 14,
    "rope_theta": 10000, "downsample_ratio": 3, "max_image_tokens": 1024, "min_pixels": 295936, "max_wh_ratio": None,
}

TEXT_CONFIG["engram_num_embeddings"] = [sum(p) for p in engram_primes(2, 4, 2, 1000)]


def e8m0(exponents: torch.Tensor) -> torch.Tensor:
    return (exponents + 127).to(torch.uint8).view(torch.float8_e8m0fnu)


class Checkpoint:
    """Random tensors with the names and types of the released checkpoint. `expected` has the dequantized values."""

    def __init__(self, **text_overrides):
        self.gen = torch.Generator().manual_seed(0)
        self.tensors: dict[str, torch.Tensor] = {}
        self.expected: dict[str, torch.Tensor] = {}
        self.tc = {**TEXT_CONFIG, **text_overrides}
        tc = self.tc
        n_embd = tc["hidden_size"]
        self.bf16("embed.weight", tc["vocab_size"], n_embd)
        self.bf16("head.weight", tc["vocab_size"], n_embd)
        self.bf16("norm.weight", n_embd, mean=1.0)
        for il in range(tc["num_hidden_layers"]):
            self.add_layer(f"layers.{il}", il)
        # a DSpark draft tensor, which the converter drops
        self.fp8("mtp.0.main_proj", n_embd, 3 * n_embd)
        self.add_vision()

    def rnd(self, *shape):
        return torch.randn(*shape, generator=self.gen)

    def bf16(self, name, *shape, std=1.0, mean=0.0):
        self.tensors[name] = (self.rnd(*shape) * std + mean).bfloat16()

    def f32(self, name, *shape, std=1.0):
        self.tensors[name] = self.rnd(*shape) * std

    def fp8(self, name, n_out, n_in, gain=1.0, block=(32, 32)):
        shape = (math.ceil(n_out / block[0]), math.ceil(n_in / block[1]))
        # every block has another scale, so a wrong block order changes the values
        exp = torch.randint(-2, 3, shape, generator=self.gen)
        weight = (self.rnd(n_out, n_in) * gain / math.sqrt(n_in)).to(torch.float8_e4m3fn)
        self.tensors[name + ".weight"] = weight
        self.tensors[name + ".scale"] = e8m0(exp)
        scale = torch.exp2(exp.float()).repeat_interleave(block[0], 0)[:n_out].repeat_interleave(block[1], 1)[:, :n_in]
        self.expected[name + ".weight"] = weight.float() * scale

    def fp4(self, name, n_out, n_in):
        values = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
        codes = torch.randint(0, 16, (n_out, n_in), dtype=torch.uint8, generator=self.gen)
        exp = torch.randint(-5, -2, (n_out, n_in // 32), generator=self.gen)
        self.tensors[name + ".weight"] = (codes[:, 0::2] | (codes[:, 1::2] << 4)).view(torch.int8)
        self.tensors[name + ".scale"] = e8m0(exp)
        self.expected[name + ".weight"] = values[codes.long()] * torch.exp2(exp.float()).repeat_interleave(32, 1)

    def add_layer(self, p, il):
        tc = self.tc
        n_embd, n_head, n_head_dim, n_ff = tc["hidden_size"], tc["num_attention_heads"], tc["head_dim"], tc["moe_intermediate_size"]
        for part in ("attn", "ffn"):
            self.f32(f"{p}.hc_{part}_fn", 24, 4 * n_embd, std=0.05)
            self.f32(f"{p}.hc_{part}_base", 24)
            self.f32(f"{p}.hc_{part}_scale", 3)
            self.bf16(f"{p}.{part}_norm.weight", n_embd, std=0.1, mean=1.0)

        a = f"{p}.attn."
        self.bf16(a + "attn_sink", n_head)
        self.fp8(a + "wq_a", tc["q_lora_rank"], n_embd)
        self.bf16(a + "q_norm.weight", tc["q_lora_rank"], std=0.1, mean=1.0)
        self.fp8(a + "wq_b", n_head * n_head_dim, tc["q_lora_rank"])
        self.fp8(a + "wkv", n_head_dim, n_embd)
        self.bf16(a + "kv_norm.weight", n_head_dim, std=0.1, mean=1.0)
        self.fp8(a + "wo_a", tc["o_groups"] * tc["o_lora_rank"], n_head * n_head_dim // tc["o_groups"], gain=4.0)
        self.fp8(a + "wo_b", n_embd, tc["o_groups"] * tc["o_lora_rank"])
        if il in tc["kv_source_layer_ids"]:
            self.bf16(a + "compressor.wkv.weight", n_head_dim, n_embd, std=0.2)
            self.bf16(a + "compressor.norm.weight", n_head_dim, std=0.1, mean=1.0)
            if tc["compress_ratios"][il] > 1:
                self.bf16(a + "compressor.wgate.weight", n_head_dim, n_embd, std=0.2)
            self.bf16(a + "indexer.wk.weight", tc["index_head_dim"], n_head_dim, std=0.2)
            self.bf16(a + "indexer.k_norm.weight", tc["index_head_dim"], std=0.1, mean=1.0)
        if il in tc["index_source_layer_ids"]:
            self.fp8(a + "indexer.wq_b", tc["index_n_heads"] * tc["index_head_dim"], tc["q_lora_rank"])
            self.bf16(a + "indexer.weights_proj.weight", tc["index_n_heads"], n_embd)

        if il in tc["engram_layer_ids"]:
            e = f"{p}.engram."
            n_rows, n_cols = tc["engram_num_embeddings"][tc["engram_layer_ids"].index(il)], tc["engram_head_dim"]
            self.fp8(e + "embed", n_rows, n_cols, gain=4.0, block=(1, 32))
            self.fp8(e + "wkv", 5 * n_embd, (tc["engram_max_ngram_size"] - 1) * tc["engram_n_heads"] * n_cols)
            self.bf16(e + "q_weight", 4, n_embd)
            self.bf16(e + "k_weight", 4, n_embd)

        f = f"{p}.ffn."
        self.bf16(f + "gate.weight", tc["n_routed_experts"], n_embd, std=0.2)
        self.f32(f + "gate.bias", tc["n_routed_experts"], std=0.1)
        self.f32(f + "gate.bias_vl", tc["n_routed_experts"], std=0.1)
        for w, n_out, n_in in (("w1", n_ff, n_embd), ("w2", n_embd, n_ff), ("w3", n_ff, n_embd)):
            self.fp8(f"{f}shared_experts.{w}", n_out, n_in)
            for e in range(tc["n_routed_experts"]):
                self.fp4(f"{f}experts.{e}.{w}", n_out, n_in)

    def add_vision(self):
        vc = VISION_CONFIG
        n, n_ff = vc["hidden_size"], vc["intermediate_size"]
        n_text = self.tc["hidden_size"]
        self.bf16("vision.patch_embed.proj.weight", n, 3 * vc["patch_size"] ** 2, std=0.05)
        self.bf16("vision.patch_embed.proj.bias", n)
        self.bf16("vision.norm.weight", n, std=0.1, mean=1.0)
        for il in range(vc["num_hidden_layers"]):
            p = f"vision.blocks.{il}."
            self.bf16(p + "norm1.weight", n, std=0.1, mean=1.0)
            self.bf16(p + "norm2.weight", n, std=0.1, mean=1.0)
            self.bf16(p + "attn.wqkv.weight", 3 * n, n, std=0.2)
            self.bf16(p + "attn.wqkv.bias", 3 * n, std=0.2)
            self.bf16(p + "attn.wo.weight", n, n, std=0.2)
            self.bf16(p + "attn.wo.bias", n, std=0.2)
            self.bf16(p + "mlp.w1.weight", 2 * n_ff, n, std=0.2)
            self.bf16(p + "mlp.w2.weight", n, n_ff, std=0.2)
        self.bf16("aligner.w1.weight", n_text, 9 * n, std=0.1)
        self.bf16("aligner.w1.bias", n_text, std=0.1)
        self.bf16("aligner.w2.weight", n_text, n_text, std=0.1)
        self.bf16("aligner.w2.bias", n_text, std=0.1)
        for name in ("image_start", "image_end", "image_newline"):
            self.bf16(name, n_text)

    def config(self) -> dict:
        return {
            "architectures": ["DeepseekV41ForCausalLM"], "model_type": "deepseek_v41", "image_token_id": 14,
            "quantization_config": {"quant_method": "fp8", "weight_block_size": [32, 32], "scale_fmt": "ue8m0", "expert_dtype": "fp4"},
            "text_config": self.tc, "vision_config": VISION_CONFIG,
        }

    def write(self, path: Path):
        (path / "config.json").write_text(json.dumps(self.config()))
        save_file({k: v.contiguous() for k, v in self.tensors.items()}, path / "model.safetensors")

    def value(self, name) -> np.ndarray:
        return self.expected.get(name, self.tensors[name]).float().numpy()


def write_tokenizer(path: Path):
    tok = Tokenizer(models.BPE(vocab={t: i for i, t in enumerate(VOCAB)}, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.save(str(path / "tokenizer.json"))
    (path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "PreTrainedTokenizerFast"}))


def convert(cls, ckpt: Checkpoint, ftype=gguf.LlamaFileType.GUESSED):
    """Returns ({name: (type, F32 values)}, {key: value}, file type)"""
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)
        ckpt.write(path)
        write_tokenizer(path)
        model = cls(path, ftype, path / "unused.gguf", hparams=json.loads(json.dumps(ckpt.config())))
        model._ENGRAM_CHUNK_ROWS = 1000  # more than one chunk per table
        model.prepare_tensors()
        model.set_gguf_parameters()
        out = {}
        for name, info in model.gguf_writer.tensors[0].items():
            with (path / "tensor.bin").open("wb") as f:
                info.tensor.tofile(f)
            data = np.fromfile(path / "tensor.bin", dtype=info.tensor.dtype).reshape(info.tensor.shape)
            out[name] = (info.dtype, gguf.quants.dequantize(data, info.dtype))
        return out, {key: value.value for key, value in model.gguf_writer.kv_data[0].items()}, model


class TestDeepseek41Conversion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ckpt = Checkpoint()
        cls.out, cls.kv, cls.model = convert(DeepseekV41Model, cls.ckpt)

    def assert_tensor(self, name, expected, dtype):
        self.assertIn(name, self.out)
        self.assertEqual(self.out[name][0], dtype, name)
        np.testing.assert_array_equal(self.out[name][1], expected, name)

    def test_registration(self):
        self.assertIs(get_model_class("DeepseekV41ForCausalLM"), DeepseekV41Model)
        self.assertIs(get_model_class("DeepseekV41ForCausalLM", mmproj=True), DeepseekV41VisionModel)

    def test_dense_weights_are_exact(self):
        # FP8 has at most 4 significant bits, so BF16 holds every value
        for gguf_name, name in (
            ("attn_q_a", "attn.wq_a"), ("attn_q_b", "attn.wq_b"), ("attn_kv", "attn.wkv"),
            ("attn_output_a", "attn.wo_a"), ("attn_output_b", "attn.wo_b"),
            ("ffn_gate_shexp", "ffn.shared_experts.w1"), ("ffn_down_shexp", "ffn.shared_experts.w2"), ("ffn_up_shexp", "ffn.shared_experts.w3"),
        ):
            self.assert_tensor(f"blk.3.{gguf_name}.weight", self.ckpt.value(f"layers.3.{name}.weight"), QT.BF16)
        self.assert_tensor("token_embd.weight", self.ckpt.value("embed.weight"), QT.BF16)
        self.assert_tensor("output.weight", self.ckpt.value("head.weight"), QT.BF16)

    def test_sparse_attention(self):
        for gguf_name, name, dtype in (
            ("attn_compressor_kv", "compressor.wkv", QT.BF16), ("attn_compressor_gate", "compressor.wgate", QT.BF16),
            ("attn_compressor_norm", "compressor.norm", QT.F32), ("indexer.attn_k", "indexer.wk", QT.BF16),
            ("indexer.k_norm", "indexer.k_norm", QT.F32), ("indexer.attn_q_b", "indexer.wq_b", QT.BF16),
            ("indexer.proj", "indexer.weights_proj", QT.BF16),
        ):
            self.assert_tensor(f"blk.4.{gguf_name}.weight", self.ckpt.value(f"layers.4.attn.{name}.weight"), dtype)
        # ratio 1 has no gate, an index source without its own KV has no key projection
        self.assertNotIn("blk.6.attn_compressor_gate.weight", self.out)
        self.assertIn("blk.8.indexer.attn_q_b.weight", self.out)
        self.assertNotIn("blk.8.indexer.attn_k.weight", self.out)

    def test_f32_tensors(self):
        for gguf_name, name in (
            ("attn_sinks.weight", "attn.attn_sink"), ("hc_attn_fn.weight", "hc_attn_fn"), ("hc_attn_base.weight", "hc_attn_base"),
            ("hc_ffn_scale.weight", "hc_ffn_scale"), ("ffn_gate_inp.weight", "ffn.gate.weight"), ("attn_kv_a_norm.weight", "attn.kv_norm.weight"),
            ("exp_probs_b.bias", "ffn.gate.bias"), ("exp_probs_b_vl.bias", "ffn.gate.bias_vl"),
        ):
            self.assert_tensor(f"blk.5.{gguf_name}", self.ckpt.value(f"layers.5.{name}"), QT.F32)

    def test_experts(self):
        for gguf_name, w in (("gate", "w1"), ("down", "w2"), ("up", "w3")):
            expected = np.stack([self.ckpt.value(f"layers.7.ffn.experts.{e}.{w}.weight") for e in range(TEXT_CONFIG["n_routed_experts"])])
            self.assert_tensor(f"blk.7.ffn_{gguf_name}_exps.weight", expected, QT.MXFP4)

    def test_engram(self):
        # one table, the rows of the second layer after the rows of the first
        table = np.concatenate([self.ckpt.value(f"layers.{il}.engram.embed.weight") for il in (1, 4)])
        self.assert_tensor("per_layer_token_embd.weight", table, QT.BF16)
        gate = self.ckpt.value("layers.4.engram.q_weight") * self.ckpt.value("layers.4.engram.k_weight")
        self.assert_tensor("blk.4.engram_gate.weight", gate, QT.F32)
        self.assert_tensor("blk.4.engram_kv.weight", self.ckpt.value("layers.4.engram.wkv.weight"), QT.BF16)

        a = "deepseek41."
        sizes = self.kv[a + "ple.head_vocab_sizes"]
        self.assertEqual(sizes[:6], [1009, 1013, 1019, 1021, 1031, 1033])
        self.assertEqual(len(set(sizes)), 2 * 3 * 2)
        self.assertEqual(self.kv[a + "ple.head_offsets"], [sum(sizes[:i]) for i in range(len(sizes))])
        self.assertEqual(sum(sizes), len(table))
        token_map = self.kv[a + "engram.token_map"]
        self.assertEqual(len(token_map), len(VOCAB))
        self.assertEqual(max(token_map) + 1, TEXT_CONFIG["engram_compressed_vocab_size"])
        ids = {token: token_map[i] for i, token in enumerate(VOCAB)}
        self.assertEqual(ids["a"], ids["A"])
        self.assertEqual(ids["a"], ids["\u0120a"])
        self.assertEqual(ids["ab"], ids["aB"])
        self.assertNotEqual(ids["a"], ids["b"])

    def test_released_engram_constants(self):
        # the values in the GGUF files of DeepSeek-V4.1-Flash
        primes = engram_primes(2, 4, 8, 16000000)
        self.assertEqual([sum(p) for p in primes], [384006168, 384016682])
        self.assertEqual(primes[0][:3] + primes[1][-1:], [16000057, 16000079, 16000081, 16000889])
        self.assertEqual(engram_multipliers([1, 14], 4, 99092), [
            76632096046245, 4839876093313, 35959672319349, 73987337458391, 67716810739261, 51510806800915, 30921347202721, 82619226485591])

    def test_kv(self):
        a = "deepseek41."
        expected = {
            "general.architecture": "deepseek41", a + "block_count": 10, a + "embedding_length": 64,
            a + "attention.head_count_kv": 1, a + "attention.key_length": 64, a + "attention.q_lora_rank": 32,
            a + "attention.output_lora_rank": 48, a + "attention.output_group_count": 2, a + "attention.sliding_window": 16,
            a + "attention.compress_ratios": TEXT_CONFIG["compress_ratios"], a + "attention.compress_rope_freq_base": 160000,
            a + "attention.kv_source_layers": [2, 4, 6], a + "attention.indexer.source_layers": [2, 4, 6, 8],
            a + "attention.indexer.candidate_source_layer": 6, a + "attention.indexer.candidate_block_size": 4,
            a + "attention.indexer.candidate_top_k_blocks": 6, a + "attention.indexer.top_k": 8,
            a + "rope.dimension_count": 16, a + "rope.scaling.type": "yarn", a + "rope.scaling.factor": 16,
            a + "expert_gating_func": gguf.ExpertGatingFuncType.SQRTSOFTPLUS, a + "expert_weights_scale": 1.5,
            a + "hyper_connection.count": 4, a + "ple.layers": [1, 4], a + "embedding_length_per_layer_input": 32,
        }
        for key, value in expected.items():
            self.assertEqual(self.kv[key], value, key)
        self.assertTrue(self.model._is_mxfp4)
        # the draft and the vision tower are not in this file
        self.assertFalse([name for name in self.out if name.startswith(("blk.10.", "v.", "mm.")) or "mtp" in name])

    def test_q8_0(self):
        out, _, _ = convert(DeepseekV41Model, self.ckpt, gguf.LlamaFileType.MOSTLY_Q8_0)
        for name in ("token_embd.weight", "per_layer_token_embd.weight", "blk.2.attn_q_a.weight", "blk.1.engram_kv.weight"):
            self.assertEqual(out[name][0], QT.Q8_0, name)
        # same tensors as in tensor_allows_quantization (src/llama-quant.cpp)
        for name in ("blk.2.indexer.attn_q_b.weight", "blk.2.indexer.proj.weight", "blk.2.attn_compressor_kv.weight"):
            self.assertEqual(out[name][0], QT.BF16, name)
        for name in ("blk.2.hc_attn_fn.weight", "blk.2.ffn_gate_inp.weight", "blk.1.engram_gate.weight"):
            self.assertEqual(out[name][0], QT.F32, name)
        self.assertEqual(out["blk.2.ffn_up_exps.weight"][0], QT.MXFP4)

    def test_no_engram(self):
        ckpt = Checkpoint(engram_layer_ids=[], engram_num_embeddings=[])
        out, kv, _ = convert(DeepseekV41Model, ckpt)
        self.assertFalse([name for name in out if "engram" in name or "per_layer" in name])
        self.assertFalse([key for key in kv if ".ple." in key or ".engram." in key])

    def test_bad_checkpoints(self):
        with self.assertRaisesRegex(ValueError, "token map"):
            convert(DeepseekV41Model, Checkpoint(engram_compressed_vocab_size=9))
        ckpt = Checkpoint()
        del ckpt.tensors["layers.3.attn.wq_a.scale"]
        with self.assertRaisesRegex(ValueError, "without a scale"):
            convert(DeepseekV41Model, ckpt)
        ckpt = Checkpoint()
        ckpt.tensors["layers.3.attn.wq_a.scale"] = e8m0(torch.full((1, 2), 125))
        with self.assertRaisesRegex(ValueError, "BF16"):
            convert(DeepseekV41Model, ckpt)

    def test_mmproj(self):
        out, kv, _ = convert(DeepseekV41VisionModel, self.ckpt, gguf.LlamaFileType.ALL_F32)
        names = {re.sub(r"\.\d+\.", ".N.", name, count=1) for name in out}
        self.assertEqual(names, {
            "v.patch_embd.weight", "v.patch_embd.bias", "v.post_ln.weight", "v.image_newline", "v.token_embd.img_start", "v.token_embd.img_end",
            "v.blk.N.ln1.weight", "v.blk.N.ln2.weight", "v.blk.N.attn_qkv.weight", "v.blk.N.attn_qkv.bias", "v.blk.N.attn_out.weight",
            "v.blk.N.attn_out.bias", "v.blk.N.ffn_gate.weight", "v.blk.N.ffn_up.weight", "v.blk.N.ffn_down.weight",
            "mm.N.weight", "mm.N.bias",
        })
        for key, value in {
            "clip.projector_type": "deepseek41v", "clip.vision.projection_dim": 64, "clip.vision.image_size": 672, "clip.vision.patch_size": 14,
            "clip.vision.projector.scale_factor": 3, "clip.vision.image_min_pixels": 295936, "clip.use_silu": True,
        }.items():
            self.assertEqual(kv[key], value, key)
        w1 = self.ckpt.value("vision.blocks.1.mlp.w1.weight")
        np.testing.assert_array_equal(out["v.blk.1.ffn_gate.weight"][1], w1[:48])
        np.testing.assert_array_equal(out["v.blk.1.ffn_up.weight"][1], w1[48:])
        np.testing.assert_array_equal(out["v.patch_embd.weight"][1].reshape(32, -1), self.ckpt.value("vision.patch_embed.proj.weight"))


if __name__ == "__main__":
    unittest.main()
