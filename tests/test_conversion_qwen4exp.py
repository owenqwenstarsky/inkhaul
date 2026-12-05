"""Test Qwen3.8-Flash-Next and Qwen4 (qwen4exp) conversion with small synthetic checkpoints; no GPU or model downloads required.

Install dependencies and run from the repository root:
    python -m pip install -r requirements/requirements-convert_hf_to_gguf.txt
    python -m unittest discover -s tests -p 'test_conversion_qwen4exp.py' -v

Use unittest discovery so the repository root is available for imports.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers, decoders

from conversion import get_model_class
from conversion.base import TextModel, gguf
from conversion.qwen4exp import Qwen4ExpTextModel, Qwen4ExpVisionModel


H, N_VOCAB = 32, 64
LAYER_TYPES = ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
N_HEAD, N_KV, HEAD_DIM = 2, 1, 256
LK_HEADS, LV_HEADS, LK_DIM, LV_DIM, CONV_K = 2, 4, 8, 4, 4
CONV_DIM = 2 * LK_HEADS * LK_DIM + LV_HEADS * LV_DIM
N_EXP, N_EXP_USED, N_FF_EXP, N_FF_SHEXP = 4, 2, 16, 24
HC, HC_LR = 4, 6
IDX_HEADS, IDX_DIM, IDX_BUDGET, IDX_RATIO = 2, 16, 64, 4
# PLE on layer 1 (ple_layer_ids is 1-based in the config): 2 n-gram sizes x 2 heads, each row H / 4 wide
PLE_LAYER, NGRAM, HEADS_PER_NGRAM, PLE_CONV_K = 1, 3, 2, 4
PLE_HEADS = (NGRAM - 1) * HEADS_PER_NGRAM
PLE_DIM, PLE_SHARD_ROWS, PLE_SHARDS = H // PLE_HEADS, 40, 3
# 45-bit multipliers, as in the real checkpoint: a float32 round trip would change them
PLE_MULTIPLIERS = [1, 35184372088891, 17592186044423]
EOS, IMAGE_TOKEN = 60, 61
N_FF = 40
TEXT_NAMES = ("Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLM", "Qwen4MoeForConditionalGeneration",
              "Qwen4MoeForCausalLM", "Qwen4ForConditionalGeneration", "Qwen4ForCausalLM")
MMPROJ_NAMES = ("Qwen4ExpForConditionalGeneration", "Qwen4MoeForConditionalGeneration", "Qwen4ForConditionalGeneration")
V_H, V_DEPTH, V_FF, V_PATCH, V_NPOS = 16, 2, 32, 4, 16

# the tensor names of the ggml-org Qwen3.8-Flash-Next Q8_0 GGUF header, with the block id replaced by N
GGUF_NAMES = {
    "token_embd.weight", "output.weight", "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight",
    "per_layer_token_embd.weight",
    "blk.N.attn_k.weight", "blk.N.attn_k_norm.weight", "blk.N.attn_output.weight", "blk.N.attn_q.weight",
    "blk.N.attn_q_norm.weight", "blk.N.attn_qkv_gate.weight", "blk.N.attn_v.weight",
    "blk.N.ffn_down_exps.weight", "blk.N.ffn_down_shexp.weight", "blk.N.ffn_gate_exps.weight", "blk.N.ffn_gate_inp.weight",
    "blk.N.ffn_gate_inp_shexp.weight", "blk.N.ffn_gate_shexp.weight", "blk.N.ffn_up_exps.weight", "blk.N.ffn_up_shexp.weight",
    "blk.N.hc_attn_down_inject.weight", "blk.N.hc_attn_norm.weight", "blk.N.hc_attn_up.weight",
    "blk.N.hc_ffn_down_inject.weight", "blk.N.hc_ffn_norm.weight", "blk.N.hc_ffn_up.weight",
    "blk.N.indexer.k_norm.weight", "blk.N.indexer.k_proj.weight", "blk.N.indexer.q_norm.weight", "blk.N.indexer.q_proj.weight",
    "blk.N.ple_conv1d.weight", "blk.N.ple_key.weight", "blk.N.ple_norm_conv.weight", "blk.N.ple_norm_key.weight",
    "blk.N.ple_norm_query.weight", "blk.N.ple_value.weight",
    "blk.N.ssm_a", "blk.N.ssm_beta_alpha.weight", "blk.N.ssm_conv1d.weight", "blk.N.ssm_dt.bias", "blk.N.ssm_norm.weight",
    "blk.N.ssm_out.weight",
}


def text_config() -> dict:
    return {
        "attn_output_gate": True, "full_attention_interval": 4, "head_dim": HEAD_DIM, "hidden_size": H,
        "layer_types": LAYER_TYPES, "linear_conv_kernel_dim": CONV_K, "linear_key_head_dim": LK_DIM,
        "linear_num_key_heads": LK_HEADS, "linear_num_value_heads": LV_HEADS, "linear_value_head_dim": LV_DIM,
        "max_position_embeddings": 262144, "mtp_num_hidden_layers": 1, "num_attention_heads": N_HEAD,
        "num_hidden_layers": len(LAYER_TYPES), "num_key_value_heads": N_KV, "rms_norm_eps": 1e-06, "vocab_size": N_VOCAB,
        "rope_parameters": {"mrope_interleaved": True, "mrope_section": [11, 11, 10], "rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25},
        "num_experts": N_EXP, "num_experts_per_tok": N_EXP_USED, "moe_intermediate_size": N_FF_EXP, "shared_expert_intermediate_size": N_FF_SHEXP,
        "hc_count": HC, "hc_lowrank": HC_LR,
        "indexer_n_heads": IDX_HEADS, "indexer_head_dim": IDX_DIM, "indexer_budget": IDX_BUDGET, "indexer_compress_ratio": IDX_RATIO,
        "ple_layer_ids": [PLE_LAYER + 1], "ngram_size": NGRAM, "heads_per_ngram": HEADS_PER_NGRAM, "ple_conv_kernel_size": PLE_CONV_K,
        "split_ngram_parts": PLE_SHARDS, "eos_token_id": EOS,
    }


def vision_config() -> dict:
    return {
        "deepstack_visual_indexes": [], "depth": V_DEPTH, "hidden_size": V_H, "intermediate_size": V_FF, "num_heads": 2,
        "num_position_embeddings": V_NPOS, "out_hidden_size": H, "patch_size": V_PATCH, "spatial_merge_size": 2, "temporal_patch_size": 2,
    }


class Checkpoint:
    """Random tensors with the Qwen3.8-Flash-Next checkpoint names (model.language_model.*, model.visual.*, mtp.*)."""

    def __init__(self):
        self.gen = torch.Generator().manual_seed(0)
        p = "model.language_model."
        t = self.tensors = {p + "embed_tokens.weight": self.rnd(N_VOCAB, H), "lm_head.weight": self.rnd(N_VOCAB, H)}
        self.add_hc(p + "hyper_connection_mixer", inject=False)
        for i, layer_type in enumerate(LAYER_TYPES):
            self.add_layer(f"{p}layers.{i}", layer_type)
        # the MTP block, which the converter drops
        t["mtp.fc_embedding.weight"] = self.rnd(H, H)
        t["mtp.fc_hidden.weight"] = self.rnd(H, H)
        t["mtp.pre_fc_norm_embedding.weight"] = self.rnd(H)
        self.add_attention("mtp.layers.0")
        self.add_vision()

    def rnd(self, *shape):
        return torch.randn(*shape, generator=self.gen)

    def add_hc(self, p, inject=True):
        t = self.tensors
        t[f"{p}.hc_norm.weight"] = self.rnd(HC * H)
        t[f"{p}.input_mix_weight_down.weight"] = self.rnd(HC_LR, HC * H)
        t[f"{p}.input_mix_weight_up.weight"] = self.rnd(HC * H, HC_LR)
        if inject:
            t[f"{p}.block_inject_weight.weight"] = self.rnd(HC, HC * H)

    def add_attention(self, p):
        t = self.tensors
        t[f"{p}.self_attn.q_proj.weight"] = self.rnd(N_HEAD * HEAD_DIM * 2, H)
        t[f"{p}.self_attn.k_proj.weight"] = self.rnd(N_KV * HEAD_DIM, H)
        t[f"{p}.self_attn.v_proj.weight"] = self.rnd(N_KV * HEAD_DIM, H)
        t[f"{p}.self_attn.o_proj.weight"] = self.rnd(H, N_HEAD * HEAD_DIM)
        t[f"{p}.self_attn.q_norm.weight"] = self.rnd(HEAD_DIM)
        t[f"{p}.self_attn.k_norm.weight"] = self.rnd(HEAD_DIM)
        t[f"{p}.self_attn.indexer.index_qk_proj.weight"] = self.rnd((IDX_HEADS + 1) * IDX_DIM, H)
        t[f"{p}.self_attn.indexer.q_layernorm.weight"] = self.rnd(IDX_DIM)
        t[f"{p}.self_attn.indexer.k_layernorm.weight"] = self.rnd(IDX_DIM)

    def add_layer(self, p, layer_type):
        t = self.tensors
        self.add_hc(f"{p}.attn_hyper_connection")
        self.add_hc(f"{p}.mlp_hyper_connection")
        if layer_type == "linear_attention":
            t[f"{p}.linear_attn.A_log"] = self.rnd(LV_HEADS)
            t[f"{p}.linear_attn.conv1d.weight"] = self.rnd(CONV_DIM, 1, CONV_K)
            t[f"{p}.linear_attn.dt_bias"] = self.rnd(LV_HEADS)
            t[f"{p}.linear_attn.in_proj_a.weight"] = self.rnd(LV_HEADS, H)
            t[f"{p}.linear_attn.in_proj_b.weight"] = self.rnd(LV_HEADS, H)
            t[f"{p}.linear_attn.in_proj_qkv.weight"] = self.rnd(CONV_DIM, H)
            t[f"{p}.linear_attn.in_proj_z.weight"] = self.rnd(LV_HEADS * LV_DIM, H)
            t[f"{p}.linear_attn.norm.weight"] = self.rnd(LV_DIM)
            t[f"{p}.linear_attn.out_proj.weight"] = self.rnd(H, LV_HEADS * LV_DIM)
        else:
            self.add_attention(p)
        if p.endswith(f".{PLE_LAYER}"):
            q = f"{p}.ple."
            t[q + "key_proj.weight"] = self.rnd(HC * H, H)
            t[q + "value_proj.weight"] = self.rnd(H, H)
            for norm in ("norm_key", "norm_query", "norm_conv"):
                t[q + f"{norm}.weight"] = self.rnd(HC * H)
            t[q + "conv1d.weight"] = self.rnd(HC * H, 1, PLE_CONV_K)
            e = q + "ple_embedding."
            t[e + "layer_multipliers"] = torch.tensor(PLE_MULTIPLIERS, dtype=torch.int64)
            t[e + "ngram_heads_offsets"] = torch.tensor([h * N_VOCAB for h in range(PLE_HEADS)], dtype=torch.int64)
            t[e + "ngram_heads_vocab_sizes"] = torch.tensor([N_VOCAB - h for h in range(PLE_HEADS)], dtype=torch.int64)
            for s in range(PLE_SHARDS):
                t[e + f"ngram_embedding.shard_{s}.weight"] = self.rnd(PLE_SHARD_ROWS, PLE_DIM)
        m = f"{p}.mlp."
        t[m + "gate.weight"] = self.rnd(N_EXP, H)
        t[m + "shared_expert.gate_proj.weight"] = self.rnd(N_FF_SHEXP, H)
        t[m + "shared_expert.up_proj.weight"] = self.rnd(N_FF_SHEXP, H)
        t[m + "shared_expert.down_proj.weight"] = self.rnd(H, N_FF_SHEXP)
        t[m + "shared_expert_gate.weight"] = self.rnd(1, H)
        t[m + "experts.gate_up_proj"] = self.rnd(N_EXP, 2 * N_FF_EXP, H)
        t[m + "experts.down_proj"] = self.rnd(N_EXP, H, N_FF_EXP)

    def add_vision(self):
        p = "model.visual."
        t = self.tensors
        t[p + "patch_embed.proj.weight"] = self.rnd(V_H, 3, 2, V_PATCH, V_PATCH)
        t[p + "patch_embed.proj.bias"] = self.rnd(V_H)
        t[p + "pos_embed.weight"] = self.rnd(V_NPOS, V_H)
        for name, shape in (("norm", (V_H,)), ("linear_fc1", (4 * V_H, 4 * V_H)), ("linear_fc2", (H, 4 * V_H))):
            t[f"{p}merger.{name}.weight"] = self.rnd(*shape)
            t[f"{p}merger.{name}.bias"] = self.rnd(shape[0])
        for i in range(V_DEPTH):
            for name, shape in (("attn.qkv", (3 * V_H, V_H)), ("attn.proj", (V_H, V_H)), ("mlp.linear_fc1", (V_FF, V_H)),
                                ("mlp.linear_fc2", (V_H, V_FF)), ("norm1", (V_H,)), ("norm2", (V_H,))):
                t[f"{p}blocks.{i}.{name}.weight"] = self.rnd(*shape)
                t[f"{p}blocks.{i}.{name}.bias"] = self.rnd(shape[0])

    architecture = "Qwen4ExpForConditionalGeneration"

    def config(self) -> dict:
        return {"architectures": [self.architecture], "text_config": text_config(), "vision_config": vision_config(),
                "image_token_id": IMAGE_TOKEN, "tie_word_embeddings": False}


class Qwen4Checkpoint(Checkpoint):
    """Qwen4-35B-A3B has the Qwen3.8-Flash-Next tensors under a new architecture name."""

    architecture = "Qwen4MoeForConditionalGeneration"


class DenseCheckpoint(Checkpoint):
    """No experts: every layer has one gated FFN (mlp.gate_proj, up_proj, down_proj)."""

    architecture = "Qwen4ForConditionalGeneration"

    def add_layer(self, p, layer_type):
        super().add_layer(p, layer_type)
        t = self.tensors
        m = f"{p}.mlp."
        for name in [name for name in t if name.startswith(m)]:
            del t[name]
        t[m + "gate_proj.weight"] = self.rnd(N_FF, H)
        t[m + "up_proj.weight"] = self.rnd(N_FF, H)
        t[m + "down_proj.weight"] = self.rnd(H, N_FF)

    def config(self) -> dict:
        config = super().config()
        tc = config["text_config"]
        for key in ("num_experts_per_tok", "moe_intermediate_size", "shared_expert_intermediate_size"):
            del tc[key]
        tc["num_experts"] = 0
        tc["intermediate_size"] = N_FF
        return config


def convert(cls, ckpt: Checkpoint, ftype=gguf.LlamaFileType.ALL_F32):
    """Returns ({name: (dtype, array)}, {key: value}) for the converted model."""
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)
        config = ckpt.config()
        (path / "config.json").write_text(json.dumps(config))
        (path / "preprocessor_config.json").write_text(json.dumps({"image_mean": [0.5] * 3, "image_std": [0.5] * 3}))
        save_file({k: v.contiguous() for k, v in ckpt.tensors.items()}, path / "model.safetensors")
        model = cls(path, ftype, path / "unused.gguf", hparams=json.loads(json.dumps(config)))
        model.prepare_tensors()
        model.set_gguf_parameters()
        out = {}
        for name, info in model.gguf_writer.tensors[0].items():
            if isinstance(info.tensor, gguf.LazyChunkedTensor):
                # written like the GGUF writer does, a chunked tensor has no other read path
                with (path / "tensor.bin").open("wb") as f:
                    info.tensor.tofile(f)
                data = np.frombuffer((path / "tensor.bin").read_bytes(), dtype=info.tensor.dtype).reshape(info.tensor.shape).copy()
            else:
                # copy: the tensors are views of the mmapped checkpoint, which must be closed before the directory is removed
                data = gguf.LazyNumpyTensor.to_eager(info.tensor).copy()
            out[name] = (info.dtype, data)
        kv = {key: value.value for key, value in model.gguf_writer.kv_data[0].items()}
        return out, kv


class TestQwen4ExpConversion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ckpt = Checkpoint()
        cls.out, cls.kv = convert(Qwen4ExpTextModel, cls.ckpt)

    def assert_tensor(self, name, expected, dtype=gguf.GGMLQuantizationType.F32):
        self.assertIn(name, self.out)
        actual_dtype, actual = self.out[name]
        self.assertEqual(actual_dtype, dtype, name)
        np.testing.assert_array_equal(actual, expected.float().numpy(), name)

    def src(self, name):
        return self.ckpt.tensors["model.language_model." + name]

    def test_registration(self):
        for name in TEXT_NAMES:
            self.assertIs(get_model_class(name), Qwen4ExpTextModel, name)
        for name in MMPROJ_NAMES:
            self.assertIs(get_model_class(name, mmproj=True), Qwen4ExpVisionModel, name)

    def test_names_match_the_published_gguf(self):
        names = {re.sub(r"^blk\.\d+\.", "blk.N.", name) for name in self.out}
        self.assertEqual(names, GGUF_NAMES)
        # the MTP block is not exported
        self.assertFalse([name for name in self.out if name.startswith(f"blk.{len(LAYER_TYPES)}.") or "nextn" in name])

    def test_kv(self):
        a = "qwen4exp."
        expected = {
            "general.architecture": "qwen4exp",
            a + "block_count": len(LAYER_TYPES), a + "embedding_length": H,
            a + "attention.recurrent_layers": [True, True, True, False],
            a + "hyper_connection.count": HC, a + "hyper_connection.low_rank": HC_LR,
            a + "attention.indexer.head_count": IDX_HEADS, a + "attention.indexer.key_length": IDX_DIM,
            a + "attention.indexer.top_k": IDX_BUDGET, a + "attention.compress_ratios": [0, 0, 0, IDX_RATIO],
            a + "ple.layers": [PLE_LAYER], a + "ple.ngram_size": NGRAM, a + "ple.heads_per_ngram": HEADS_PER_NGRAM,
            a + "ple.conv_kernel": PLE_CONV_K, a + "ple.eos_token_id": EOS, a + "ple.image_token_id": IMAGE_TOKEN,
            a + "embedding_length_per_layer_input": PLE_DIM,
            a + "ple.layer_multipliers": PLE_MULTIPLIERS,
            a + "ple.head_offsets": [h * N_VOCAB for h in range(PLE_HEADS)],
            a + "ple.head_vocab_sizes": [N_VOCAB - h for h in range(PLE_HEADS)],
            a + "expert_count": N_EXP, a + "expert_used_count": N_EXP_USED,
            a + "expert_feed_forward_length": N_FF_EXP, a + "expert_shared_feed_forward_length": N_FF_SHEXP,
            a + "rope.dimension_sections": [11, 11, 10, 0],
        }
        for key, value in expected.items():
            self.assertEqual(self.kv[key], value, key)
        self.assertNotIn(a + "nextn_predict_layers", self.kv)

    def test_hyper_connections(self):
        for gguf_name, hf in (("output_hc", "hyper_connection_mixer"), ("blk.3.hc_attn", "layers.3.attn_hyper_connection"),
                              ("blk.0.hc_ffn", "layers.0.mlp_hyper_connection")):
            # the gammas are zero-centred
            self.assert_tensor(f"{gguf_name}_norm.weight", self.src(f"{hf}.hc_norm.weight") + 1)
            self.assert_tensor(f"{gguf_name}_up.weight", self.src(f"{hf}.input_mix_weight_up.weight"))
            down = self.src(f"{hf}.input_mix_weight_down.weight")
            if gguf_name == "output_hc":
                self.assert_tensor("output_hc_down.weight", down)
            else:
                # down and inject read the same input: one weight, the down rows then the inject rows
                inject = self.src(f"{hf}.block_inject_weight.weight")
                self.assert_tensor(f"{gguf_name}_down_inject.weight", torch.cat([down, inject]))

    def test_indexer(self):
        qk = self.src("layers.3.self_attn.indexer.index_qk_proj.weight")
        self.assert_tensor("blk.3.indexer.q_proj.weight", qk[:IDX_HEADS * IDX_DIM])
        self.assert_tensor("blk.3.indexer.k_proj.weight", qk[IDX_HEADS * IDX_DIM:])
        self.assert_tensor("blk.3.indexer.q_norm.weight", self.src("layers.3.self_attn.indexer.q_layernorm.weight") + 1)
        self.assert_tensor("blk.3.indexer.k_norm.weight", self.src("layers.3.self_attn.indexer.k_layernorm.weight") + 1)
        self.assert_tensor("blk.3.attn_q_norm.weight", self.src("layers.3.self_attn.q_norm.weight") + 1)

    def test_ple(self):
        p = f"layers.{PLE_LAYER}.ple."
        blk = f"blk.{PLE_LAYER}."
        self.assert_tensor(blk + "ple_key.weight", self.src(p + "key_proj.weight"))
        self.assert_tensor(blk + "ple_value.weight", self.src(p + "value_proj.weight"))
        for norm in ("norm_key", "norm_query", "norm_conv"):
            self.assert_tensor(blk + f"ple_{norm}.weight", self.src(p + f"{norm}.weight") + 1)
        self.assert_tensor(blk + "ple_conv1d.weight", self.src(p + "conv1d.weight").squeeze(1))
        # the shards in index order, as one table
        shards = [self.src(p + f"ple_embedding.ngram_embedding.shard_{s}.weight") for s in range(PLE_SHARDS)]
        self.assert_tensor("per_layer_token_embd.weight", torch.cat(shards))
        self.assertEqual([name for name in self.out if "ple" in name and not name.startswith(blk) and name != "per_layer_token_embd.weight"], [])

    def test_experts(self):
        m = "layers.0.mlp."
        gate_up = self.src(m + "experts.gate_up_proj")
        self.assert_tensor("blk.0.ffn_gate_exps.weight", gate_up[:, :N_FF_EXP])
        self.assert_tensor("blk.0.ffn_up_exps.weight", gate_up[:, N_FF_EXP:])
        self.assert_tensor("blk.0.ffn_down_exps.weight", self.src(m + "experts.down_proj"))
        self.assert_tensor("blk.0.ffn_gate_inp_shexp.weight", self.src(m + "shared_expert_gate.weight"))

    def test_mmproj(self):
        out, kv = convert(Qwen4ExpVisionModel, self.ckpt)
        self.assertEqual(kv["clip.projector_type"], "qwen3vl_merger")
        self.assertEqual(kv["clip.vision.projection_dim"], H)
        self.assertEqual(kv["clip.vision.is_deepstack_layers"], [False] * V_DEPTH)
        self.assertTrue(all(name.startswith(("v.", "mm.")) for name in out))


class TestQwen4Conversion(unittest.TestCase):
    """Qwen4-35B-A3B gives the same tensors and keys as Qwen3.8-Flash-Next."""

    @classmethod
    def setUpClass(cls):
        cls.ckpt = Qwen4Checkpoint()
        cls.out, cls.kv = convert(Qwen4ExpTextModel, cls.ckpt)

    def test_names_match_the_published_gguf(self):
        names = {re.sub(r"^blk\.\d+\.", "blk.N.", name) for name in self.out}
        self.assertEqual(names, GGUF_NAMES)
        self.assertFalse([name for name in self.out if name.startswith(f"blk.{len(LAYER_TYPES)}.") or "nextn" in name])

    def test_kv(self):
        a = "qwen4exp."
        self.assertEqual(self.kv["general.architecture"], "qwen4exp")
        self.assertEqual(self.kv[a + "attention.compress_ratios"], [0, 0, 0, IDX_RATIO])
        self.assertEqual(self.kv[a + "ple.layers"], [PLE_LAYER])
        self.assertEqual(self.kv[a + "expert_count"], N_EXP)
        self.assertNotIn(a + "nextn_predict_layers", self.kv)

    def test_mmproj(self):
        out, kv = convert(Qwen4ExpVisionModel, self.ckpt)
        self.assertEqual(kv["clip.vision.projection_dim"], H)
        self.assertTrue(all(name.startswith(("v.", "mm.")) for name in out))


class TestQwen4ExpDense(unittest.TestCase):
    """With no experts, the converter writes the dense FFN that the runtime loads when expert_count is 0."""

    @classmethod
    def setUpClass(cls):
        cls.ckpt = DenseCheckpoint()
        cls.out, cls.kv = convert(Qwen4ExpTextModel, cls.ckpt)

    def test_dense_ffn(self):
        names = {re.sub(r"^blk\.\d+\.", "blk.N.", name) for name in self.out}
        dense = {"blk.N.ffn_gate.weight", "blk.N.ffn_up.weight", "blk.N.ffn_down.weight"}
        moe = {name for name in GGUF_NAMES if "_exps." in name or "shexp" in name or "ffn_gate_inp" in name}
        self.assertEqual(names, (GGUF_NAMES - moe) | dense)
        for i in range(len(LAYER_TYPES)):
            for name in ("gate", "up", "down"):
                self.assertIn(f"blk.{i}.ffn_{name}.weight", self.out)
        m = "model.language_model.layers.2.mlp."
        np.testing.assert_array_equal(self.out["blk.2.ffn_gate.weight"][1], self.ckpt.tensors[m + "gate_proj.weight"].numpy())
        np.testing.assert_array_equal(self.out["blk.2.ffn_down.weight"][1], self.ckpt.tensors[m + "down_proj.weight"].numpy())

    def test_kv(self):
        a = "qwen4exp."
        self.assertEqual(self.kv[a + "expert_count"], 0)
        self.assertEqual(self.kv[a + "feed_forward_length"], N_FF)
        self.assertNotIn(a + "expert_feed_forward_length", self.kv)


class TestQwen4Vocab(unittest.TestCase):
    """Qwen4 keeps tokenizer.json in tokenizer-compat/, and its BPE has ignore_merges (tiktoken order).

    The tiny tokenizer cannot give the Qwen 3.5 check hash, so the base pre-tokenizer lookup is patched to give "qwen35".
    """

    # "abcd" is a token that the merges cannot reach, as in tests/test-vocab-qwen4.cpp
    VOCAB = {"a": 0, "b": 1, "c": 2, "d": 3, "\u0120": 4, "ab": 5, "cd": 6, "abcd": 7}
    MERGES = [("a", "b"), ("c", "d")]

    def write_tokenizer(self, directory: Path, ignore_merges: bool):
        directory.mkdir(parents=True, exist_ok=True)
        tok = Tokenizer(models.BPE(vocab=self.VOCAB, merges=self.MERGES, ignore_merges=ignore_merges))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
        tok.decoder = decoders.ByteLevel()
        tok.save(str(directory / "tokenizer.json"))
        (directory / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "PreTrainedTokenizerFast"}))

    def set_vocab(self, compat: bool | None, root: bool | None, base_pre: str = "qwen35") -> dict:
        """compat and root: None for no tokenizer there, else its ignore_merges."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            config = Qwen4Checkpoint().config()
            (path / "config.json").write_text(json.dumps(config))
            save_file({"model.language_model.embed_tokens.weight": torch.zeros(N_VOCAB, H)}, path / "model.safetensors")
            if compat is not None:
                self.write_tokenizer(path / "tokenizer-compat", compat)
            if root is not None:
                self.write_tokenizer(path, root)
            model = Qwen4ExpTextModel(path, gguf.LlamaFileType.ALL_F32, path / "unused.gguf", hparams=json.loads(json.dumps(config)))
            with mock.patch.object(TextModel, "get_vocab_base_pre", return_value=base_pre):
                model.set_vocab()
            self.assertEqual(model.dir_model, path)
            return {key: value.value for key, value in model.gguf_writer.kv_data[0].items()}

    def test_compat_dir(self):
        kv = self.set_vocab(compat=True, root=None)
        self.assertEqual(kv["tokenizer.ggml.model"], "gpt2")
        self.assertEqual(kv["tokenizer.ggml.pre"], "qwen4")
        self.assertEqual(kv["tokenizer.ggml.tokens"][:len(self.VOCAB)], list(self.VOCAB))
        self.assertEqual(kv["tokenizer.ggml.merges"], [" ".join(m) for m in self.MERGES])

    def test_ignore_merges_selects_qwen4(self):
        self.assertEqual(self.set_vocab(compat=False, root=None)["tokenizer.ggml.pre"], "qwen35")
        # a tokenizer.json at the root wins over tokenizer-compat/
        self.assertEqual(self.set_vocab(compat=False, root=True)["tokenizer.ggml.pre"], "qwen4")
        self.assertEqual(self.set_vocab(compat=True, root=False)["tokenizer.ggml.pre"], "qwen35")

    def test_other_pre_is_kept(self):
        # ignore_merges only changes the Qwen 3.5 result
        self.assertEqual(self.set_vocab(compat=True, root=None, base_pre="qwen2")["tokenizer.ggml.pre"], "qwen2")


class TestQwen4ExpPleScale(unittest.TestCase):
    """FP8 checkpoints store the n-gram table as shards with one shared scale under the parent module name."""

    PREFIX = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding."
    SHARDS = (torch.tensor([[1., -2.], [3., 4.]]), torch.tensor([[5., 6.], [-7., 8.]]))
    TABLE = "per_layer_token_embd.weight"
    SCALE = "per_layer_token_embd.scale"

    def convert(self, ftype=gguf.LlamaFileType.GUESSED, scaled=True, quant_method="modelopt", **kwargs):
        # shard 1 first: the row order must follow the shard index
        tensors = {self.PREFIX + f"shard_{i}.weight": self.SHARDS[i].to(torch.float8_e4m3fn) for i in (1, 0)}
        if scaled:
            tensors[self.PREFIX + "weight_scale"] = torch.tensor([0.25], dtype=torch.bfloat16)
        hparams = {
            "model_type": "qwen4exp",
            "architectures": ["Qwen4ExpForCausalLM"],
            "num_hidden_layers": 2,
            "mtp_num_hidden_layers": 1,
            "split_ngram_parts": 2,
            "quantization_config": {"quant_method": quant_method},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "config.json").write_text(json.dumps(hparams))
            save_file(tensors, str(path / "model.safetensors"))
            model = Qwen4ExpTextModel(path, ftype, path / "out.gguf", hparams=hparams, **kwargs)
            model.prepare_tensors()
            result = {}
            for name, info in model.gguf_writer.tensors[0].items():
                if isinstance(info.tensor, gguf.LazyChunkedTensor):
                    with (path / "tensor.bin").open("wb") as f:
                        info.tensor.tofile(f)
                    data = np.frombuffer((path / "tensor.bin").read_bytes(), dtype=info.tensor.dtype).reshape(info.tensor.shape).copy()
                else:
                    data = np.asarray(gguf.LazyNumpyTensor.to_eager(info.tensor))
                result[name] = (info.dtype, data)
            return result

    def test_fp8_table_keeps_bytes_and_scale(self):
        raw = torch.cat(self.SHARDS).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
        for kwargs in ({}, {"quant_method": "fp8"}):
            with self.subTest(**kwargs):
                result = self.convert(**kwargs)
                self.assertEqual(set(result), {self.TABLE, self.SCALE})
                dtype, data = result[self.TABLE]
                self.assertEqual(dtype, gguf.GGMLQuantizationType.F8_E4M3)
                np.testing.assert_array_equal(data, raw)
                dtype, data = result[self.SCALE]
                self.assertEqual(dtype, gguf.GGMLQuantizationType.F32)
                np.testing.assert_array_equal(data, [0.25])

        result = self.convert(scaled=False)
        self.assertEqual(set(result), {self.TABLE})
        np.testing.assert_array_equal(result[self.TABLE][1], raw)

    def test_scale_is_folded_into_other_types(self):
        values = torch.cat(self.SHARDS).numpy()
        for kwargs, qtype in (
            ({"ftype": gguf.LlamaFileType.ALL_F32}, gguf.GGMLQuantizationType.F32),
            ({"ftype": gguf.LlamaFileType.MOSTLY_F16}, gguf.GGMLQuantizationType.F16),
            ({"fp8_as_q8": True}, gguf.GGMLQuantizationType.F16),
        ):
            for scaled in (False, True):
                with self.subTest(scaled=scaled, **kwargs):
                    result = self.convert(scaled=scaled, **kwargs)
                    self.assertEqual(set(result), {self.TABLE})
                    dtype, data = result[self.TABLE]
                    self.assertEqual(dtype, qtype)
                    np.testing.assert_array_equal(data, values * (0.25 if scaled else 1.))


if __name__ == "__main__":
    unittest.main()
