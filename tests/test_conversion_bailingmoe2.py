"""Test Ling 2.0 / Ring 2.0 (bailingmoe2) conversion with small synthetic checkpoints; no GPU or model downloads required.

Install dependencies and run from the repository root:
    python -m pip install -r requirements/requirements-convert_hf_to_gguf.txt
    python -m unittest discover -s tests -p 'test_conversion_bailingmoe2.py' -v

Use unittest discovery so the repository root is available for imports.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from safetensors.torch import save_file

from conversion import get_model_class
from conversion.base import gguf
from conversion.bailingmoe2 import BailingMoeV2Model


H, N_VOCAB, N_LAYER, N_DENSE = 32, 64, 3, 1
N_HEAD, N_KV, HEAD_DIM = 4, 2, 16
N_FF, N_EXP, N_EXP_USED, N_FF_EXP, N_FF_SHEXP = 48, 4, 2, 8, 12
N_GROUP, TOPK_GROUP = 2, 1

# the tensor names of a Ling-mini-2.0 GGUF, with the block id replaced by N
GGUF_NAMES = {
    "token_embd.weight", "output_norm.weight", "output.weight",
    "blk.N.attn_norm.weight", "blk.N.attn_qkv.weight", "blk.N.attn_output.weight",
    "blk.N.attn_q_norm.weight", "blk.N.attn_k_norm.weight", "blk.N.ffn_norm.weight",
    "blk.N.ffn_gate.weight", "blk.N.ffn_up.weight", "blk.N.ffn_down.weight",
    "blk.N.ffn_gate_inp.weight", "blk.N.exp_probs_b.bias",
    "blk.N.ffn_gate_exps.weight", "blk.N.ffn_up_exps.weight", "blk.N.ffn_down_exps.weight",
    "blk.N.ffn_gate_shexp.weight", "blk.N.ffn_up_shexp.weight", "blk.N.ffn_down_shexp.weight",
}
NEXTN_NAMES = {"blk.N.nextn.eh_proj.weight", "blk.N.nextn.enorm.weight", "blk.N.nextn.hnorm.weight", "blk.N.layer_output_norm.weight"}


class Checkpoint:
    """Random tensors with the BailingMoeV2ForCausalLM checkpoint names."""

    def __init__(self, n_nextn=0, partial_rotary_factor: float | None = 0.5):
        self.n_nextn = n_nextn
        self.partial_rotary_factor = partial_rotary_factor
        self.gen = torch.Generator().manual_seed(0)
        t = self.tensors = {
            "model.word_embeddings.weight": self.rnd(N_VOCAB, H),
            "model.norm.weight": self.rnd(H),
            "lm_head.weight": self.rnd(N_VOCAB, H),
        }
        for i in range(N_LAYER + n_nextn):
            self.add_layer(i)
            if i >= N_LAYER:
                p = f"model.layers.{i}."
                t[p + "eh_proj.weight"] = self.rnd(H, 2 * H)
                t[p + "enorm.weight"] = self.rnd(H)
                t[p + "hnorm.weight"] = self.rnd(H)
                t[p + "final_layernorm.weight"] = self.rnd(H)

    def rnd(self, *shape):
        return torch.randn(*shape, generator=self.gen)

    def add_layer(self, i):
        t = self.tensors
        p = f"model.layers.{i}."
        t[p + "input_layernorm.weight"] = self.rnd(H)
        t[p + "attention.query_key_value.weight"] = self.rnd((N_HEAD + 2 * N_KV) * HEAD_DIM, H)
        t[p + "attention.dense.weight"] = self.rnd(H, N_HEAD * HEAD_DIM)
        t[p + "attention.query_layernorm.weight"] = self.rnd(HEAD_DIM)
        t[p + "attention.key_layernorm.weight"] = self.rnd(HEAD_DIM)
        t[p + "post_attention_layernorm.weight"] = self.rnd(H)
        m = p + "mlp."
        if i < N_DENSE:
            t[m + "gate_proj.weight"] = self.rnd(N_FF, H)
            t[m + "up_proj.weight"] = self.rnd(N_FF, H)
            t[m + "down_proj.weight"] = self.rnd(H, N_FF)
            return
        t[m + "gate.weight"] = self.rnd(N_EXP, H)
        t[m + "gate.expert_bias"] = self.rnd(N_EXP)
        for x in range(N_EXP):
            t[m + f"experts.{x}.gate_proj.weight"] = self.rnd(N_FF_EXP, H)
            t[m + f"experts.{x}.up_proj.weight"] = self.rnd(N_FF_EXP, H)
            t[m + f"experts.{x}.down_proj.weight"] = self.rnd(H, N_FF_EXP)
        t[m + "shared_experts.gate_proj.weight"] = self.rnd(N_FF_SHEXP, H)
        t[m + "shared_experts.up_proj.weight"] = self.rnd(N_FF_SHEXP, H)
        t[m + "shared_experts.down_proj.weight"] = self.rnd(H, N_FF_SHEXP)

    def config(self) -> dict:
        config = {
            "architectures": ["BailingMoeV2ForCausalLM"], "model_type": "bailing_moe",
            "num_hidden_layers": N_LAYER, "hidden_size": H, "intermediate_size": N_FF, "first_k_dense_replace": N_DENSE,
            "num_attention_heads": N_HEAD, "num_key_value_heads": N_KV, "head_dim": HEAD_DIM,
            "rope_theta": 600000, "rope_scaling": None, "max_position_embeddings": 32768, "rms_norm_eps": 1e-06,
            "vocab_size": N_VOCAB, "tie_word_embeddings": False, "use_qk_norm": True,
            "num_experts": N_EXP, "num_experts_per_tok": N_EXP_USED, "num_shared_experts": 1,
            "moe_intermediate_size": N_FF_EXP, "moe_shared_expert_intermediate_size": N_FF_SHEXP,
            "n_group": N_GROUP, "topk_group": TOPK_GROUP, "score_function": "sigmoid", "moe_router_enable_expert_bias": True,
            "routed_scaling_factor": 2.5, "norm_topk_prob": True, "num_nextn_predict_layers": self.n_nextn,
        }
        if self.partial_rotary_factor is not None:
            config["partial_rotary_factor"] = self.partial_rotary_factor
        return config


def convert(ckpt: Checkpoint, ftype=gguf.LlamaFileType.ALL_F32, **kwargs):
    """Returns ({name: (dtype, array)}, {key: value}) for the converted model."""
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)
        config = ckpt.config()
        (path / "config.json").write_text(json.dumps(config))
        save_file({k: v.contiguous() for k, v in ckpt.tensors.items()}, path / "model.safetensors")
        model = BailingMoeV2Model(path, ftype, path / "unused.gguf", hparams=json.loads(json.dumps(config)), **kwargs)
        model.prepare_tensors()
        model.set_gguf_parameters()
        out = {}
        for name, info in model.gguf_writer.tensors[0].items():
            # copy: the tensors are views of the mmapped checkpoint, which must be closed before the directory is removed
            out[name] = (info.dtype, gguf.LazyNumpyTensor.to_eager(info.tensor).copy())
        kv = {key: value.value for key, value in model.gguf_writer.kv_data[0].items()}
        return out, kv


class BailingMoeV2Test(unittest.TestCase):
    def assert_tensor(self, out, name, expected, dtype=gguf.GGMLQuantizationType.F32):
        self.assertIn(name, out)
        actual_dtype, actual = out[name]
        self.assertEqual(actual_dtype, dtype, name)
        np.testing.assert_array_equal(actual, expected.float().numpy(), name)


class TestBailingMoeV2Conversion(BailingMoeV2Test):
    @classmethod
    def setUpClass(cls):
        cls.ckpt = Checkpoint()
        cls.out, cls.kv = convert(cls.ckpt)

    def src(self, name):
        return self.ckpt.tensors[name]

    def test_registration(self):
        self.assertIs(get_model_class("BailingMoeV2ForCausalLM"), BailingMoeV2Model)

    def test_names(self):
        names = {re.sub(r"^blk\.\d+\.", "blk.N.", name) for name in self.out}
        self.assertEqual(names, GGUF_NAMES)
        # the dense lead layer has no experts, the MoE layers no dense FFN
        self.assertIn("blk.0.ffn_gate.weight", self.out)
        self.assertNotIn("blk.0.ffn_gate_exps.weight", self.out)
        self.assertNotIn("blk.1.ffn_gate.weight", self.out)

    def test_kv(self):
        a = "bailingmoe2."
        expected = {
            "general.architecture": "bailingmoe2",
            a + "block_count": N_LAYER, a + "embedding_length": H, a + "feed_forward_length": N_FF,
            a + "attention.head_count": N_HEAD, a + "attention.head_count_kv": N_KV,
            a + "rope.dimension_count": HEAD_DIM // 2, a + "rope.freq_base": 600000.0,
            a + "leading_dense_block_count": N_DENSE, a + "vocab_size": N_VOCAB,
            a + "expert_count": N_EXP, a + "expert_used_count": N_EXP_USED, a + "expert_shared_count": 1,
            a + "expert_feed_forward_length": N_FF_EXP, a + "expert_shared_feed_forward_length": N_FF_SHEXP,
            a + "expert_group_count": N_GROUP, a + "expert_group_used_count": TOPK_GROUP,
            a + "expert_gating_func": int(gguf.ExpertGatingFuncType.SIGMOID),
            a + "expert_weights_scale": 2.5, a + "expert_weights_norm": True,
        }
        for key, value in expected.items():
            self.assertEqual(self.kv[key], value, key)
        self.assertNotIn(a + "nextn_predict_layers", self.kv)

    def test_attention(self):
        self.assert_tensor(self.out, "blk.1.attn_qkv.weight", self.src("model.layers.1.attention.query_key_value.weight"))
        self.assert_tensor(self.out, "blk.1.attn_output.weight", self.src("model.layers.1.attention.dense.weight"))
        self.assert_tensor(self.out, "blk.1.attn_q_norm.weight", self.src("model.layers.1.attention.query_layernorm.weight"))
        self.assert_tensor(self.out, "blk.1.attn_k_norm.weight", self.src("model.layers.1.attention.key_layernorm.weight"))

    def test_experts(self):
        m = "model.layers.2.mlp."
        for gguf_name, hf_name in (("gate", "gate_proj"), ("up", "up_proj"), ("down", "down_proj")):
            stacked = torch.stack([self.src(m + f"experts.{x}.{hf_name}.weight") for x in range(N_EXP)])
            self.assert_tensor(self.out, f"blk.2.ffn_{gguf_name}_exps.weight", stacked)
            self.assert_tensor(self.out, f"blk.2.ffn_{gguf_name}_shexp.weight", self.src(m + f"shared_experts.{hf_name}.weight"))
        self.assert_tensor(self.out, "blk.2.exp_probs_b.bias", self.src(m + "gate.expert_bias"))
        self.assert_tensor(self.out, "blk.2.ffn_gate_inp.weight", self.src(m + "gate.weight"))

    def test_fused_gate_up(self):
        out, _ = convert(self.ckpt, fuse_gate_up_exps=True)
        m = "model.layers.1.mlp."
        gate = torch.stack([self.src(m + f"experts.{x}.gate_proj.weight") for x in range(N_EXP)])
        up = torch.stack([self.src(m + f"experts.{x}.up_proj.weight") for x in range(N_EXP)])
        self.assert_tensor(out, "blk.1.ffn_gate_up_exps.weight", torch.cat([gate, up], dim=1))
        self.assertNotIn("blk.1.ffn_gate_exps.weight", out)
        self.assertNotIn("blk.1.ffn_up_exps.weight", out)

    def test_partial_rotary_default(self):
        # Ling-1T has no partial_rotary_factor in its config, the model uses half of the head
        _, kv = convert(Checkpoint(partial_rotary_factor=None))
        self.assertEqual(kv["bailingmoe2.rope.dimension_count"], HEAD_DIM // 2)


class TestBailingMoeV2Nextn(BailingMoeV2Test):
    def tearDown(self):
        BailingMoeV2Model.no_mtp = False
        BailingMoeV2Model.mtp_only = False

    def test_nextn_kept(self):
        out, kv = convert(Checkpoint(n_nextn=1))
        self.assertEqual(kv["bailingmoe2.block_count"], N_LAYER + 1)
        self.assertEqual(kv["bailingmoe2.nextn_predict_layers"], 1)
        names = {re.sub(r"^blk\.\d+\.", "blk.N.", name) for name in out if name.startswith(f"blk.{N_LAYER}.")}
        dense = {"blk.N.ffn_gate.weight", "blk.N.ffn_up.weight", "blk.N.ffn_down.weight"}
        self.assertEqual(names, {name for name in GGUF_NAMES | NEXTN_NAMES if name.startswith("blk.")} - dense)

    def test_no_mtp(self):
        BailingMoeV2Model.no_mtp = True
        out, kv = convert(Checkpoint(n_nextn=1))
        self.assertEqual(kv["bailingmoe2.block_count"], N_LAYER)
        self.assertNotIn("bailingmoe2.nextn_predict_layers", kv)
        self.assertFalse([name for name in out if name.startswith(f"blk.{N_LAYER}.")])

    def test_mtp_only_rejected(self):
        BailingMoeV2Model.mtp_only = True
        with self.assertRaises(ValueError):
            convert(Checkpoint(n_nextn=1))


if __name__ == "__main__":
    unittest.main()
