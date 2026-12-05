"""Test Flint conversion with a small synthetic checkpoint; no GPU or model downloads required.

Install dependencies and run from the repository root:
    python -m pip install -r requirements/requirements-convert_hf_to_gguf.txt
    python -m unittest discover -s tests -p 'test_conversion_flint.py' -v

Use unittest discovery so the repository root is available for imports.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from safetensors.torch import save_file

from conversion import get_model_class
from conversion.base import gguf
from conversion.flint import FlintModel


H, N_VOCAB, N_FF = 32, 64, 24
N_HEAD, N_KV, HEAD_DIM = 2, 1, 16
N_EXP, N_EXP_USED, N_FF_EXP, N_FF_SHEXP = 4, 2, 8, 16
LAYER_TYPES = ["full_attention", "sliding_attention", "sliding_attention", "full_attention"]
NO_ROPE = [0, 3]
DENSE = [0]
SLIDING_WINDOW = 9


def config() -> dict:
    return {
        "architectures": ["FlintForCausalLM"], "model_type": "flint",
        "vocab_size": N_VOCAB, "hidden_size": H, "intermediate_size": N_FF, "num_hidden_layers": len(LAYER_TYPES),
        "num_attention_heads": N_HEAD, "num_key_value_heads": N_KV, "head_dim": HEAD_DIM,
        "max_position_embeddings": 4096, "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "tie_word_embeddings": False,
        "layer_types": LAYER_TYPES, "no_rope_layer_indices": NO_ROPE, "mlp_only_layers": DENSE,
        "sliding_window": SLIDING_WINDOW, "use_sliding_window": True, "softmax_type": "learnable",
        "num_experts": N_EXP, "num_experts_per_tok": N_EXP_USED, "moe_intermediate_size": N_FF_EXP,
        "shared_expert_intermediate_size": N_FF_SHEXP, "norm_topk_prob": True, "router_score_function": "sigmoid",
        "decoder_sparse_step": 1, "torch_dtype": "float32",
    }


class Checkpoint:
    """A Flint checkpoint with the tensor names of RecursiveSI/flint-v1.1: per-expert weights, no router bias."""

    def __init__(self):
        self.gen = torch.Generator().manual_seed(0)
        self.tensors: dict[str, torch.Tensor] = {
            "model.embed_tokens.weight": self.rnd(N_VOCAB, H),
            "model.norm.weight": self.rnd(H),
            "lm_head.weight": self.rnd(N_VOCAB, H),
        }
        for bid in range(len(LAYER_TYPES)):
            p = f"model.layers.{bid}."
            self.tensors.update({
                p + "input_layernorm.weight": self.rnd(H),
                p + "post_attention_layernorm.weight": self.rnd(H),
                p + "self_attn.q_proj.weight": self.rnd(N_HEAD * HEAD_DIM, H),
                p + "self_attn.k_proj.weight": self.rnd(N_KV * HEAD_DIM, H),
                p + "self_attn.v_proj.weight": self.rnd(N_KV * HEAD_DIM, H),
                p + "self_attn.o_proj.weight": self.rnd(H, N_HEAD * HEAD_DIM),
                p + "self_attn.q_norm.weight": self.rnd(HEAD_DIM),
                p + "self_attn.k_norm.weight": self.rnd(HEAD_DIM),
                p + "self_attn.softmax_offset": self.rnd(N_HEAD),
            })
            if bid in DENSE:
                self.tensors.update({
                    p + "mlp.gate_proj.weight": self.rnd(N_FF, H),
                    p + "mlp.up_proj.weight": self.rnd(N_FF, H),
                    p + "mlp.down_proj.weight": self.rnd(H, N_FF),
                })
                continue
            self.tensors[p + "mlp.gate.weight"] = self.rnd(N_EXP, H)
            for xid in range(N_EXP):
                self.tensors.update({
                    p + f"mlp.experts.{xid}.gate_proj.weight": self.rnd(N_FF_EXP, H),
                    p + f"mlp.experts.{xid}.up_proj.weight": self.rnd(N_FF_EXP, H),
                    p + f"mlp.experts.{xid}.down_proj.weight": self.rnd(H, N_FF_EXP),
                })
            for proj, shape in (("gate", (N_FF_SHEXP, H)), ("up", (N_FF_SHEXP, H)), ("down", (H, N_FF_SHEXP))):
                self.tensors[p + f"mlp.shared_expert.{proj}_proj.weight"] = self.rnd(*shape)

    def rnd(self, *shape):
        return torch.randn(*shape, generator=self.gen)


class TestFlintConversion(unittest.TestCase):
    def convert(self, ckpt: Checkpoint, cfg: dict):
        """Returns ({name: (dtype, array)}, {key: value}) for the converted model."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "config.json").write_text(json.dumps(cfg))
            save_file({k: v.contiguous() for k, v in ckpt.tensors.items()}, path / "model.safetensors")
            model = FlintModel(path, gguf.LlamaFileType.ALL_F32, path / "unused.gguf", hparams=json.loads(json.dumps(cfg)))
            model.prepare_tensors()
            model.set_gguf_parameters()
            # copy: the tensors are views of the mmapped checkpoint, which must be closed before the directory is removed
            out = {name: (info.dtype, gguf.LazyNumpyTensor.to_eager(info.tensor).copy()) for name, info in model.gguf_writer.tensors[0].items()}
            kv = {key: value.value for key, value in model.gguf_writer.kv_data[0].items()}
            return out, kv

    def assert_tensor(self, out, name, expected):
        self.assertIn(name, out)
        actual_dtype, actual = out[name]
        self.assertEqual(actual_dtype, gguf.GGMLQuantizationType.F32, name)
        np.testing.assert_array_equal(actual, expected.float().numpy(), name)

    def test_registration(self):
        self.assertIs(get_model_class("FlintForCausalLM"), FlintModel)

    def test_convert(self):
        ckpt = Checkpoint()
        out, kv = self.convert(ckpt, config())

        self.assertEqual(kv["general.architecture"], "flint")
        expected_kv = {
            "block_count": len(LAYER_TYPES), "embedding_length": H, "feed_forward_length": N_FF, "context_length": 4096,
            "attention.head_count": N_HEAD, "attention.head_count_kv": N_KV,
            "attention.key_length": HEAD_DIM, "attention.value_length": HEAD_DIM,
            "rope.freq_base": 10000.0,
            "expert_count": N_EXP, "expert_used_count": N_EXP_USED, "expert_gating_func": gguf.ExpertGatingFuncType.SIGMOID,
            "expert_feed_forward_length": N_FF_EXP, "expert_shared_feed_forward_length": N_FF_SHEXP,
            "expert_shared_count": N_FF_SHEXP // N_FF_EXP, "leading_dense_block_count": len(DENSE),
            "expert_weights_norm": True, "expert_weights_scale": 1.0,
            "attention.sliding_window": SLIDING_WINDOW,
            "attention.sliding_window_pattern": [kind == "sliding_attention" for kind in LAYER_TYPES],
            "attention.rope_pattern": [bid not in NO_ROPE for bid in range(len(LAYER_TYPES))],
        }
        for key, value in expected_kv.items():
            self.assertEqual(kv[f"flint.{key}"], value, key)
        self.assertAlmostEqual(kv["flint.attention.layer_norm_rms_epsilon"], 1e-6)

        # the names and shapes that src/models/flint.cpp creates
        expected = {"token_embd.weight": (N_VOCAB, H), "output_norm.weight": (H,), "output.weight": (N_VOCAB, H)}
        for bid in range(len(LAYER_TYPES)):
            blk = f"blk.{bid}."
            expected.update({
                blk + "attn_norm.weight": (H,), blk + "ffn_norm.weight": (H,),
                blk + "attn_q.weight": (N_HEAD * HEAD_DIM, H), blk + "attn_k.weight": (N_KV * HEAD_DIM, H),
                blk + "attn_v.weight": (N_KV * HEAD_DIM, H), blk + "attn_output.weight": (H, N_HEAD * HEAD_DIM),
                blk + "attn_q_norm.weight": (HEAD_DIM,), blk + "attn_k_norm.weight": (HEAD_DIM,),
                blk + "attn_sinks.weight": (N_HEAD,),
            })
            if bid in DENSE:
                expected.update({blk + "ffn_gate.weight": (N_FF, H), blk + "ffn_up.weight": (N_FF, H), blk + "ffn_down.weight": (H, N_FF)})
            else:
                expected.update({
                    blk + "ffn_gate_inp.weight": (N_EXP, H),
                    blk + "ffn_gate_exps.weight": (N_EXP, N_FF_EXP, H), blk + "ffn_up_exps.weight": (N_EXP, N_FF_EXP, H),
                    blk + "ffn_down_exps.weight": (N_EXP, H, N_FF_EXP),
                    blk + "ffn_gate_shexp.weight": (N_FF_SHEXP, H), blk + "ffn_up_shexp.weight": (N_FF_SHEXP, H),
                    blk + "ffn_down_shexp.weight": (H, N_FF_SHEXP),
                })
        self.assertEqual({name: value.shape for name, (_, value) in out.items()}, expected)

        # the values are copied as they are, the experts are stacked in id order
        p = "model.layers.1."
        self.assert_tensor(out, "blk.1.attn_sinks.weight", ckpt.tensors[p + "self_attn.softmax_offset"])
        self.assert_tensor(out, "blk.1.attn_q_norm.weight", ckpt.tensors[p + "self_attn.q_norm.weight"])
        self.assert_tensor(out, "blk.1.ffn_gate_inp.weight", ckpt.tensors[p + "mlp.gate.weight"])
        for proj in ("gate", "up", "down"):
            self.assert_tensor(out, f"blk.1.ffn_{proj}_exps.weight", torch.stack([ckpt.tensors[p + f"mlp.experts.{xid}.{proj}_proj.weight"] for xid in range(N_EXP)]))
            self.assert_tensor(out, f"blk.1.ffn_{proj}_shexp.weight", ckpt.tensors[p + f"mlp.shared_expert.{proj}_proj.weight"])
        self.assert_tensor(out, "blk.0.ffn_down.weight", ckpt.tensors["model.layers.0.mlp.down_proj.weight"])
        self.assert_tensor(out, "output_norm.weight", ckpt.tensors["model.norm.weight"])

    def test_dense_layers_must_lead(self):
        cfg = config()
        cfg["mlp_only_layers"] = [1]
        with self.assertRaises(ValueError):
            self.convert(Checkpoint(), cfg)


if __name__ == "__main__":
    unittest.main()
