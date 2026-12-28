# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Testing suite for the PyTorch Spark2_5 model."""

import math
import unittest

from transformers import Spark2_5Config, Spark2_5ForCausalLM, Spark2_5Model, is_torch_available
from transformers.testing_utils import require_torch, torch_device

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester
from ...unittest_compat import UnittestCompatMixin


if is_torch_available():
    import torch
    import torch.nn.functional as F

    from transformers.activations import ACT2FN
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask


class Spark2_5ModelTester(CausalLMModelTester):
    base_model_class = Spark2_5Model

    small_config_overrides = {
        "hidden_size": 32,
        "intermediate_size": 37,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "layer_types": ["sliding_attention", "full_attention"],
        "tie_word_embeddings": True,
    }


def reference_logits(model, config, input_ids):
    """Minimal fp32 reference ported from the checkpoints' remote code (modeling_spark.py)."""
    sd = {k: v.detach().float() for k, v in model.state_dict().items()}
    bsz, seq_len = input_ids.shape
    position_ids = torch.arange(seq_len).unsqueeze(0)
    embeds = F.embedding(input_ids, sd["model.embedding.weight"])

    config._attn_implementation = "eager"
    mask_kwargs = {
        "config": config,
        "inputs_embeds": embeds,
        "attention_mask": None,
        "cache": None,
        "position_ids": position_ids,
    }
    masks = {
        "full_attention": create_causal_mask(**mask_kwargs),
        "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
    }

    def rope(layer_type):
        params = config.rope_parameters[layer_type]
        dim = int(config.head_dim * params.get("partial_rotary_factor", 1.0))
        inv_freq = 1.0 / (params["rope_theta"] ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim))
        freqs = position_ids[0].float()[:, None] * inv_freq[None, :]
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos()[None, None], emb.sin()[None, None]

    def rotate_half(x):
        x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    def rms(x, weight):
        variance = x.pow(2).mean(-1, keepdim=True)
        return weight * (x * torch.rsqrt(variance + config.rms_norm_eps))

    q_dim = config.num_attention_heads * config.head_dim
    kv_dim = config.num_key_value_heads * config.head_dim
    n_rep = config.num_attention_heads // config.num_key_value_heads
    hidden = embeds
    for i in range(config.num_hidden_layers):
        p = f"model.layers.{i}."
        layer_type = config.layer_types[i]
        x = rms(hidden, sd[p + "input_layernorm.weight"])
        qkv = F.linear(x, sd[p + "self_attn.q_k_v_proj.weight"])
        q, k, v = qkv.split([q_dim, kv_dim, kv_dim], dim=-1)
        q = q.view(bsz, seq_len, config.num_attention_heads, config.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, config.num_key_value_heads, config.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, config.num_key_value_heads, config.head_dim).transpose(1, 2)
        cos, sin = rope(layer_type)
        rd = cos.shape[-1]
        q = torch.cat([q[..., :rd] * cos + rotate_half(q[..., :rd]) * sin, q[..., rd:]], dim=-1)
        k = torch.cat([k[..., :rd] * cos + rotate_half(k[..., :rd]) * sin, k[..., rd:]], dim=-1)
        k = k.repeat_interleave(n_rep, dim=1)
        v = v.repeat_interleave(n_rep, dim=1)
        scores = q @ k.transpose(-1, -2) / math.sqrt(config.head_dim)
        if masks[layer_type] is not None:
            scores = scores + masks[layer_type][:, :, :seq_len, :seq_len]
        attn = (scores.softmax(dim=-1) @ v).transpose(1, 2)
        if config.headwise_attn_output_gate:
            gate = torch.sigmoid(F.linear(x, sd[p + "self_attn.g_proj.weight"]).unsqueeze(-1))
            attn = attn * gate
        attn = attn.reshape(bsz, seq_len, -1)
        hidden = hidden + F.linear(attn, sd[p + "self_attn.out_proj.weight"])
        x = rms(hidden, sd[p + "post_attention_layernorm.weight"])
        gate_out = ACT2FN[config.hidden_act](F.linear(x, sd[p + "mlp.gate_proj.weight"]))
        hidden = hidden + F.linear(
            gate_out * F.linear(x, sd[p + "mlp.up_proj.weight"]), sd[p + "mlp.down_proj.weight"]
        )
    hidden = rms(hidden, sd["model.norm.weight"])
    return F.linear(hidden, sd["model.embedding.weight"])  # tied embeddings


@require_torch
class Spark2_5ModelTest(CausalLMModelTest, UnittestCompatMixin):
    model_tester_class = Spark2_5ModelTester

    def test_default_layer_types_pattern(self):
        config = Spark2_5Config(num_hidden_layers=8)
        self.assertEqual(
            config.layer_types,
            ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"] * 2,
        )

    def test_parity_with_remote_code_reference(self):
        # window 512: no truncation at this seq length; window 3: exercises the sliding mask
        for sliding_window in (512, 3):
            config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
            config._attn_implementation = "eager"
            config.sliding_window = sliding_window
            input_ids = inputs_dict["input_ids"][:1, :5].cpu()
            model = Spark2_5ForCausalLM(config).eval().cpu()
            with torch.no_grad():
                logits = model(input_ids, attention_mask=None, use_cache=False).logits
                expected = reference_logits(model, config, input_ids)
            torch.testing.assert_close(logits, expected, atol=1e-4, rtol=1e-4)

    def test_generation_beyond_sliding_window(self):
        """Greedy generation past the sliding window must match cache-free generation (hybrid cache + mask slicing)."""
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        config.sliding_window = 4
        config._attn_implementation = "eager"
        model = Spark2_5ForCausalLM(config).to(torch_device).eval()
        input_ids = inputs_dict["input_ids"][:2]
        attention_mask = torch.ones_like(input_ids)
        generate_kwargs = {
            "attention_mask": attention_mask,
            "max_new_tokens": 5,
            "do_sample": False,
            "disable_compile": True,
        }
        with torch.no_grad():
            # two runs: the second reuses an initialized model._cache
            for _ in range(2):
                out_cached = model.generate(input_ids, use_cache=True, **generate_kwargs)
            out_uncached = model.generate(input_ids, use_cache=False, **generate_kwargs)
        self.assertTrue(torch.equal(out_cached, out_uncached))


if __name__ == "__main__":
    unittest.main()
