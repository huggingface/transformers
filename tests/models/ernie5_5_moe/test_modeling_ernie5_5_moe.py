# Copyright 2026 Baidu and HuggingFace Inc. team. All rights reserved.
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
"""Testing suite for the PyTorch ERNIE 5.5 MoE model."""

import copy
import tempfile
import unittest
from pathlib import Path

from parameterized import parameterized
from safetensors.torch import load_file, save_file

from transformers import is_torch_available
from transformers.testing_utils import (
    require_torch,
    torch_device,
)


if is_torch_available():
    import torch

    from transformers import Ernie5_5_MoeConfig, Ernie5_5_MoeModel

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester


class Ernie5_5_MoeModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = Ernie5_5_MoeModel

    forced_config_args = [*CausalLMModelTester.forced_config_args, "per_layer_config"]
    small_config_overrides = {
        "hidden_size": 64,
        "intermediate_size": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "num_hidden_layers": 2,
        "max_position_embeddings": 64,
        "head_dim": 32,
        "q_lora_rank": 32,
        "o_groups": 2,
        "o_lora_rank": 16,
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 32,
        "moe_hidden_size": 48,
        "mlp_layer_types": ["sparse", "sparse"],
        "layer_types": ["heavily_compressed_attention", "indexed_attention"],
        "compress_rates": {"heavily_compressed_attention": 8},
        "sliding_window": 4,
        "hc_mult": 2,
        "hc_sinkhorn_iters": 3,
        "index_n_heads": 2,
        "index_head_dim": 16,
        "index_topk": 2,
        "per_layer_config": {
            1: {
                "head_dim": 16,
                "kv_lora_rank": 16,
                "qk_nope_head_dim": 8,
                "qk_rope_head_dim": 8,
                "v_head_dim": 16,
            },
        },
        "rope_parameters": {
            "heavily_compressed_attention": {"rope_theta": 160000.0, "partial_rotary_factor": 0.25},
            "indexed_attention": {"rope_theta": 10000.0, "partial_rotary_factor": 0.5},
        },
    }


@require_torch
class Ernie5_5_MoeModelTest(CausalLMModelTest, unittest.TestCase):
    model_tester_class = Ernie5_5_MoeModelTester

    # The indexer only feeds a non-differentiable top-k, so it gets no gradient from the LM loss
    test_all_params_have_gradient = False

    def is_pipeline_test_to_skip(self, *args, **kwargs):
        return True

    def test_attention_outputs(self):
        # The common checks use the first layer's key length. HCA also exposes a masked slot for an incomplete group.
        seq_length = self.model_tester.seq_length
        compress_rate = self.model_tester.compress_rates["heavily_compressed_attention"]
        self.model_tester.key_length = seq_length + (seq_length + compress_rate - 1) // compress_rate
        super().test_attention_outputs()

    def _check_attentions_for_generate(
        self, batch_size, attentions, prompt_length, output_length, config, decoder_cache
    ):
        # The HCA layers attend to extra compressed positions and the DSA layers to the MLA heads, so only the batch
        # axis is shared across layers
        self.assertIsInstance(attentions, tuple)
        self.assertEqual(len(attentions), output_length - prompt_length)
        for iter_attentions in attentions:
            for layer_attention in iter_attentions:
                self.assertEqual(layer_attention.shape[0], batch_size)

    def _check_hidden_states_for_generate(
        self, batch_size, hidden_states, prompt_length, output_length, config, use_cache=False
    ):
        # Per-layer hidden states carry the `hc_mult` hyper-connection streams
        self.assertIsInstance(hidden_states, tuple)
        self.assertEqual(len(hidden_states), output_length - prompt_length)
        for iter_hidden_states in hidden_states:
            for layer_hidden in iter_hidden_states:
                self.assertEqual(layer_hidden.shape[0], batch_size)
                self.assertEqual(layer_hidden.shape[-1], config.hidden_size)

    def _check_cache_for_generate(self, batch_size, cache, seq_length, config):
        # Every layer keeps a sliding window (HCA) or an MLA cache with its own head dims, so only the batch axis is
        # checked here; `test_incremental_decoding_matches_full_forward` covers the cache contents
        for layer in cache.layers:
            self.assertEqual(layer.keys.shape[0], batch_size)

    def test_hidden_states_output(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        config.output_hidden_states = True
        batch_size, seq_len = inputs_dict["input_ids"].shape
        for model_class in self.all_model_classes:
            model = model_class(config).to(torch_device).eval()
            with torch.no_grad():
                hidden_states = model(**inputs_dict).hidden_states
            self.assertEqual(len(hidden_states), config.num_hidden_layers + 1)
            for layer_hidden in hidden_states:
                self.assertIn(
                    tuple(layer_hidden.shape),
                    [
                        (batch_size, seq_len, config.hidden_size),
                        (batch_size, seq_len, config.hc_mult, config.hidden_size),
                    ],
                )

    def test_config_folds_compress_ratios(self):
        # Original configs describe the layer schedule with per-layer `compress_ratios`
        config = Ernie5_5_MoeConfig(num_hidden_layers=3, compress_ratios=[128, -2, 128], first_k_dense_replace=1)
        self.assertEqual(
            config.layer_types, ["heavily_compressed_attention", "indexed_attention", "heavily_compressed_attention"]
        )
        self.assertEqual(config.mlp_layer_types, ["dense", "sparse", "sparse"])
        self.assertEqual(config.compress_rates, {"heavily_compressed_attention": 128})
        config = Ernie5_5_MoeConfig(
            num_hidden_layers=3, first_k_dense_replace=3, mlp_layer_types=["sparse", "dense", "sparse"]
        )
        self.assertEqual(config.mlp_layer_types, ["sparse", "dense", "sparse"])
        self.assertNotIn("first_k_dense_replace", config.to_dict())

    def test_config_preserves_checkpoint_aliases_and_extra_fields(self):
        config = Ernie5_5_MoeConfig(
            moe_latent_size=48,
            moe_intermediate_size=32,
            scoring_func="sigmoid",
            norm_topk_prob=True,
            routed_scaling_factor=3.0,
            attention_bias=False,
        )
        self.assertEqual(config.moe_hidden_size, 48)
        self.assertEqual(config.moe_latent_size, 48)
        self.assertEqual(config.moe_intermediate_size, 32)
        with tempfile.TemporaryDirectory() as directory:
            config.save_pretrained(directory)
            reloaded = Ernie5_5_MoeConfig.from_pretrained(directory)
        for name in (
            "moe_hidden_size",
            "moe_intermediate_size",
            "scoring_func",
            "norm_topk_prob",
            "routed_scaling_factor",
            "attention_bias",
        ):
            self.assertEqual(getattr(reloaded, name), getattr(config, name))

    def test_model_rope_scaling_frequencies(self):
        # The generic test assumes one rotary fraction and tests dynamic scaling. ERNIE uses per-type plain/YaRN RoPE.
        config = Ernie5_5_MoeConfig(
            num_hidden_layers=2,
            layer_types=["heavily_compressed_attention", "indexed_attention"],
            rope_theta=8_000_000,
            compress_rope_theta=160_000,
            qk_rope_head_dim=64,
            rope_scaling={"type": "yarn", "factor": 16.0, "original_max_position_embeddings": 65536},
        )
        from transformers.models.ernie5_5_moe.modeling_ernie5_5_moe import Ernie5_5_MoeRotaryEmbedding

        hca = "heavily_compressed_attention"
        indexed = "indexed_attention"
        self.assertEqual(config.rope_parameters[hca]["rope_type"], "yarn")
        self.assertEqual(config.rope_parameters[hca]["attention_factor"], 1.0)
        self.assertEqual(config.rope_parameters[hca]["partial_rotary_factor"], 0.125)
        self.assertEqual(config.rope_parameters[indexed]["rope_type"], "default")
        self.assertEqual(config.rope_parameters[indexed]["partial_rotary_factor"], 0.25)
        with tempfile.TemporaryDirectory() as directory:
            config.save_pretrained(directory)
            reloaded = Ernie5_5_MoeConfig.from_pretrained(directory)
        self.assertEqual(reloaded.rope_parameters, config.rope_parameters)
        rotary = Ernie5_5_MoeRotaryEmbedding(reloaded)
        positions = torch.tensor([[0, 128, 65536]])
        for layer_type in (hca, indexed):
            cos, sin = rotary(torch.zeros(1), positions, layer_type=layer_type)
            self.assertEqual(cos.shape, (1, 3, 64))
            torch.testing.assert_close(cos[..., ::2], cos[..., 1::2], atol=0, rtol=0)
            torch.testing.assert_close(sin[..., ::2], sin[..., 1::2], atol=0, rtol=0)
            torch.testing.assert_close(cos[:, 0], torch.ones_like(cos[:, 0]), atol=0, rtol=0)
        expected_inv_freq = 1.0 / (8_000_000 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64))
        torch.testing.assert_close(rotary.indexed_attention_inv_freq, expected_inv_freq)

    def test_reverse_loading_mapping(self):
        # The generic test expects every renaming to match a serialized key. ERNIE also chains renamings and accepts
        # older Transformers aliases. Check the released layout and the full state dict through both model entry points.
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        for model_class in self.all_model_classes:
            with self.subTest(model_class=model_class.__name__), tempfile.TemporaryDirectory() as directory:
                model = model_class(config)
                model.save_pretrained(directory)
                checkpoint = Path(directory) / "model.safetensors"
                saved = load_file(checkpoint)
                prefix = "model." if model_class is self.model_tester.causal_lm_class else ""
                self.assertIn(f"{prefix}layers.0.self_attn.core_attention.attn_sink", saved)
                self.assertIn(f"{prefix}layers.1.self_attn.core_attention.softmax_offset", saved)
                self.assertIn(f"{prefix}layers.1.block_sparse_moe.fc1_latent_proj.weight", saved)
                self.assertIn(f"{prefix}layers.1.block_sparse_moe.fc2_latent_proj.weight", saved)
                self.assertIn(f"{prefix}layers.1.block_sparse_moe.gate.weight", saved)
                self.assertIn(f"{prefix}layers.1.block_sparse_moe.gate.weight_1", saved)
                reloaded, info = model_class.from_pretrained(directory, output_loading_info=True, use_kernels=False)
                self.assertFalse(any(info.values()), info)
                torch.testing.assert_close(reloaded.state_dict(), model.state_dict(), atol=0, rtol=0)
                reloaded.save_pretrained(directory)
                torch.testing.assert_close(load_file(checkpoint), saved, atol=0, rtol=0)

    @torch.no_grad()
    def test_replacing_lm_head_preserves_multimax_and_loss(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        model = self.model_tester.causal_lm_class(config).to(torch_device).eval()
        model.multimax.multimax_ranges.copy_(torch.tensor([0.2, 0.4, -0.1, 0.3], device=torch_device))
        model.multimax.multimax_ts.copy_(torch.tensor([0.1, 0.2, 0.03, -0.04], device=torch_device))
        replacement = torch.nn.Linear(config.hidden_size, config.vocab_size, bias=False).to(torch_device)
        model.set_output_embeddings(replacement)
        labels = inputs["input_ids"]
        output = model(**inputs, labels=labels)
        hidden_states = model.model(**inputs).last_hidden_state
        raw_logits = replacement(hidden_states).float()
        ranges = model.multimax.multimax_ranges
        coefficients = model.multimax.multimax_ts
        linear_corrected_logits = (
            raw_logits
            + coefficients[0] * torch.relu(ranges[0] - raw_logits)
            + coefficients[1] * torch.relu(raw_logits - ranges[1])
        )
        expected_logits = (
            linear_corrected_logits
            + coefficients[2] * torch.relu(ranges[2] - linear_corrected_logits).square()
            + coefficients[3] * torch.relu(linear_corrected_logits - ranges[3]).square()
        )
        torch.testing.assert_close(output.logits, expected_logits, atol=0, rtol=0)
        torch.testing.assert_close(output.loss, model.loss_function(expected_logits, labels, config.vocab_size))

    @parameterized.expand([("original",), ("previous_transformers",), ("split",), ("default_save",)])
    @torch.no_grad()
    def test_multimax_checkpoint_loading(self, layout):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        model = self.model_tester.causal_lm_class(config).eval()
        model.multimax.multimax_ranges.copy_(torch.tensor([0.2, 0.4, -0.1, 0.3]))
        model.multimax.multimax_ts.copy_(torch.tensor([0.1, 0.2, 0.03, -0.04]))
        inputs = {name: value.cpu() if isinstance(value, torch.Tensor) else value for name, value in inputs.items()}
        expected_logits = model(**inputs).logits
        with tempfile.TemporaryDirectory() as directory:
            model.save_pretrained(directory, save_original_format=layout == "default_save")
            legacy_prefix = {"original": "model.lm_head", "previous_transformers": "lm_head"}.get(layout)
            if legacy_prefix is not None:
                checkpoint = str(Path(directory) / "model.safetensors")
                state_dict = load_file(checkpoint)
                for name in ("multimax_ranges", "multimax_ts"):
                    state_dict[f"{legacy_prefix}.{name}"] = state_dict.pop(f"multimax.{name}")
                save_file(state_dict, checkpoint, metadata={"format": "pt"})
            reloaded, info = self.model_tester.causal_lm_class.from_pretrained(
                directory, output_loading_info=True, dtype=torch.bfloat16, use_kernels=False
            )
            self.assertFalse(info["missing_keys"])
            self.assertFalse(info["unexpected_keys"])
            self.assertEqual(reloaded.multimax.multimax_ranges.dtype, torch.float32)
            self.assertEqual(reloaded.multimax.multimax_ts.dtype, torch.float32)
            torch.testing.assert_close(reloaded.multimax.multimax_ranges, model.multimax.multimax_ranges)
            torch.testing.assert_close(reloaded.multimax.multimax_ts, model.multimax.multimax_ts)
            reloaded = self.model_tester.causal_lm_class.from_pretrained(directory, use_kernels=False).eval()
            torch.testing.assert_close(reloaded(**inputs).logits, expected_logits, atol=0, rtol=0)

    def test_fp8_experts_run_in_latent_space(self):
        # The routed experts sit between the latent projections, so their FP8 replacement must use `moe_hidden_size`
        from transformers import FineGrainedFP8Config
        from transformers.integrations.finegrained_fp8 import replace_with_fp8_linear

        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        with torch.device("meta"):
            model = self.model_tester.causal_lm_class(config)
        for expert_dtype in ["fp8", "fp4"]:
            quantization_config = FineGrainedFP8Config(weight_block_size=(16, 16), expert_dtype=expert_dtype)
            experts = (
                replace_with_fp8_linear(
                    copy.deepcopy(model), quantization_config=quantization_config, pre_quantized=True
                )
                .model.layers[0]
                .mlp.experts
            )
            packing = 2 if expert_dtype == "fp4" else 1
            self.assertEqual(
                experts.gate_up_proj.shape,
                (config.n_routed_experts, 2 * config.moe_intermediate_size, config.moe_hidden_size // packing),
            )
            self.assertEqual(
                experts.down_proj.shape,
                (config.n_routed_experts, config.moe_hidden_size, config.moe_intermediate_size // packing),
            )

    @parameterized.expand([("dynamic",), ("static",)])
    def test_incremental_decoding_matches_full_forward(self, cache_implementation):
        # Exercises the sliding window, the HCA compressor and the DSA indexer caches past their warm-up
        from transformers import DynamicCache, StaticCache

        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        model = self.model_tester.causal_lm_class(config).to(torch_device).eval()
        input_ids = torch.randint(3, config.vocab_size, (2, 24), device=torch_device)
        input_ids[1, :3] = config.pad_token_id
        attention_mask = input_ids.ne(config.pad_token_id).long()
        cache = (
            StaticCache(config=config, max_cache_len=input_ids.shape[1])
            if cache_implementation == "static"
            else DynamicCache(config=config)
        )
        with torch.no_grad():
            full = model(input_ids, attention_mask=attention_mask, use_cache=False).logits
            out = model(input_ids[:, :9], attention_mask=attention_mask[:, :9], cache=cache, use_cache=True)
            steps = [out.logits]
            for t in range(9, input_ids.shape[1]):
                out = model(
                    input_ids[:, t : t + 1], attention_mask=attention_mask[:, : t + 1], cache=out.cache, use_cache=True
                )
                steps.append(out.logits)
        valid_tokens = attention_mask.bool()
        torch.testing.assert_close(torch.cat(steps, dim=1)[valid_tokens], full[valid_tokens], atol=1e-4, rtol=1e-4)
