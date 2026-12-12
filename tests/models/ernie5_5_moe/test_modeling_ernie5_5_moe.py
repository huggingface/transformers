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
import unittest

from parameterized import parameterized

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

    small_config_overrides = {
        "hidden_size": 64,
        "intermediate_size": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "num_hidden_layers": 2,
        "max_position_embeddings": 64,
        "head_dim": 32,
        "partial_rotary_factor": 0.25,
        "q_lora_rank": 32,
        "o_groups": 2,
        "o_lora_rank": 16,
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 32,
        "moe_latent_size": 48,
        "first_k_dense_replace": 0,
        "layer_types": ["heavily_compressed_attention", "indexed_attention"],
        # Longer than the common tests' 7-token inputs, so their attention shapes see no compressed entries
        "compress_rates": {"heavily_compressed_attention": 8},
        "sliding_window": 4,
        "hc_mult": 2,
        "hc_sinkhorn_iters": 3,
        "index_n_heads": 2,
        "index_head_dim": 16,
        "index_topk": 2,
        "hybrid_mla_num_attention_heads": 4,
        "hybrid_mla_q_lora_rank": 32,
        "hybrid_mla_kv_lora_rank": 16,
        "hybrid_mla_qk_nope_head_dim": 8,
        "hybrid_mla_qk_rope_head_dim": 8,
        "hybrid_mla_v_head_dim": 16,
        "rope_theta": 10000.0,
        "compress_rope_theta": 160000.0,
    }


@require_torch
class Ernie5_5_MoeModelTest(CausalLMModelTest, unittest.TestCase):
    model_tester_class = Ernie5_5_MoeModelTester

    # The indexer only feeds a non-differentiable top-k, so it gets no gradient from the LM loss
    test_all_params_have_gradient = False

    def is_pipeline_test_to_skip(self, *args, **kwargs):
        return True

    @unittest.skip(
        "The HCA compressor pools windows of `compress_rate` tokens before the mask is applied, so left padding "
        "shifts the window boundaries (same limitation as DeepSeek-V4)."
    )
    def test_left_padding_compatibility(self):
        pass

    @unittest.skip(
        "The HCA compressor pools windows of `compress_rate` tokens before the mask is applied, so the padded inputs "
        "of this test give different compressed entries with and without the cache (same limitation as left padding)."
    )
    def test_cached_decode_matches_cacheless(self):
        pass

    @parameterized.expand([("random",), ("same",)])
    @unittest.skip(
        "Assisted decoding needs a cache that can be cropped; the HCA compressor state cannot be rolled back."
    )
    def test_assisted_decoding_matches_greedy_search(self, assistant_type):
        pass

    @unittest.skip(
        "Assisted decoding needs a cache that can be cropped; the HCA compressor state cannot be rolled back."
    )
    def test_assisted_decoding_sample(self):
        pass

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

    def test_fp8_experts_run_in_latent_space(self):
        # The routed experts sit between the latent projections, so their FP8 replacement must use `moe_latent_size`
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
                (config.n_routed_experts, 2 * config.moe_intermediate_size, config.moe_latent_size // packing),
            )
            self.assertEqual(
                experts.down_proj.shape,
                (config.n_routed_experts, config.moe_latent_size, config.moe_intermediate_size // packing),
            )

    def test_incremental_decoding_matches_full_forward(self):
        # Exercises the sliding window, the HCA compressor and the DSA indexer caches past their warm-up
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        model = self.model_tester.causal_lm_class(config).to(torch_device).eval()
        input_ids = torch.randint(3, config.vocab_size, (2, 24), device=torch_device)
        with torch.no_grad():
            full = model(input_ids).logits
            out = model(input_ids[:, :9], use_cache=True)
            steps = [out.logits]
            for t in range(9, 24):
                out = model(input_ids[:, t : t + 1], cache=out.cache, use_cache=True)
                steps.append(out.logits)
        torch.testing.assert_close(torch.cat(steps, dim=1), full, atol=1e-4, rtol=1e-4)
