# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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
"""Testing suite for the PyTorch DBRX model."""

import unittest

from transformers import is_torch_available
from transformers.testing_utils import require_torch, slow

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester


if is_torch_available():
    import torch

    from transformers import DbrxConfig, DbrxForCausalLM, DbrxModel
    from transformers.models.dbrx.configuration_dbrx import DbrxAttentionConfig
    from transformers.models.dbrx.modeling_dbrx import DbrxRotaryEmbedding


class DbrxModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = DbrxModel

    small_config_overrides = {
        "hidden_dropout_prob": 0.0,
        "attention_probs_dropout_prob": 0.0,
        "initializer_range": 0.02,
        "pad_token_id": 0,
        "is_decoder": True,
        # Set DBRX's unusual params
        "clip_qkv": 8,
        "attn_config": {
            "clip_qkv": 8,
            "model_type": "",
            "rope_theta": 500000,
        },
    }

    @classmethod
    def get_small_config_defaults(cls, **kwargs):
        values = super().get_small_config_defaults(**kwargs)
        # DBRX takes sub-configurations for the FFN and attention layers, so we need to set that correctly here.
        # `ffn_config.hidden_size` is not set here on purpose: it always mirrors the model's `hidden_size` and
        # is propagated by `DbrxConfig`.
        values.setdefault(
            "ffn_config",
            {
                "ffn_hidden_size": 2 * values["hidden_size"],
                "moe_jitter_eps": 0.0,
                "moe_loss_weight": 0.05,
                "moe_num_experts": 8,
                "moe_top_k": 4,
                "model_type": "",
                "ffn_act_fn": {"name": values["hidden_act"]},
            },
        )
        return values

    @property
    def config_args(self):
        return super().config_args + ["ffn_config", "attn_config"]


@require_torch
class DbrxModelTest(CausalLMModelTest, unittest.TestCase):
    model_tester_class = DbrxModelTester

    def test_legacy_nested_rope_theta(self):
        for attn_config in (
            {"rope_theta": 500000.0},
            DbrxAttentionConfig(rope_theta=500000.0),
        ):
            with self.subTest(attn_config=attn_config):
                config = DbrxConfig(
                    d_model=64,
                    n_heads=4,
                    attn_config=attn_config,
                )

                self.assertEqual(config.rope_parameters["rope_theta"], 500000.0)

                rotary = DbrxRotaryEmbedding(config)
                head_dim = config.hidden_size // config.num_attention_heads
                expected_inv_freq = 1.0 / (500000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float) / head_dim))

                torch.testing.assert_close(rotary.inv_freq, expected_inv_freq)

                restored = DbrxConfig.from_dict(config.to_dict())
                self.assertEqual(restored.rope_parameters, config.rope_parameters)

    def test_rope_theta_precedence(self):
        for kwargs, expected_theta in (
            ({"rope_theta": 200000.0}, 200000.0),
            (
                {"rope_parameters": {"rope_type": "default", "rope_theta": 300000.0}},
                300000.0,
            ),
            (
                {"rope_parameters": {"rope_type": "default"}},
                500000.0,
            ),
        ):
            with self.subTest(kwargs=kwargs):
                config = DbrxConfig(
                    attn_config={"rope_theta": 500000.0},
                    **kwargs,
                )

                self.assertEqual(config.rope_parameters["rope_theta"], expected_theta)

        self.assertEqual(DbrxConfig().rope_parameters["rope_theta"], 10000.0)

    @slow
    def test_model_from_pretrained(self):
        model_name = "hf-internal-testing/tiny-DbrxForCausalLM"
        model = DbrxModel.from_pretrained(model_name)
        self.assertIsNotNone(model)

    # Offload does not work with Dbrx models because of the forward of DbrxExperts where we chunk the experts.
    # The issue is that the offloaded weights of the mlp layer are still on meta device (w1_chunked, v1_chunked, w2_chunked)
    @unittest.skip(reason="Dbrx models do not work with offload")
    def test_cpu_offload(self):
        pass

    @unittest.skip(reason="DbrxConfig rejects `tie_word_embeddings=True`, so the head is never tied")
    def test_tied_weights_are_sharded_together(self):
        pass

    @unittest.skip(reason="Dbrx models do not work with offload")
    def test_disk_offload_safetensors(self):
        pass

    @unittest.skip(reason="Dbrx models do not work with offload")
    def test_disk_offload_bin(self):
        pass


@require_torch
class DbrxModelIntegrationTest(unittest.TestCase):
    @slow
    def test_tiny_model_logits(self):
        model = DbrxForCausalLM.from_pretrained("Rocketknight1/dbrx-tiny-random", dtype=torch.float32)
        input_ids = torch.tensor([[0, 1, 2, 3, 4, 5]])
        output = model(input_ids)[0]
        vocab_size = model.vocab_size

        expected_shape = torch.Size((1, 6, vocab_size))
        self.assertEqual(output.shape, expected_shape)

        expected_slice = torch.tensor(
            [
                [
                    [-1.6300e-04, 5.0118e-04, 2.5437e-04],
                    [2.0422e-05, 2.7210e-04, -1.5125e-04],
                    [-1.5105e-04, 4.6879e-04, 3.3309e-04],
                ]
            ]
        )
        torch.testing.assert_close(output[:, :3, :3], expected_slice, rtol=1e-4, atol=1e-4)
