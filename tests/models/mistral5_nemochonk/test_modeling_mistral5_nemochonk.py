# Copyright 2026 the HuggingFace Team. All rights reserved.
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
"""Testing suite for the PyTorch Mistral5Nemochonk model."""

import copy
import unittest

from transformers import Mistral5NemochonkConfig, Mistral5NemochonkTextConfig, is_torch_available
from transformers.testing_utils import require_torch, torch_device

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester
from ...unittest_compat import UnittestCompatMixin
from ...vlm_tester import VLMModelTest, VLMModelTester


if is_torch_available():
    import torch

    from transformers import (
        Mistral5NemochonkForCausalLM,
        Mistral5NemochonkForConditionalGeneration,
        Mistral5NemochonkModel,
        Mistral5NemochonkTextModel,
    )


class Mistral5NemochonkTextModelTester(CausalLMModelTester):
    config_class = Mistral5NemochonkTextConfig
    base_model_class = Mistral5NemochonkTextModel
    causal_lm_class = Mistral5NemochonkForCausalLM

    small_config_overrides = {
        "batch_size": 2,
        "hidden_size": 32,
        "intermediate_size": 32,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "hidden_act": "silu",
        "layer_types": ["linear_attention", "linear_attention", "indexed_attention"],
        "mlp_layer_types": ["dense", "none", "sparse"],
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 2,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "linear_conv_kernel_dim": 4,
        "linear_num_householder": 3,
        "index_n_heads": 2,
        "index_head_dim": 16,
        "index_topk": 4,
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 16,
        "moe_latent_size": 16,
        "mlp_hidden_act": "relu2_softcap",
        "mlp_softcap": 16.0,
        "hc_mult": 3,
    }


class Mistral5NemochonkVisionText2TextModelTester(VLMModelTester):
    config_class = Mistral5NemochonkConfig
    base_model_class = Mistral5NemochonkModel
    conditional_generation_class = Mistral5NemochonkForConditionalGeneration

    small_config_overrides = {
        "batch_size": 2,
        "hidden_size": 32,
        "intermediate_size": 32,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "hidden_act": "silu",
        "layer_types": ["linear_attention", "linear_attention", "indexed_attention"],
        "mlp_layer_types": ["dense", "none", "sparse"],
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 2,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "linear_conv_kernel_dim": 4,
        "linear_num_householder": 3,
        "index_n_heads": 2,
        "index_head_dim": 16,
        "index_topk": 4,
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 16,
        "moe_latent_size": 16,
        "mlp_hidden_act": "relu2_softcap",
        "mlp_softcap": 16.0,
        "hc_mult": 3,
        "image_token_index": 3,
        "image_token_id": 3,
        "image_size": 16,
        "patch_size": 4,
        "spatial_merge_size": 2,
        "num_image_tokens": 4,
        "projector_hidden_act": "gelu_pytorch_tanh",
        "vision_hidden_size": 32,
        "vision_intermediate_size": 32,
        "vision_num_attention_heads": 4,
        "vision_num_hidden_layers": 2,
        "vision_hidden_act": "gelu",
    }

    def get_additional_inputs(self, config, input_ids, modality_inputs, batch_size: int | None = None):
        """Override to provide the original image sizes required by Pixtral."""
        batch_size = batch_size if batch_size is not None else self.batch_size
        return {
            "image_sizes": torch.tensor([[self.image_size, self.image_size]] * batch_size, device=torch_device),
        }


@require_torch
class Mistral5NemochonkTextModelTest(CausalLMModelTest, UnittestCompatMixin):
    model_tester_class = Mistral5NemochonkTextModelTester

    is_compression_based = True
    test_all_params_have_gradient = False
    model_split_percents = [0.5, 0.9]

    def _get_conv_state_shape(self, batch_size, config):
        """Override to account for the Householder-expanded GDP convolution state."""
        key_dim = config.linear_num_key_heads * config.linear_key_head_dim
        value_dim = config.linear_num_value_heads * config.linear_value_head_dim
        conv_dim = key_dim + config.linear_num_householder * (key_dim + value_dim)
        return (batch_size, conv_dim, config.linear_conv_kernel_dim)

    def _get_recurrent_state_shape(self, batch_size, config):
        """Override to account for the GDP recurrent state dimensions."""
        return (batch_size, config.linear_num_value_heads, config.linear_key_head_dim, config.linear_value_head_dim)

    def _check_hidden_states_for_generate(
        self, batch_size, hidden_states, prompt_length, output_length, config, use_cache=False
    ):
        """Override to account for the hyper-connection streams and collapsed final state."""
        config = config.get_text_config()
        self.assertIsInstance(hidden_states, tuple)
        self.assertEqual(len(hidden_states), output_length - prompt_length)

        for step, states in enumerate(hidden_states):
            seq_len = 1 if use_cache and step > 0 else prompt_length + step
            self.assertIsInstance(states, tuple)
            self.assertEqual(len(states), config.num_hidden_layers + 1)

            stream_shape = (batch_size, seq_len, config.hc_mult, config.hidden_size)
            final_shape = (batch_size, seq_len, config.hidden_size)
            self.assertListEqual(
                [state.shape for state in states], [stream_shape] * config.num_hidden_layers + [final_shape]
            )

    def test_hidden_states_output(self):
        """Override to account for the hyper-connection streams and collapsed final state."""
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        text_config = config.get_text_config()
        batch_size, seq_len = inputs["input_ids"].shape

        for model_class in self.all_model_classes:
            for from_config in (False, True):
                model_config = copy.deepcopy(config)
                model_config.output_hidden_states = from_config
                model_config.get_text_config().output_hidden_states = from_config
                model = model_class(model_config).to(torch_device).eval()
                kwargs = {} if from_config else {"output_hidden_states": True}

                with torch.no_grad():
                    outputs = model(**self._prepare_for_class(inputs, model_class), **kwargs)

                states = outputs.hidden_states
                self.assertIsInstance(states, tuple)
                self.assertEqual(len(states), text_config.num_hidden_layers + 1)
                for state in states[:-1]:
                    self.assertEqual(state.shape, (batch_size, seq_len, text_config.hc_mult, text_config.hidden_size))
                self.assertEqual(states[-1].shape, (batch_size, seq_len, text_config.hidden_size))

    def test_attention_outputs(self):
        """Override because only indexed attention layers return attention weights."""
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        text_config = config.get_text_config()
        batch_size, seq_len = inputs["input_ids"].shape
        inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
        num_indexed_layers = text_config.layer_types.count("indexed_attention")

        for model_class in self.all_model_classes:
            for from_config in (False, True):
                model_config = copy.deepcopy(config)
                model_config.output_attentions = from_config
                model_config.get_text_config().output_attentions = from_config
                model = model_class._from_config(model_config, attn_implementation="eager").to(torch_device).eval()
                kwargs = {} if from_config else {"output_attentions": True}

                with torch.no_grad():
                    outputs = model(**self._prepare_for_class(inputs, model_class), **kwargs)

                self.assertEqual(len(outputs.attentions), num_indexed_layers)
                for attention in outputs.attentions:
                    self.assertEqual(attention.shape, (batch_size, text_config.num_attention_heads, seq_len, seq_len))
                    self.assertTrue(torch.isfinite(attention).all())
                    self.assertEqual(torch.count_nonzero(attention.triu(diagonal=1)).item(), 0)
                    self.assertTrue((torch.count_nonzero(attention, dim=-1) <= text_config.index_topk).all())


@require_torch
class Mistral5NemochonkModelTest(VLMModelTest, unittest.TestCase):
    model_tester_class = Mistral5NemochonkVisionText2TextModelTester

    # Pixtral packs image patches into a single sequence, not a batch of sequences.
    skip_test_image_features_output_shape = True

    is_compression_based = True
    test_all_params_have_gradient = False
    model_split_percents = [0.5, 0.9]

    def _get_conv_state_shape(self, batch_size, config):
        """Override to account for the Householder-expanded GDP convolution state."""
        key_dim = config.linear_num_key_heads * config.linear_key_head_dim
        value_dim = config.linear_num_value_heads * config.linear_value_head_dim
        conv_dim = key_dim + config.linear_num_householder * (key_dim + value_dim)
        return (batch_size, conv_dim, config.linear_conv_kernel_dim)

    def _get_recurrent_state_shape(self, batch_size, config):
        """Override to account for the GDP recurrent state dimensions."""
        return (batch_size, config.linear_num_value_heads, config.linear_key_head_dim, config.linear_value_head_dim)

    def _check_hidden_states_for_generate(
        self, batch_size, hidden_states, prompt_length, output_length, config, use_cache=False
    ):
        """Override to account for the hyper-connection streams and collapsed final state."""
        config = config.get_text_config()
        self.assertIsInstance(hidden_states, tuple)
        self.assertEqual(len(hidden_states), output_length - prompt_length)

        for step, states in enumerate(hidden_states):
            seq_len = 1 if use_cache and step > 0 else prompt_length + step
            self.assertIsInstance(states, tuple)
            self.assertEqual(len(states), config.num_hidden_layers + 1)

            stream_shape = (batch_size, seq_len, config.hc_mult, config.hidden_size)
            final_shape = (batch_size, seq_len, config.hidden_size)
            self.assertListEqual(
                [state.shape for state in states], [stream_shape] * config.num_hidden_layers + [final_shape]
            )

    def test_hidden_states_output(self):
        """Override to account for the hyper-connection streams and collapsed final state."""
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        text_config = config.get_text_config()
        batch_size, seq_len = inputs["input_ids"].shape

        for model_class in self.all_model_classes:
            for from_config in (False, True):
                model_config = copy.deepcopy(config)
                model_config.output_hidden_states = from_config
                model_config.get_text_config().output_hidden_states = from_config
                model = model_class(model_config).to(torch_device).eval()
                kwargs = {} if from_config else {"output_hidden_states": True}

                with torch.no_grad():
                    outputs = model(**self._prepare_for_class(inputs, model_class), **kwargs)

                states = outputs.hidden_states
                self.assertIsInstance(states, tuple)
                self.assertEqual(len(states), text_config.num_hidden_layers + 1)
                for state in states[:-1]:
                    self.assertEqual(state.shape, (batch_size, seq_len, text_config.hc_mult, text_config.hidden_size))
                self.assertEqual(states[-1].shape, (batch_size, seq_len, text_config.hidden_size))

    def test_attention_outputs(self):
        """Override because only indexed attention layers return attention weights."""
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        text_config = config.get_text_config()
        batch_size, seq_len = inputs["input_ids"].shape
        inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
        num_indexed_layers = text_config.layer_types.count("indexed_attention")

        for model_class in self.all_model_classes:
            for from_config in (False, True):
                model_config = copy.deepcopy(config)
                model_config.output_attentions = from_config
                model_config.get_text_config().output_attentions = from_config
                model = model_class._from_config(model_config, attn_implementation="eager").to(torch_device).eval()
                kwargs = {} if from_config else {"output_attentions": True}

                with torch.no_grad():
                    outputs = model(**self._prepare_for_class(inputs, model_class), **kwargs)

                self.assertEqual(len(outputs.attentions), num_indexed_layers)
                for attention in outputs.attentions:
                    self.assertEqual(attention.shape, (batch_size, text_config.num_attention_heads, seq_len, seq_len))
                    self.assertTrue(torch.isfinite(attention).all())
                    self.assertEqual(torch.count_nonzero(attention.triu(diagonal=1)).item(), 0)
                    self.assertTrue((torch.count_nonzero(attention, dim=-1) <= text_config.index_topk).all())

    def _image_features_get_expected_num_attentions(self):
        """Override to use the number of vision layers."""
        return self.model_tester.vision_num_hidden_layers

    def _image_features_get_expected_num_hidden_states(self):
        """Override to use the number of vision layers plus the embedding output."""
        return self.model_tester.vision_num_hidden_layers + 1

    @unittest.skip("Pixtral backbone already overrides this test, no need to test again.")
    def test_vision_axial_rope(self):
        pass
