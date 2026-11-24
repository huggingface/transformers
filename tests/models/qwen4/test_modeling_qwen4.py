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
"""Tests for the PyTorch Qwen4 model."""

import tempfile

from transformers import is_torch_available
from transformers.testing_utils import torch_device

from ...generation.test_utils import GenerationTesterMixin
from ...test_modeling_common import ModelTesterMixin
from ..qwen4_exp import test_modeling_qwen4_exp as qwen4_exp_tests


if is_torch_available():
    import torch

    from transformers import (
        AutoModel,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        Qwen4Config,
        Qwen4ForCausalLM,
        Qwen4ForConditionalGeneration,
        Qwen4Model,
        Qwen4TextConfig,
        Qwen4TextModel,
        Qwen4VisionModel,
    )


class Qwen4TextModelTester(qwen4_exp_tests.Qwen4ExpTextModelTester):
    if is_torch_available():
        all_model_classes = (Qwen4TextModel, Qwen4ForCausalLM)
        base_model_class = Qwen4TextModel
        causal_lm_class = Qwen4ForCausalLM
        config_class = Qwen4TextConfig


class Qwen4ModelTester(qwen4_exp_tests.Qwen4ExpVisionText2TextModelTester):
    if is_torch_available():
        all_model_classes = (Qwen4Model, Qwen4ForConditionalGeneration)
        base_model_class = Qwen4Model
        causal_lm_class = Qwen4ForCausalLM
        conditional_generation_class = Qwen4ForConditionalGeneration
        config_class = Qwen4Config


class Qwen4DenseModelTestMixin:
    # Dense has no PLE layer, so generation can use the standard EOS and input-embedding tests.
    prepare_config_and_inputs_for_generate = GenerationTesterMixin.prepare_config_and_inputs_for_generate
    test_generate_from_random_inputs_embeds = GenerationTesterMixin.test_generate_from_random_inputs_embeds
    test_model_forward_default_config_values = ModelTesterMixin.test_model_forward_default_config_values

    def _get_conv_state_shape(self, batch_size: int, config):
        conv_channels = (
            2 * config.linear_num_key_heads * config.linear_key_head_dim
            + config.linear_num_value_heads * config.linear_value_head_dim
        )
        return (batch_size, conv_channels, config.linear_conv_kernel_dim)


class Qwen4TextModelTest(Qwen4DenseModelTestMixin, qwen4_exp_tests.Qwen4ExpTextModelTest):
    model_tester_class = Qwen4TextModelTester

    def test_dense_text_checkpoint_and_cache(self):
        config = self.model_tester.get_config()
        text_model = AutoModel.from_config(config)
        self.assertIsInstance(text_model, Qwen4TextModel)
        self.assertFalse(hasattr(config, "ple_layer_ids"))
        self.assertFalse(hasattr(config, "num_experts"))
        self.assertFalse(hasattr(text_model.layers[0], "ple"))
        self.assertFalse(hasattr(text_model.layers[0].mlp, "experts"))
        self.assertEqual(text_model.layers[0].mlp.gate_proj.out_features, config.intermediate_size)

        model = AutoModelForCausalLM.from_config(config).to(torch_device).eval()
        self.assertIsInstance(model, Qwen4ForCausalLM)
        input_ids = torch.tensor([[7, 8, 9, 10]], device=torch_device)

        with tempfile.TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            loaded_model, loading_info = AutoModelForCausalLM.from_pretrained(directory, output_loading_info=True)
            loaded_model.to(torch_device)

        self.assertFalse(loading_info["missing_keys"])
        self.assertFalse(loading_info["unexpected_keys"])
        with torch.no_grad():
            full_output = model(input_ids, use_cache=False)
            prefill = loaded_model(input_ids[:, :-1], use_cache=True)
            decode = loaded_model(input_ids[:, -1:], cache=prefill.cache, use_cache=True)
        torch.testing.assert_close(decode.logits[:, -1], full_output.logits[:, -1], rtol=1e-4, atol=1e-4)


class Qwen4ModelTest(Qwen4DenseModelTestMixin, qwen4_exp_tests.Qwen4ExpVisionText2TextModelTest):
    model_tester_class = Qwen4ModelTester

    def test_dense_multimodal_forward(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        model = AutoModelForImageTextToText.from_config(config).to(torch_device).eval()
        self.assertIsInstance(model, Qwen4ForConditionalGeneration)
        self.assertIsInstance(model.model, Qwen4Model)
        self.assertIsInstance(model.model.visual, Qwen4VisionModel)
        with torch.no_grad():
            outputs = model(**inputs)
        self.assertEqual(outputs.logits.shape, (*inputs["input_ids"].shape, config.text_config.vocab_size))
