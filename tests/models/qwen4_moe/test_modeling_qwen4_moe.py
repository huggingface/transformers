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
"""Tests for the PyTorch Qwen4 MoE model."""

import json
import tempfile
from pathlib import Path

from transformers import is_torch_available
from transformers.testing_utils import torch_device

from ..qwen4_exp import test_modeling_qwen4_exp as qwen4_exp_tests


if is_torch_available():
    import torch

    from transformers import (
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        Qwen4ExpForConditionalGeneration,
        Qwen4MoeConfig,
        Qwen4MoeForCausalLM,
        Qwen4MoeForConditionalGeneration,
        Qwen4MoeModel,
        Qwen4MoeTextConfig,
        Qwen4MoeTextModel,
        Qwen4MoeVisionModel,
    )


class Qwen4MoeTextModelTester(qwen4_exp_tests.Qwen4ExpTextModelTester):
    if is_torch_available():
        all_model_classes = (Qwen4MoeTextModel, Qwen4MoeForCausalLM)
        base_model_class = Qwen4MoeTextModel
        causal_lm_class = Qwen4MoeForCausalLM
        config_class = Qwen4MoeTextConfig


class Qwen4MoeModelTester(qwen4_exp_tests.Qwen4ExpVisionText2TextModelTester):
    if is_torch_available():
        all_model_classes = (Qwen4MoeModel, Qwen4MoeForConditionalGeneration)
        base_model_class = Qwen4MoeModel
        causal_lm_class = Qwen4MoeForCausalLM
        conditional_generation_class = Qwen4MoeForConditionalGeneration
        config_class = Qwen4MoeConfig


class Qwen4MoeTextModelTest(qwen4_exp_tests.Qwen4ExpTextModelTest):
    model_tester_class = Qwen4MoeTextModelTester


class Qwen4MoeModelTest(qwen4_exp_tests.Qwen4ExpVisionText2TextModelTest):
    model_tester_class = Qwen4MoeModelTester

    def test_exp_checkpoint_loads_with_moe_names(self):
        exp_tester = qwen4_exp_tests.Qwen4ExpVisionText2TextModelTester(self)
        config, inputs = exp_tester.prepare_config_and_inputs_for_common()
        exp_model = Qwen4ExpForConditionalGeneration(config).to(torch_device).eval()
        with tempfile.TemporaryDirectory() as directory:
            exp_model.save_pretrained(directory)
            config_file = Path(directory) / "config.json"
            config_dict = json.loads(config_file.read_text())
            config_dict.update(model_type="qwen4_moe", architectures=["Qwen4MoeForConditionalGeneration"])
            config_dict["text_config"]["model_type"] = "qwen4_moe_text"
            config_dict["vision_config"]["model_type"] = "qwen4_moe_vision"
            config_file.write_text(json.dumps(config_dict))

            model, info = AutoModelForImageTextToText.from_pretrained(directory, output_loading_info=True)
            text_model, text_info = AutoModelForCausalLM.from_pretrained(directory, output_loading_info=True)

        self.assertIsInstance(model, Qwen4MoeForConditionalGeneration)
        self.assertIsInstance(model.model, Qwen4MoeModel)
        self.assertIsInstance(model.model.visual, Qwen4MoeVisionModel)
        self.assertIsInstance(text_model, Qwen4MoeForCausalLM)
        self.assertIsInstance(text_model.model, Qwen4MoeTextModel)
        for loading_info in (info, text_info):
            self.assertFalse(loading_info["missing_keys"])
            self.assertFalse(loading_info["unexpected_keys"])
            self.assertFalse(loading_info["mismatched_keys"])

        model.to(torch_device)
        text_model.to(torch_device)
        input_ids = torch.tensor([[7, 8, 9, 10]], device=torch_device)
        with torch.no_grad():
            expected_multimodal = exp_model(**inputs).logits
            actual_multimodal = model(**inputs).logits
            expected_text = exp_model(input_ids=input_ids, use_cache=False).logits
            actual_text = text_model(input_ids=input_ids, use_cache=False).logits
        torch.testing.assert_close(actual_multimodal, expected_multimodal)
        torch.testing.assert_close(actual_text, expected_text)
