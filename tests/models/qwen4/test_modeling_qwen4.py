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
import unittest

from transformers import is_torch_available
from transformers.testing_utils import require_torch, torch_device

from ..qwen4_exp.test_modeling_qwen4_exp import Qwen4ExpTextModelTester, Qwen4ExpVisionText2TextModelTester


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
    )


def dense_text_config(exp_config):
    kwargs = {key: value for key, value in exp_config.to_dict().items() if key in Qwen4TextConfig.__annotations__}
    return Qwen4TextConfig(**kwargs, intermediate_size=32)


@require_torch
class Qwen4ModelTest(unittest.TestCase):
    all_model_classes = (
        (Qwen4Model, Qwen4TextModel, Qwen4ForCausalLM, Qwen4ForConditionalGeneration) if is_torch_available() else ()
    )

    def test_dense_text_checkpoint_and_cache(self):
        config = dense_text_config(Qwen4ExpTextModelTester(self).get_config())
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

    def test_dense_multimodal_forward(self):
        exp_config, inputs = Qwen4ExpVisionText2TextModelTester(self).prepare_config_and_inputs_for_common()
        config = Qwen4Config(
            text_config=dense_text_config(exp_config.text_config),
            vision_config=exp_config.vision_config.to_dict(),
            image_token_id=exp_config.image_token_id,
            video_token_id=exp_config.video_token_id,
            vision_start_token_id=exp_config.vision_start_token_id,
            vision_end_token_id=exp_config.vision_end_token_id,
        )
        model = AutoModelForImageTextToText.from_config(config).to(torch_device).eval()
        self.assertIsInstance(model, Qwen4ForConditionalGeneration)
        self.assertIsInstance(model.model, Qwen4Model)
        with torch.no_grad():
            outputs = model(**inputs)
        self.assertEqual(outputs.logits.shape, (*inputs["input_ids"].shape, config.text_config.vocab_size))
