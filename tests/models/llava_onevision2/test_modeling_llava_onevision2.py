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

import tempfile
import unittest

from huggingface_hub.errors import StrictDataclassClassValidationError

from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    LlavaOnevision2Config,
    LlavaOnevision2ForConditionalGeneration,
    LlavaOnevision2Model,
    LlavaOnevision2Processor,
    LlavaOnevision2VisionConfig,
    Qwen3Config,
    is_torch_available,
)
from transformers.testing_utils import require_torch, require_torch_accelerator, require_vision, slow, torch_device
from transformers.vision_utils import get_vision_position_ids

from ...test_image_processing_common import load_test_image
from ...test_memory_cleanup_mixin import MemoryCleanupMixin
from ...test_modeling_common import floats_tensor
from ...vlm_tester import VLMModelTest, VLMModelTester


if is_torch_available():
    import torch


class LlavaOnevision2ModelTester(VLMModelTester):
    base_model_class = LlavaOnevision2Model
    conditional_generation_class = LlavaOnevision2ForConditionalGeneration
    config_class = LlavaOnevision2Config
    text_config_class = Qwen3Config
    vision_config_class = LlavaOnevision2VisionConfig

    small_config_overrides = {
        "hidden_size": 64,
        "intermediate_size": 96,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "patch_size": 2,
        "spatial_merge_size": 2,
        "num_image_tokens": 4,
        "out_hidden_size": 64,
    }

    def create_pixel_values(self, batch_size=None):
        batch_size = self.batch_size if batch_size is None else batch_size
        grid_size = self.image_size // self.patch_size
        return floats_tensor([batch_size * grid_size**2, self.num_channels * self.patch_size**2])

    def get_additional_inputs(self, config, input_ids, pixel_values, batch_size=None):
        batch_size = self.batch_size if batch_size is None else batch_size
        grid_size = self.image_size // self.patch_size
        return {"image_grid_thw": torch.tensor([[1, grid_size, grid_size]] * batch_size, device=torch_device)}


@require_torch
class LlavaOnevision2ModelTest(VLMModelTest, unittest.TestCase):
    model_tester_class = LlavaOnevision2ModelTester
    # The first dimension contains spatially merged patches across the batch.
    skip_test_image_features_output_shape = True
    skip_test_video_features_output_shape = True

    @unittest.skip("The packed vision attention returns hidden states without attention weights.")
    def test_get_image_features_attentions(self):
        pass

    @unittest.skip("The packed vision attention returns hidden states without attention weights.")
    def test_get_video_features_attentions(self):
        pass

    def test_temporal_window_isolation(self):
        model = LlavaOnevision2Model(self.model_tester.get_config()).visual.eval()
        grid = torch.tensor([[8, 2, 2]])
        window_grid = torch.tensor([[4, 2, 2], [4, 2, 2]])
        pixels = torch.randn(32, 12)
        positions = get_vision_position_ids(grid, 2, include_temporal=True)
        changed = pixels.clone()
        changed[16:] += torch.randn_like(changed[16:])
        with torch.no_grad():
            before = model(pixels, grid).last_hidden_state
            from_windows = model(pixels, window_grid, patch_positions=positions).last_hidden_state
            after = model(changed, window_grid, patch_positions=positions).last_hidden_state
        torch.testing.assert_close(before, from_windows, rtol=0, atol=0)
        torch.testing.assert_close(before[:4], after[:4], rtol=0, atol=0)
        self.assertFalse(torch.equal(before[4:], after[4:]))

    def test_partial_rope_parameters_override(self):
        config = self.model_tester.get_config().vision_config
        sections = [6, 5, 5]
        config.rope_parameters["mrope_section"] = sections
        with tempfile.TemporaryDirectory() as directory:
            config.save_pretrained(directory)
            for kwargs in ({"rope_theta": 20000.0}, {"rope_parameters": {"rope_theta": 20000.0}}):
                with self.subTest(kwargs=kwargs):
                    config = LlavaOnevision2VisionConfig.from_pretrained(directory, **kwargs)
                    self.assertEqual(config.rope_parameters["rope_theta"], 20000.0)
                    self.assertEqual(config.rope_parameters["mrope_section"], sections)
            with self.assertRaisesRegex(StrictDataclassClassValidationError, "mrope_section"):
                LlavaOnevision2VisionConfig.from_pretrained(directory, rope_parameters={"mrope_section": [2, 2, 2]})


@slow
@require_torch
@require_torch_accelerator
@require_vision
class LlavaOnevision2IntegrationTest(MemoryCleanupMixin, unittest.TestCase):
    model_id = "lmms-lab-encoder/LLaVA-OneVision-2-8B-Instruct"

    def test_image_generation(self):
        processor = AutoProcessor.from_pretrained(self.model_id, trust_remote_code=False)
        self.assertIsInstance(processor, LlavaOnevision2Processor)
        model, loading_info = AutoModelForImageTextToText.from_pretrained(
            self.model_id, dtype="auto", device_map=torch_device, output_loading_info=True, trust_remote_code=False
        )
        self.assertFalse(any(loading_info.values()), loading_info)

        image = load_test_image(
            "https://huggingface.co/datasets/hf-internal-testing/fixtures_image_utils/resolve/main/pipeline-cat-chonk.jpeg"
        )
        messages = [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "What animal is in the image?"}]}
        ]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=prompt, images=image, return_tensors="pt").to(model.device)
        generated = model.generate(**inputs, max_new_tokens=16, do_sample=False)
        result = processor.decode(generated[0, inputs.input_ids.shape[-1] :], skip_special_tokens=True)
        self.assertEqual(result, "There is a cat in the image.")
