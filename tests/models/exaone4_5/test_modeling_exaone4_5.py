# Copyright 2026 The LG AI Research and The HuggingFace Inc. team. All rights reserved.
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
"""Testing suite for the PyTorch EXAONE 4.5 model."""

import unittest

from transformers import (
    is_torch_available,
)
from transformers.image_utils import load_image
from transformers.testing_utils import (
    Expectations,
    cleanup,
    require_deterministic_for_xpu,
    require_torch,
    slow,
    torch_device,
)

from ...unittest_compat import UnittestCompatMixin
from ...vlm_tester import VLMModelTest, VLMModelTester


if is_torch_available():
    import torch

    from transformers import (
        Exaone4_5_Config,
        Exaone4_5_ForConditionalGeneration,
        Exaone4_5_Model,
        Exaone4_5_Processor,
    )


class Exaone4_5_ModelTester(VLMModelTester):
    base_model_class = Exaone4_5_Model
    config_class = Exaone4_5_Config

    conditional_generation_class = Exaone4_5_ForConditionalGeneration

    small_config_overrides = {
        "image_token_id": 3,
        "video_token_id": 4,
        "vision_start_token_id": 5,
        "vision_end_token_id": 6,
        "image_size": 32,
        "patch_size": 16,
        "num_image_tokens": 4,
        "hidden_act": "silu",
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "depth": 2,
        "num_heads": 4,
        "spatial_merge_size": 1,
        "temporal_patch_size": 2,
        "out_hidden_size": 32,
    }

    @classmethod
    def get_small_config_defaults(cls, **kwargs):
        values = super().get_small_config_defaults(**kwargs)
        # Exaone4_5 vision config expects `in_channels` instead of `num_channels`.
        values["in_channels"] = values["num_channels"]
        return values

    def create_pixel_values(self, batch_size: int | None = None):
        # Override to 5D for patch-based models
        batch_size = batch_size if batch_size is not None else self.batch_size
        # EXAONE 4.5 vision tower expects flattened patches:
        # (total_patches, channels * patch_size^2 * temporal_patch_size)
        return torch.rand(
            batch_size * (self.image_size**2) // (self.patch_size**2),
            self.num_channels * (self.patch_size**2) * self.temporal_patch_size,
            device=torch_device,
        )

    def get_additional_inputs(self, config, input_ids, pixel_values, batch_size: int | None = None):
        batch_size = batch_size if batch_size is not None else self.batch_size
        return {"image_grid_thw": torch.tensor([[1, 2, 2]] * batch_size, device=torch_device)}

    def get_config(self):
        config = super().get_config()
        # Some generic generation tests expect these attrs for VLMs.
        config.vision_start_token_id = self.vision_start_token_id
        config.vision_end_token_id = self.vision_end_token_id
        return config


@require_torch
class Exaone4_5_ModelTest(VLMModelTest, UnittestCompatMixin):
    model_tester_class = Exaone4_5_ModelTester

    def test_reverse_loading_mapping(self):
        super().test_reverse_loading_mapping(skip_base_model=True)

    @unittest.skip("Model parallel auto-sharding for EXAONE 4.5 VLM is not supported yet.")
    def test_model_parallelism(self):
        pass


@require_torch
@slow
class Exaone4_5_IntegrationTest(unittest.TestCase):
    model_id = "LGAI-EXAONE/EXAONE-4.5-33B"
    model = None
    processor = None

    @classmethod
    def setUpClass(cls):
        cleanup(torch_device, gc_collect=True)
        cls.model = Exaone4_5_ForConditionalGeneration.from_pretrained(cls.model_id, device_map="auto")
        cls.processor = Exaone4_5_Processor.from_pretrained(cls.model_id)

    def tearDown(self):
        cleanup(torch_device, gc_collect=True)

    @require_deterministic_for_xpu
    def test_model_logits(self):
        input_ids = [70045, 1109, 115406, 16943, 11697, 115365, 19816, 12137, 375]
        input_ids = torch.tensor([input_ids]).to(torch_device)

        with torch.no_grad():
            out = self.model(input_ids).logits.float().cpu()

        EXPECTED_MEAN = Expectations(
            {
                ("cuda", (8, 6)): torch.tensor(
                    [[44.8527, 45.7216, 71.1159, 36.9564, 44.3283, 22.0527, 28.3233, 62.5739, 46.0708]]
                ),
                ("xpu", 5): torch.tensor(
                    [[45.3240, 45.4474, 71.1335, 36.9607, 44.2124, 21.9089, 28.4014, 62.6306, 46.1001]]
                ),
                ("tpu", None): torch.tensor(
                    [[46.6915, 45.5538, 71.1672, 37.0053, 44.1942, 21.9794, 28.7542, 62.5389, 45.9914]]
                ),
            }
        )
        EXPECTED_SLICE = Expectations(
            {
                ("cuda", (8, 6)): torch.tensor(
                    [42.2500, 43.0000, 42.5000, 44.7500, 49.5000, 46.0000, 46.5000, 46.5000, 45.7500, 46.2500]
                ),
                ("xpu", 5): torch.tensor(
                    [42.7500, 43.5000, 43.0000, 45.5000, 50.0000, 46.5000, 46.7500, 46.7500, 46.0000, 46.5000]
                ),
                ("tpu", None): torch.tensor(
                    [44.2500, 45.0000, 44.5000, 47.0000, 51.5000, 48.0000, 48.2500, 48.2500, 47.5000, 48.0000]
                ),
            }
        )

        torch.testing.assert_close(out.mean(-1), EXPECTED_MEAN.get_expectation(), atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(out[0, 0, :10], EXPECTED_SLICE.get_expectation(), atol=1e-4, rtol=1e-4)

    @require_deterministic_for_xpu
    def test_model_generation_text_only(self):
        EXPECTED_TEXT = Expectations(
            {
                ("cuda", 8): (
                    '\nTell me about the Miracle on the Han river.\n\n<think>\n\n</think>\n\nThe **"Miracle on the Han River"**'
                    " is a term used to describe the rapid economic development and industrialization that South Korea experienced"
                ),
                ("xpu", 5): (
                    '\nTell me about the Miracle on the Han river.\n\n<think>\n\n</think>\n\nThe **"Miracle on the Han River"**'
                    " is a term used to describe the rapid economic development and industrialization that South Korea experienced"
                ),
                ("tpu", None): (
                    '\nTell me about the Miracle on the Han river.\n\n<think>\n\n</think>\n\nThe **"Miracle on the Han River"**'
                    " is a term used to describe the rapid economic development and industrialization that South Korea experienced"
                ),
            }
        )
        messages = [
            {"role": "user", "content": [{"type": "text", "text": "Tell me about the Miracle on the Han river."}]}
        ]
        input_ids = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            enable_thinking=False,
        ).to(torch_device)

        generated_ids = self.model.generate(input_ids=input_ids, max_new_tokens=20, do_sample=False)
        text = self.processor.decode(generated_ids[0], skip_special_tokens=True)
        self.assertEqual(text, EXPECTED_TEXT.get_expectation())

    @require_deterministic_for_xpu
    def test_model_generation_image_text(self):
        IMAGE_URL = "https://huggingface.co/datasets/hf-internal-testing/fixtures_image_utils/resolve/main/pipeline-cat-chonk.jpeg"
        EXPECTED_TEXT = Expectations(
            {
                ("cuda", 8): (
                    "\n\nDescribe the image.\n\n<think>\n\n</think>\n\nThe image captures a fluffy, young lynx kitten walking across a snowy surface, its thick"
                ),
                ("xpu", 5): (
                    "\n\nDescribe the image.\n\n<think>\n\n</think>\n\nThe image captures a young, fluffy wild cat—likely a lynx kitten or bobcat cub"
                ),
                ("tpu", None): (
                    "\n\nDescribe the image.\n\n<think>\n\n</think>\n\nThe image captures a young, fluffy wild cat—likely a lynx kitten—walking through a"
                ),
            }
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": "https://huggingface.co/datasets/hf-internal-testing/fixtures_image_utils/resolve/main/pipeline-cat-chonk.jpeg",
                    },
                    {"type": "text", "text": "Describe the image."},
                ],
            }
        ]
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        image = load_image(IMAGE_URL).convert("RGB")

        inputs = self.processor(text=[text], images=[image], padding=True, return_tensors="pt").to(torch_device)
        generated_ids = self.model.generate(**inputs, max_new_tokens=20, do_sample=False)
        text = self.processor.decode(generated_ids[0], skip_special_tokens=True)
        self.assertEqual(text, EXPECTED_TEXT.get_expectation())
