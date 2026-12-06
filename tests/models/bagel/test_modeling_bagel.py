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
"""Testing suite for the PyTorch BAGEL model."""

import unittest

from transformers import (
    AutoProcessor,
    BagelConfig,
    BagelForConditionalGeneration,
    BagelModel,
    is_torch_available,
)
from transformers.testing_utils import (
    Expectations,
    cleanup,
    require_torch,
    require_torch_accelerator,
    slow,
    torch_device,
)

from ...test_modeling_common import floats_tensor
from ...test_processing_common import url_to_local_path
from ...vlm_tester import VLMModelTest, VLMModelTester


if is_torch_available():
    import torch

    from transformers.models.bagel.modeling_bagel import get_block_sequence_ids, get_text_position_ids


class BagelVisionText2TextModelTester(VLMModelTester):
    base_model_class = BagelModel
    config_class = BagelConfig
    conditional_generation_class = BagelForConditionalGeneration

    small_config_overrides = {
        "vocab_size": 99,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 128,
        "image_token_id": 3,
        "vision_start_token_id": 4,
        "vision_end_token_id": 5,
        "image_size": 8,
        "patch_size": 2,
        "num_channels": 3,
        "projector_hidden_act": "gelu_pytorch_tanh",
    }

    @property
    def _special_token_ids(self):
        return super()._special_token_ids | {self.vision_start_token_id, self.vision_end_token_id}

    def create_pixel_values(self, batch_size: int | None = None):
        # BAGEL takes images already cut into patches: (total patches, channels * patch_size**2).
        batch_size = batch_size if batch_size is not None else self.batch_size
        return floats_tensor([batch_size * self.num_image_tokens, self.num_channels * self.patch_size**2])

    def place_image_tokens(self, input_ids, config):
        input_ids = input_ids.clone()
        input_ids[:, 0] = self.vision_start_token_id
        input_ids[:, 1 : self.num_image_tokens + 1] = self.image_token_id
        input_ids[:, self.num_image_tokens + 1] = self.vision_end_token_id
        return input_ids

    def get_additional_inputs(self, config, input_ids, pixel_values, batch_size: int | None = None):
        batch_size = batch_size if batch_size is not None else self.batch_size
        grid = self.image_size // self.patch_size
        return {"image_grid_thw": torch.tensor([[1, grid, grid]] * batch_size, device=input_ids.device)}


@require_torch
class BagelModelTest(VLMModelTest, unittest.TestCase):
    model_tester_class = BagelVisionText2TextModelTester
    test_torch_exportable = False  # images of different sizes are split with data-dependent shapes

    def test_reverse_loading_mapping(self):
        # The conversion mapping targets the conditional model (`lm_head`, `model.*`), not the bare model.
        super().test_reverse_loading_mapping(skip_base_model=True)

    def test_text_position_ids(self):
        # Every token of an image block shares one position, the token after it moves on by one, padding gets 0.
        input_ids = torch.tensor([[0, 0, 7, 4, 3, 3, 3, 5, 8, 9], [7, 4, 3, 3, 3, 5, 8, 4, 3, 5]])
        attention_mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]])
        position_ids = get_text_position_ids(input_ids, attention_mask, image_token_id=3, vision_end_token_id=5)
        expected = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1, 2, 3], [0, 1, 1, 1, 1, 1, 2, 3, 3, 3]])
        self.assertListEqual(position_ids.tolist(), expected.tolist())

    def test_block_sequence_ids(self):
        input_ids = torch.tensor([[7, 4, 3, 3, 5, 8, 4, 3, 5, 9]])
        block_ids = get_block_sequence_ids(input_ids, vision_start_token_id=4, vision_end_token_id=5)
        # Tokens of an image block (start to end, inclusive) share an id counted from 0; text gets -1.
        self.assertListEqual(block_ids.tolist(), [[-1, 0, 0, 0, 0, -1, 1, 1, 1, -1]])

    def test_image_block_is_bidirectional(self):
        # Changing the last patch of an image must change the hidden state of the first image token.
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        model = BagelModel(config).to(torch_device).eval()
        with torch.no_grad():
            hidden = model(**inputs).last_hidden_state
            inputs["pixel_values"] = inputs["pixel_values"].clone()
            inputs["pixel_values"][self.model_tester.num_image_tokens - 1] += 1.0
            changed = model(**inputs).last_hidden_state
        # `<|vision_start|>` comes before every patch, so it only sees the last one through bidirectional attention.
        self.assertFalse(torch.allclose(hidden[0, 0], changed[0, 0]))
        self.assertFalse(torch.allclose(hidden[0, 1], changed[0, 1]))

    def test_generate_with_and_without_position_ids(self):
        # Overrides the common test: BAGEL positions are not a cumsum of the attention mask (image blocks share one).
        config, inputs_dict = self.prepare_config_and_inputs_for_generate()
        model = BagelForConditionalGeneration(config).to(torch_device).eval()
        out_wo_positions = model.generate(**inputs_dict, max_new_tokens=5, use_cache=True, do_sample=False)
        position_ids = model.model.get_position_ids(inputs_dict["input_ids"], inputs_dict.get("attention_mask"))
        out_w_positions = model.generate(
            **inputs_dict, position_ids=position_ids, max_new_tokens=5, use_cache=True, do_sample=False
        )
        self.assertListEqual(out_wo_positions.tolist(), out_w_positions.tolist())


@slow
@require_torch_accelerator
class BagelForConditionalGenerationIntegrationTest(unittest.TestCase):
    model_id = "ByteDance-Seed/BAGEL-7B-MoT"
    # TODO: drop once https://huggingface.co/ByteDance-Seed/BAGEL-7B-MoT/discussions/29 (processor, chat template,
    # generation config) is merged
    revision = "refs/pr/29"

    @classmethod
    def setUpClass(cls):
        cls.processor = AutoProcessor.from_pretrained(cls.model_id, revision=cls.revision)
        cls.model, cls.loading_info = BagelForConditionalGeneration.from_pretrained(
            cls.model_id,
            revision=cls.revision,
            dtype=torch.bfloat16,
            device_map=torch_device,
            output_loading_info=True,
        )

    @classmethod
    def tearDownClass(cls):
        del cls.model
        del cls.processor
        cleanup(torch_device, gc_collect=True)

    def test_image_understanding(self):
        self.assertFalse(self.loading_info["missing_keys"])
        self.assertFalse(self.loading_info["unexpected_keys"])
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "url": url_to_local_path(
                            "https://huggingface.co/datasets/hf-internal-testing/fixtures_image_utils/resolve/main/bee.jpg"
                        ),
                    },
                    {"type": "text", "text": "Identify the main subject of this image briefly."},
                ],
            }
        ]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        ).to(torch_device)

        output = self.model.generate(**inputs, max_new_tokens=30, do_sample=False)
        generated_text = self.processor.decode(output[0, inputs.input_ids.shape[1] :], skip_special_tokens=True)
        # Same text as the original BAGEL `chat()` (bf16, 2x T4)
        expected_text = Expectations(
            {
                ("cuda", None): "The main subject of the image is a bee collecting nectar from a pink flower.",
            }
        ).get_expectation()  # fmt: skip
        self.assertEqual(generated_text, expected_text)
