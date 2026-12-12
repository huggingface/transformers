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
    require_torch,
    require_torch_accelerator,
    slow,
    torch_device,
)

from ..._helpers import floats_tensor
from ...test_memory_cleanup_mixin import MemoryCleanupMixin
from ...test_processing_common import url_to_local_path
from ...vlm_tester import VLMModelTest, VLMModelTester


if is_torch_available():
    import torch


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
        return {
            "image_grid_thw": torch.tensor([[1, grid, grid]] * batch_size, device=input_ids.device),
            "mm_token_type_ids": (input_ids == self.image_token_id).int(),
        }


@require_torch
class BagelModelTest(VLMModelTest, unittest.TestCase):
    model_tester_class = BagelVisionText2TextModelTester
    test_torch_exportable = False  # images of different sizes are split with data-dependent shapes

    def test_reverse_loading_mapping(self):
        # The conversion mapping targets the conditional model (`lm_head`, `model.*`), not the bare model.
        super().test_reverse_loading_mapping(skip_base_model=True)

    def test_prepare_position_ids_for_generation(self):
        # Every token of an image block (`4 3 3 3 5`) shares one position, the token after it moves on by one and
        # padding gets 0. Continuing from a cache, positions go on from the prompt's last one.
        config = self.model_tester.get_config()
        model = BagelForConditionalGeneration(config).to(torch_device).eval()
        input_ids = torch.tensor([[0, 0, 7, 4, 3, 3, 3, 5, 8, 9], [7, 4, 3, 3, 3, 5, 8, 4, 3, 5]], device=torch_device)
        model_kwargs = {
            "input_ids": input_ids,
            "attention_mask": torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1, 1, 1], [1] * 10], device=torch_device),
            "mm_token_type_ids": (input_ids == 3).int(),
        }
        position_ids = model._prepare_position_ids_for_generation(input_ids, model_kwargs)
        expected = [[0, 0, 0, 1, 1, 1, 1, 1, 2, 3], [0, 1, 1, 1, 1, 1, 2, 3, 3, 3]]
        self.assertListEqual(position_ids.tolist(), expected)

        # One more generated token, with the prompt in the cache
        with torch.no_grad():
            model_kwargs["cache"] = model(**model_kwargs, use_cache=True).cache
        model_kwargs["attention_mask"] = torch.cat(
            [model_kwargs["attention_mask"], torch.ones(2, 1, dtype=torch.long, device=torch_device)], dim=-1
        )
        position_ids = model._prepare_position_ids_for_generation(input_ids, model_kwargs)
        self.assertListEqual(position_ids[:, -1].tolist(), [4, 4])

    def test_create_masks_for_generate(self):
        # Tokens of an image block (start to end, inclusive) attend to each other in both directions; text is causal.
        model = BagelForConditionalGeneration(self.model_tester.get_config()).to(torch_device)
        input_ids = torch.tensor([[7, 4, 3, 3, 5, 8, 4, 3, 5, 9]], device=torch_device)
        mask = model.create_masks_for_generate(
            config=model.config,
            inputs_embeds=torch.empty((1, 10, 0), device=torch_device),
            attention_mask=torch.ones_like(input_ids),
            cache=None,
            mm_token_type_ids=(input_ids == 3).int(),
        )["full_attention"]
        allowed = (mask[0, 0] if mask.dtype == torch.bool else mask[0, 0] == 0).tolist()
        self.assertTrue(allowed[1][4])  # `<|vision_start|>` sees its `<|vision_end|>`
        self.assertTrue(allowed[6][8])  # the same in the second image
        self.assertFalse(allowed[1][6])  # but not the next image
        self.assertFalse(allowed[0][1])  # text stays causal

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
        generate_kwargs = {
            "max_new_tokens": 5,
            "use_cache": True,
            "do_sample": False,
            **self._get_modality_bad_words_kwargs(config),
        }
        out_wo_positions = model.generate(**inputs_dict, **generate_kwargs)
        position_ids, _ = model.model.get_position_ids(
            inputs_dict["mm_token_type_ids"], inputs_dict.get("attention_mask")
        )
        out_w_positions = model.generate(**inputs_dict, position_ids=position_ids, **generate_kwargs)
        self.assertListEqual(out_wo_positions.tolist(), out_w_positions.tolist())


@slow
@require_torch_accelerator
class BagelForConditionalGenerationIntegrationTest(MemoryCleanupMixin, unittest.TestCase):
    model_id = "ByteDance-Seed/BAGEL-7B-MoT"
    # TODO: drop once https://huggingface.co/ByteDance-Seed/BAGEL-7B-MoT/discussions/29 (processor, chat template,
    # generation config) is merged
    revision = "refs/pr/29"
    bee_url = "https://huggingface.co/datasets/hf-internal-testing/fixtures_image_utils/resolve/main/bee.jpg"
    cats_url = (
        "https://huggingface.co/datasets/hf-internal-testing/fixtures-coco/resolve/main/val2017/000000039769.jpg"
    )

    @classmethod
    def setUpClass(cls):
        cls.processor = AutoProcessor.from_pretrained(cls.model_id, revision=cls.revision, padding_side="left")
        cls.model, cls.loading_info = BagelForConditionalGeneration.from_pretrained(
            cls.model_id,
            revision=cls.revision,
            dtype=torch.bfloat16,
            device_map=torch_device,
            output_loading_info=True,
        )

    def generate(self, conversations):
        inputs = self.processor.apply_chat_template(
            conversations,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"padding": True},
        ).to(torch_device)
        # Greedy without repetition penalty, like the original `chat()`; the Hub generation config samples
        output = self.model.generate(**inputs, max_new_tokens=30, do_sample=False, repetition_penalty=1.0)
        return self.processor.batch_decode(output[:, inputs.input_ids.shape[1] :], skip_special_tokens=True)

    @staticmethod
    def conversation(image_url, question):
        content = [{"type": "image", "url": url_to_local_path(image_url)}, {"type": "text", "text": question}]
        return [{"role": "user", "content": content}]

    def test_image_understanding(self):
        self.assertFalse(self.loading_info["missing_keys"])
        self.assertFalse(self.loading_info["unexpected_keys"])
        generated_texts = self.generate(
            [self.conversation(self.bee_url, "Identify the main subject of this image briefly.")]
        )
        # Same text as the original BAGEL `chat()` (bf16, 2x T4)
        expected_text = Expectations(
            {
                ("cuda", None): "The main subject of the image is a bee collecting nectar from a pink flower.",
            }
        ).get_expectation()  # fmt: skip
        self.assertEqual(generated_texts, [expected_text])

    def test_batched_image_understanding(self):
        # Two prompts of different lengths, left-padded into one batch; same texts as each prompt run alone (bf16, 2x T4)
        generated_texts = self.generate(
            [
                self.conversation(self.bee_url, "Identify the main subject of this image briefly."),
                self.conversation(self.cats_url, "How many cats are there?"),
            ]
        )
        expected_texts = Expectations(
            {
                ("cuda", None): [
                    "The main subject of the image is a bee collecting nectar from a pink flower.",
                    "2",
                ],
            }
        ).get_expectation()  # fmt: skip
        self.assertEqual(generated_texts, expected_texts)
