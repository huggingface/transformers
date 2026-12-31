# Copyright 2026 HuggingFace Inc.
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

import copy
import unittest

from ._helpers import floats_tensor
from .multimodal_tester import MultiModalModelTest, MultiModalModelTester
from .test_modeling_common import (
    is_torch_available,
    torch_device,
)


if is_torch_available():
    import torch


class VLMModelTester(MultiModalModelTester):
    @property
    def pipeline_model_mapping(self):
        return {
            "feature-extraction": self.base_model_class,
            "image-text-to-text": self.conditional_generation_class,
        }

    defaults = {
        **MultiModalModelTester.defaults,
        "pad_token_id": 0,
        "use_token_type_ids": False,
        "hidden_dropout_prob": 0.1,
        "attention_probs_dropout_prob": 0.1,
        "type_vocab_size": 16,
        "type_sequence_label_size": 2,
        "initializer_range": 0.02,
        "num_labels": 3,
        "num_choices": 4,
        "image_token_id": 3,
        "is_decoder": False,
        "image_size": 8,
        "patch_size": 4,
        "num_channels": 3,
        "projection_dim": 32,
        "projector_hidden_act": "gelu",
        "vision_feature_select_strategy": "default",
        "vision_feature_layer": -1,
        "tie_word_embeddings": False,
        "vision_rope_parameters": {"rope_type": "axial", "rope_theta": 10000},
    }

    @classmethod
    def get_small_config_defaults(cls, **kwargs):
        values = super().get_small_config_defaults(**kwargs)
        if "num_image_tokens" not in values:
            values["num_image_tokens"] = (values["image_size"] // values["patch_size"]) ** 2
        # The shared text sequence length is replaced by the vision default,
        # unless a model or caller explicitly supplies it.
        explicit_seq_length = "seq_length" in kwargs or "seq_length" in cls.small_config_overrides
        if not explicit_seq_length:
            values["seq_length"] = 7 + values["num_image_tokens"]
        if "head_dim" not in values:
            values["head_dim"] = values["hidden_size"] // values["num_attention_heads"]
        return values

    # -- Overridable VLM-specific hooks ------------------------------------------------------

    def create_pixel_values(self, batch_size: int | None = None):
        # Override to 5D for patch-based models
        batch_size = batch_size if batch_size is not None else self.batch_size
        return floats_tensor([batch_size, self.num_channels, self.image_size, self.image_size], scale=1.0)

    def place_image_tokens(self, input_ids, config):
        # Images of single token usually don't stuble upon edge cases like real model
        # Lets enforce bigger images for better testing
        if self.num_image_tokens == 1:
            raise ValueError("You must use a bigger test image to occupy at least `2` tokens.")

        # Override if the image tokens shouldn't be placed at the start of the test sequence
        image_token_id = getattr(config, "image_token_id", self.image_token_id)
        input_ids = input_ids.clone()
        # Place image tokens at the start
        input_ids[:, : self.num_image_tokens] = image_token_id
        return input_ids

    # -- Hooks consumed by the shared base ---------------------------------------------------

    @property
    def _special_token_ids(self):
        return super()._special_token_ids | {self.image_token_id}

    def _prepare_modality_inputs(self, input_ids, config, batch_size: int | None = None):
        pixel_values = self.create_pixel_values(batch_size=batch_size)
        input_ids = self.place_image_tokens(input_ids, config)
        additional_inputs = self.get_additional_inputs(config, input_ids, pixel_values, batch_size=batch_size)
        return input_ids, {"pixel_values": pixel_values, **additional_inputs}


class VLMModelTest(MultiModalModelTest):
    """
    Base test class for Vision-Language Models.

    Subclasses should set:
    - `model_tester_class`: The tester class (subclass of VLMModelTester)

    Optional:
    - `all_model_classes`: Override if not using default from model_tester
    - `pipeline_model_mapping`: Override if not using default from model_tester
    """

    def test_mismatching_num_image_tokens(self):
        """
        Tests that VLMs throw an error with explicit message saying what is wrong
        when number of images don't match number of image tokens in the text.
        Also we need to test multi-image cases when one prompt has multiple image tokens.
        """
        config, input_dict = self.model_tester.prepare_config_and_inputs_for_common()
        for model_class in self.all_model_classes:
            model = model_class(config).to(torch_device)
            model.eval()
            curr_input_dict = copy.deepcopy(input_dict)

            input_ids = curr_input_dict["input_ids"]
            batch_size = input_ids.shape[0]
            _ = model(**curr_input_dict)  # successful forward with no modifications

            # Test 1: remove one image but leave the image token in text
            smaller_input_ids, smaller_input_dict = self.model_tester._prepare_modality_inputs(
                input_ids, config, batch_size=batch_size - 1
            )
            smaller_input_dict.update({k: v for k, v in curr_input_dict.items() if k not in smaller_input_dict})
            if "mm_token_type_ids" in curr_input_dict:
                smaller_input_dict["mm_token_type_ids"] = curr_input_dict["mm_token_type_ids"]
            elif "token_type_ids" in curr_input_dict:
                smaller_input_dict["token_type_ids"] = curr_input_dict["token_type_ids"]
            with self.assertRaises(ValueError):
                _ = model(**smaller_input_dict)

            # Test 2: simulate multi-image case by concatenating inputs where each has exactly one image/image-token
            # First, create multimodal inputs with bs=1, i.e. we have only one image in total
            single_input_ids, single_input_dict = self.model_tester._prepare_modality_inputs(
                input_ids, config, batch_size=1
            )

            # Double the batch size for all batch-dimension tensors except `image/videos`
            # This simulates having 2 prompts (each with image tokens) but only 1 image
            batch_tensors_to_double = ["input_ids", "attention_mask", "token_type_ids", "mm_token_type_ids"]
            for key in batch_tensors_to_double:
                if key in curr_input_dict and curr_input_dict[key] is not None:
                    curr_input_dict[key] = torch.cat([curr_input_dict[key], curr_input_dict[key]], dim=0)

            # one image and two image tokens raise an error
            with self.assertRaises(ValueError):
                _ = model(**curr_input_dict)

            # Test 3: two images and two image tokens don't raise an error
            double_input_ids, double_input_dict = self.model_tester._prepare_modality_inputs(
                input_ids, config, batch_size=batch_size * 2
            )
            double_input_dict.update({k: v for k, v in curr_input_dict.items() if k not in double_input_dict})
            if "mm_token_type_ids" in curr_input_dict:
                double_input_dict["mm_token_type_ids"] = curr_input_dict["mm_token_type_ids"]
            elif "token_type_ids" in curr_input_dict:
                double_input_dict["token_type_ids"] = curr_input_dict["token_type_ids"]
            _ = model(**double_input_dict)

    def test_multimodal_beam_expansion(self):
        """
        Tests that multiple images per prompt are expanded in the correct order during beam search

        See https://github.com/huggingface/transformers/pull/52199
        """
        if self.model_tester.conditional_generation_class is None:
            self.skipTest("Model does not support generation")

        config, input_dict = self.model_tester.prepare_config_and_inputs_for_common()
        input_ids = input_dict["input_ids"]
        batch_size = input_ids.shape[0]

        # Simulate two images per prompt
        _, double_input_dict = self.model_tester._prepare_modality_inputs(
            torch.cat([input_ids, input_ids], dim=1), config, batch_size=batch_size * 2
        )
        double_input_dict.update({k: v for k, v in input_dict.items() if k not in double_input_dict})

        for key in ["input_ids", "attention_mask", "token_type_ids", "mm_token_type_ids"]:
            if key in input_dict and input_dict[key] is not None:
                double_input_dict[key] = torch.cat([input_dict[key], input_dict[key]], dim=1)

        model = self.model_tester.conditional_generation_class(config).to(torch_device)
        model.eval()

        generation_kwargs = {
            "max_new_tokens": 1,
            "do_sample": False,
            "return_dict_in_generate": True,
            "output_logits": True,
        }
        greedy_outputs = model.generate(**double_input_dict, **generation_kwargs)
        beam_outputs = model.generate(**double_input_dict, num_beams=2, **generation_kwargs)

        torch.testing.assert_close(
            beam_outputs.logits[0],
            greedy_outputs.logits[0].repeat_interleave(2, dim=0),
            atol=1e-5,
            rtol=1e-4,
        )

    @unittest.skip(
        "VLMs need lots of steps to prepare images/mask correctly to get pad-free inputs. "
        "Can be tested as part of LLM test"
    )
    def test_flash_attention_2_padding_matches_padding_free_with_position_ids(self):
        pass
