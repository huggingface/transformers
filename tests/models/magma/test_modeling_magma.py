# Copyright 2026 Microsoft Research and the HuggingFace Inc. team. All rights reserved.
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
"""Testing suite for the PyTorch Magma model."""

import unittest

import pytest

from transformers import (
    MagmaConfig,
    MagmaForConditionalGeneration,
    MagmaModel,
    is_torch_available,
)
from transformers.testing_utils import require_torch

from ...test_modeling_common import floats_tensor
from ...vlm_tester import VLMModelTest, VLMModelTester


if is_torch_available():
    import torch


class MagmaVisionText2TextModelTester(VLMModelTester):
    base_model_class = MagmaModel
    config_class = MagmaConfig
    conditional_generation_class = MagmaForConditionalGeneration

    # Magma's ConvNeXt trunk has no `CLS` token, and it reassembles the crops of an image into one feature grid
    # laid out as `num_crop_rows x num_crop_columns`. The tests use a single row of two crops.
    small_config_overrides = {
        "image_token_id": 3,
        "image_size": 16,
        "num_crop_rows": 1,
        "num_crop_columns": 2,
        "vision_num_stages": 2,
        "vision_depths": [1, 1],
        "vision_hidden_sizes": [8, 16],
        "vision_feature_select_strategy": "full",
        "vision_feature_layer": -1,
    }

    @classmethod
    def get_small_config_defaults(cls, **kwargs):
        values = {**cls.small_config_overrides, **kwargs}
        image_size = values["image_size"]
        # ConvNeXt downsamples by `patch_size` in the stem and by 2 between each pair of stages.
        total_stride = values.get("patch_size", 4) * 2 ** (values["vision_num_stages"] - 1)
        features_per_crop_side = image_size // total_stride
        feature_rows = values["num_crop_rows"] * features_per_crop_side
        feature_columns = values["num_crop_columns"] * features_per_crop_side
        # Every row of the feature grid ends with an `image_newline` separator.
        kwargs.setdefault("num_image_tokens", feature_rows * (feature_columns + 1))
        return super().get_small_config_defaults(**kwargs)

    def create_pixel_values(self, batch_size: int | None = None):
        """Magma expects 5D pixel_values: (batch_size, num_crops, channels, height, width)."""
        batch_size = batch_size if batch_size is not None else self.batch_size
        return floats_tensor(
            [
                batch_size,
                self.num_crop_rows * self.num_crop_columns,
                self.num_channels,
                self.image_size,
                self.image_size,
            ]
        )

    def get_additional_inputs(self, config, input_ids, pixel_values, batch_size: int | None = None):
        batch_size = batch_size if batch_size is not None else self.batch_size
        # Magma's `image_sizes` is the crop grid each image was cut into, not its pixel size.
        return {
            "image_sizes": torch.tensor([[self.num_crop_rows, self.num_crop_columns]] * batch_size),
        }


@require_torch
class MagmaForConditionalGenerationModelTest(VLMModelTest, unittest.TestCase):
    """
    Model tester for `MagmaForConditionalGeneration`.
    """

    model_tester_class = MagmaVisionText2TextModelTester
    skip_test_image_features_output_shape = True

    @pytest.mark.xfail(reason="This architecture seems to not compute gradients for some layer.")
    def test_training_gradient_checkpointing(self):
        super().test_training_gradient_checkpointing()

    @pytest.mark.xfail(reason="This architecture seems to not compute gradients for some layer.")
    def test_training_gradient_checkpointing_use_reentrant_false(self):
        super().test_training_gradient_checkpointing_use_reentrant_false()

    @pytest.mark.xfail(reason="This architecture seems to not compute gradients for some layer.")
    def test_training_gradient_checkpointing_use_reentrant_true(self):
        super().test_training_gradient_checkpointing_use_reentrant_true()

    @unittest.skip(
        "VLMs need lots of steps to prepare images/mask correctly to get pad-free inputs. Can be tested as part of LLM test"
    )
    def test_flash_attention_2_padding_matches_padding_free_with_position_ids(self):
        pass

    @unittest.skip("Magma's vision tower is a ConvNeXt trunk, which has no attentions to return.")
    def test_get_image_features_attentions(self):
        pass

    @unittest.skip("Magma's vision tower is a ConvNeXt trunk, so its image outputs carry no `attentions`.")
    def test_multimodal_outputs_are_returned(self):
        pass
