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

import unittest

from transformers import MagmaProcessor
from transformers.testing_utils import require_vision

from ...test_processing_common import ProcessorTesterMixin


@require_vision
class MagmaProcessorTest(ProcessorTesterMixin, unittest.TestCase):
    processor_class = MagmaProcessor

    @classmethod
    def _setup_tokenizer(cls):
        tokenizer_class = cls._get_component_class_from_processor("tokenizer")
        tokenizer = tokenizer_class.from_pretrained("hf-internal-testing/tiny-processor-llava")
        tokenizer.add_special_tokens({"additional_special_tokens": ["<image>"]})
        if not tokenizer.pad_token:
            tokenizer.pad_token = "[PAD]"
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token_id = 0
        return tokenizer

    @staticmethod
    def prepare_processor_dict():
        # A coarse patch size keeps the placeholder count small enough for the shared kwargs tests.
        return {"patch_size": 256}

    def test_get_num_vision_tokens(self):
        "Tests general functionality of the helper used internally in vLLM"

        processor = self.get_processor()

        output = processor._get_num_multimodal_tokens(image_sizes=[(100, 100), (300, 100), (500, 30)])
        self.assertTrue("num_image_tokens" in output)
        self.assertEqual(len(output["num_image_tokens"]), 3)

        self.assertTrue("num_image_patches" in output)
        self.assertEqual(len(output["num_image_patches"]), 3)

    def test_num_tokens_match_the_feature_grid(self):
        """The placeholder count must equal the features Magma produces: one row separator per feature row."""
        processor = self.get_processor()
        base_img_size = processor.image_processor.base_img_size
        features_per_crop_side = base_img_size // processor.patch_size

        for num_crop_rows, num_crop_columns in [(1, 1), (1, 4), (4, 1), (2, 2)]:
            feature_rows = num_crop_rows * features_per_crop_side
            feature_columns = num_crop_columns * features_per_crop_side
            self.assertEqual(
                processor._get_number_of_features(num_crop_rows, num_crop_columns, base_img_size, base_img_size),
                feature_rows * (feature_columns + 1),
            )
