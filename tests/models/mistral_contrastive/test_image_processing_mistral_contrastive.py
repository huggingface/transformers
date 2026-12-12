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

import unittest

import numpy as np

from transformers.testing_utils import require_torch, require_vision
from transformers.utils import is_vision_available

from ...test_image_processing_common import ImageProcessingTester, ImageProcessingTestMixin


if is_vision_available():
    from PIL import Image

    from transformers.models.mistral_contrastive.image_processing_mistral_contrastive import (
        get_keep_ratio_resize_size,
    )


class MistralContrastiveImageProcessingTester(ImageProcessingTester):
    def __init__(self, **kwargs):
        kwargs.setdefault("size", {"longest_edge": 32})
        kwargs.setdefault("patch_size", 4)
        kwargs.setdefault("spatial_merge_size", 2)
        super().__init__(**kwargs)

    def expected_output_image_shape(self, images):
        if not isinstance(images, (list, tuple)):
            images = [images]
        grid_unit = self.patch_size * self.spatial_merge_size
        max_height = max_width = 0
        for image in images:
            if isinstance(image, Image.Image):
                width, height = image.size
            elif isinstance(image, np.ndarray):
                height, width = image.shape[:2]
            else:
                height, width = image.shape[-2:]
            height, width = get_keep_ratio_resize_size(height, width, self.size["longest_edge"], grid_unit)
            max_height, max_width = max(max_height, height), max(max_width, width)
        return self.num_channels, max_height, max_width


@require_torch
@require_vision
class MistralContrastiveImageProcessingTest(ImageProcessingTestMixin, unittest.TestCase):
    image_processor_tester_class = MistralContrastiveImageProcessingTester

    def test_keep_ratio_resize_size(self):
        # The longest side is scaled to `longest_edge` (up or down), then both sides are rounded up to the grid
        self.assertEqual(get_keep_ratio_resize_size(480, 640, 448, 28), (336, 448))
        self.assertEqual(get_keep_ratio_resize_size(200, 900, 448, 28), (112, 448))
        self.assertEqual(get_keep_ratio_resize_size(64, 48, 448, 28), (448, 336))
        self.assertEqual(get_keep_ratio_resize_size(1, 2000, 448, 28), (28, 448))

    def test_image_sizes_and_padding(self):
        for image_processing_class in self.image_processing_classes.values():
            image_processor = image_processing_class(**self.image_processor_dict)
            images = [np.zeros((30, 60, 3), dtype=np.uint8), np.zeros((60, 20, 3), dtype=np.uint8)]
            outputs = image_processor(images, return_tensors="pt")
            self.assertEqual(outputs.image_sizes.tolist(), [[16, 32], [32, 16]])
            self.assertEqual(tuple(outputs.pixel_values.shape), (2, 3, 32, 32))
            # Padding is zero after normalization
            self.assertEqual(outputs.pixel_values[0, :, 16:].abs().sum().item(), 0)
