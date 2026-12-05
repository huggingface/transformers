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
"""Testing suite for the Co-DETR image processor."""

import unittest

import numpy as np

from transformers.testing_utils import require_torch, require_torchvision, require_vision
from transformers.utils import is_torch_available, is_torchvision_available, is_vision_available


if is_torch_available():
    import torch

if is_vision_available() and is_torchvision_available():
    from PIL import Image

    from transformers import CoDetrImageProcessor


@require_torch
@require_vision
@require_torchvision
class CoDetrImageProcessingTest(unittest.TestCase):
    def get_image(self, height, width):
        rng = np.random.default_rng(0)
        return Image.fromarray(rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8))

    def test_default_configuration(self):
        processor = CoDetrImageProcessor()
        # same as the `(2048, 1280)` test scale of the original MMDetection pipeline
        self.assertEqual(processor.size.shortest_edge, 1280)
        self.assertEqual(processor.size.longest_edge, 2048)
        self.assertEqual(processor.size_divisor, 32)
        self.assertEqual(processor.model_input_names, ["pixel_values", "pixel_mask"])

    def test_resize_keeps_aspect_ratio_and_pads_to_multiple_of_32(self):
        processor = CoDetrImageProcessor(size={"shortest_edge": 100, "longest_edge": 160})
        # 60x90 -> scale = min(160 / 90, 100 / 60) = 1.667 -> 100 x 150
        encoding = processor(self.get_image(60, 90), return_tensors="pt")
        pixel_values, pixel_mask = encoding["pixel_values"], encoding["pixel_mask"]
        self.assertEqual(tuple(pixel_values.shape), (1, 3, 128, 160))  # 100 -> 128, 150 -> 160
        self.assertEqual(tuple(pixel_mask.shape), (1, 128, 160))
        self.assertEqual(int(pixel_mask.sum()), 100 * 150)
        # padding is on the bottom / right and masked out
        self.assertTrue(bool(pixel_mask[0, :100, :150].all()))
        self.assertFalse(bool(pixel_mask[0, 100:, :].any()))
        self.assertFalse(bool(pixel_mask[0, :, 150:].any()))

    def test_batch_is_padded_to_the_largest_image(self):
        processor = CoDetrImageProcessor(size={"shortest_edge": 64, "longest_edge": 128})
        encoding = processor([self.get_image(40, 80), self.get_image(80, 40)], return_tensors="pt")
        height, width = encoding["pixel_values"].shape[-2:]
        self.assertEqual((height % 32, width % 32), (0, 0))
        self.assertEqual(tuple(encoding["pixel_mask"].shape), (2, height, width))

    def test_normalization_uses_imagenet_statistics(self):
        processor = CoDetrImageProcessor(size={"shortest_edge": 32, "longest_edge": 32}, do_pad=False)
        image = Image.fromarray(np.full((32, 32, 3), 255, dtype=np.uint8))
        pixel_values = processor(image, return_tensors="pt")["pixel_values"]
        mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
        std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
        torch.testing.assert_close(pixel_values[0], ((1.0 - mean) / std).expand(3, 32, 32), rtol=1e-4, atol=1e-4)
