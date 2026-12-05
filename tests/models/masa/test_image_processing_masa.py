# Copyright 2026 The HuggingFace Team. All rights reserved.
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
"""Testing suite for the MASA image processor."""

import unittest

from transformers import is_torch_available
from transformers.testing_utils import require_torch, require_torchvision


if is_torch_available():
    import torch

    from transformers import MasaImageProcessor


@require_torch
@require_torchvision
class MasaImageProcessorTest(unittest.TestCase):
    def test_resize_longest_edge_and_pad_to_divisor(self):
        processor = MasaImageProcessor()
        image = torch.randint(0, 256, (3, 300, 500), dtype=torch.uint8)
        pixel_values = processor(image, return_tensors="pt").pixel_values
        # 500x300 -> 1024x614, then padded (bottom/right) to a multiple of 32
        self.assertEqual(pixel_values.shape, (1, 3, 640, 1024))
        self.assertEqual(pixel_values[0, :, 614:].abs().max().item(), 0.0)

    def test_batch_is_padded_to_the_largest_image(self):
        processor = MasaImageProcessor(size={"longest_edge": 128})
        images = [
            torch.randint(0, 256, (3, 60, 100), dtype=torch.uint8),
            torch.randint(0, 256, (3, 100, 50), dtype=torch.uint8),
        ]
        self.assertEqual(processor(images, return_tensors="pt").pixel_values.shape, (2, 3, 128, 128))
