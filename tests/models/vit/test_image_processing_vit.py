# Copyright 2021 HuggingFace Inc.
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
import torch

from transformers.testing_utils import require_torch, require_torchvision, require_vision
from transformers.utils import is_torchvision_available, is_vision_available

from ...test_image_processing_common import ImageProcessingTester, ImageProcessingTestMixin


if is_vision_available():
    from PIL import Image

    if is_torchvision_available():
        pass


class ViTImageProcessingTester(ImageProcessingTester):
    def __init__(self, **kwargs):
        # Image processor init kwargs
        kwargs.setdefault("size", {"height": 18, "width": 18})

        super().__init__(**kwargs)


@require_torch
@require_vision
class ViTImageProcessingTest(ImageProcessingTestMixin, unittest.TestCase):
    image_processor_tester_class = ViTImageProcessingTester

    @require_torchvision
    def test_call_grayscale_uint8(self):
        """
        Check that uint8 grayscale inputs are broadcast to the 3 channels of the mean and std when they are not
        converted to RGB. See https://github.com/huggingface/transformers/pull/51611
        """
        image_processing_class = self.image_processing_classes["torchvision"]
        image_processing = image_processing_class(**{**self.image_processor_dict, "do_convert_rgb": False})
        image = np.random.randint(0, 255, (18, 18), dtype=np.uint8)
        expected = image_processing(np.repeat(image[None], 3, axis=0), return_tensors="pt").pixel_values
        for image_input in [Image.fromarray(image), image[None], image[..., None]]:
            pixel_values = image_processing(image_input, return_tensors="pt").pixel_values
            self.assertEqual(tuple(pixel_values.shape), (1, 3, 18, 18))
            torch.testing.assert_close(pixel_values, expected)

    def test_call_grayscale_uint8_pil(self):
        """
        Check that PIL backend uint8 grayscale inputs are broadcast to the 3 channels of mean and std when not
        converted to RGB, matching the torchvision backend. See https://github.com/huggingface/transformers/issues/51846
        """
        image_processing_class = self.image_processing_classes["pil"]
        image_processing = image_processing_class(**{**self.image_processor_dict, "do_convert_rgb": False})
        image = np.random.randint(0, 255, (18, 18), dtype=np.uint8)
        expected = image_processing(np.repeat(image[None], 3, axis=0), return_tensors="pt").pixel_values
        for image_input in [Image.fromarray(image), image[None], image[..., None]]:
            pixel_values = image_processing(image_input, return_tensors="pt").pixel_values
            self.assertEqual(tuple(pixel_values.shape), (1, 3, 18, 18))
            torch.testing.assert_close(pixel_values, expected)
