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

from transformers.testing_utils import require_torch, require_torchvision, require_vision
from transformers.utils import is_vision_available

from ...test_image_processing_common import ImageProcessingTester, ImageProcessingTestMixin


if is_vision_available():
    from PIL import Image

    from transformers.models.bagel.image_processing_bagel import smart_resize


class BagelImageProcessingTester(ImageProcessingTester):
    def __init__(self, **kwargs):
        kwargs.setdefault("min_resolution", 30)
        kwargs.setdefault("max_resolution", 60)
        kwargs.setdefault("patch_size", 14)
        kwargs.setdefault("size", {"shortest_edge": 28, "longest_edge": 56})
        super().__init__(**kwargs)

    def expected_output_image_shape(self, images):
        # Packed patches of all images: (total patches, channels * patch_size**2)
        num_patches = 0
        for image in images:
            if isinstance(image, Image.Image):
                width, height = image.size
            else:  # channels-last arrays, channels-first tensors
                height, width = image.shape[:2] if isinstance(image, np.ndarray) else image.shape[-2:]
            height, width = smart_resize(
                height, width, self.patch_size, self.size["shortest_edge"], self.size["longest_edge"]
            )
            num_patches += (height // self.patch_size) * (width // self.patch_size)
        return num_patches, self.num_channels * self.patch_size**2


@require_torch
@require_torchvision
@require_vision
class BagelImageProcessingTest(ImageProcessingTestMixin, unittest.TestCase):
    image_processor_tester_class = BagelImageProcessingTester
    backend_equivalence_atol = 0.5  # Pillow 13.x changed bicubic resize pass order (see #50105)

    # The common `test_call_*` add a batch dimension, which packed patches don't have
    def test_call_pil(self):
        self._check_call()

    def test_call_numpy(self):
        self._check_call(numpify=True)

    def test_call_pytorch(self):
        self._check_call(torchify=True)

    def test_call_numpy_4_channels(self):
        self.image_processor_tester.num_channels = 4
        self._check_call(
            numpify=True,
            do_convert_rgb=False,
            input_data_format="channels_last",
            image_mean=[0.0] * 4,
            image_std=[1.0] * 4,
        )

    def _check_call(self, numpify=False, torchify=False, **kwargs):
        images = self.image_processor_tester.prepare_image_inputs(
            equal_resolution=False, numpify=numpify, torchify=torchify
        )
        for image_processing_class in self.image_processing_classes.values():
            image_processor = image_processing_class(**self.image_processor_dict)
            for batch in (images[:1], images):
                pixel_values = image_processor(batch, return_tensors="pt", **kwargs).pixel_values
                expected_shape = self.image_processor_tester.expected_output_image_shape(batch)
                self.assertEqual(tuple(pixel_values.shape), expected_shape)

    def test_smart_resize(self):
        # Values from the original `MaxLongEdgeMinShortEdgeResize(980, 224, 14, 14 * 14 * 9 * 1024)`.
        for (height, width), expected in [
            ((50, 70), (224, 308)),
            ((480, 640), (476, 644)),
            ((300, 2000), (140, 980)),
            ((3000, 4000), (728, 980)),
        ]:
            self.assertEqual(smart_resize(height, width, factor=14, min_size=224, max_size=980), expected)

    def test_patch_order(self):
        # Patches go row by row, each flattened in (row, column, channel) order.
        image = np.arange(28 * 28 * 3, dtype=np.uint8).reshape(28, 28, 3)
        for image_processing_class in self.image_processing_classes.values():
            image_processor = image_processing_class(do_resize=False, do_rescale=False, do_normalize=False)
            pixel_values = image_processor(image, return_tensors="pt").pixel_values
            np.testing.assert_array_equal(pixel_values[1].numpy(), image[:14, 14:].reshape(-1))
