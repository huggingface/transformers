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
    from transformers.models.bagel.image_processing_bagel import get_resize_output_size


class BagelImageProcessingTester(ImageProcessingTester):
    def __init__(self, **kwargs):
        kwargs.setdefault("min_resolution", 30)
        kwargs.setdefault("max_resolution", 60)
        kwargs.setdefault("patch_size", 14)
        kwargs.setdefault("size", {"shortest_edge": 28, "longest_edge": 56})
        super().__init__(**kwargs)


@require_torch
@require_torchvision
@require_vision
class BagelImageProcessingTest(ImageProcessingTestMixin, unittest.TestCase):
    image_processor_tester_class = BagelImageProcessingTester
    backend_equivalence_atol = 0.5  # PIL and torchvision bicubic resizes differ slightly

    def _check_output(self, output, num_images):
        patch_dim = self.image_processor_tester.num_channels * self.image_processor_tester.patch_size**2
        self.assertEqual(output.image_grid_thw.shape, (num_images, 3))
        self.assertEqual(output.pixel_values.shape, (int(output.image_grid_thw.prod(-1).sum()), patch_dim))

    def test_call_pil(self):
        self._check_call()

    def test_call_numpy(self):
        self._check_call(numpify=True)

    def test_call_pytorch(self):
        self._check_call(torchify=True)

    def _check_call(self, **kwargs):
        for image_processing_class in self.image_processing_classes.values():
            image_processor = image_processing_class(**self.image_processor_dict)
            images = self.image_processor_tester.prepare_image_inputs(equal_resolution=False, **kwargs)
            self._check_output(image_processor(images[0], return_tensors="pt"), 1)
            self._check_output(image_processor(images, return_tensors="pt"), len(images))

    @unittest.skip(reason="BAGEL converts inputs to RGB")
    def test_call_numpy_4_channels(self):
        pass

    def test_resize_output_size(self):
        # Values from the original `MaxLongEdgeMinShortEdgeResize(980, 224, 14, 14 * 14 * 9 * 1024)`.
        for (height, width), expected in [
            ((50, 70), (224, 308)),
            ((480, 640), (476, 644)),
            ((300, 2000), (140, 980)),
            ((3000, 4000), (728, 980)),
        ]:
            self.assertEqual(get_resize_output_size(height, width, 224, 980, 14, 14 * 14 * 9 * 1024), expected)

    def test_patch_order(self):
        # Patches go row by row, each flattened in (row, column, channel) order.
        image = np.arange(28 * 28 * 3, dtype=np.uint8).reshape(28, 28, 3)
        for image_processing_class in self.image_processing_classes.values():
            image_processor = image_processing_class(do_resize=False, do_rescale=False, do_normalize=False)
            pixel_values = image_processor(image, return_tensors="pt").pixel_values
            np.testing.assert_array_equal(pixel_values[1].numpy(), image[:14, 14:].reshape(-1))
