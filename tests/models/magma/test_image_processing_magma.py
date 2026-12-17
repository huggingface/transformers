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

from transformers.models.magma.image_processing_magma import get_magma_grid_pinpoints
from transformers.testing_utils import require_torch, require_vision
from transformers.utils import is_vision_available

from ...test_image_processing_common import ImageProcessingTester, ImageProcessingTestMixin


if is_vision_available():
    from PIL import Image


class MagmaImageProcessingTester(ImageProcessingTester):
    def __init__(self, **kwargs):
        # A small crop so the tests stay fast: an image is cut into at most 4 crops of 16x16.
        kwargs.setdefault("size", {"height": 16, "width": 16})
        kwargs.setdefault("base_img_size", 16)
        kwargs.setdefault("max_num_crops", 4)

        super().__init__(**kwargs)

    def expected_output_image_shape(self, images):
        """Magma returns one `base_img_size` crop per cell of an image's crop grid, padded to the batch's largest."""
        num_crops = max(self._num_crops(image) for image in images)
        return num_crops, self.num_channels, self.base_img_size, self.base_img_size

    def _num_crops(self, image):
        from transformers.image_processing_utils import select_best_resolution
        from transformers.models.magma.image_processing_magma import get_magma_grid_pinpoints

        if isinstance(image, Image.Image):
            width, height = image.size
        elif hasattr(image, "shape"):
            # The test inputs are channels-first tensors but channels-last arrays, so drop the channel axis
            # wherever it is. Only the number of crops matters here, so which of the two is the height is moot.
            dims = [dim for axis, dim in enumerate(image.shape) if axis != self._channel_axis(image)]
            height, width = dims
        else:
            raise TypeError(f"Unsupported image type {type(image)}")
        best_resolution = select_best_resolution(
            (height, width), get_magma_grid_pinpoints(self.max_num_crops, self.base_img_size)
        )
        return (best_resolution[0] // self.base_img_size) * (best_resolution[1] // self.base_img_size)

    def _channel_axis(self, image):
        if image.shape[0] == self.num_channels:
            return 0
        if image.shape[-1] == self.num_channels:
            return len(image.shape) - 1
        raise ValueError(f"Cannot tell which axis of {image.shape} is the channel axis")


@require_torch
@require_vision
class MagmaImageProcessingTest(ImageProcessingTestMixin, unittest.TestCase):
    image_processor_tester_class = MagmaImageProcessingTester

    def test_grid_pinpoints(self):
        """Every grid holds at most `max_num_crops` crops of `base_img_size`, as Magma's own code builds them."""
        self.assertEqual(
            get_magma_grid_pinpoints(4, 512),
            [
                (512, 512),
                (512, 1024),
                (512, 1536),
                (512, 2048),
                (1024, 512),
                (1024, 1024),
                (1536, 512),
                (2048, 512),
            ],
        )
        self.assertEqual(get_magma_grid_pinpoints(1, 512), [(512, 512)])

    def test_crop_grid_follows_aspect_ratio(self):
        """A wide image is cut into a row of crops, a tall one into a column, and a square one into a block."""
        expectations = {
            (320, 80): [1, 4],  # (width, height): a wide image -> 1 row of 4 crops
            (80, 320): [4, 1],  # a tall image -> 4 rows of 1 crop
            (100, 100): [2, 2],  # a square image -> a 2x2 block
        }
        for image_processing_class in self.image_processing_classes.values():
            image_processing = image_processing_class(**self.image_processor_dict)
            for (width, height), expected_grid in expectations.items():
                image = Image.new("RGB", (width, height))
                encoded = image_processing(image, return_tensors="pt")
                self.assertEqual(encoded["image_sizes"].tolist(), [expected_grid])
                # One crop per cell of the grid, each `base_img_size` square.
                self.assertEqual(
                    tuple(encoded["pixel_values"].shape),
                    (1, expected_grid[0] * expected_grid[1], 3, 16, 16),
                )

    def test_batching_pads_to_the_largest_crop_count(self):
        """Images with different crop counts are padded on the crop axis so they stack into one tensor."""
        for image_processing_class in self.image_processing_classes.values():
            image_processing = image_processing_class(**self.image_processor_dict)
            images = [Image.new("RGB", (320, 80)), Image.new("RGB", (16, 16))]
            encoded = image_processing(images, return_tensors="pt")
            self.assertEqual(encoded["image_sizes"].tolist(), [[1, 4], [1, 1]])
            # The second image needs 1 crop, the first 4, so both are stored as 4.
            self.assertEqual(tuple(encoded["pixel_values"].shape), (2, 4, 3, 16, 16))
