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

import unittest
from types import SimpleNamespace

import numpy as np

from transformers import is_torch_available, is_vision_available
from transformers.testing_utils import require_cv2, require_torch, require_vision

from ...test_image_processing_common import ImageProcessingTester, ImageProcessingTestMixin


if is_torch_available():
    import torch

if is_vision_available():
    from PIL import Image


class PPDocLayoutV3ImageProcessingTester(ImageProcessingTester):
    def __init__(self, **kwargs):
        # Image processor init kwargs
        kwargs.setdefault("size", {"height": 40, "width": 40})

        super().__init__(**kwargs)


@require_torch
@require_vision
class PPDocLayoutV3ImageProcessingTest(ImageProcessingTestMixin, unittest.TestCase):
    image_processor_tester_class = PPDocLayoutV3ImageProcessingTester

    @unittest.skip(
        reason="PPDocLayoutV3 uses antialias=False which is not supported for 4-channel images consistently"
    )
    def test_call_numpy_4_channels(self):
        pass

    def test_post_process(self):
        """Regression test that checks on samples where the cropped mask would result into and empty tensor, see #45281"""
        # Dummy values
        outputs = SimpleNamespace(
            pred_boxes=torch.rand(1, 300, 4),
            logits=torch.rand(1, 300, 25),
            order_logits=torch.rand(1, 300, 300),
            out_masks=torch.rand(1, 300, 200, 200),
        )
        for image_processing_class in self.image_processing_classes.values():
            image_processor = image_processing_class(**self.image_processor_dict)
            image_processor.post_process_object_detection(outputs, threshold=0.1, target_sizes=[(24, 24)])

    @require_cv2
    def test_post_process_masks_follow_repeated_queries_in_reading_order(self):
        outputs = SimpleNamespace(
            pred_boxes=torch.tensor([0.5, 0.5, 1.0, 1.0]).repeat(2, 4, 1),
            logits=torch.full((2, 4, 2), -5.0),
            order_logits=torch.zeros(2, 4, 4),
            out_masks=torch.zeros(2, 4, 10, 10),
        )
        # Query 2 scores highest under two labels, but query 0 comes first in reading order.
        outputs.pred_boxes[0, 0] = torch.tensor([0.25, 0.25, 0.5, 0.5])
        outputs.logits[0, 2] = torch.tensor([5.0, 4.0])
        outputs.logits[0, 0, 0] = 0.0
        outputs.out_masks[0, 0, 1:4, 2:5] = 1.0
        outputs.out_masks[0, 2, 4:9, 4:9] = 1.0

        for image_processing_class in self.image_processing_classes.values():
            image_processor = image_processing_class(**self.image_processor_dict)
            page, empty = image_processor.post_process_object_detection(outputs, target_sizes=[(40, 40), (40, 40)])
            self.assertEqual(page["order_seq"].tolist(), [0, 2, 2])
            self.assertEqual(page["labels"][0].item(), 0)
            self.assertCountEqual(page["labels"][1:].tolist(), [0, 1])
            self.assertEqual(page["boxes"].tolist(), [[0, 0, 20, 20], [0, 0, 40, 40], [0, 0, 40, 40]])
            self.assertEqual(page["scores"][0].item(), 0.5)
            self.assertEqual([p.min(axis=0).tolist() for p in page["polygon_points"]], [[8, 4], [16, 16], [16, 16]])
            np.testing.assert_array_equal(page["polygon_points"][1], page["polygon_points"][2])
            self.assertEqual(empty["polygon_points"], [])
            self.assertEqual(empty["boxes"].shape, (0, 4))

    def test_non_rgb_images_are_converted_to_rgb_by_default(self):
        """
        Non-RGB PIL images ("1", "P", "LA", "RGBA", "CMYK") are converted to RGB by default, as the Hub preprocessor
        configs leave `do_convert_rgb` unset. See https://github.com/huggingface/transformers/pull/51958
        """
        image = Image.fromarray(np.random.default_rng(0).integers(0, 256, (30, 20, 3), dtype=np.uint8))
        for image_processing_class in self.image_processing_classes.values():
            image_processor = image_processing_class(**self.image_processor_dict)
            for mode in ("1", "P", "LA", "RGBA", "CMYK"):
                converted = image.convert(mode)
                torch.testing.assert_close(
                    image_processor(converted, return_tensors="pt").pixel_values,
                    image_processor(converted.convert("RGB"), return_tensors="pt").pixel_values,
                )
