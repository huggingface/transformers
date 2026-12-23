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

import numpy as np

from transformers import is_torch_available, is_vision_available
from transformers.testing_utils import require_scipy, require_torch, require_vision

from ...test_image_processing_common import ImageProcessingTester, ImageProcessingTestMixin


if is_torch_available():
    import torch

    from transformers.models.pp_doclayout_v4.modeling_pp_doclayout_v4 import PPDocLayoutV4ForObjectDetectionOutput

if is_vision_available():
    from PIL import Image


class PPDocLayoutV4ImageProcessingTester(ImageProcessingTester):
    def __init__(self, **kwargs):
        kwargs.setdefault("size", {"height": 40, "width": 40})
        kwargs.setdefault("do_resize", True)
        kwargs.setdefault("do_normalize", True)
        kwargs.setdefault("image_mean", [0.0, 0.0, 0.0])
        kwargs.setdefault("image_std", [1.0, 1.0, 1.0])
        super().__init__(**kwargs)


# `[center_x, center_y, dx1, dy1, ..., dx4, dy4]`, offsets are shifted by +0.5
_DUMMY_QUAD = [0.5, 0.5, 0.4, 0.4, 0.6, 0.4, 0.6, 0.6, 0.4, 0.6]


def _dummy_logits(scores_per_query, num_labels=25):
    """
    Builds class logits that make the flattened `query x class` top-k select one distinct query per entry.

    `post_process_object_detection` runs `topk` over `num_queries * num_labels` scores and keeps `num_queries` of
    them, so a query is only represented in the output if one of its class logits makes it into that top-k. Giving
    every query exactly one dominant class, with all the others far below, is what keeps the selected queries
    distinct -- uniform logits would return the same query under `num_queries` different labels instead.
    """
    num_queries = len(scores_per_query)
    logits = torch.full((1, num_queries, num_labels), -10.0)
    for query, score in enumerate(scores_per_query):
        logits[:, query, query % num_labels] = score
    return logits


def _dummy_outputs(num_queries=8, num_labels=25):
    """
    Builds model-shaped outputs whose reading order is the single chain `0 -> 1 -> ... -> num_queries - 1`.

    The confidences run the other way, so the top-k returns the queries in reverse reading order and the decode has
    to permute them back. A post-processor that ignored the order heads would come out backwards.
    """
    successor = torch.full((1, num_queries, num_queries), -10.0)
    for i in range(num_queries - 1):
        successor[:, i, i + 1] = 5.0
    relative = torch.triu(torch.full((num_queries, num_queries), 5.0), diagonal=1)
    relative = (relative - relative.T).unsqueeze(0).contiguous()
    quad = torch.tensor(_DUMMY_QUAD)
    return PPDocLayoutV4ForObjectDetectionOutput(
        logits=_dummy_logits([1.0 + query for query in range(num_queries)], num_labels=num_labels),
        pred_boxes=quad.expand(1, num_queries, 10).contiguous(),
        relative_order_logits=relative,
        successor_order_logits=successor,
    )


@require_scipy
@require_torch
@require_vision
class PPDocLayoutV4ImageProcessingTest(ImageProcessingTestMixin, unittest.TestCase):
    image_processor_tester_class = PPDocLayoutV4ImageProcessingTester

    def test_post_process_page_geometry(self):
        for image_processing_class in self.image_processing_classes.values():
            processor = image_processing_class()
            outputs = _dummy_outputs()
            outputs.warp_params = torch.tensor([[90.0, 0.9, 10.0, 0.2, -0.3]])
            for threshold in (0.5, 1.0):
                result = processor.post_process_object_detection(
                    outputs, threshold=threshold, target_sizes=[(200, 400)]
                )[0]
                torch.testing.assert_close(result["warp_params"], outputs.warp_params[0])
            outputs.warp_params = None
            result = processor.post_process_object_detection(outputs, target_sizes=[(200, 400)])[0]
            self.assertNotIn("warp_params", result)

    @unittest.skip(
        reason="PPDocLayoutV4 uses antialias=False which is not supported for 4-channel images consistently"
    )
    def test_call_numpy_4_channels(self):
        pass

    def test_post_process_quad_and_boxes(self):
        outputs = _dummy_outputs()
        for image_processing_class in self.image_processing_classes.values():
            image_processor = image_processing_class(**self.image_processor_dict)
            result = image_processor.post_process_object_detection(outputs, threshold=0.0, target_sizes=[(200, 100)])[
                0
            ]

            self.assertEqual(result["polygon_points"].shape[-2:], torch.Size((4, 2)))
            # The quad is a centered rectangle spanning 20% of each side, scaled by (width, height).
            torch.testing.assert_close(
                result["polygon_points"][0],
                torch.tensor([[40.0, 80.0], [60.0, 80.0], [60.0, 120.0], [40.0, 120.0]]),
            )
            # `boxes` is the axis aligned rect enclosing the quad, in (x1, y1, x2, y2) order.
            torch.testing.assert_close(result["boxes"][0], torch.tensor([40.0, 80.0, 60.0, 120.0]))

    def test_post_process_reading_order_is_sorted(self):
        num_queries = 8
        outputs = _dummy_outputs(num_queries=num_queries)
        for image_processing_class in self.image_processing_classes.values():
            image_processor = image_processing_class(**self.image_processor_dict)
            result = image_processor.post_process_object_detection(outputs, threshold=0.0, target_sizes=[(200, 100)])[
                0
            ]

            self.assertEqual(len(result["order_seq"]), num_queries)
            self.assertEqual(result["order_seq"].tolist(), list(range(num_queries)))
            # Query `q` carries label `q` and is read at rank `q`, so the labels come back in ascending order even
            # though the top-k handed them over sorted by descending confidence.
            self.assertEqual(result["labels"].tolist(), list(range(num_queries)))
            scores = result["scores"]
            self.assertTrue(bool((scores[1:] > scores[:-1]).all()))

    def test_post_process_reading_order_breaks_cycles(self):
        """Each cyclic component loses its weakest edge; relative order ranks disconnected components."""
        for num_queries, cycles in ((4, ((0, 1, 2),)), (6, ((0, 1, 2), (3, 4, 5)))):
            with self.subTest(num_queries=num_queries):
                outputs = _dummy_outputs(num_queries=num_queries)
                successor = torch.full((1, num_queries, num_queries), -10.0)
                for first, second, third in cycles:
                    successor[:, first, second] = 5.0
                    successor[:, second, third] = 4.0
                    successor[:, third, first] = 0.5
                outputs.successor_order_logits = successor
                for image_processing_class in self.image_processing_classes.values():
                    image_processor = image_processing_class(**self.image_processor_dict)
                    result = image_processor.post_process_object_detection(
                        outputs, threshold=0.0, target_sizes=[(200, 100)]
                    )[0]
                    self.assertEqual(result["order_seq"].tolist(), list(range(num_queries)))
                    self.assertEqual(result["labels"].tolist(), list(range(num_queries)))

    def test_post_process_repeated_query_keeps_single_rank(self):
        """The top-k is over `query x class`, so one query can be kept under several labels with one shared rank."""
        num_queries = 4
        logits = torch.full((1, num_queries, 25), -10.0)
        # Query 1 is confident under two labels, so it takes two of the four top-k slots and query 3 takes none.
        logits[:, 0, 0], logits[:, 1, 1], logits[:, 1, 2], logits[:, 2, 3] = 6.0, 5.0, 4.9, 3.0
        successor = torch.full((1, num_queries, num_queries), -10.0)
        successor[:, 0, 1] = 5.0
        successor[:, 1, 2] = 5.0
        relative = torch.triu(torch.full((num_queries, num_queries), 5.0), diagonal=1)
        relative = (relative - relative.T).unsqueeze(0).contiguous()
        outputs = PPDocLayoutV4ForObjectDetectionOutput(
            logits=logits,
            pred_boxes=torch.tensor(_DUMMY_QUAD).expand(1, num_queries, 10).contiguous(),
            relative_order_logits=relative,
            successor_order_logits=successor,
        )

        for image_processing_class in self.image_processing_classes.values():
            image_processor = image_processing_class(**self.image_processor_dict)
            result = image_processor.post_process_object_detection(outputs, threshold=0.0, target_sizes=[(200, 100)])[
                0
            ]

            self.assertEqual(len(result["scores"]), num_queries)
            # Ranks are per query, not per kept detection, so query 1's two labels share rank 1.
            self.assertEqual(result["order_seq"].tolist(), [0, 1, 1, 2])
            self.assertEqual(result["labels"].tolist(), [0, 1, 2, 3])

    def test_post_process_without_detections(self):
        outputs = _dummy_outputs(num_queries=8)
        for image_processing_class in self.image_processing_classes.values():
            image_processor = image_processing_class(**self.image_processor_dict)
            result = image_processor.post_process_object_detection(outputs, threshold=1.0, target_sizes=[(200, 100)])[
                0
            ]

            self.assertEqual(result["scores"].shape, torch.Size((0,)))
            self.assertEqual(result["boxes"].shape, torch.Size((0, 4)))
            self.assertEqual(result["polygon_points"].shape, torch.Size((0, 4, 2)))
            self.assertEqual(result["order_seq"].shape, torch.Size((0,)))

    def test_resize_runs_in_float_and_clips_overshoot(self):
        """Bicubic resizing must clip ringing in the input range without quantizing rescaled pixels."""
        image = torch.zeros(3, 64, 64, dtype=torch.float32)
        image[:, :, 30:34] = 255
        for image_processing_class in self.image_processing_classes.values():
            image_processor = image_processing_class(**self.image_processor_dict)
            reference = image_processor(images=image, return_tensors="pt")["pixel_values"]
            # Resizing in uint8 would quantize to multiples of 1/255.
            self.assertGreater((reference * 255 - (reference * 255).round()).abs().max().item(), 1e-3)
            cases = (
                (image, True, 1.0),
                (image.float() / 255, False, 1.0),
                (image.float(), False, 255.0),
            )
            for pixels, do_rescale, upper_bound in cases:
                with self.subTest(dtype=pixels.dtype, do_rescale=do_rescale, upper_bound=upper_bound):
                    result = image_processor(images=pixels, do_rescale=do_rescale, return_tensors="pt")["pixel_values"]
                    self.assertEqual(result.dtype, torch.float32)
                    self.assertGreaterEqual(result.min().item(), 0.0)
                    self.assertLessEqual(result.max().item(), upper_bound)
                    torch.testing.assert_close(result / upper_bound, reference, rtol=0, atol=1e-6)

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
