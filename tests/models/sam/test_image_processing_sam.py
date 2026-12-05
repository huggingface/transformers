# Copyright 2025 HuggingFace Inc.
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

from transformers.file_utils import is_torch_available
from transformers.testing_utils import require_torch, require_vision

from ...test_image_processing_common import ImageProcessingTester, ImageProcessingTestMixin


if is_torch_available():
    import torch


class SamImageProcessingTester(ImageProcessingTester):
    def __init__(self, **kwargs):
        # Image processor init kwargs
        kwargs.setdefault("size", {"longest_edge": 20})
        kwargs.setdefault("pad_size", {"height": 20, "width": 20})
        kwargs.setdefault("mask_size", {"longest_edge": 12})
        kwargs.setdefault("mask_pad_size", {"height": 12, "width": 12})

        super().__init__(**kwargs)

    def expected_output_image_shape(self, images):
        return self.num_channels, self.pad_size["height"], self.pad_size["width"]


@require_torch
@require_vision
class SamImageProcessingTest(ImageProcessingTestMixin, unittest.TestCase):
    image_processor_tester_class = SamImageProcessingTester

    def test_call_segmentation_maps(self):
        for image_processing_class in self.image_processing_classes.values():
            # Initialize image_processor
            image_processor = image_processing_class(**self.image_processor_dict)
            # create random PyTorch tensors
            image_inputs = self.image_processor_tester.prepare_image_inputs(equal_resolution=False, torchify=True)
            maps = []
            for image in image_inputs:
                self.assertIsInstance(image, torch.Tensor)
                maps.append(torch.zeros(image.shape[-2:]).long())

            # Test not batched input
            encoding = image_processor(image_inputs[0], maps[0], return_tensors="pt")
            self.assertEqual(
                encoding["pixel_values"].shape,
                (
                    1,
                    self.image_processor_tester.num_channels,
                    self.image_processor_tester.pad_size["height"],
                    self.image_processor_tester.pad_size["width"],
                ),
            )
            self.assertEqual(
                encoding["labels"].shape,
                (
                    1,
                    self.image_processor_tester.mask_pad_size["height"],
                    self.image_processor_tester.mask_pad_size["width"],
                ),
            )
            self.assertEqual(encoding["labels"].dtype, torch.long)
            self.assertTrue(encoding["labels"].min().item() >= 0)
            self.assertTrue(encoding["labels"].max().item() <= 255)

            # Test batched
            encoding = image_processor(image_inputs, maps, return_tensors="pt")
            self.assertEqual(
                encoding["pixel_values"].shape,
                (
                    self.image_processor_tester.batch_size,
                    self.image_processor_tester.num_channels,
                    self.image_processor_tester.pad_size["height"],
                    self.image_processor_tester.pad_size["width"],
                ),
            )
            self.assertEqual(
                encoding["labels"].shape,
                (
                    self.image_processor_tester.batch_size,
                    self.image_processor_tester.mask_pad_size["height"],
                    self.image_processor_tester.mask_pad_size["width"],
                ),
            )
            self.assertEqual(encoding["labels"].dtype, torch.long)
            self.assertTrue(encoding["labels"].min().item() >= 0)
            self.assertTrue(encoding["labels"].max().item() <= 255)

            # Test not batched input (PIL images)
            image, segmentation_map = self.image_processor_tester.prepare_semantic_segmentation_inputs_ade20k()

            encoding = image_processor(image, segmentation_map, return_tensors="pt")
            self.assertEqual(
                encoding["pixel_values"].shape,
                (
                    1,
                    self.image_processor_tester.num_channels,
                    self.image_processor_tester.pad_size["height"],
                    self.image_processor_tester.pad_size["width"],
                ),
            )
            self.assertEqual(
                encoding["labels"].shape,
                (
                    1,
                    self.image_processor_tester.mask_pad_size["height"],
                    self.image_processor_tester.mask_pad_size["width"],
                ),
            )
            self.assertEqual(encoding["labels"].dtype, torch.long)
            self.assertTrue(encoding["labels"].min().item() >= 0)
            self.assertTrue(encoding["labels"].max().item() <= 255)

            # Test batched input (PIL images)
            images, segmentation_maps = self.image_processor_tester.prepare_semantic_segmentation_inputs_ade20k(
                batched=True
            )

            encoding = image_processor(images, segmentation_maps, return_tensors="pt")
            self.assertEqual(
                encoding["pixel_values"].shape,
                (
                    2,
                    self.image_processor_tester.num_channels,
                    self.image_processor_tester.pad_size["height"],
                    self.image_processor_tester.pad_size["width"],
                ),
            )
            self.assertEqual(
                encoding["labels"].shape,
                (
                    2,
                    self.image_processor_tester.mask_pad_size["height"],
                    self.image_processor_tester.mask_pad_size["width"],
                ),
            )
            self.assertEqual(encoding["labels"].dtype, torch.long)
            self.assertTrue(encoding["labels"].min().item() >= 0)
            self.assertTrue(encoding["labels"].max().item() <= 255)

    def test_post_process_mask_generation_half_precision(self):
        rle_masks = [{"size": [2, 2], "counts": [0, 4]}, {"size": [2, 2], "counts": [0, 4]}]
        boxes = torch.tensor([[0, 0, 2, 2], [0, 0, 2, 2]])

        for image_processing_class in self.image_processing_classes.values():
            image_processor = image_processing_class(**self.image_processor_dict)
            for dtype in (torch.float16, torch.bfloat16):
                scores = torch.tensor([0.5, 0.75], dtype=dtype)

                _, kept_scores, _, _ = image_processor.post_process_for_mask_generation(rle_masks, scores, boxes, 0.7)

                torch.testing.assert_close(kept_scores, torch.tensor([0.75], dtype=dtype))

    def test_same_points_generated(self):
        image = torch.randint(256, (3, 100, 200), dtype=torch.uint8)

        for image_processing_class in self.image_processing_classes.values():
            image_processor = image_processing_class()

            _, points, crops, _ = image_processor.generate_crop_boxes(image, 1024, crop_n_layers=1, points_per_crop=4)

            for c, crop in enumerate(crops):
                _, crop_points, _, _ = image_processor.generate_crop_boxes(
                    crop, 1024, crop_n_layers=0, points_per_crop=4
                )
                torch.testing.assert_close(points[0, :, c], crop_points[0, :, 0])

    def test_backends_equivalence(self):
        """Override base class test to also compare segmentation labels."""
        if len(self.image_processing_classes) < 2:
            self.skipTest(reason="Skipping backends equivalence test as there are less than 2 backends")

        dummy_image, dummy_map = self.image_processor_tester.prepare_semantic_segmentation_inputs_ade20k()

        encodings = {}
        for backend_name, image_processing_class in self.image_processing_classes.items():
            image_processor = image_processing_class(**self.image_processor_dict)
            encodings[backend_name] = image_processor(dummy_image, segmentation_maps=dummy_map, return_tensors="pt")

        backend_names = list(encodings.keys())
        reference_backend = backend_names[0]
        for backend_name in backend_names[1:]:
            self._assert_tensors_equivalence(
                encodings[reference_backend].pixel_values, encodings[backend_name].pixel_values, atol=1e-1
            )
            self.assertLessEqual(
                torch.mean(
                    torch.abs(encodings[reference_backend].pixel_values - encodings[backend_name].pixel_values)
                ).item(),
                1e-3,
            )
            self._assert_tensors_equivalence(
                encodings[reference_backend].labels.float(), encodings[backend_name].labels.float(), atol=1e-1
            )

    def test_backends_equivalence_batched(self):
        """Override base class test to also compare segmentation labels."""
        if len(self.image_processing_classes) < 2:
            self.skipTest(reason="Skipping backends equivalence test as there are less than 2 backends")

        dummy_images, dummy_maps = self.image_processor_tester.prepare_semantic_segmentation_inputs_ade20k(
            batched=True
        )

        encodings = {}
        for backend_name, image_processing_class in self.image_processing_classes.items():
            image_processor = image_processing_class(**self.image_processor_dict)
            encodings[backend_name] = image_processor(dummy_images, segmentation_maps=dummy_maps, return_tensors="pt")

        backend_names = list(encodings.keys())
        reference_backend = backend_names[0]
        for backend_name in backend_names[1:]:
            self._assert_tensors_equivalence(
                encodings[reference_backend].pixel_values, encodings[backend_name].pixel_values, atol=1e-1
            )
            self.assertLessEqual(
                torch.mean(
                    torch.abs(encodings[reference_backend].pixel_values - encodings[backend_name].pixel_values)
                ).item(),
                1e-3,
            )
            self._assert_tensors_equivalence(
                encodings[reference_backend].labels.float(), encodings[backend_name].labels.float(), atol=1e-1
            )
