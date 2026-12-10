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

from transformers import LlavaOnevision2Processor
from transformers.testing_utils import require_torch, require_torchvision, require_vision

from ...test_processing_common import ProcessorTesterMixin


@require_torch
@require_torchvision
@require_vision
class LlavaOnevision2ProcessorTest(ProcessorTesterMixin, unittest.TestCase):
    processor_class = LlavaOnevision2Processor
    model_id = "lmms-lab-encoder/LLaVA-OneVision-2-8B-Instruct"
    videos_text_kwargs_max_length = 256
    videos_unstructured_max_length = 256

    @property
    def video_sampling_expectations(self):
        patches_per_frame = 18 * 22
        return [
            {"num_frames": 3, "fps": None, "expected_dim": 0, "output_length": 3 * patches_per_frame},
            {"num_frames": None, "fps": 10, "expected_dim": 0, "output_length": 3 * patches_per_frame},
            {"do_sample_frames": False, "fps": 10, "expected_dim": 0, "output_length": 11 * patches_per_frame},
            {"do_sample_frames": False, "expected_dim": 0, "output_length": 11 * patches_per_frame},
            {"expected_dim": 0, "output_length": 8 * patches_per_frame},
        ]

    def setUp(self):
        super().setUp()
        self.image = np.zeros((56, 56, 3), dtype=np.uint8)
        self.image_prompt = f"<|vision_start|>{self.image_token}<|vision_end|>Describe."

    def test_subprocessor_defaults_2_videos(self):
        processor = self.get_processor()
        videos = self._prepare_modality_input("videos")
        for return_tensors in ("np", "pt"):
            with self.subTest(return_tensors=return_tensors):
                kwargs = {"do_sample_frames": False, "return_tensors": return_tensors}
                video_inputs = processor.video_processor(videos, **kwargs)
                inputs = processor(videos=videos, videos_kwargs=kwargs)

                np.testing.assert_array_equal(inputs["pixel_values_videos"], video_inputs["pixel_values_videos"])
                np.testing.assert_array_equal(inputs["patch_positions_videos"], video_inputs["patch_positions"])
                video_grid = video_inputs["video_grid_thw"]
                self.assertIsInstance(inputs["video_grid_thw"], type(video_grid))
                np.testing.assert_array_equal(inputs["video_grid_thw"], video_grid)
                self.assertNotIn("num_chunks_per_video", inputs)

    def test_image_tokens_match_patches(self):
        processor = self.get_processor()
        outputs = processor(images=self.image, text=self.image_prompt, return_tensors="pt")
        self.assertEqual(outputs["pixel_values"].shape, (16, 588))
        self.assertEqual((outputs["input_ids"] == processor.image_token_id).sum(), 4)
        self.assertNotIn("patch_positions", outputs)

    def test_multiple_images(self):
        processor = self.get_processor()
        outputs = processor(images=[self.image, self.image], text=self.image_prompt * 2, return_tensors="pt")
        self.assertEqual(outputs["image_grid_thw"].shape, (2, 3))
        self.assertEqual((outputs["input_ids"] == processor.image_token_id).sum(), 8)

    def test_images_without_text(self):
        outputs = self.get_processor()(images=self.image, return_tensors="pt")
        self.assertEqual(outputs["pixel_values"].shape, (16, 588))
        self.assertNotIn("input_ids", outputs)

    def test_image_merge_size_override(self):
        processor = self.get_processor()
        outputs = processor(
            images=self.image, text=self.image_prompt, images_kwargs={"merge_size": 1}, return_tensors="np"
        )
        self.assertEqual((outputs["input_ids"] == processor.image_token_id).sum(), len(outputs["pixel_values"]))

    def test_truncated_visual_tokens(self):
        processor = self.get_processor()
        with self.assertRaises(ValueError):
            processor(images=self.image, text=self.image_prompt, truncation=True, max_length=2)

    def test_batch_with_unequal_visual_counts(self):
        outputs = self.get_processor()(
            images=[self.image] * 3, text=[self.image_prompt, self.image_prompt * 2], padding=True, return_tensors="pt"
        )
        self.assertEqual(outputs["input_ids"].shape[0], 2)
        self.assertEqual(outputs["image_grid_thw"].shape[0], 3)

    def test_visual_input_count_validation(self):
        processor = self.get_processor()
        with self.assertRaises((ValueError, StopIteration)):
            processor(images=[self.image] * 2, text=self.image_prompt)
        with self.assertRaises((ValueError, StopIteration)):
            processor(images=self.image, text=self.image_prompt * 2)
