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

from transformers.image_utils import IMAGENET_STANDARD_MEAN, IMAGENET_STANDARD_STD
from transformers.testing_utils import require_torch, require_torchvision, require_vision
from transformers.utils import is_torchvision_available, is_vision_available
from transformers.video_utils import VideoMetadata

from ...test_video_processing_common import VideoProcessingTestMixin, prepare_video_inputs


if is_vision_available() and is_torchvision_available():
    from transformers import Molmo3VideoProcessor


class Molmo3VideoProcessingTester:
    def __init__(
        self,
        parent,
        batch_size=5,
        num_frames=8,
        num_channels=3,
        min_resolution=32,
        max_resolution=80,
        size=None,
        patch_size=14,
    ):
        self.parent = parent
        self.batch_size = batch_size
        self.num_frames = num_frames
        self.num_channels = num_channels
        self.min_resolution = min_resolution
        self.max_resolution = max_resolution
        self.size = size if size is not None else {"height": 378, "width": 378}
        self.patch_size = patch_size

    def prepare_video_processor_dict(self):
        return {
            "size": self.size,
            "image_mean": IMAGENET_STANDARD_MEAN,
            "image_std": IMAGENET_STANDARD_STD,
            "patch_size": self.patch_size,
            "do_sample_frames": False,
        }

    def expected_output_video_shape(self, videos):
        # Every frame is resized to `size` and patchified, and the frames of all videos are concatenated
        num_patches = (self.size["height"] // self.patch_size) * (self.size["width"] // self.patch_size)
        return [len(videos) * self.num_frames, num_patches, self.num_channels * self.patch_size**2]

    def prepare_video_inputs(self, equal_resolution=False, return_tensors="pil"):
        return prepare_video_inputs(
            self.batch_size,
            self.num_frames,
            self.num_channels,
            self.min_resolution,
            self.max_resolution,
            equal_resolution=equal_resolution,
            return_tensors=return_tensors,
        )


@require_torch
@require_vision
@require_torchvision
class Molmo3VideoProcessingTest(VideoProcessingTestMixin, unittest.TestCase):
    fast_video_processing_class = (
        Molmo3VideoProcessor if (is_vision_available() and is_torchvision_available()) else None
    )
    video_processing_class = Molmo3VideoProcessor if (is_vision_available() and is_torchvision_available()) else None

    def setUp(self):
        super().setUp()
        self.video_processor_tester = Molmo3VideoProcessingTester(self)

    @property
    def video_processor_dict(self):
        return self.video_processor_tester.prepare_video_processor_dict()

    def assert_expected_videos_shape(self, encoded_videos, expected_output_video_shape, num_videos):
        self.assertEqual(list(encoded_videos.shape), expected_output_video_shape)

    def test_video_processor_from_dict_with_kwargs(self):
        video_processor = self.fast_video_processing_class.from_dict(self.video_processor_dict)
        self.assertEqual(video_processor.size, {"height": 378, "width": 378})

        video_processor = self.fast_video_processing_class.from_dict(
            self.video_processor_dict, size={"height": 252, "width": 252}
        )
        self.assertEqual(video_processor.size, {"height": 252, "width": 252})

    def test_sample_frames(self):
        # Difference from Molmo2: evenly spaced frames from the first one, without adding the last frame
        metadata = VideoMetadata(total_num_frames=243, fps=25.0)
        for video_processing_class in self.video_processor_list:
            video_processing = video_processing_class(**self.video_processor_dict)
            # `max_fps=2` caps a 9.72s video at 19 frames
            expected = [0, 12, 25, 38, 51, 63, 76, 89, 102, 115, 127, 140, 153, 166, 179, 191, 204, 217, 230]
            self.assertEqual(video_processing.sample_frames(metadata, num_frames=384).tolist(), expected)
            expected = [0, 30, 60, 91, 121, 151, 182, 212]
            self.assertEqual(video_processing.sample_frames(metadata, num_frames=8).tolist(), expected)

    @unittest.skip(
        reason="The frames of all videos are concatenated along the first axis, not stacked per video. "
        "`video_sampling_expectations` in the processor tests covers the number of sampled frames."
    )
    def test_call_sample_frames(self):
        pass

    @unittest.skip(reason="Molmo3VideoProcessor always converts to RGB, 4-channel videos are not supported.")
    def test_call_numpy_4_channels(self):
        pass

    @unittest.skip(
        reason="As in Molmo2, frames are resized without antialiasing to match the reference processor, and under "
        "inductor the bilinear kernel rounds a few pixels to the neighboring uint8 value, which exceeds the test's "
        "tolerance."
    )
    def test_can_compile_fast_video_processor(self):
        pass
