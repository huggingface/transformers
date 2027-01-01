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

from transformers.image_utils import OPENAI_CLIP_MEAN, OPENAI_CLIP_STD
from transformers.testing_utils import require_torch, require_vision
from transformers.utils import is_torchvision_available, is_vision_available

from ...test_video_processing_common import VideoProcessingTestMixin, prepare_video_inputs


if is_vision_available():
    from PIL import Image

if is_vision_available() and is_torchvision_available():
    from transformers import MistralContrastiveVideoProcessor


class MistralContrastiveVideoProcessingTester:
    def __init__(
        self,
        parent,
        batch_size=5,
        num_frames=8,
        num_channels=3,
        min_resolution=30,
        max_resolution=80,
        size=None,
        patch_size=4,
        spatial_merge_size=2,
        do_sample_frames=False,
    ):
        self.parent = parent
        self.batch_size = batch_size
        self.num_frames = num_frames
        self.num_channels = num_channels
        self.min_resolution = min_resolution
        self.max_resolution = max_resolution
        self.size = size if size is not None else {"longest_edge": 32}
        self.patch_size = patch_size
        self.spatial_merge_size = spatial_merge_size
        self.do_sample_frames = do_sample_frames

    def prepare_video_processor_dict(self):
        return {
            "do_resize": True,
            "size": self.size,
            "patch_size": self.patch_size,
            "spatial_merge_size": self.spatial_merge_size,
            "do_normalize": True,
            "image_mean": OPENAI_CLIP_MEAN,
            "image_std": OPENAI_CLIP_STD,
            "do_convert_rgb": True,
            "do_sample_frames": self.do_sample_frames,
        }

    def expected_output_video_shape(self, videos):
        # All the test videos share one resolution (see `prepare_video_inputs`)
        video = videos[0]
        if isinstance(video, list):
            frame = video[0]
            height, width = (frame.height, frame.width) if isinstance(frame, Image.Image) else frame.shape[:2]
        elif video.shape[-1] in (1, 3, 4):
            height, width = video.shape[-3:-1]
        else:
            height, width = video.shape[-2:]
        grid_unit = self.patch_size * self.spatial_merge_size
        scale = self.size["longest_edge"] / max(height, width)
        height = -(-max(round(height * scale), 1) // grid_unit) * grid_unit
        width = -(-max(round(width * scale), 1) // grid_unit) * grid_unit
        return self.num_frames, self.num_channels, height, width

    def prepare_video_inputs(self, equal_resolution=False, return_tensors="pil"):
        # Videos of different sizes are returned as a list, so the common tests use one resolution
        return prepare_video_inputs(
            batch_size=self.batch_size,
            num_frames=self.num_frames,
            num_channels=self.num_channels,
            min_resolution=self.min_resolution,
            max_resolution=self.max_resolution,
            equal_resolution=True,
            return_tensors=return_tensors,
        )


@require_torch
@require_vision
class MistralContrastiveVideoProcessingTest(VideoProcessingTestMixin, unittest.TestCase):
    fast_video_processing_class = MistralContrastiveVideoProcessor if is_torchvision_available() else None

    def setUp(self):
        super().setUp()
        self.video_processor_tester = MistralContrastiveVideoProcessingTester(self)

    @property
    def video_processor_dict(self):
        return self.video_processor_tester.prepare_video_processor_dict()

    def test_video_processor_from_dict_with_kwargs(self):
        video_processor = self.fast_video_processing_class.from_dict(self.video_processor_dict)
        self.assertEqual(video_processor.size, {"longest_edge": 32})

        # An int size gives a square size
        video_processor = self.fast_video_processing_class.from_dict(self.video_processor_dict, size=42)
        self.assertEqual((video_processor.size.height, video_processor.size.width), (42, 42))

    def test_videos_of_different_sizes(self):
        video_processor = self.fast_video_processing_class(**self.video_processor_dict)
        videos = [np.zeros((4, 30, 60, 3), dtype=np.uint8), np.zeros((4, 60, 30, 3), dtype=np.uint8)]
        outputs = video_processor(videos, return_tensors="pt")
        self.assertEqual(tuple(outputs.pixel_values_videos.shape), (2, 4, 3, 32, 32))
        self.assertEqual(outputs.video_sizes.tolist(), [[16, 32], [32, 16]])
        # Without padding, the videos are returned at their own size
        outputs = video_processor(videos, do_pad=False)
        self.assertEqual(
            [tuple(video.shape) for video in outputs.pixel_values_videos], [(4, 3, 16, 32), (4, 3, 32, 16)]
        )
        with self.assertRaises(ValueError):
            video_processor([videos[0], videos[1][:2]], return_tensors="pt")
