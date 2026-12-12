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

import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from transformers import LlavaOnevision2VideoProcessor
from transformers.image_utils import PILImageResampling
from transformers.testing_utils import require_torch, require_torchvision, require_vision
from transformers.video_utils import VideoMetadata

from ...test_video_processing_common import VideoProcessingTestMixin, prepare_video, prepare_video_inputs


class LlavaOnevision2VideoProcessingTester:
    batch_size = 3
    num_frames = 6
    num_channels = 3

    def prepare_video_inputs(self, equal_resolution=False, return_tensors="pil"):
        return prepare_video_inputs(
            batch_size=self.batch_size,
            num_frames=self.num_frames,
            num_channels=self.num_channels,
            min_resolution=8,
            max_resolution=10,
            equal_resolution=equal_resolution,
            return_tensors=return_tensors,
        )

    def expected_output_video_shape(self, videos):
        # The 8- and 9-pixel inputs both resize to 8 pixels, or four patches per side.
        return (sum(map(len, videos)) * 4**2, self.num_channels * 2**2)


@require_torch
@require_torchvision
@require_vision
class LlavaOnevision2VideoProcessorTest(VideoProcessingTestMixin, unittest.TestCase):
    fast_video_processing_class = LlavaOnevision2VideoProcessor
    video_processor_dict = {
        "patch_size": 2,
        "size": {"shortest_edge": 16, "longest_edge": 64},
        "do_sample_frames": False,
    }

    def setUp(self):
        super().setUp()
        self.video_processor_tester = LlavaOnevision2VideoProcessingTester()
        self.processor = self.fast_video_processing_class(**self.video_processor_dict)

    def assert_expected_videos_shape(self, encoded_videos, expected_output_video_shape, num_videos):
        self.assertEqual(tuple(encoded_videos.shape), expected_output_video_shape)

    def test_call_numpy_4_channels(self):
        self.skipTest("The shared four-channel test expects a batch axis, but OV2 returns flattened patches.")

    def test_video_processor_from_dict_with_kwargs(self):
        size = {"shortest_edge": 64, "longest_edge": 256}
        processor = self.fast_video_processing_class.from_dict(self.video_processor_dict, size=size)
        self.assertEqual(processor.size, size)

    def test_call_sample_frames(self):
        video = prepare_video(32, 3, width=8, height=8, return_tensors="np")
        outputs = self.processor(
            video,
            video_metadata={"total_num_frames": 32, "fps": 8},
            do_sample_frames=True,
            num_frames=4,
            return_tensors="pt",
        )
        self.assertEqual(outputs["video_grid_thw"].tolist(), [[1, 4, 4]] * 4)
        self.assertEqual(outputs["num_chunks_per_video"].tolist(), [4])
        self.assertEqual(outputs["patch_positions"][:, 0].unique_consecutive().tolist(), [0, 10, 21, 31])
        self.assertEqual(outputs["frame_timestamps"][0], [0, 1.25, 2.625, 3.875])

    def test_duration_sampling(self):
        for duration, expected in ((5, 8), (20, 16), (40, 32)):
            indices = self.processor.sample_frames(VideoMetadata(total_num_frames=duration * 8, fps=8), max_frames=32)
            self.assertEqual(len(indices), expected)
        with self.assertRaises(ValueError):
            self.processor.sample_frames(VideoMetadata(total_num_frames=32, fps=8), num_frames=4, fps=2)

    def test_call_does_not_mutate_defaults(self):
        video = prepare_video(8, 3, width=8, height=8, return_tensors="np")
        self.processor(video, do_sample_frames=True, num_frames=2)
        self.assertIsNone(self.processor.num_frames)
        self.assertEqual(self.processor(video)["num_chunks_per_video"].tolist(), [8])

    def test_invalid_backend(self):
        with self.assertRaises(ValueError):
            self.processor(prepare_video(2, 3, width=8, height=8, return_tensors="np"), video_backend="invalid")

    def test_codec_windows_preserve_source_positions(self):
        def run_preinfer(path, directory, **kwargs):
            num_canvases, fps = {"a.mp4": (5, 30.0), "b.mp4": (3, 25.0)}[path]
            directory = Path(directory)
            prepare_video(1, 3, width=8, height=8)[0].save(directory / "canvas.png")
            source = np.zeros((num_canvases, 16, 3), dtype=np.int64)
            source[:, :, 0] = 2 * np.arange(num_canvases)[:, None]
            np.save(directory / "src_patch_position.npy", source)
            meta_path = directory / "meta.json"
            meta_path.write_text(json.dumps({"total_frames": 20, "fps": fps, "orig_hw": [12, 16]}))
            return SimpleNamespace(canvas_files=["canvas.png"] * num_canvases, meta_path=meta_path)

        codec = SimpleNamespace(run_preinfer=run_preinfer)
        with (
            patch.dict("sys.modules", {"codec_video_prep": codec}),
            patch(
                "transformers.models.llava_onevision2.video_processing_llava_onevision2.shutil.which",
                return_value="ffmpeg",
            ),
            patch.object(self.processor, "fetch_videos", wraps=self.processor.fetch_videos) as fetch_videos,
            patch.object(self.processor, "sample_frames", side_effect=AssertionError("Codec sampled twice")),
        ):
            output = self.processor(
                [[Path("a.mp4")], ["b.mp4"]], video_backend="codec", return_tensors="np", return_metadata=True
            )
        fetch_videos.assert_called_once()
        self.assertEqual(fetch_videos.call_args.kwargs["video_backend"], "codec")
        self.assertEqual(output.video_grid_thw.tolist(), [[4, 4, 4], [1, 4, 4], [3, 4, 4]])
        self.assertEqual(output.num_chunks_per_video.tolist(), [2, 1])
        np.testing.assert_array_equal(output.patch_positions[::16, 0], [0, 2, 4, 6, 8, 0, 2, 4])
        self.assertEqual(output.frame_timestamps, [30.0, 25.0])
        first, second = output.video_metadata
        self.assertFalse(hasattr(first, "_codec_source_positions"))
        self.assertEqual((first.total_num_frames, first.height, first.width), (20, 12, 16))
        self.assertEqual(first.video_backend, "codec")
        self.assertEqual(first.timestamps, [index / 30.0 for index in (0, 2, 4, 6, 8)])
        self.assertEqual(second.timestamps, [index / 25.0 for index in (0, 2, 4)])

    def test_conflicting_video_geometry(self):
        video = prepare_video(2, 3, width=8, height=8, return_tensors="np")
        for name, value in (("patch_size", 4), ("merge_size", 1), ("temporal_patch_size", 2)):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, f"{name} must match"):
                self.processor(video, **{name: value})

    def test_patch_dtype_without_rescale_or_normalize(self):
        video = prepare_video(2, 3, width=8, height=8, return_tensors="np")
        outputs = self.processor(video, do_rescale=False, do_normalize=False, return_tensors="np")
        self.assertEqual(outputs.pixel_values_videos.dtype, np.float32)

    def test_invalid_sampling_arguments(self):
        metadata = VideoMetadata(total_num_frames=32, fps=8)
        for name in ("num_frames", "fps", "max_frames"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, f"{name} must be positive"):
                self.processor.sample_frames(metadata, **{name: 0})

    def test_resample_override(self):
        video = np.arange(2 * 12 * 12 * 3, dtype=np.uint8).reshape(2, 12, 12, 3)
        bicubic = self.processor(video, do_sample_frames=False, return_tensors="np")
        nearest = self.processor(
            video, do_sample_frames=False, resample=PILImageResampling.NEAREST, return_tensors="np"
        )
        np.testing.assert_array_equal(bicubic["patch_positions"], nearest["patch_positions"])
        self.assertFalse(np.allclose(bicubic["pixel_values_videos"], nearest["pixel_values_videos"]))
