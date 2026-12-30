# Copyright 2026 The HuggingFace Team. All rights reserved.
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

from transformers import SpatialLMProcessor
from transformers.testing_utils import require_torch

from ...test_processing_common import ProcessorTesterMixin


@require_torch
class SpatialLMProcessorTest(ProcessorTesterMixin, unittest.TestCase):
    processor_class = SpatialLMProcessor
    model_id = "manycore-research/SpatialLM1.1-Qwen-0.5B"

    @unittest.skip("The chat template only supports messages whose content is a string")
    def test_apply_chat_template_tool_calls_no_content(self):
        pass

    def test_model_input_names(self):
        processor = self.get_processor()
        inputs = processor(text="<|point_pad|>", point_clouds=np.zeros((1, 6)))
        self.assertEqual(set(inputs), set(processor.model_input_names))

    def test_voxels(self):
        processor = SpatialLMProcessor(self.get_component("tokenizer"), voxel_size=0.5, num_bins=8)
        point_cloud = np.array(
            [
                [1.0, 2.0, 3.0, 0, 127.5, 255],
                [2.1, 2.0, 3.0, 255, 255, 255],
                [1.2, 2.3, 3.4, 255, 0, 0],  # same voxel as the first point
                [9.0, 2.0, 3.0, 0, 0, 0],  # outside of the grid
                [np.nan, 0.0, 0.0, 0, 0, 0],
            ]
        )
        with self.assertLogs("transformers.models.spatiallm.processing_spatiallm", level="WARNING"):
            inputs = processor(point_clouds=point_cloud)
        np.testing.assert_array_equal(inputs["point_coordinates"], [[[0, 0, 0], [2, 0, 0], [7, 0, 0]]])
        expected_values = [[[0, 0, 0, -1, 0, 1], [1.1, 0, 0, 1, 1, 1], [8, 0, 0, -1, -1, -1]]]
        np.testing.assert_allclose(inputs["point_values"], expected_values, rtol=1e-6, atol=1e-6)

        for empty_point_cloud in (point_cloud[:0], point_cloud[-1:]):
            with self.assertRaisesRegex(ValueError, "at least one point"):
                processor(point_clouds=empty_point_cloud)

    def test_point_tokens(self):
        """The point token is repeated for each voxel of 0.4 meters, and the point clouds of a batch are padded."""
        processor = self.get_processor()
        point_clouds = [np.zeros((3, 6)), np.zeros((1, 6))]
        point_clouds[0][:, 0] = [0.0, 0.1, 0.5]
        inputs = processor(text=["<|point_pad|>Detect walls."] * 2, point_clouds=point_clouds, return_tensors="pt")
        self.assertEqual((inputs["input_ids"] == processor.point_token_id).sum(1).tolist(), [2, 1])
        self.assertEqual(inputs["point_values"].shape, (2, 3, 6))
        self.assertEqual((inputs["point_coordinates"][..., 0] >= 0).sum(1).tolist(), [3, 1])

        for text, clouds in (
            ("<|point_pad|>", point_clouds),
            ("<|point_pad|>", None),
            ("<|point_pad|>" * 2, point_clouds),
        ):
            with self.assertRaisesRegex(ValueError, "There must be one"):
                processor(text=text, point_clouds=clouds)

    def test_assistant_mask(self):
        """The mask must not be shifted by the expansion of the point token."""
        processor = self.get_processor()
        inputs = processor.apply_chat_template(
            [{"role": "user", "content": "<|point_pad|>Detect walls.\n"}, {"role": "assistant", "content": "wall_0"}],
            chat_template="{{ messages[0].content }}{% generation %}{{ messages[1].content }}{% endgeneration %}",
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            return_assistant_tokens_mask=True,
            processor_kwargs={"point_clouds": np.eye(6) * 4},
        )
        assistant_ids = inputs["input_ids"][inputs["assistant_masks"].bool()]
        self.assertEqual(processor.decode(assistant_ids), "wall_0")

    def test_post_process_layout(self):
        text = (
            "wall_0=Wall(0,40,80,1280,40,80,100,0)\n"
            "door_0=Door(wall_0, 40, 80, 120, 50, 100)\n"
            "door_1=Door(wall_7,40,80,120,50,100)\n"  # there is no such wall
            "wall_1=Wall(wall_0,0,40,80,1280,40,80,100,0)\n"  # walls do not have a name
            "bbox_1=Bbox(40,80,120,640,64,128,192)\n"  # the class is missing
            "bbox_1=Wall(40,80,120,640,64,128,192)\n"  # this is not a wall
            "wall_1=Door(wall_0,0,40,80,1280,40,80,100,0)\n"  # this is not a door
            "bbox_2=Bbox(chair,40,80,120,640,64,128,19\n"  # incomplete
            "bbox_0=Bbox(3d_printer,40,80,120,640,64,128,192)<|im_end|>"
        )
        layout = self.get_processor().post_process_layout(text, origin=(1.0, 2.0, 3.0))

        corners = {"ax": 1.0, "ay": 3.0, "az": 5.0, "bx": 33.0, "by": 3.0, "bz": 5.0}
        position = {"position_x": 2.0, "position_y": 4.0, "position_z": 6.0}
        scale = {"scale_x": 1.0, "scale_y": 2.0, "scale_z": 3.0}
        self.assertEqual(
            layout,
            [
                {"type": "wall", "id": "wall_0", **corners, "height": 2.0, "thickness": 0.0},
                {"type": "door", "id": "door_0", "wall_id": "wall_0", **position, "width": 1.0, "height": 2.0},
                {"type": "bbox", "id": "bbox_0", "class": "3d_printer", **position, "angle_z": 0.0, **scale},
            ],
        )
