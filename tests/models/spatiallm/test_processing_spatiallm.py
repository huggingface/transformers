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

import tempfile
import unittest

import numpy as np

from transformers import AutoProcessor, AutoTokenizer, SpatialLMFeatureExtractor, SpatialLMProcessor
from transformers.testing_utils import require_torch

from ...test_processing_common import ProcessorTesterMixin


@require_torch
class SpatialLMProcessorTest(ProcessorTesterMixin, unittest.TestCase):
    processor_class = SpatialLMProcessor

    @classmethod
    def _setup_tokenizer(cls):
        return AutoTokenizer.from_pretrained("manycore-research/SpatialLM1.1-Qwen-0.5B", padding_side="left")

    @classmethod
    def _setup_feature_extractor(cls):
        return SpatialLMFeatureExtractor()

    def prepare_point_clouds(self):
        """Point clouds that occupy 2 and 1 voxels of the output of the encoder, which are 0.4 meters wide."""
        first = np.zeros((3, 6))
        first[:, 0] = [0.0, 0.1, 0.5]
        return [first, np.zeros((1, 6))]

    def maybe_skip_typed_test_for_modality(self, modality: str, attributes: list):
        if modality == "audio":
            self.skipTest("The feature extractor is for point clouds")
        super().maybe_skip_typed_test_for_modality(modality, attributes)

    @unittest.skip("The point clouds are not one of the modalities of the common tests")
    def test_model_input_names(self):
        pass

    @unittest.skip("The point clouds are not one of the modalities of the common tests")
    def test_processor_with_multiple_inputs(self):
        pass

    def _test_apply_chat_template(self, modality: str, *args, **kwargs):
        self.skipTest(f"The model does not support the {modality} modality")

    @unittest.skip("The feature extractor is for point clouds")
    def test_subprocessor_defaults_3_audio(self):
        pass

    @unittest.skip("The feature extractor is for point clouds")
    def test_chat_template_audio_sampling_rate(self):
        pass

    @unittest.skip("The chat template only supports messages whose content is a string")
    def test_apply_chat_template_tool_calls_no_content(self):
        pass

    def test_point_tokens(self):
        processor = self.get_processor()
        text = [
            "<|point_start|><|point_pad|><|point_end|>Detect walls.",
            "<|point_start|><|point_pad|><|point_end|>Hi",
        ]
        inputs = processor(text=text, point_clouds=self.prepare_point_clouds(), return_tensors="pt")

        self.assertEqual(set(inputs), set(processor.model_input_names))
        self.assertEqual((inputs["input_ids"] == processor.point_token_id).sum(1).tolist(), [2, 1])
        self.assertEqual(inputs["point_values"].shape, (2, 3, 6))
        self.assertEqual(inputs["point_attention_mask"].sum(1).tolist(), [3, 1])
        # Padded on the left, for generation
        self.assertEqual(inputs["attention_mask"][:, -1].tolist(), [1, 1])

    def test_mismatching_point_tokens(self):
        processor = self.get_processor()
        with self.assertRaisesRegex(ValueError, "There must be one token per point cloud"):
            processor(text="<|point_pad|>", point_clouds=self.prepare_point_clouds())
        with self.assertRaisesRegex(ValueError, "There must be one token per point cloud"):
            processor(text="<|point_pad|>")
        with self.assertRaisesRegex(ValueError, "There must be one token per point cloud"):
            processor(text="<|point_pad|>", point_clouds=[])

    def test_assistant_mask_with_point_clouds(self):
        """The assistant mask must not be shifted by the expansion of the point tokens before it."""
        processor = self.get_processor()
        template = (
            "{% for message in messages %}{% if message['role'] == 'assistant' %}{% generation %}"
            "{{ message['content'] }}{% endgeneration %}{% else %}{{ message['content'] }}{% endif %}{% endfor %}"
        )
        messages = [
            {"role": "user", "content": "<|point_pad|>Detect walls.\n"},
            {"role": "assistant", "content": "wall_0=Wall(1,2,3)"},
        ]
        inputs = processor.apply_chat_template(
            messages,
            chat_template=template,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            return_assistant_tokens_mask=True,
            processor_kwargs={"point_clouds": self.prepare_point_clouds()[0]},
        )
        assistant_ids = inputs["input_ids"][inputs["assistant_masks"].bool()]
        self.assertEqual(processor.decode(assistant_ids), "wall_0=Wall(1,2,3)")

    def test_several_point_clouds_in_a_text(self):
        with self.assertRaisesRegex(ValueError, "only have one point cloud"):
            self.get_processor()(text="<|point_pad|><|point_pad|>", point_clouds=self.prepare_point_clouds())

    def test_auto_processor(self):
        processor = self.get_processor()
        with tempfile.TemporaryDirectory() as tmpdirname:
            processor.save_pretrained(tmpdirname)
            reloaded = AutoProcessor.from_pretrained(tmpdirname)
        self.assertIsInstance(reloaded, SpatialLMProcessor)
        self.assertEqual(reloaded.chat_template, processor.chat_template)
        kwargs = {"text": "<|point_pad|>Hi", "point_clouds": self.prepare_point_clouds()[0], "return_tensors": "np"}
        expected, actual = processor(**kwargs), reloaded(**kwargs)
        self.assertEqual(set(actual), set(expected))
        for name, value in expected.items():
            np.testing.assert_array_equal(actual[name], value)

    def test_truncated_point_tokens(self):
        with self.assertRaisesRegex(ValueError, "Mismatch in `point` token count"):
            self.get_processor()(
                text="<|point_pad|>", point_clouds=self.prepare_point_clouds()[:1], truncation=True, max_length=1
            )

    def test_post_process_layout(self):
        text = (
            "wall_0=Wall(0,40,80,1280,40,80,100,0)\n"
            "door_0=Door(wall_0,40,80,120,50,100)\n"
            "door_1=Door(wall_7,40,80,120,50,100)\n"  # there is no such wall
            "bbox_0=Bbox(dining_table,40,80,120,640,64,128,192)\n"
            "wall_2=Chair(0,40,80,1280,40,80,100,0)\n"
            "wall_3=Wall(9999,40,80,1280,40,80,100,0)\n"
            "wall_4=Wall(0,40,80,1280,40,80,100,0)junk\n"
            "bbox_1=Bbox(chair,40,80"
        )
        (layout,) = self.get_processor().post_process_layout(text, origins=[[1.0, 2.0, 3.0]])

        expected = [
            {
                "type": "wall",
                "id": "wall_0",
                **{"ax": 1.0, "ay": 3.0, "az": 5.0, "bx": 33.0, "by": 3.0, "bz": 5.0, "height": 2.0, "thickness": 0.0},
            },
            {
                "type": "door",
                "id": "door_0",
                "wall_id": "wall_0",
                **{"position_x": 2.0, "position_y": 4.0, "position_z": 6.0, "width": 1.0, "height": 2.0},
            },
            {
                "type": "bbox",
                "id": "bbox_0",
                "class": "dining_table",
                **{"position_x": 2.0, "position_y": 4.0, "position_z": 6.0, "angle_z": 0.0},
                **{"scale_x": 1.0, "scale_y": 2.0, "scale_z": 3.0},
            },
        ]
        self.assertEqual(len(layout), len(expected))
        for element, expected_element in zip(layout, expected):
            self.assertEqual(element.keys(), expected_element.keys())
            for name, value in expected_element.items():
                if isinstance(value, str):
                    self.assertEqual(element[name], value)
                else:
                    self.assertAlmostEqual(element[name], value)
