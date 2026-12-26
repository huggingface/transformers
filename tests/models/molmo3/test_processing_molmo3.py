# Copyright 2026 the HuggingFace Team. All rights reserved.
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
from PIL import Image

from transformers import AutoTokenizer, Molmo2ImageProcessor, Molmo3Processor, Molmo3VideoProcessor
from transformers.testing_utils import require_torch, require_torchvision, require_vision
from transformers.utils import is_torch_available

from ...test_processing_common import ProcessorTesterMixin


if is_torch_available():
    import torch

    from transformers.models.molmo3.generation_molmo3 import Molmo3GroundingOutput

# The tokens the model writes in the `coords` of a grounding tag
POINT_PATCH = "<|POINT_PATCH|>"
POINT_SUBPATCH = "<|POINT_SUBPATCH|>"
POINT_LOC = "<|POINT_LOC|>"
CENTER_PATCH = "<|CENTER_PATCH|>"


def generated_grounding(point_indices):
    """A `Molmo3GroundingOutput` of points with tensor indices, as `generate` returns it."""
    return Molmo3GroundingOutput(
        point_indices=list(torch.tensor(point_indices, dtype=torch.long).reshape(-1, 3)),
        mask_indices=[],
        mask_scores=[],
    )


def prompt_point_indices(processor, inputs, row=0):
    """The point indices of a prompt, in order, read from its `grounding_indices`."""
    input_ids, grounding_indices = torch.as_tensor(inputs["input_ids"][row]), inputs["grounding_indices"][row]
    location_id = processor.tokenizer.convert_tokens_to_ids(POINT_LOC)
    # Each point index is at the position after its location token
    return grounding_indices[1:][input_ids[:-1] == location_id].tolist()


@require_vision
@require_torch
@require_torchvision
class Molmo3ProcessorTest(ProcessorTesterMixin, unittest.TestCase):
    processor_class = Molmo3Processor
    videos_input_name = "pixel_values"

    model_id = "allenai/Molmo3-4B"

    @property
    def video_sampling_expectations(self):
        # `pixel_values` concatenates the frames of all videos. Frames are sampled at most at `max_fps=2`, so the
        # 0.37s video has a single frame unless `max_fps` is raised
        return [
            {"num_frames": 3, "fps": None, "expected_dim": 0, "output_length": 1},
            {"num_frames": 3, "fps": None, "max_fps": 1000, "expected_dim": 0, "output_length": 3},
            {"num_frames": None, "fps": 10, "expected_dim": 0, "output_length": 3},
            {"do_sample_frames": False, "fps": 10, "expected_dim": 0, "output_length": 11},
            {"do_sample_frames": False, "expected_dim": 0, "output_length": 11},
            {"expected_dim": 0, "output_length": 1},
        ]

    @classmethod
    def _setup_tokenizer(cls):
        return AutoTokenizer.from_pretrained(cls.model_id)

    @classmethod
    def _setup_image_processor(cls):
        return Molmo2ImageProcessor(size={"height": 56, "width": 56}, max_crops=2, overlap_margins=[1, 1])

    @classmethod
    def _setup_video_processor(cls):
        return Molmo3VideoProcessor(size={"height": 56, "width": 56}, num_frames=4)

    @staticmethod
    def prepare_processor_dict():
        # Override the chat template to support the "system" role used by the base test harness.
        # The original Molmo3 template enforces strict user/assistant alternation without system.
        return {
            "chat_template": (
                "{%- if messages[0]['role'] == 'system' -%}"
                "  {%- set loop_messages = messages[1:] -%}"
                "{%- else -%}"
                "  {%- set loop_messages = messages -%}"
                "{%- endif -%}"
                "{%- set counts = namespace(images=0, image=0) -%}"
                "{%- for message in loop_messages -%}"
                "  {%- if message['content'] is not string -%}"
                "    {%- for item in message['content'] -%}"
                "      {%- if item['type'] == 'image' -%}"
                "        {%- set counts.images = counts.images + 1 -%}"
                "      {%- endif -%}"
                "    {%- endfor -%}"
                "  {%- endif -%}"
                "{%- endfor -%}"
                "{%- for message in loop_messages -%}"
                "  {%- set text = namespace(value='') -%}"
                "  {%- if message['content'] is string -%}"
                "    {%- set text.value = message['content'] -%}"
                "  {%- else -%}"
                "    {%- for item in message['content'] -%}"
                "      {%- if item['type'] == 'image' -%}"
                "        {%- set counts.image = counts.image + 1 -%}"
                "        {%- if counts.images > 1 -%}"
                "          {%- set text.value = text.value + 'Image ' + counts.image|string -%}"
                "        {%- endif -%}"
                "        {%- set text.value = text.value + '<|image|>' -%}"
                "      {%- elif item['type'] == 'video' -%}"
                "        {%- set text.value = text.value + '<|video|>' -%}"
                "      {%- elif item['type'] == 'text' -%}"
                "        {%- if item['style'] is defined and item['style'] -%}"
                "          {%- set text.value = text.value + item['style'] + ': ' + item['text'] -%}"
                "        {%- else -%}"
                "          {%- set text.value = text.value + item['text'] -%}"
                "        {%- endif -%}"
                "      {%- elif item['type'] == 'points' -%}"
                "        {%- set coords = namespace(value='') -%}"
                "        {%- for coordinate in item['coordinates'] -%}"
                "          {%- set coords.value = coords.value + '<|POINT_PATCH|><|POINT_SUBPATCH|><|POINT_LOC|>' + loop.index|string -%}"
                "        {%- endfor -%}"
                "        {%- set tag = '<points coords=\"' + coords.value + '<|POINT_PATCH|>\"' -%}"
                "        {%- if item['label'] is defined and item['label'] -%}"
                "          {%- set text.value = text.value + tag + '>' + item['label'] + '</points>' -%}"
                "        {%- else -%}"
                "          {%- set text.value = text.value + tag + '/>' -%}"
                "        {%- endif -%}"
                "      {%- endif -%}"
                "    {%- endfor -%}"
                "  {%- endif -%}"
                "  {%- if message['role'] == 'user' -%}"
                "    {%- if not loop.first -%}"
                "      {{ '<|im_end|>\\n' }}"
                "    {%- endif -%}"
                "    {{ '<|im_start|>user\\n' + text.value + '<|im_end|>\\n' }}"
                "  {%- else -%}"
                "    {{ '<|im_start|>assistant\\n' + text.value }}"
                "  {%- endif -%}"
                "{%- endfor -%}"
                "{%- if add_generation_prompt -%}"
                "  {{ '<|im_start|>assistant\\n' }}"
                "{%- endif -%}"
            ),
        }

    def _test_apply_chat_template(
        self,
        modality: str,
        batch_size: int,
        return_tensors: str,
        input_name: str,
        processor_name: str,
        input_data: list,
    ):
        # Overridden because `pixel_values` concatenates the crops of all images and the frames of all videos, whose
        # numbers are in `image_num_crops`
        processor = self.get_processor()
        if processor_name not in self.processor_class.get_attributes():
            self.skipTest(f"{processor_name} attribute not present in {self.processor_class}")

        batch_messages = [
            [
                {"role": "system", "content": [{"type": "text", "text": "You are a helpful assistant."}]},
                {"role": "user", "content": [{"type": "text", "text": "Describe this."}]},
            ]
        ] * batch_size

        # Test that jinja can be applied
        formatted_prompt = processor.apply_chat_template(batch_messages, add_generation_prompt=True, tokenize=False)
        self.assertEqual(len(formatted_prompt), batch_size)

        # Test that tokenizing with template and directly with `self.tokenizer` gives same output
        formatted_prompt_tokenized = processor.apply_chat_template(
            batch_messages, add_generation_prompt=True, tokenize=True, return_tensors=return_tensors
        )
        tok_output = processor.tokenizer(formatted_prompt, return_tensors=return_tensors)
        self.assertListEqual(tok_output.input_ids.tolist(), formatted_prompt_tokenized.tolist())

        # Test that kwargs passed to processor's `__call__` are actually used
        tokenized_prompt_100 = processor.apply_chat_template(
            batch_messages,
            add_generation_prompt=True,
            tokenize=True,
            return_tensors=return_tensors,
            processor_kwargs={
                "padding": "max_length",
                "truncation": True,
                "max_length": self.chat_template_max_length,
            },
        )
        self.assertEqual(len(tokenized_prompt_100[0]), self.chat_template_max_length)

        # Test that `return_dict=True` returns text related inputs in the dict
        out_dict_text = processor.apply_chat_template(
            batch_messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors=return_tensors,
        )
        self.assertTrue(all(key in out_dict_text for key in ["input_ids", "attention_mask"]))
        self.assertEqual(len(out_dict_text["input_ids"]), batch_size)
        self.assertEqual(len(out_dict_text["attention_mask"]), batch_size)

        # Test that with modality URLs and `return_dict=True`, we get modality inputs in the dict
        for idx, url in enumerate(input_data[:batch_size]):
            batch_messages[idx][1]["content"] = [batch_messages[idx][1]["content"][0], {"type": modality, "url": url}]

        out_dict = processor.apply_chat_template(
            batch_messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors=return_tensors,
            processor_kwargs={"num_frames": 2, "fps": None},
        )
        input_name = getattr(self, input_name)
        self.assertTrue(input_name in out_dict)
        self.assertEqual(len(out_dict["input_ids"]), batch_size)
        self.assertEqual(len(out_dict["attention_mask"]), batch_size)
        self.assertEqual(len(out_dict[input_name]), int(out_dict["image_num_crops"].sum()))

        return_tensor_to_type = {"pt": torch.Tensor, "np": np.ndarray, None: list}
        for k in out_dict:
            self.assertIsInstance(out_dict[k], return_tensor_to_type[return_tensors])

        # Test continue from final message
        assistant_message = {"role": "assistant", "content": [{"type": "text", "text": "It is the sound of"}]}
        for idx in range(batch_size):
            batch_messages[idx] = batch_messages[idx] + [assistant_message]
        continue_prompt = processor.apply_chat_template(batch_messages, continue_final_message=True, tokenize=False)
        for prompt in continue_prompt:
            self.assertTrue(prompt.endswith("It is the sound of"))

    def _count_embed_tokens(self, processor, inputs, modality):
        # Two tokens hold image embeddings: one for the low-resolution view and one for the high-resolution view
        tokenizer = processor.tokenizer
        entries = [entry for row in inputs["text_replacement_offsets"] for entry in row if entry["type"] == modality]
        return [
            entry["replacement"].count(tokenizer.image_patch_token)
            + entry["replacement"].count(tokenizer.image_low_res_token)
            for entry in entries
        ]

    def test_parse_response_batch_cut_off(self):
        """Each answer of a batch gets its own grounding; an answer cut off inside a tag drops that tag and its indices."""
        processor = self.get_processor()
        point = f"{POINT_PATCH}{POINT_SUBPATCH}{POINT_LOC}"
        complete = f'<points coords="{point}1{POINT_PATCH}">a</points>'
        cut_off = f'Here: <points coords="{point}1{POINT_PATCH}">a</points> <points coords="{point}1'
        responses = [complete + "<|im_end|>", cut_off]
        groundings = [
            generated_grounding([(1, 0, 3)]),
            generated_grounding([(2, 1, 4), (3, 2, 5)]),
        ]
        messages = processor.parse_response(responses, prefix="", grounding=groundings)

        self.assertEqual(messages[0]["content"], complete)
        self.assertEqual(messages[0]["grounding"], {"point_indices": [[1, 0, 3]], "mask_indices": []})
        self.assertEqual(messages[1]["content"], f'Here: <points coords="{point}1{POINT_PATCH}">a</points>')
        self.assertEqual(messages[1]["grounding"], {"point_indices": [[2, 1, 4]], "mask_indices": []})

    def test_no_grounding(self):
        """Without a grounding, `grounding_indices` selects nothing."""
        processor = self.get_processor()
        inputs = processor(
            text=processor.image_token, images=self.prepare_images_inputs(nested=False), return_tensors="pt"
        )
        self.assertEqual(tuple(inputs["grounding_indices"].shape), (1, len(inputs["input_ids"][0]), 3))
        self.assertTrue((inputs["grounding_indices"] == -1).all())
        # `return_tensors` given for the tokenizer applies to all outputs
        nested = processor(
            text=processor.image_token,
            images=self.prepare_images_inputs(nested=False),
            text_kwargs={"return_tensors": "pt"},
        )
        self.assertIsInstance(nested["grounding_indices"], torch.Tensor)

    def test_missing_grounding(self):
        """A prompt with points or masks but without their grounding is rejected."""
        processor = self.get_processor()
        answer = f'<points coords="{POINT_PATCH}{POINT_SUBPATCH}{POINT_LOC}1{POINT_PATCH}">a</points>'
        with self.assertRaisesRegex(ValueError, "1 points and 0 masks, but its grounding has 0 points"):
            processor(text=processor.image_token + answer, images=self.prepare_images_inputs(nested=False))

    def test_point_outside_image(self):
        """A point of a `points` block that is not on its image is rejected."""
        processor = self.get_processor()
        for coordinate in ({"x": -5, "y": 10}, {"x_norm": 1.5, "y_norm": 0.5}):
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": self.prepare_images_inputs(nested=False)[0]},
                        {"type": "points", "coordinates": [coordinate]},
                    ],
                }
            ]
            with self.assertRaisesRegex(ValueError, "outside of its image"):
                processor.apply_chat_template(messages, tokenize=True, return_dict=True)

    def test_post_process_grounding_boxes_3d(self):
        """A 3D box is a point on the object, its center, then its depth, size and rotation. The predicted camera
        lifts the centers into the camera frame."""
        processor = self.get_processor()
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": Image.fromarray(np.random.randint(255, size=(120, 90, 3), dtype=np.uint8)),
                    },
                    {"type": "points", "coordinates": [{"x": 45, "y": 60}, {"x": 80, "y": 10}]},
                ],
            }
        ]
        inputs = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        )
        reference_index, center_index = (tuple(index) for index in prompt_point_indices(processor, inputs))
        point = POINT_PATCH + POINT_SUBPATCH + POINT_LOC
        center = CENTER_PATCH + POINT_SUBPATCH + POINT_LOC
        answer = (
            "<camera hfov=90.00 vfov=90.00/>"
            f'<box3d coords="{point}{center} 0.00 0.5 0.6 0.7 0.00 2.00 0.00 3.00 5.00 0.00{POINT_PATCH}">cup</box3d>'
        )
        grounding = generated_grounding([reference_index, center_index])
        ids = processor.tokenizer.encode(answer + "<|im_end|>", add_special_tokens=False)
        ((boxes, camera),) = processor.post_process_grounding([ids], [grounding], inputs, target_sizes=[[(120, 90)]])
        self.assertEqual((boxes["type"], boxes["label"], camera["type"]), ("boxes_3d", "cup", "camera"))
        self.assertEqual(camera["fovs"].tolist(), [[90.0, 90.0]])
        torch.testing.assert_close(boxes["reference_points"], torch.tensor([[80.0, 10.0]]), atol=4, rtol=0)
        torch.testing.assert_close(boxes["points"], torch.tensor([[45.0, 60.0]]), atol=4, rtol=0)
        torch.testing.assert_close(boxes["depth"], torch.tensor([1.0]))
        torch.testing.assert_close(boxes["sizes"], torch.tensor([[0.5, 0.6, 0.7]]))
        # The two written axes are orthonormalized: (0, 1, 0), then (1, 0, 0), and their cross product
        rotation = torch.tensor([[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]])
        torch.testing.assert_close(boxes["rotations"], rotation)
        # The center of the image is on the optical axis
        torch.testing.assert_close(boxes["centers"], torch.tensor([[0.0, 0.0, 1.0]]), atol=0.1, rtol=0)

    def test_post_process_grounding_found_none(self):
        """A tag the model found nothing for gives an element with no rows, and the tags after it keep their points."""
        processor = self.get_processor()
        image = Image.fromarray(np.random.randint(255, size=(120, 90, 3), dtype=np.uint8))
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "points", "coordinates": [{"x": 45, "y": 60}]},
                ],
            }
        ]
        inputs = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        )
        point_index = tuple(prompt_point_indices(processor, inputs)[0])
        point = f"{POINT_PATCH}{POINT_SUBPATCH}{POINT_LOC}"
        answer = (
            f'<points coords="{POINT_PATCH}">dogs</points> <seg coords="{POINT_PATCH}">cats</seg> '
            f'<points3d coords="{POINT_PATCH}">birds</points3d> <box3d coords="{CENTER_PATCH}"/> '
            f'<points coords="{point}1{POINT_PATCH}">cup</points>'
        )
        ids = processor.tokenizer.encode(answer + "<|im_end|>", add_special_tokens=False)
        (elements,) = processor.post_process_grounding(
            [ids], [generated_grounding([point_index])], inputs, target_sizes=[[(120, 90)]]
        )

        types = [(element["type"], element["label"]) for element in elements]
        expected = [("points", "dogs"), ("segmentation", "cats"), ("points_3d", "birds"), ("boxes_3d", None)]
        self.assertEqual(types, expected + [("points", "cup")])
        for element in elements[:-1]:
            self.assertEqual(len(element["masks"] if element["type"] == "segmentation" else element["points"]), 0)
        self.assertEqual(tuple(elements[0]["points"].shape), (0, 2))
        self.assertEqual(tuple(elements[3]["rotations"].shape), (0, 3, 3))
        torch.testing.assert_close(elements[-1]["points"], torch.tensor([[45.0, 60.0]]), atol=4, rtol=0)

    def test_post_process_grounding_self_closing_box3d(self):
        """A `box3d` tag without a label may close itself."""
        processor = self.get_processor()
        image = Image.fromarray(np.random.randint(255, size=(120, 90, 3), dtype=np.uint8))
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "points", "coordinates": [{"x": 45, "y": 60}]},
                ],
            }
        ]
        inputs = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        )
        center_index = tuple(prompt_point_indices(processor, inputs)[0])
        center = CENTER_PATCH + POINT_SUBPATCH + POINT_LOC
        answer = f'<box3d coords="{center} 0.00 0.5 0.6 0.7 0.00 2.00 0.00 3.00 5.00 0.00{POINT_PATCH}"/>'
        ids = processor.tokenizer.encode(answer + "<|im_end|>", add_special_tokens=False)
        ((boxes,),) = processor.post_process_grounding(
            [ids], [generated_grounding([center_index])], inputs, target_sizes=[[(120, 90)]]
        )
        self.assertEqual((boxes["type"], boxes["label"]), ("boxes_3d", None))
        torch.testing.assert_close(boxes["points"], torch.tensor([[45.0, 60.0]]), atol=4, rtol=0)
        torch.testing.assert_close(boxes["sizes"], torch.tensor([[0.5, 0.6, 0.7]]))

    def test_post_process_grounding_batched(self):
        """Each sequence of a batch is decoded with the images of its own prompt, as the processor processed them."""
        processor = self.get_processor()
        sizes = [[(120, 90), (100, 150)], [(80, 60)]]
        coordinates = [[{"mm_ix": 1, "x": 140, "y": 20}], [{"mm_ix": 0, "x": 10, "y": 70}]]
        conversations = [
            [
                {
                    "role": "user",
                    "content": [
                        *(
                            {
                                "type": "image",
                                "image": Image.fromarray(
                                    np.random.randint(255, size=(height, width, 3), dtype=np.uint8)
                                ),
                            }
                            for height, width in sample_sizes
                        ),
                        {"type": "points", "coordinates": points},
                    ],
                }
            ]
            for sample_sizes, points in zip(sizes, coordinates)
        ]
        inputs = processor.apply_chat_template(
            conversations,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"max_crops": 1, "padding": True},
        )

        point = f'<points coords="{POINT_PATCH}{POINT_SUBPATCH}{POINT_LOC}1{POINT_PATCH}"/>'
        generated_ids = processor.tokenizer(
            [point + "<|im_end|>", point + "<|im_end|>"], add_special_tokens=False, padding=True
        )["input_ids"]
        groundings = [
            generated_grounding([tuple(prompt_point_indices(processor, inputs, row)[0])])
            for row in range(len(conversations))
        ]
        elements = processor.post_process_grounding(generated_ids, groundings, inputs, target_sizes=sizes)
        for (element,), points in zip(elements, coordinates):
            self.assertEqual(element["image_index"].tolist(), [points[0]["mm_ix"]])
            expected = torch.tensor([[points[0]["x"], points[0]["y"]]], dtype=torch.float32)
            torch.testing.assert_close(element["points"], expected, atol=6, rtol=0)
