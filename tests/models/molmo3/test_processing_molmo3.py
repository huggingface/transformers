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

import json
import unittest

import numpy as np
from PIL import Image

from transformers import AutoTokenizer, Molmo3ImageProcessor, Molmo3Processor, Molmo3VideoProcessor
from transformers.testing_utils import require_torch, require_torchvision, require_vision
from transformers.utils import is_torch_available

from ...test_processing_common import ProcessorTesterMixin
from ..molmo2 import test_processing_molmo2


# TODO: the public checkpoint once released. Until then the prerelease checkpoint, whose `transformers-molmo3` branch
# holds the processor of `convert_molmo3_to_hf.py --no_weights`
MOLMO3_CHECKPOINT = "mm-hf/molmo3-hf-prelease-v11"
MOLMO3_REVISION = "transformers-molmo3"


if is_torch_available():
    import torch

    from transformers.models.molmo3.convert_molmo3_to_hf import CHAT_TEMPLATE
    from transformers.models.molmo3.generation_molmo3 import Molmo3GroundingOutput
    from transformers.models.molmo3.modeling_molmo3 import get_block_sequence_ids_for_mask

# The tokens the model writes in the `coords` of a grounding tag
POINT_PATCH = "<|POINT_PATCH|>"
POINT_SUBPATCH = "<|POINT_SUBPATCH|>"
POINT_LOC = "<|POINT_LOC|>"
SEG_MASK = "<|SEG_MASK|>"
CENTER_PATCH = "<|CENTER_PATCH|>"
CORRESPONDING_PATCH = "<|CORRESPONDING_PATCH|>"


def prompt_selections(processor, inputs, row=0):
    """The point and mask selections of a prompt, in order, read from its `grounding_indices`."""
    input_ids, grounding_indices = torch.as_tensor(inputs["input_ids"][row]), inputs["grounding_indices"][row]
    location_id, mask_id = processor.tokenizer.convert_tokens_to_ids([POINT_LOC, SEG_MASK])
    points = grounding_indices[input_ids == location_id].tolist()
    masks = grounding_indices[:-1][input_ids[1:] == mask_id, 0].tolist()
    return points, masks


@require_vision
@require_torch
@require_torchvision
class Molmo3ProcessorTest(ProcessorTesterMixin, unittest.TestCase):
    processor_class = Molmo3Processor
    videos_input_name = "pixel_values"
    model_id = MOLMO3_CHECKPOINT

    # As in Molmo2, `pixel_values` concatenates the crops of all images and videos are sampled at most at `max_fps`
    _test_apply_chat_template = test_processing_molmo2.Molmo2ProcessorTest._test_apply_chat_template
    test_apply_chat_template_video_frame_sampling = (
        test_processing_molmo2.Molmo2ProcessorTest.test_apply_chat_template_video_frame_sampling
    )

    # Molmo3 samples every `1 / max_fps` seconds from the first frame, without adding the last frame
    max_fps_capped_num_frames = 1

    def get_video_frame_counts(self, inputs):
        return inputs["image_num_crops"]

    @classmethod
    def _setup_tokenizer(cls):
        return AutoTokenizer.from_pretrained(cls.model_id, revision=MOLMO3_REVISION)

    @classmethod
    def _setup_image_processor(cls):
        return Molmo3ImageProcessor(size={"height": 56, "width": 56}, max_crops=2, overlap_margins=[1, 1])

    @classmethod
    def _setup_video_processor(cls):
        return Molmo3VideoProcessor(size={"height": 56, "width": 56}, num_frames=4)

    @classmethod
    def _setup_from_pretrained(cls, model_id, **kwargs):
        return super()._setup_from_pretrained(model_id, revision=MOLMO3_REVISION, **kwargs)

    @staticmethod
    def prepare_processor_dict():
        # Molmo3 has no system role; the common tests start their chats with one, which is dropped here
        drop_system = "{%- if messages[0]['role'] == 'system' -%}{%- set messages = messages[1:] -%}{%- endif -%}"
        return {"chat_template": drop_system + CHAT_TEMPLATE}

    @staticmethod
    def image(height=100, width=150):
        return Image.fromarray(np.random.randint(255, size=(height, width, 3), dtype=np.uint8))

    def prepare_images_inputs(self, batch_size: int | None = None, nested: bool = False):
        # Overwritten because Molmo3 needs the images nested per sample
        images = super().prepare_images_inputs(batch_size, nested=nested)
        if batch_size is not None and not nested:
            images = [[image] for image in images]
        return images

    def test_get_num_multimodal_tokens_matches_processor_call(self):
        """Overwritten because Molmo3 needs the images nested per sample"""
        processor = self.get_processor()
        image_sizes = [(100, 100), (300, 100), (500, 30), (213, 167)]
        images = [np.random.randint(255, size=(h, w, 3), dtype=np.uint8) for h, w in image_sizes]

        inputs = processor(
            text=[f"This is an image {processor.image_token}"] * len(images),
            images=[[image] for image in images],
            padding=True,
            return_mm_token_type_ids=True,
            return_tensors="pt",
        )
        num_image_tokens_from_call = inputs.mm_token_type_ids.sum(-1).tolist()
        num_image_tokens_from_helper = processor._get_num_multimodal_tokens(image_sizes=image_sizes)
        self.assertListEqual(num_image_tokens_from_call, num_image_tokens_from_helper["num_image_tokens"])

        # Two images per sample
        inputs = processor(
            text=[f"These are two images {processor.image_token}{processor.image_token}"] * len(images),
            images=[[image, image] for image in images],
            padding=True,
            return_mm_token_type_ids=True,
            return_tensors="pt",
        )
        num_image_tokens_from_call = inputs.mm_token_type_ids.sum(-1).tolist()
        num_image_tokens_from_helper = processor._get_num_multimodal_tokens(
            image_sizes=[size for size in image_sizes for _ in range(2)]
        )["num_image_tokens"]
        self.assertListEqual(
            num_image_tokens_from_call, [a + b for a, b in zip(*[iter(num_image_tokens_from_helper)] * 2)]
        )

    def test_images_must_be_nested_per_sample(self):
        processor = self.get_processor()
        with self.assertRaisesRegex(ValueError, "list of lists"):
            processor(text=[processor.image_token, processor.image_token], images=[self.image(), self.image()])

    def test_parse_response_round_trip(self):
        """An answer's points and masks, passed back through the chat template, become `grounding_indices`."""
        processor = self.get_processor()
        image = self.image()
        answer = (
            f'<points coords="{POINT_PATCH}{POINT_SUBPATCH}{POINT_LOC}1{POINT_PATCH}{POINT_SUBPATCH}{POINT_LOC}2'
            f'{POINT_PATCH}">cats</points> <seg coords="{POINT_PATCH}{SEG_MASK}">dog</seg>'
        )
        generated_ids = processor.tokenizer.encode(answer + "<|im_end|>", add_special_tokens=False)
        grounding = Molmo3GroundingOutput(point_indices=[(1, 0, 3), (5, 2, 7)], mask_indices=[4], mask_scores=[])

        message = processor.parse_response(generated_ids, prefix="", grounding=grounding)
        self.assertEqual(message["role"], "assistant")
        self.assertEqual(message["content"], answer)
        self.assertEqual(message["grounding"], {"point_indices": [[1, 0, 3], [5, 2, 7]], "mask_indices": [4]})

        messages = [
            {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": "Find them."}]},
            message,
            {"role": "user", "content": "And now?"},
        ]
        prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
        self.assertIn(answer, prompt)

        inputs = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        )
        self.assertEqual(prompt_selections(processor, inputs), ([[1, 0, 3], [5, 2, 7]], [4]))
        self.assertIn(answer, processor.decode(inputs["input_ids"][0]))

        # The grounding of a message is plain data, so a chat can be saved as JSON and continued
        saved = json.loads(json.dumps(messages[1:]))
        inputs = processor.apply_chat_template(
            [messages[0]] + saved, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        )
        self.assertEqual(prompt_selections(processor, inputs), ([[1, 0, 3], [5, 2, 7]], [4]))

    def test_parse_response_batch_cut_off(self):
        """Each answer of a batch gets its own grounding; an answer cut off inside a tag drops that tag and its indices."""
        processor = self.get_processor()
        point = f"{POINT_PATCH}{POINT_SUBPATCH}{POINT_LOC}"
        complete = f'<points coords="{point}1{POINT_PATCH}">a</points>'
        cut_off = f'Here: <points coords="{point}1{POINT_PATCH}">a</points> <points coords="{point}1'
        responses = [complete + "<|im_end|>", cut_off]
        groundings = [
            Molmo3GroundingOutput(point_indices=[(1, 0, 3)], mask_indices=[], mask_scores=[]),
            Molmo3GroundingOutput(point_indices=[(2, 1, 4), (3, 2, 5)], mask_indices=[], mask_scores=[]),
        ]
        messages = processor.parse_response(responses, prefix="", grounding=groundings)

        self.assertEqual(messages[0]["content"], complete)
        self.assertEqual(messages[0]["grounding"], {"point_indices": [[1, 0, 3]], "mask_indices": []})
        self.assertEqual(messages[1]["content"], f'Here: <points coords="{point}1{POINT_PATCH}">a</points>')
        self.assertEqual(messages[1]["grounding"], {"point_indices": [[2, 1, 4]], "mask_indices": []})

    def test_corresponding_and_center_patches(self):
        """Corresponding and center patches take their indices from the grounding like the other points."""
        processor = self.get_processor()
        answer = (
            f'<points3d coords="{CORRESPONDING_PATCH}{POINT_SUBPATCH}{POINT_LOC}1 0{CORRESPONDING_PATCH}">a</points3d>'
            f' <tracks coords="{CENTER_PATCH}{POINT_SUBPATCH}{POINT_LOC}1 0.5{CENTER_PATCH}">b</tracks>'
        )
        generated_ids = processor.tokenizer.encode(answer + "<|im_end|>", add_special_tokens=False)
        grounding = Molmo3GroundingOutput(point_indices=[(2, 1, 0), (6, 3, 15)], mask_indices=[], mask_scores=[])
        message = processor.parse_response(generated_ids, prefix="", grounding=grounding)

        inputs = processor(
            text=processor.image_token + message["content"],
            images=[self.image()],
            grounding=[[message["grounding"]]],
            return_tensors="pt",
        )
        self.assertEqual(prompt_selections(processor, inputs), ([[2, 1, 0], [6, 3, 15]], []))
        self.assertIn(answer, processor.decode(inputs["input_ids"][0]))

    def test_no_grounding(self):
        """Without a grounding, `grounding_indices` selects nothing."""
        processor = self.get_processor()
        for return_tensors in ("pt", None):
            inputs = processor(text=processor.image_token, images=[self.image()], return_tensors=return_tensors)
            self.assertEqual(tuple(inputs["grounding_indices"].shape), (1, len(inputs["input_ids"][0]), 3))
            self.assertTrue((inputs["grounding_indices"] == -1).all())

    def test_missing_grounding(self):
        """A prompt with points or masks but without their grounding is rejected."""
        processor = self.get_processor()
        answer = f'<points coords="{POINT_PATCH}{POINT_SUBPATCH}{POINT_LOC}1{POINT_PATCH}">a</points>'
        with self.assertRaisesRegex(ValueError, "1 points and 0 masks, but its grounding has 0 points"):
            processor(text=processor.image_token + answer, images=[self.image()])

    def test_points_content_block(self):
        """A `points` block is written as the model writes points, and its coordinates become `grounding_indices`,
        which decode back to within their location."""
        processor = self.get_processor()
        image = self.image(height=120, width=90)
        points = {
            "type": "points",
            "coordinates": [{"mm_ix": 0, "x": 80, "y": 10}, {"mm_ix": 0, "x_norm": 0.1, "y_norm": 0.9}],
            "label": "here",
        }
        messages = [
            {
                "role": "user",
                "content": [{"type": "image", "image": image}, {"type": "text", "text": "What is at "}, points],
            }
        ]
        block = f"{POINT_PATCH}{POINT_SUBPATCH}{POINT_LOC}"
        tag = f'<points coords="{block}1{block}2{POINT_PATCH}">here</points>'
        prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
        self.assertIn(f"What is at {tag}", prompt)
        del points["label"]
        prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
        self.assertIn(f'What is at <points coords="{block}1{block}2{POINT_PATCH}"/>', prompt)

        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"return_metadata": True},
        )
        ((layout,),) = inputs["layouts"]
        self.assertEqual((layout["height"], layout["width"]), (120, 90))
        point_indices, _ = prompt_selections(processor, inputs)
        # The points are listed in the order of their image tokens
        self.assertEqual(point_indices, sorted(point_indices))

        generated_ids = processor.tokenizer.encode(tag + "<|im_end|>", add_special_tokens=False)
        grounding = Molmo3GroundingOutput(point_indices=point_indices, mask_indices=[], mask_scores=[])
        ((element,),) = processor.post_process_grounding([generated_ids], [grounding], layouts=inputs["layouts"])
        self.assertEqual(element["image_index"].tolist(), [0, 0])
        for x, y in [(80, 10), (9, 108)]:
            distances = (element["points"] - torch.tensor([x, y])).abs().max(-1).values
            self.assertLess(distances.min().item(), 4)

    def test_points_content_block_video(self):
        """Points on a video, given with the video's metadata, take the indices of the frame nearest to their time."""
        processor = self.get_processor()
        frames = np.random.randint(255, size=(4, 60, 80, 3), dtype=np.uint8)
        metadata = {"total_num_frames": 4, "fps": 1.0, "width": 80, "height": 60, "frames_indices": [0, 1, 2, 3]}
        tag = f'<points coords="{POINT_PATCH}{POINT_SUBPATCH}{POINT_LOC}1{POINT_PATCH}"/>'
        points = {"coordinates": [{"time": 2.1, "x": 20, "y": 50}]}
        call_kwargs = {
            "text": processor.video_token + tag,
            "videos": [frames],
            "video_metadata": [metadata],
            "grounding": [[points]],
            "return_tensors": "pt",
        }
        # The layouts and the metadata are only returned when asked for
        self.assertNotIn("video_metadata", processor(**call_kwargs))
        self.assertNotIn("layouts", processor(**call_kwargs))
        inputs = processor(**call_kwargs, return_metadata=True)

        generated_ids = processor.tokenizer.encode(tag + "<|im_end|>", add_special_tokens=False)
        point_indices, _ = prompt_selections(processor, inputs)
        grounding = Molmo3GroundingOutput(point_indices=point_indices, mask_indices=[], mask_scores=[])
        ((element,),) = processor.post_process_grounding([generated_ids], [grounding], layouts=inputs["layouts"])
        self.assertEqual(element["type"], "video_points")
        self.assertEqual(element["timestamps"].tolist(), [2.0])
        torch.testing.assert_close(element["points"], torch.tensor([[20.0, 50.0]]), atol=4, rtol=0)

    def test_grounding_layouts_for_mixed_batch(self):
        processor = self.get_processor()
        tag = f'<points coords="{POINT_PATCH}{POINT_SUBPATCH}{POINT_LOC}1{POINT_PATCH}"/>'
        inputs = processor(
            text=[processor.video_token + tag, "Text only", processor.image_token + tag],
            videos=[np.zeros((2, 60, 80, 3), dtype=np.uint8)],
            video_metadata=[{"total_num_frames": 2, "fps": 1.0, "frames_indices": [0, 1]}],
            images=[[], [], [self.image()]],
            grounding=[
                [{"coordinates": [{"time": 1.0, "x": 20, "y": 50}]}],
                [],
                [{"coordinates": [{"x": 30, "y": 70}]}],
            ],
            padding=True,
            return_tensors="pt",
            return_metadata=True,
        )
        generated_ids = processor.tokenizer.encode(tag + "<|im_end|>", add_special_tokens=False)
        groundings = [
            Molmo3GroundingOutput(
                point_indices=prompt_selections(processor, inputs, row)[0], mask_indices=[], mask_scores=[]
            )
            for row in range(3)
        ]
        (video_points,), text_only_grounding, (image_points,) = processor.post_process_grounding(
            [generated_ids, [], generated_ids],
            groundings,
            layouts=inputs.layouts,
        )
        self.assertEqual(text_only_grounding, [])
        self.assertEqual(video_points["timestamps"].tolist(), [1.0])
        self.assertEqual(image_points["image_index"].tolist(), [0])
        torch.testing.assert_close(video_points["points"], torch.tensor([[20.0, 50.0]]), atol=4, rtol=0)
        torch.testing.assert_close(image_points["points"], torch.tensor([[30.0, 70.0]]), atol=6, rtol=0)

    def test_interleaved_grounding_layouts(self):
        processor = self.get_processor()
        point = POINT_PATCH + POINT_SUBPATCH + POINT_LOC
        tag = f'<points coords="{point}1{point}2{point}3{POINT_PATCH}"/>'
        coordinates = [
            {"mm_ix": 0, "x": 30, "y": 70},
            {"time": 1.0, "x": 20, "y": 50},
            {"mm_ix": 1, "x": 10, "y": 30},
        ]
        inputs = processor(
            text=processor.image_token + processor.video_token + processor.image_token + tag,
            images=[[self.image(), self.image(height=60, width=80)]],
            videos=[np.zeros((2, 60, 80, 3), dtype=np.uint8)],
            video_metadata=[{"total_num_frames": 2, "fps": 1.0, "frames_indices": [0, 1]}],
            grounding=[[{"coordinates": coordinates}]],
            return_metadata=True,
            return_tensors="pt",
        )
        (prompt_layouts,) = inputs.layouts
        first_image_layout, video_layout, second_image_layout = prompt_layouts
        self.assertEqual(first_image_layout["pooled_patch_offset"], 0)
        self.assertEqual(video_layout["pooled_patch_offset"], len(first_image_layout["token_patch_indices"]))
        self.assertEqual(
            second_image_layout["pooled_patch_offset"],
            video_layout["pooled_patch_offset"] + len(video_layout["token_patch_indices"]),
        )

        point_indices, _ = prompt_selections(processor, inputs)
        num_tokens, num_subpatches = inputs.image_token_pooling.shape
        grounding = Molmo3GroundingOutput(
            point_indices=point_indices,
            mask_indices=[point_indices[-1][0]],
            mask_scores=[torch.ones(num_tokens, num_subpatches, processor.subpatch_location_size**2)],
        )
        mask_tag = f'<seg coords="{POINT_PATCH}{SEG_MASK}">last image</seg>'
        generated_ids = processor.tokenizer.encode(tag + mask_tag + "<|im_end|>", add_special_tokens=False)
        (elements,) = processor.post_process_grounding([generated_ids], [grounding], inputs.layouts)
        *point_elements, segmentation = elements
        self.assertEqual(segmentation["type"], "segmentation")
        self.assertEqual(segmentation["image_index"].tolist(), [1])
        self.assertEqual(tuple(segmentation["masks"][0].shape), (60, 80))
        self.assertEqual([element["type"] for element in point_elements], ["points", "video_points", "points"])
        self.assertEqual(point_elements[0]["image_index"].tolist(), [0])
        self.assertEqual(point_elements[1]["timestamps"].tolist(), [1.0])
        self.assertEqual(point_elements[2]["image_index"].tolist(), [1])
        for element, coordinate in zip(point_elements, coordinates, strict=True):
            expected = torch.tensor([[coordinate["x"], coordinate["y"]]], dtype=torch.float32)
            torch.testing.assert_close(element["points"], expected, atol=6, rtol=0)

    def test_image_and_video_packed_in_prompt_order(self):
        processor = self.get_processor()
        images = [self.image(), self.image(height=60, width=80)]
        frames = np.zeros((2, 60, 80, 3), dtype=np.uint8)
        video_kwargs = {
            "videos": [frames],
            "video_metadata": [{"total_num_frames": 2, "fps": 1.0, "frames_indices": [0, 1]}],
            "do_sample_frames": False,
        }
        image_prompt = processor.image_token * len(images)
        image_inputs = processor(text=image_prompt, images=[images], return_tensors="pt")
        video_inputs = processor(text=processor.video_token, **video_kwargs, return_tensors="pt")
        for video_first in (True, False):
            prompts = (
                [processor.video_token, "Text only", image_prompt]
                if video_first
                else [image_prompt, "Text only", processor.video_token]
            )
            inputs = processor(
                text=prompts,
                images=[[], [], images] if video_first else [images, [], []],
                **video_kwargs,
                padding=True,
                return_tensors="pt",
            )
            # Putting the same placeholders in one prompt yields the same packed vision inputs.
            single_prompt_inputs = processor(
                text=" ".join(prompts), images=[images], **video_kwargs, return_tensors="pt"
            )
            for key in ("image_grids", "image_num_crops", "pixel_values", "image_position_ids", "image_token_pooling"):
                torch.testing.assert_close(single_prompt_inputs[key], inputs[key])
            self.assertNotIn("pixel_values_videos", inputs)
            image_pixels, video_pixels = image_inputs.pixel_values, video_inputs.pixel_values
            image_token_pooling = torch.nn.functional.pad(image_inputs.image_token_pooling, (0, 5), value=-1)
            video_token_pooling = video_inputs.image_token_pooling
            if video_first:
                pixel_values = [video_pixels, image_pixels]
                position_ids = [video_inputs.image_position_ids, image_inputs.image_position_ids]
                first_token_pooling, second_token_pooling = video_token_pooling, image_token_pooling
            else:
                pixel_values = [image_pixels, video_pixels]
                position_ids = [image_inputs.image_position_ids, video_inputs.image_position_ids]
                first_token_pooling, second_token_pooling = image_token_pooling, video_token_pooling
            # The pooling indices of each image or video index its own patches
            token_pooling = torch.cat((first_token_pooling, second_token_pooling))
            ordered_inputs = (video_inputs, image_inputs) if video_first else (image_inputs, video_inputs)
            torch.testing.assert_close(
                inputs.image_grids, torch.cat([visual_inputs.image_grids for visual_inputs in ordered_inputs])
            )
            torch.testing.assert_close(
                inputs.image_num_crops, torch.cat([visual_inputs.image_num_crops for visual_inputs in ordered_inputs])
            )
            torch.testing.assert_close(inputs.pixel_values, torch.cat(pixel_values))
            torch.testing.assert_close(inputs.image_position_ids, torch.cat(position_ids))
            torch.testing.assert_close(inputs.image_token_pooling, token_pooling)

    def test_video_prompt_timestamp_rounding(self):
        processor = self.get_processor()
        frames = np.zeros((2, 60, 80, 3), dtype=np.uint8)
        metadata = {"total_num_frames": 20, "fps": 20.0, "frames_indices": [3, 17]}
        inputs = processor(
            text=processor.video_token,
            videos=[frames],
            video_metadata=[metadata],
            do_sample_frames=False,
            return_metadata=True,
        )
        # 3/20 and 17/20 would render as 0.2 and 0.9 if rounded to float32 before formatting.
        num_frames = inputs["image_num_crops"][0].item()
        num_tokens = inputs["image_token_pooling"].shape[0] // num_frames
        patches = processor.image_patch_token * num_tokens
        expected = f"{processor.frame_start_token}0.1 {patches} 0.8 {patches}{processor.frame_end_token}"
        self.assertIn(expected, processor.decode(inputs["input_ids"][0]))
        torch.testing.assert_close(inputs["layouts"][0][0]["timestamps"], torch.tensor([0.15, 0.85]))

    @require_torch
    def test_mm_token_type_ids_image_then_video(self):
        """The tokens of a video, which are also image tokens, have type 2 from `<frame_start>` to `<frame_end>`. The
        blocks of the attention mask match the original implementation: runs of vision tokens, and a `<frame_start>`
        starts a new one."""
        processor = self.get_processor()
        image = np.zeros((60, 80, 3), dtype=np.uint8)
        frames = np.zeros((2, 60, 80, 3), dtype=np.uint8)
        metadata = {"total_num_frames": 20, "fps": 20.0, "frames_indices": [3, 17]}
        inputs = processor(
            text=f"Look {processor.image_token}{processor.video_token} here",
            images=[[image]],
            videos=[frames],
            video_metadata=[metadata],
            do_sample_frames=False,
            return_tensors="pt",
        )
        input_ids, mm_token_type_ids = inputs["input_ids"][0], inputs["mm_token_type_ids"][0]
        is_vision = torch.isin(input_ids, torch.tensor(processor.image_token_ids))
        video_start = (input_ids == processor.frame_start_token_id).nonzero().item()
        video_end = (input_ids == processor.frame_end_token_id).nonzero().item()
        in_video = torch.zeros_like(is_vision)
        in_video[video_start : video_end + 1] = True
        self.assertEqual(mm_token_type_ids.tolist(), torch.where(is_vision, 1 + in_video.long(), 0).tolist())
        # The image is right before the video
        self.assertEqual(mm_token_type_ids[video_start - 1].item(), 1)

        is_frame_start = input_ids == processor.frame_start_token_id
        expected_blocks = torch.where(is_vision, torch.cumsum(~is_vision | is_frame_start, -1), -1)
        blocks = get_block_sequence_ids_for_mask(mm_token_type_ids[None], device="cpu")[0]
        # Same partition into blocks, up to their numbering
        self.assertEqual(
            (blocks[:, None] == blocks[None]).tolist(), (expected_blocks[:, None] == expected_blocks[None]).tolist()
        )

    def test_post_process_grounding(self):
        """Points and masks of an answer decode to pixel coordinates and masks of the size of their image."""
        processor = self.get_processor()
        image = self.image(height=120, width=90)
        point = f'<points coords="{POINT_PATCH}{POINT_SUBPATCH}{POINT_LOC}1{POINT_PATCH}"/>'
        inputs = processor(
            text=processor.image_token + point,
            images=[image],
            grounding=[[{"coordinates": [{"x": 30, "y": 70}]}]],
            return_metadata=True,
        )
        point_indices = [tuple(idx) for idx in prompt_selections(processor, inputs)[0]]
        answer = (
            f'Here <points coords="{POINT_PATCH}{POINT_SUBPATCH}{POINT_LOC}1{POINT_PATCH}">a dot</points> and '
            f'<seg coords="{POINT_PATCH}{SEG_MASK}{POINT_PATCH}">a blob</seg>.<|im_end|>'
        )
        generated_ids = processor.tokenizer.encode(answer, add_special_tokens=False)
        num_tokens, num_subpatches = inputs["image_token_pooling"].shape
        grounding = Molmo3GroundingOutput(
            point_indices=point_indices,
            mask_indices=[point_indices[0][0]],
            mask_scores=[torch.ones(num_tokens, num_subpatches, processor.subpatch_location_size**2)],
        )
        ((points, segmentation),) = processor.post_process_grounding(
            [generated_ids], [grounding], layouts=inputs["layouts"]
        )

        self.assertEqual((points["type"], points["label"]), ("points", "a dot"))
        self.assertEqual(points["image_index"].tolist(), [0])
        torch.testing.assert_close(points["points"], torch.tensor([[30.0, 70.0]]), atol=4, rtol=0)

        self.assertEqual((segmentation["type"], segmentation["label"]), ("segmentation", "a blob"))
        self.assertEqual(segmentation["image_index"].tolist(), [0])
        (mask,) = segmentation["masks"]
        self.assertEqual((mask.shape, mask.dtype), ((120, 90), torch.bool))
        self.assertTrue(mask.all())

    def test_post_process_grounding_point_metadata_alignment(self):
        processor = self.get_processor()
        point = POINT_PATCH + POINT_SUBPATCH + POINT_LOC
        corresponding = CORRESPONDING_PATCH + POINT_SUBPATCH + POINT_LOC
        answer = (
            f'<bboxes coords="{point}1">box</bboxes> '
            f'<points3d coords="{point}1 1 2.5{point}2 1 3.5{corresponding}3 1 4.5{POINT_PATCH}">dots</points3d>'
        )
        layout = {
            "height": 40,
            "width": 80,
            "grid_size": (1, 2),
            "token_patch_indices": torch.tensor([[0], [1]]),
            "patch_positions": torch.tensor([[0, 0, 0], [0, 0, 1]]),
            "num_low_res_tokens": 0,
            "pooled_patch_offset": 0,
            "timestamps": None,
        }
        # The box consumes the first index. The middle depth point is outside the layout.
        grounding = Molmo3GroundingOutput(
            point_indices=[(1, 0, 0), (0, 0, 0), (2, 0, 0), (1, 0, 0)], mask_indices=[], mask_scores=[]
        )
        ids = processor.tokenizer.encode(answer + "<|im_end|>", add_special_tokens=False)
        ((element,),) = processor.post_process_grounding([ids], [grounding], layouts=[[layout]])
        self.assertEqual((element["type"], element["label"]), ("points_3d", "dots"))
        torch.testing.assert_close(element["points"], torch.tensor([[5.0, 5.0], [45.0, 5.0]]))
        torch.testing.assert_close(element["depth"], torch.tensor([2.5, 4.5]))

    def test_post_process_grounding_batched(self):
        """Each sequence of a batch is decoded with the images of its own prompt, as the processor processed them."""
        processor = self.get_processor()
        point = f'<points coords="{POINT_PATCH}{POINT_SUBPATCH}{POINT_LOC}1{POINT_PATCH}"/>'
        text = [processor.image_token * 2 + point, processor.image_token + point]
        sizes = [[(120, 90), (100, 150)], [(80, 60)]]
        coordinates = [[{"mm_ix": 1, "x": 140, "y": 20}], [{"mm_ix": 0, "x": 10, "y": 70}]]
        images = [[self.image(height, width) for height, width in sample] for sample in sizes]
        inputs = processor(
            text=text,
            images=images,
            grounding=[[{"coordinates": points}] for points in coordinates],
            max_crops=1,
            padding=True,
            return_metadata=True,
            return_tensors="pt",
        )
        layout_sizes = [[(layout["height"], layout["width"]) for layout in sample] for sample in inputs["layouts"]]
        self.assertEqual(layout_sizes, sizes)

        generated_ids = processor.tokenizer(
            [point + "<|im_end|>", point + "<|im_end|>"], add_special_tokens=False, padding=True
        )["input_ids"]
        groundings = [
            Molmo3GroundingOutput(
                point_indices=[tuple(prompt_selections(processor, inputs, row)[0][0])], mask_indices=[], mask_scores=[]
            )
            for row in range(len(text))
        ]
        elements = processor.post_process_grounding(generated_ids, groundings, layouts=inputs["layouts"])
        for (element,), points in zip(elements, coordinates):
            self.assertEqual(element["image_index"].tolist(), [points[0]["mm_ix"]])
            expected = torch.tensor([[points[0]["x"], points[0]["y"]]], dtype=torch.float32)
            torch.testing.assert_close(element["points"], expected, atol=6, rtol=0)

    def test_image_position_ids_per_sample(self):
        """The time position of the image patches continues across the images of a sample, not of the batch, in the
        processor and in the image processor given the images nested per sample."""
        processor = self.get_processor()
        image = self.image()
        single = processor(text=processor.image_token, images=[image], return_tensors="pt")
        inputs = processor(
            text=[processor.image_token * 2, processor.image_token],
            images=[[image, image], [image]],
            padding=True,
            return_tensors="pt",
        )
        positions = single["image_position_ids"]
        num_crops = positions.shape[0]
        shifted = positions.clone()
        shifted[..., 0] += 2
        torch.testing.assert_close(inputs["image_position_ids"][:num_crops], positions)
        torch.testing.assert_close(inputs["image_position_ids"][num_crops : 2 * num_crops], shifted)
        torch.testing.assert_close(inputs["image_position_ids"][2 * num_crops :], positions)

        image_inputs = processor.image_processor([[image, image], [image]], return_tensors="pt")
        torch.testing.assert_close(image_inputs["image_position_ids"], inputs["image_position_ids"])
