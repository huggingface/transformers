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
import torch
from PIL import Image

from transformers import Molmo2ImageProcessor, Molmo2Processor, Molmo2VideoProcessor
from transformers.testing_utils import require_torch, require_torchvision, require_vision
from transformers.video_utils import get_video_size

from ...test_processing_common import ProcessorTesterMixin


@require_vision
@require_torch
@require_torchvision
class Molmo2ProcessorTest(ProcessorTesterMixin, unittest.TestCase):
    processor_class = Molmo2Processor
    model_id = "allenai/Molmo2-8B"

    @unittest.skip(
        "Processor prepends the BOS token as text, which shifts the offsets the assistant mask is computed from"
    )
    def test_apply_chat_template_assistant_mask(self):
        pass

    # Frames sampled from the 0.37s tiny_video with the default `max_fps=2`: the first and the last, like the Hub processor
    max_fps_capped_num_frames = 2

    def get_video_frame_counts(self, inputs):
        """The number of frames of each video, overridden by models that report them differently."""
        return inputs["video_grids"][:, 0]

    @classmethod
    def _setup_image_processor(cls):
        return Molmo2ImageProcessor(size={"height": 56, "width": 56}, max_crops=1, overlap_margins=[1, 1])

    @classmethod
    def _setup_video_processor(cls):
        return Molmo2VideoProcessor(size={"height": 56, "width": 56}, num_frames=4)

    @staticmethod
    def prepare_processor_dict():
        # Override the chat template to support the "system" role used by the base test harness.
        # The original Molmo2 template enforces strict user/assistant alternation without system.
        return {
            "chat_template": (
                "{{ bos_token }}"
                "{%- if messages[0]['role'] == 'system' -%}"
                "  {%- set system_message = messages[0]['content'][0]['text'] -%}"
                "  {%- set loop_messages = messages[1:] -%}"
                "{%- else -%}"
                "  {%- set system_message = '' -%}"
                "  {%- set loop_messages = messages -%}"
                "{%- endif -%}"
                "{%- for message in loop_messages -%}"
                "  {%- if message['role'] == 'user' -%}"
                "    {{ '<|im_start|>user\\n' }}"
                "    {%- if message['content'] is string -%}"
                "      {{ message['content'] }}"
                "    {%- else -%}"
                "      {%- for item in message['content'] -%}"
                "        {%- if item['type'] == 'image' -%}"
                "          {{ '<|image|>' }}"
                "        {%- elif item['type'] == 'video' -%}"
                "          {{ '<|video|>' }}"
                "        {%- elif item['type'] == 'text' -%}"
                "          {{ item['text'] }}"
                "        {%- endif -%}"
                "      {%- endfor -%}"
                "    {%- endif -%}"
                "    {{ '<|im_end|>\\n' }}"
                "  {%- elif message['role'] == 'assistant' -%}"
                "    {{ '<|im_start|>assistant\\n' }}"
                "    {%- if message['content'] is string -%}"
                "      {{ message['content'] }}"
                "    {%- else -%}"
                "      {%- for item in message['content'] -%}"
                "        {%- if item['type'] == 'text' -%}"
                "          {{ item['text'] }}"
                "        {%- endif -%}"
                "      {%- endfor -%}"
                "    {%- endif -%}"
                "  {%- endif -%}"
                "{%- endfor -%}"
                "{%- if add_generation_prompt -%}"
                "  {{ '<|im_start|>assistant\\n' }}"
                "{%- endif -%}"
            ),
        }

    @require_torch
    def _test_apply_chat_template(
        self,
        modality: str,
        batch_size: int,
        return_tensors: str,
        input_name: str,
        processor_name: str,
        input_data: list,
    ):
        processor = self.get_processor()
        if processor.chat_template is None:
            self.skipTest("Processor has no chat template")

        if processor_name not in self.processor_class.get_attributes():
            self.skipTest(f"{processor_name} attribute not present in {self.processor_class}")

        if getattr(processor, processor_name).__class__.__name__.endswith("Fast"):
            return_tensors = "pt"

        batch_messages = [
            [
                {"role": "system", "content": [{"type": "text", "text": "You are a helpful assistant."}]},
                {"role": "user", "content": [{"type": "text", "text": "Describe this."}]},
            ]
        ] * batch_size

        formatted_prompt = processor.apply_chat_template(batch_messages, add_generation_prompt=True, tokenize=False)
        self.assertEqual(len(formatted_prompt), batch_size)

        formatted_prompt_tokenized = processor.apply_chat_template(
            batch_messages, add_generation_prompt=True, tokenize=True, return_tensors=return_tensors
        )
        add_special_tokens = True
        if processor.tokenizer.bos_token is not None and formatted_prompt[0].startswith(processor.tokenizer.bos_token):
            add_special_tokens = False
        tok_output = processor.tokenizer(
            formatted_prompt, return_tensors=return_tensors, add_special_tokens=add_special_tokens
        )
        self.assertListEqual(tok_output.input_ids.tolist(), formatted_prompt_tokenized.tolist())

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

        for idx, url in enumerate(input_data[:batch_size]):
            batch_messages[idx][1]["content"] = [batch_messages[idx][1]["content"][0], {"type": modality, "url": url}]

        out_dict = processor.apply_chat_template(
            batch_messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors=return_tensors,
            processor_kwargs={"num_frames": 2},
        )
        input_name = getattr(self, input_name)
        self.assertTrue(input_name in out_dict)
        self.assertEqual(len(out_dict["input_ids"]), batch_size)
        self.assertEqual(len(out_dict["attention_mask"]), batch_size)
        if modality == "video":
            expected_len = int(self.get_video_frame_counts(out_dict).sum().item())
        else:
            expected_len = int(out_dict["image_num_crops"].sum().item())
        self.assertEqual(len(out_dict[input_name]), expected_len)

        return_tensor_to_type = {"pt": torch.Tensor, "np": np.ndarray, None: list}
        for k in out_dict:
            self.assertIsInstance(out_dict[k], return_tensor_to_type[return_tensors])

        assistant_message = {"role": "assistant", "content": [{"type": "text", "text": "It is the sound of"}]}
        for idx, url in enumerate(input_data[:batch_size]):
            batch_messages[idx] = batch_messages[idx] + [assistant_message]
        continue_prompt = processor.apply_chat_template(batch_messages, continue_final_message=True, tokenize=False)
        for prompt in continue_prompt:
            self.assertTrue(prompt.endswith("It is the sound of"))

    def test_apply_chat_template_video_frame_sampling(self):
        processor = self.get_processor()
        if processor.chat_template is None:
            self.skipTest("Processor has no chat template")

        video_url = "https://huggingface.co/datasets/raushan-testing-hf/videos-test/resolve/main/tiny_video.mp4"
        messages = [
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "video", "url": video_url},
                        {"type": "text", "text": "What is shown in this video?"},
                    ],
                },
            ]
        ]

        # Default `max_fps=2` caps `num_frames=3` for the 0.37s tiny_video.
        out_capped = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"num_frames": 3, "fps": None},
        )
        self.assertIn(self.videos_input_name, out_capped)
        self.assertEqual(len(self.get_video_frame_counts(out_capped)), 1)
        self.assertEqual(int(self.get_video_frame_counts(out_capped)[0].item()), self.max_fps_capped_num_frames)

        # Raising the cap above the video's native fps restores the requested `num_frames`.
        out_uncapped = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"num_frames": 3, "fps": None, "max_fps": 1000},
        )
        self.assertEqual(int(self.get_video_frame_counts(out_uncapped)[0].item()), 3)

        # `fps` mode bypasses the cap entirely (different code path in sample_frames).
        out_fps = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"fps": 10, "num_frames": None},
        )
        self.assertGreaterEqual(int(self.get_video_frame_counts(out_fps)[0].item()), 1)

        # `fps` and `num_frames` are mutually exclusive.
        with self.assertRaises(ValueError):
            processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                processor_kwargs={"fps": 10, "num_frames": 3},
            )

    # `num_image_tokens` is covered by the inherited `test_get_num_multimodal_tokens_matches_processor_call`;
    # `num_image_patches` is not, and vLLM's transformers backend splits `pixel_values` per image with it.
    @unittest.skip("processor prepends BOS to the text until the hub chat templates emit it")
    def test_subprocessor_defaults_0_text(self):
        pass

    def test_get_num_multimodal_tokens_matches_num_patches(self):
        processor = self.get_processor()

        for height, width in ((354, 536), (768, 1024), (100, 100)):
            image = Image.fromarray(np.random.randint(255, size=(height, width, 3), dtype=np.uint8))
            inputs = processor(text=[processor.image_token], images=[image], return_tensors="pt")
            predicted = processor._get_num_multimodal_tokens(image_sizes=[(height, width)])

            self.assertEqual(predicted["num_image_patches"][0], inputs["pixel_values"].shape[0])

    # Molmo2 takes at most one video per sample, so only the one-video-per-text half of the common test applies
    def test_get_num_multimodal_tokens_matches_processor_call_video(self):
        processor = self.get_processor()
        video_inputs = self.prepare_videos_inputs(batch_size=2)
        video_inputs = [video_inputs[0][:7], video_inputs[1][:7, :, :, :200]]
        video_sizes = [(len(video), *get_video_size(video)) for video in video_inputs]

        inputs = processor(
            text=[f"This is a video {processor.video_token}"] * len(video_inputs),
            videos=video_inputs,
            padding=True,
            do_sample_frames=False,
            return_text_replacement_offsets=True,
            return_tensors="pt",
        )
        num_video_tokens = processor._get_num_multimodal_tokens(video_sizes=video_sizes)["num_video_tokens"]
        self.assertListEqual(self._count_embed_tokens(processor, inputs, "video"), num_video_tokens)

    @unittest.skip(
        reason="Hub processor_config.json has use_single_crop_col_tokens=False, which differs from the __init__ "
        "default of None when building from components."
    )
    def test_processor_from_pretrained_vs_from_components(self):
        pass
