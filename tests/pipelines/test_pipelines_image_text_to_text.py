# Copyright 2024 The HuggingFace Team. All rights reserved.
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

import base64
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from transformers import MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING, is_vision_available
from transformers.pipelines import ImageTextToTextPipeline, pipeline
from transformers.testing_utils import (
    CaptureLogger,
    Expectations,
    is_pipeline_test,
    require_deterministic_for_xpu,
    require_torch,
    require_torchvision,
    require_vision,
    slow,
)
from transformers.utils import logging

from .test_pipelines_common import ANY


if is_vision_available():
    from PIL import Image
else:

    class Image:
        @staticmethod
        def open(*args, **kwargs):
            pass


@is_pipeline_test
@require_vision
class ImageTextToTextPipelineTests(unittest.TestCase):
    model_mapping = MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING

    @require_torch
    @require_torchvision
    def test_mixed_text_image_batch_real_photo(self):
        import torch

        pipe = pipeline("image-text-to-text", model="trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration")
        photo = Image.open("./tests/fixtures/tests_samples/COCO/000000039769.png").convert("RGB")
        visual = [
            {
                "role": "user",
                "content": [{"type": "image", "image": photo}, {"type": "text", "text": "Describe the photograph."}],
            }
        ]
        textual = [{"role": "user", "content": [{"type": "text", "text": "Say hello."}]}]
        options = {"max_new_tokens": 1, "return_tensors": True, "generate_kwargs": {"do_sample": False}}
        for chats in ((visual, textual), (textual, visual)):
            individual = [
                torch.as_tensor(pipe(text=chat, **options)[0]["generated_token_ids"])[-1].item() for chat in chats
            ]
            batched = pipe(text=list(chats), batch_size=2, **options)
            self.assertEqual(
                [torch.as_tensor(result[0]["generated_token_ids"])[-1].item() for result in batched], individual
            )

    @require_torch
    @require_torchvision
    def test_native_chat_batching_variable_image_counts(self):
        import torch

        pipe = pipeline(
            "image-text-to-text",
            model="HuggingFaceTB/SmolVLM2-256M-Video-Instruct",
        )
        image = Image.new("RGB", (64, 64), color="red")

        def make_chat(count):
            return [
                {
                    "role": "user",
                    "content": (
                        [{"type": "image", "image": image} for _ in range(count)]
                        + [{"type": "text", "text": "Describe."}]
                    ),
                }
            ]

        chats = [make_chat(1), make_chat(2)]

        options = {
            "max_new_tokens": 1,
            "return_tensors": True,
            "generate_kwargs": {"do_sample": False},
        }

        individual = [
            torch.as_tensor(pipe(text=chat, **options)[0]["generated_token_ids"])[-1].item() for chat in chats
        ]

        for order in ((0, 1), (1, 0)):
            ordered = [chats[i] for i in order]

            with patch.object(
                pipe.processor,
                "apply_chat_template",
                wraps=pipe.processor.apply_chat_template,
            ) as processor_call:
                outputs = pipe(text=ordered, batch_size=2, **options)

            self.assertEqual(processor_call.call_count, 1)
            self.assertEqual(len(outputs), 2)
            self.assertEqual(
                [result[0]["input_text"] for result in outputs],
                ordered,
            )
            self.assertEqual(
                [torch.as_tensor(result[0]["generated_token_ids"])[-1].item() for result in outputs],
                [individual[i] for i in order],
            )

    @require_torch
    @require_torchvision
    def test_native_chat_batching_prefill_and_last_batch(self):
        pipe = pipeline(
            "image-text-to-text",
            model="trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration",
        )

        image = Image.new("RGB", (64, 64), color="red")
        visual = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": "Describe."},
                ],
            }
        ]
        textual = [
            {
                "role": "user",
                "content": [{"type": "text", "text": "Hello."}],
            }
        ]
        prefilled = textual + [{"role": "assistant", "content": "My answer is"}]

        options = {
            "max_new_tokens": 1,
            "return_full_text": True,
            "generate_kwargs": {"do_sample": False},
        }

        chats = [visual, textual, prefilled, textual, visual]
        individual = [pipe(text=chat, **options) for chat in chats]

        with patch.object(
            pipe.processor,
            "apply_chat_template",
            wraps=pipe.processor.apply_chat_template,
        ) as processor_call:
            outputs = pipe(text=chats, batch_size=3, **options)

        self.assertEqual(outputs, individual)
        # First batch: two continuation groups. Final batch: one group.
        self.assertEqual(processor_call.call_count, 3)

        # Verify the original batch_size=1 behavior remains unchanged.
        self.assertEqual(
            pipe(text=chats, batch_size=1, **options),
            individual,
        )

    @require_torch
    def test_string_assistant_prefill_full_text(self):
        import copy

        pipe = pipeline(
            "image-text-to-text",
            model="hf-internal-testing/tiny-random-Qwen2VLForConditionalGeneration",
        )
        messages = [
            {"role": "user", "content": [{"type": "text", "text": "Hello!"}]},
            {"role": "assistant", "content": "My answer is"},
        ]
        original = copy.deepcopy(messages)

        new_text = pipe(
            text=messages,
            return_full_text=False,
            continue_final_message=True,
            generate_kwargs={"max_new_tokens": 2, "do_sample": False},
        )[0]["generated_text"]

        full_text = pipe(
            text=messages,
            return_full_text=True,
            continue_final_message=True,
            generate_kwargs={"max_new_tokens": 2, "do_sample": False},
        )[0]["generated_text"]

        self.assertEqual(full_text[-1]["role"], "assistant")
        self.assertEqual(full_text[-1]["content"], "My answer is" + new_text)
        self.assertEqual(messages, original)

    @require_torch
    def test_multiple_candidates_tiny_model(self):
        pipe = pipeline(
            "image-text-to-text",
            model="trl-internal-testing/tiny-LlavaForConditionalGeneration",
            max_new_tokens=2,
        )
        kwargs = {"num_beams": 2, "num_return_sequences": 2, "do_sample": False}

        single = pipe(text="Hello", generate_kwargs=kwargs)
        batched = pipe(text=["Hello", "World"], batch_size=2, generate_kwargs=kwargs)

        self.assertEqual(len(single), 2)
        self.assertEqual([len(group) for group in batched], [2, 2])

    @require_torch
    @require_torchvision
    def test_batched_generation_left_pads_decoder_only_model(self):
        # The Qwen2.5-VL tokenizer pads on the right by default, which breaks batched decoder-only generation
        pipe = pipeline("image-text-to-text", model="trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration")
        image = Image.new("RGB", (64, 64), color=(120, 30, 200))
        messages = [
            [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": text}]}]
            for text in ("Describe.", "Describe the colors, the shapes and the overall layout of this picture.")
        ]
        kwargs = {"max_new_tokens": 6, "do_sample": False}

        single = [pipe(text=chat, generate_kwargs=kwargs, return_full_text=False) for chat in messages]
        batched = pipe(text=messages, batch_size=2, generate_kwargs=kwargs, return_full_text=False)
        self.assertEqual(batched, single)

    @require_torch
    @require_torchvision
    def test_batched_generation_tokenizer_and_feature_extractor_on_different_sides(self):
        # The Gemma 4 tokenizer pads on the left and its audio feature extractor on the right
        pipe = pipeline("image-text-to-text", model="trl-internal-testing/tiny-Gemma4ForConditionalGeneration")
        image = Image.new("RGB", (64, 64), color=(120, 30, 200))
        messages = [
            [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": text}]}]
            for text in ("Describe.", "Describe the colors, the shapes and the overall layout of this picture.")
        ]
        kwargs = {"max_new_tokens": 6, "do_sample": False}

        single = [pipe(text=chat, generate_kwargs=kwargs, return_full_text=False) for chat in messages]
        batched = pipe(text=messages, batch_size=2, generate_kwargs=kwargs, return_full_text=False)
        self.assertEqual(batched, single)

    @require_torch
    def test_return_tensors_with_chat_input(self):
        pipe = pipeline(
            "image-text-to-text",
            model="trl-internal-testing/tiny-LlavaForConditionalGeneration",
            max_new_tokens=2,
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "url": "./tests/fixtures/tests_samples/COCO/000000039769.png"},
                    {"type": "text", "text": "What is this?"},
                ],
            }
        ]

        outputs = pipe(text=messages, return_tensors=True)

        self.assertEqual(outputs[0]["input_text"], messages)

    def test_generate_kwargs_not_mutated_tiny_llava(self):
        pipe = pipeline(
            "image-text-to-text",
            model="trl-internal-testing/tiny-LlavaForConditionalGeneration",
        )
        generate_kwargs = {"do_sample": False}

        # Reuse the exact same caller-owned dictionary across calls.
        for max_new_tokens in (2, 3):
            pipe(
                text="Hello",
                generate_kwargs=generate_kwargs,
                max_new_tokens=max_new_tokens,
            )
            self.assertEqual(generate_kwargs, {"do_sample": False})

    def get_test_pipeline(self, model, tokenizer, processor, image_processor, dtype="float32"):
        pipe = ImageTextToTextPipeline(model=model, processor=processor, dtype=dtype, max_new_tokens=10)
        image_token = getattr(processor.tokenizer, "image_token", "")
        examples = [
            {
                "images": Image.open("./tests/fixtures/tests_samples/COCO/000000039769.png"),
                "text": f"{image_token}This is a ",
            },
            {
                "images": "./tests/fixtures/tests_samples/COCO/000000039769.png",
                "text": f"{image_token}Here I see a ",
            },
        ]
        return pipe, examples

    def run_pipeline_test(self, pipe, examples):
        outputs = pipe(examples[0].get("images"), text=examples[0].get("text"))
        self.assertEqual(
            outputs,
            [
                {"input_text": ANY(str), "generated_text": ANY(str)},
            ],
        )

    def test_stop_sequence_without_generate_kwargs(self):
        pipe = object.__new__(ImageTextToTextPipeline)
        tokenizer = object()
        pipe.processor = SimpleNamespace(tokenizer=tokenizer)

        _, forward_kwargs, _ = pipe._sanitize_parameters(stop_sequence=".", max_new_tokens=3)
        self.assertEqual(
            forward_kwargs["generate_kwargs"],
            {"stop_strings": ["."], "tokenizer": tokenizer, "max_new_tokens": 3},
        )

    def test_preprocess_empty_processor_kwargs_not_leaked(self):
        pipe = pipeline("image-text-to-text", model="llava-hf/llava-interleave-qwen-0.5b-hf")
        logger = logging.get_logger("transformers.processing_utils")
        logger.warning_once.cache_clear()  # clear cache before each call

        # Empty dict is explicit: nothing extra should reach the processor, so no warning raised
        with CaptureLogger(logger) as cl:
            pipe.preprocess("a single prompt", processor_kwargs={}, unrelated_kwarg=True)
        self.assertEqual(cl.out, "")

        # When `processor_kwargs` is omitted, it passes all kwargs to processor raising a warning
        logger.warning_once.cache_clear()
        with CaptureLogger(logger) as cl:
            pipe.preprocess("a single prompt", unrelated_kwarg=True)
        self.assertEqual(
            cl.out,
            "Keyword argument `unrelated_kwarg` is not a valid argument for this processor and will be ignored.\n",
        )

    @require_torch
    def test_small_model_pt_token_text_only(self):
        pipe = pipeline("image-text-to-text", model="llava-hf/llava-interleave-qwen-0.5b-hf")
        text = "What is the capital of France? Assistant:"

        outputs = pipe(text=text)
        self.assertEqual(
            outputs,
            [
                {
                    "input_text": "What is the capital of France? Assistant:",
                    "generated_text": "What is the capital of France? Assistant: The capital of France is Paris.",
                }
            ],
        )

        messages = [
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Write a poem on Hugging Face, the company"},
                    ],
                },
            ],
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What is the capital of France?"},
                    ],
                },
            ],
        ]
        outputs = pipe(text=messages)
        EXPECTED_CONTENT = Expectations(
            {
                (
                    "cuda",
                    8,
                ): "Hugging Face, a company of minds\nWith tools and services that make our lives easier\nFrom natural language processing\nTo machine learning and more, they've got it all\n\nThey've made it possible for us to be more\nInformed and efficient, with their tools and services\nFrom image and speech recognition\nTo text and language translation, they've got it all\n\nThey've made it possible for us to be more\nInformed and efficient, with their tools and services\nFrom image and speech recognition\nTo text and language translation, they've got it all\n\nThey've made it possible for us to be more\nInformed and efficient, with their tools and services\nFrom image and speech recognition\nTo text and language translation, they've got it all\n\nThey've made it possible for us to be more\nInformed and efficient, with their tools and services\nFrom image and speech recognition\nTo text and language translation, they've got it all\n\nThey've made it possible for us to be more\nInformed and efficient, with their tools and services\nFrom image and speech recognition\nTo text and language translation, they've got it all\n\nThey've made it possible for us to be more\nInformed and efficient, with their tools and",
                (
                    "rocm",
                    (9, 4),
                ): "Hugging Face, a company of minds\nWith tools and services that make our lives easier\nFrom natural language processing\nTo machine learning and more, they do it all\n\nThey help us to create and share\nContent that is both true and true\nAnd make the world a better place\nWith their tools and services, we can do it all\n\nFrom image and video to text and speech\nThey make it all possible\nWith their tools and services, we can do it all\nAnd make the world a better place\n\nSo let us embrace and use\nHugging Face's tools and services\nTo create and share\nContent that is true and true\nAnd make the world a better place.",
                (
                    "xpu",
                    3,
                ): "Hugging Face, a company of minds\nWith tools and services that make our lives easier\nFrom natural language processing\nTo machine learning and more, they do it all\n\nThey help us to create and share\nContent that's both engaging and informative\nWith their tools, we can write\nAnd create stories that are both true and true\n\nThey help us to analyze\nAnd make sense of data that's hard to see\nWith their tools, we can see\nAnd make sense of the world around us\n\nThey help us to create\nAnd share content that's both true and true\nWith their tools, we can see\nAnd make sense of the world around us\n\nSo here's to Hugging Face, a company of minds\nWith tools and services that make our lives easier\nFrom natural language processing\nTo machine learning and more, they do it all\n\nThank you, Hugging Face, for all you do\nWith tools and services that make our lives easier\nSo here's to you, and all the great things you do",
            }
        ).get_expectation()
        self.assertEqual(
            outputs,
            [
                [
                    {
                        "input_text": [
                            {
                                "role": "user",
                                "content": [{"type": "text", "text": "Write a poem on Hugging Face, the company"}],
                            }
                        ],
                        "generated_text": [
                            {
                                "role": "user",
                                "content": [{"type": "text", "text": "Write a poem on Hugging Face, the company"}],
                            },
                            {
                                "role": "assistant",
                                "content": EXPECTED_CONTENT,
                            },
                        ],
                    }
                ],
                [
                    {
                        "input_text": [
                            {
                                "role": "user",
                                "content": [{"type": "text", "text": "What is the capital of France?"}],
                            }
                        ],
                        "generated_text": [
                            {
                                "role": "user",
                                "content": [{"type": "text", "text": "What is the capital of France?"}],
                            },
                            {"role": "assistant", "content": "Paris"},
                        ],
                    }
                ],
            ],
        )

    @require_torch
    @require_deterministic_for_xpu
    def test_small_model_pt_token(self):
        pipe = pipeline("image-text-to-text", model="llava-hf/llava-interleave-qwen-0.5b-hf")
        image = "./tests/fixtures/tests_samples/COCO/000000039769.png"
        text = "<image> What this is? Assistant: This is"

        outputs = pipe(image, text=text)
        EXPECTED_CONTENT = Expectations(
            {
                (
                    "cuda",
                    8,
                ): "<image> What this is? Assistant: This is a photo of two cats lying on a pink blanket. The cats are sleeping and appear to be comfortable. The photo captures a moment of tranquility and companionship between the two feline friends.",
                (
                    "rocm",
                    (9, 4),
                ): "<image> What this is? Assistant: This is a photo of two cats lying on a pink blanket. The cats are facing the camera, and they appear to be sleeping or resting. The blanket is placed on a couch, and the cats are positioned in such a way that they are facing the camera. The image captures a peaceful moment between the two cats, and it's a great way to showcase their cuteness and relaxed demeanor.",
                (
                    "xpu",
                    3,
                ): "<image> What this is? Assistant: This is a photo of two cats lying on a pink blanket. The cats are facing the camera, and they appear to be sleeping or resting. The blanket is placed on a surface that looks like a couch or a chair, and it is covered with a soft fabric. The cats' fur is a mix of black, white, and brown, and they have a variety of patterns on their bodies. The image captures a moment of tranquility and companionship between the cats.",
            }
        ).get_expectation()
        self.assertEqual(
            outputs,
            [
                {
                    "input_text": "<image> What this is? Assistant: This is",
                    "generated_text": EXPECTED_CONTENT,
                }
            ],
        )

        outputs = pipe([image, image], text=[text, text])
        EXPECTED_CONTENT = Expectations(
            {
                (
                    "cuda",
                    8,
                ): "<image> What this is? Assistant: This is a photo of two cats lying on a pink blanket. The cats are facing the camera, and they appear to be sleeping or resting. The blanket is placed on a couch, and the cats are positioned in such a way that they are facing the camera. The image captures a peaceful moment between the two cats, and it's a great way to showcase their cuteness and relaxed demeanor.",
                (
                    "rocm",
                    (9, 4),
                ): "<image> What this is? Assistant: This is a photo of two cats lying on a pink blanket. The cats are facing the camera, and they appear to be sleeping or resting. The blanket is placed on a couch, and the overall setting is cozy and comfortable.",
                (
                    "xpu",
                    3,
                ): "<image> What this is? Assistant: This is a photo of two cats lying on a pink blanket. The cats are facing the camera, and they appear to be sleeping or resting. The blanket is placed on a surface that looks like a couch or a chair, and it is covered with a soft fabric. The cats' fur is a mix of black, white, and brown, and they have a variety of patterns on their bodies. The image captures a moment of tranquility and companionship between the cats.",
            }
        ).get_expectation()
        self.assertEqual(
            outputs,
            [
                {
                    "input_text": "<image> What this is? Assistant: This is",
                    "generated_text": EXPECTED_CONTENT,
                },
                {
                    "input_text": "<image> What this is? Assistant: This is",
                    "generated_text": EXPECTED_CONTENT,
                },
            ],
        )

    @require_torch
    def test_consistent_batching_behaviour(self):
        pipe = pipeline("image-text-to-text", model="microsoft/kosmos-2-patch14-224")
        image = "./tests/fixtures/tests_samples/COCO/000000039769.png"
        prompt = "a photo of"

        outputs = pipe([image, image], text=[prompt, prompt], max_new_tokens=10)
        outputs_batched = pipe([image, image], text=[prompt, prompt], batch_size=2, max_new_tokens=10)
        self.assertEqual(outputs, outputs_batched)

    @slow
    @require_torch
    def test_model_pt_chat_template_with_response_template_prefix(self):
        # When the chat template pre-writes the start of the assistant message (here, an
        # opening <think> block), the pipeline must pass the prompt to `parse_response` as
        # `prefix=` so that generated text is correctly routed into the prefilled region.
        pipe = pipeline("image-text-to-text", model="llava-hf/llava-interleave-qwen-0.5b-hf")
        pipe.processor.chat_template = (
            "{% for message in messages %}"
            "{{ '<|im_start|>' + message['role'] + '\n' }}"
            "{% for item in message['content'] %}"
            "{% if item['type'] == 'image' %}{{ '<image>' }}"
            "{% elif item['type'] == 'text' %}{{ item['text'] }}{% endif %}"
            "{% endfor %}"
            "{{ '<|im_end|>' + '\n' }}"
            "{% endfor %}"
            "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n<think>\n' }}{% endif %}"
        )
        pipe.tokenizer.response_template = {
            "defaults": {"role": "assistant"},
            "start_anchor": "<|im_start|>assistant\n",
            "fields": {
                "reasoning_content": {"open": "<think>", "close": "</think>", "content": "text"},
                "content": {"close": "<|im_end|>", "content": "text"},
            },
        }
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What's in this image?"},
                    {
                        "type": "image",
                        "url": "https://huggingface.co/datasets/hf-internal-testing/transformers-synthetic-assets/resolve/main/images/statue_of_liberty.jpg",
                    },
                ],
            }
        ]
        outputs = pipe(text=messages, do_sample=False, max_new_tokens=10)
        parsed_message = outputs[0]["generated_text"][-1]
        # The model never emits </think> here, so everything it generates stays inside the
        # `reasoning_content` region opened by the chat template in the prompt. Without `prefix=`,
        # the parser would never see the opening <think> and would mis-route the generated
        # text into `content` instead.
        self.assertEqual(parsed_message["role"], "assistant")
        self.assertIn("reasoning_content", parsed_message)
        self.assertNotIn("content", parsed_message)
        self.assertIsInstance(parsed_message["reasoning_content"], str)
        self.assertGreater(len(parsed_message["reasoning_content"]), 0)

    @slow
    @require_torch
    def test_model_pt_chat_template(self):
        pipe = pipeline("image-text-to-text", model="llava-hf/llava-interleave-qwen-0.5b-hf")
        image_ny = "https://huggingface.co/datasets/hf-internal-testing/transformers-synthetic-assets/resolve/main/images/statue_of_liberty.jpg"
        image_chicago = "https://huggingface.co/datasets/hf-internal-testing/transformers-synthetic-assets/resolve/main/images/skyline_chicago.jpg"
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What’s the difference between these two images?"},
                    {"type": "image"},
                    {"type": "image"},
                ],
            }
        ]
        # Deprecated behavior should raise an error after v5
        with self.assertRaises(ValueError):
            outputs = pipe([image_ny, image_chicago], text=messages, return_full_text=True, max_new_tokens=10)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What’s the difference between these two images?"},
                    {"type": "image", "url": image_ny},
                    {"type": "image", "url": image_chicago},
                ],
            }
        ]
        outputs = pipe(text=messages, return_full_text=True, max_new_tokens=10)
        EXPECTED_CONTENT = Expectations(
            {
                (None, None): "The first image shows a statue of the Statue of",
            }
        ).get_expectation()

        self.assertEqual(
            outputs,
            [
                {
                    "input_text": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "What’s the difference between these two images?"},
                                {
                                    "type": "image",
                                    "url": "https://huggingface.co/datasets/hf-internal-testing/transformers-synthetic-assets/resolve/main/images/statue_of_liberty.jpg",
                                },
                                {
                                    "type": "image",
                                    "url": "https://huggingface.co/datasets/hf-internal-testing/transformers-synthetic-assets/resolve/main/images/skyline_chicago.jpg",
                                },
                            ],
                        }
                    ],
                    "generated_text": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "What’s the difference between these two images?"},
                                {
                                    "type": "image",
                                    "url": "https://huggingface.co/datasets/hf-internal-testing/transformers-synthetic-assets/resolve/main/images/statue_of_liberty.jpg",
                                },
                                {
                                    "type": "image",
                                    "url": "https://huggingface.co/datasets/hf-internal-testing/transformers-synthetic-assets/resolve/main/images/skyline_chicago.jpg",
                                },
                            ],
                        },
                        {
                            "role": "assistant",
                            "content": EXPECTED_CONTENT,
                        },
                    ],
                }
            ],
        )

    @slow
    @require_torch
    def test_model_pt_chat_template_continue_final_message(self):
        pipe = pipeline("image-text-to-text", model="llava-hf/llava-interleave-qwen-0.5b-hf")
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": "https://huggingface.co/datasets/hf-internal-testing/transformers-synthetic-assets/resolve/main/images/qwen_vl_demo.jpeg",
                    },
                    {"type": "text", "text": "Describe this image."},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "There is a dog and"},
                ],
            },
        ]
        outputs = pipe(text=messages, max_new_tokens=10)
        self.assertEqual(
            outputs,
            [
                {
                    "input_text": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image",
                                    "image": "https://huggingface.co/datasets/hf-internal-testing/transformers-synthetic-assets/resolve/main/images/qwen_vl_demo.jpeg",
                                },
                                {"type": "text", "text": "Describe this image."},
                            ],
                        },
                        {"role": "assistant", "content": [{"type": "text", "text": "There is a dog and"}]},
                    ],
                    "generated_text": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image",
                                    "image": "https://huggingface.co/datasets/hf-internal-testing/transformers-synthetic-assets/resolve/main/images/qwen_vl_demo.jpeg",
                                },
                                {"type": "text", "text": "Describe this image."},
                            ],
                        },
                        {
                            "role": "assistant",
                            "content": [
                                {"type": "text", "text": "There is a dog and a cat in the image. The dog is located"}
                            ],
                        },
                    ],
                },
            ],
        )

    @slow
    @require_torch
    def test_model_pt_chat_template_new_text(self):
        pipe = pipeline("image-text-to-text", model="llava-hf/llava-interleave-qwen-0.5b-hf")
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": "https://huggingface.co/datasets/hf-internal-testing/transformers-synthetic-assets/resolve/main/images/qwen_vl_demo.jpeg",
                    },
                    {"type": "text", "text": "Describe this image."},
                ],
            }
        ]
        outputs = pipe(text=messages, return_full_text=False, max_new_tokens=10)
        self.assertEqual(
            outputs,
            [
                {
                    "input_text": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image",
                                    "image": "https://huggingface.co/datasets/hf-internal-testing/transformers-synthetic-assets/resolve/main/images/qwen_vl_demo.jpeg",
                                },
                                {"type": "text", "text": "Describe this image."},
                            ],
                        }
                    ],
                    "generated_text": "The image presents a vibrant and dynamic scene. Domin",
                },
            ],
        )

    @slow
    @require_torch
    def test_model_pt_chat_template_image_url(self):
        pipe = pipeline("image-text-to-text", model="llava-hf/llava-interleave-qwen-0.5b-hf")
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "https://huggingface.co/datasets/hf-internal-testing/transformers-synthetic-assets/resolve/main/images/statue_of_liberty.jpg"
                        },
                    },
                    {"type": "text", "text": "Describe this image in one sentence."},
                ],
            }
        ]
        outputs = pipe(text=messages, return_full_text=False, max_new_tokens=10)[0]["generated_text"]
        self.assertEqual(outputs, "A statue of liberty in the foreground next to a")

    @slow
    @require_torch
    def test_model_pt_chat_template_image_url_base64(self):
        with open("./tests/fixtures/tests_samples/COCO/000000039769.png", "rb") as image_file:
            base64_image = base64.b64encode(image_file.read()).decode("utf-8")

        pipe = pipeline("image-text-to-text", model="llava-hf/llava-onevision-qwen2-0.5b-ov-hf")
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
                    },
                    {"type": "text", "text": "Describe this image in one sentence."},
                ],
            }
        ]
        outputs = pipe(text=messages, return_full_text=False, max_new_tokens=10)[0]["generated_text"]
        self.assertEqual(outputs, "Two cats are sleeping on a pink blanket, with")
