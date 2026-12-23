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
"""Testing suite for the PyTorch Molmo3 model."""

import unittest

from transformers import (
    AutoProcessor,
    Molmo3Config,
    Molmo3ForConditionalGeneration,
    Molmo3Model,
    is_torch_available,
    is_vision_available,
)
from transformers.testing_utils import (
    Expectations,
    require_deterministic_for_xpu,
    require_torch,
    require_torch_accelerator,
    require_vision,
    slow,
    torch_device,
)

from ..._helpers import floats_tensor
from ...test_memory_cleanup_mixin import MemoryCleanupMixin
from ...test_processing_common import url_to_local_path
from ...unittest_compat import UnittestCompatMixin
from ...vlm_tester import VLMModelTest, VLMModelTester


if is_torch_available():
    import torch


if is_vision_available():
    from transformers.image_utils import load_image


class Molmo3VisionText2TextModelTester(VLMModelTester):
    base_model_class = Molmo3Model
    config_class = Molmo3Config
    conditional_generation_class = Molmo3ForConditionalGeneration

    small_config_overrides = {
        "image_size": 378,
        "patch_size": 14,
        "num_image_tokens": 32,
        "hidden_size": 32,
        "intermediate_size": 37,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "num_hidden_layers": 2,
        "hidden_act": "silu",
        "max_position_embeddings": 512,
        "bos_token_id": 0,
        "eos_token_id": 1,
        "pad_token_id": 2,
        "image_start_token_id": 3,
        "image_end_token_id": 4,
        "image_patch_id": 5,
        "image_low_res_id": 6,
        "low_res_image_start_token_id": 8,
        "frame_start_token_id": 9,
        "frame_end_token_id": 10,
        "point_patch_id": 11,
        "point_subpatch_id": 12,
        "point_loc_id": 13,
        "seg_mask_id": 14,
        "center_patch_id": 15,
        "vision_feature_layer": [1, 0],
        "point_query_dims": [16, 16, 8],
        "subpatch_hidden_size": 16,
        "patch_position_embedding_size": 16,
    }

    @classmethod
    def get_small_config_defaults(cls, **kwargs):
        values = super().get_small_config_defaults(**kwargs)
        values["image_token_id"] = values["image_patch_id"]
        values["vision_image_size"] = [values["image_size"], values["image_size"]]
        values["adapter_text_hidden_size"] = values["hidden_size"]
        return values

    @property
    def _special_token_ids(self):
        # All vision and grounding tokens: they never appear as random text tokens
        return super()._special_token_ids | set(range(self.image_start_token_id, self.center_patch_id + 1))

    def create_pixel_values(self, batch_size: int | None = None):
        batch_size = batch_size if batch_size is not None else self.batch_size
        num_patches = (self.image_size // self.patch_size) ** 2
        return floats_tensor([batch_size, num_patches, self.patch_size * self.patch_size * self.num_channels])

    def place_image_tokens(self, input_ids, config):
        input_ids = input_ids.clone()
        input_ids[:, -1] = self.pad_token_id
        input_ids[:, : self.num_image_tokens] = self.image_patch_id
        return input_ids

    def get_additional_inputs(self, config, input_ids, pixel_values, batch_size: int | None = None):
        batch_size = batch_size if batch_size is not None else input_ids.shape[0]
        grid = self.image_size // self.patch_size
        # The pooling indices of each image index its own patches
        image_token_pooling = torch.randint(
            0, grid * grid, (batch_size * self.num_image_tokens, 4), device=torch_device
        )
        rows, cols = torch.meshgrid(torch.arange(grid), torch.arange(grid), indexing="ij")
        positions = torch.stack([torch.zeros_like(rows), rows, cols], dim=-1).reshape(1, grid * grid, 3)
        mm_token_type_ids = torch.zeros_like(input_ids)
        mm_token_type_ids[input_ids == self.image_patch_id] = 1
        return {
            "mm_token_type_ids": mm_token_type_ids,
            "image_token_pooling": image_token_pooling,
            "image_grids": torch.tensor([[4, 4, 4, 4]] * batch_size, device=torch_device),
            "image_num_crops": torch.ones(batch_size, dtype=torch.long, device=torch_device),
            "image_position_ids": positions.repeat(batch_size, 1, 1).to(torch_device),
        }


@require_torch
class Molmo3ModelTest(VLMModelTest, UnittestCompatMixin):
    """
    Model tester for `Molmo3ForConditionalGeneration`.
    """

    model_tester_class = Molmo3VisionText2TextModelTester
    additional_model_inputs = ["mm_token_type_ids"]
    # The grounding head only runs during generation
    test_all_params_have_gradient = False

    def setUp(self):
        super().setUp()
        self.skip_unsupported_generate()

    def skip_unsupported_generate(self):
        unsupported_tests = {
            "test_assisted_decoding_matches_greedy_search_0_random",
            "test_assisted_decoding_matches_greedy_search_1_same",
            "test_assisted_decoding_sample",
            "test_multimodal_beam_expansion",
            "test_beam_sample_generate",
            "test_beam_sample_generate_dict_output",
            "test_beam_search_generate",
            "test_beam_search_generate_dict_output",
            "test_beam_search_generate_dict_outputs_use_cache",
            "test_cached_decode_matches_cacheless",
            "test_generate_from_inputs_embeds_1_beam_search",
            "test_greedy_generate_dict_outputs",
            "test_model_parallel_beam_search",
            "test_prompt_lookup_decoding_matches_greedy_search",
            "test_sample_generate_dict_output",
        }
        if self._testMethodName in unsupported_tests:
            self.skipTest(
                reason="With images, `generate` keeps a grounding state per batch row: beam search, "
                "`num_return_sequences > 1`, assisted decoding and decoding without cache are not supported"
            )

    def _video_features_prepare_config_and_inputs(self):
        # The generic helper only renames `pixel_values`; `get_video_features` also needs the pooling indices and patch
        # positions under their video names and a `[num_frames, rows, cols]` grid per video.
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        batch_size = inputs_dict["image_grids"].shape[0]
        inputs_dict = {
            "pixel_values_videos": inputs_dict["pixel_values"],
            "video_token_pooling": inputs_dict["image_token_pooling"],
            # One frame per video, as each image of the tester has one crop
            "video_grids": torch.tensor([[1, 8, 4]] * batch_size, device=torch_device),
            "video_position_ids": inputs_dict["image_position_ids"],
        }
        return config, inputs_dict

    @unittest.skip(
        "With images, `generate` needs `input_ids` along with `inputs_embeds` (the grounding head reads the image "
        "token positions from them), and this test generates from `inputs_embeds` alone"
    )
    def test_generate_from_inputs_embeds_with_static_cache(self):
        pass

    def test_generate_from_inputs_embeds_0_greedy(self):
        with self.assertRaisesRegex(ValueError, "needs `input_ids` along with `inputs_embeds`"):
            super().test_generate_from_inputs_embeds_0_greedy()

    @unittest.skip(
        reason="Molmo3 always builds an attention mask in the forward (block-sequence mask for images), and SDPA "
        "cannot dispatch masked attention to the flash kernel"
    )
    def test_sdpa_can_dispatch_on_flash(self):
        pass


def point_indices(grounding) -> list[list[int]]:
    return [point.tolist() for point in grounding.point_indices]


def mask_indices(grounding) -> list[int]:
    return [int(index) for index in grounding.mask_indices]


@slow
@require_torch_accelerator
@require_vision
class Molmo3IntegrationTest(MemoryCleanupMixin, unittest.TestCase):
    r"""Greedy decoded texts and groundings match the reference implementation (bfloat16, SDPA, H100).
    The first-step logits are those of this implementation on the same setup: they differ from the standalone
    ones by a few bfloat16 ulps, as its vision attention runs in float32.
    """

    model_id = "allenai/Molmo3-4B"

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.model = Molmo3ForConditionalGeneration.from_pretrained(
            cls.model_id, dtype=torch.bfloat16, device_map=torch_device
        ).eval()
        cls.processor = AutoProcessor.from_pretrained(cls.model_id)

    def _generate(self, messages, max_new_tokens, processor_kwargs=None):
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs=processor_kwargs,
        ).to(torch_device)
        output = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            return_dict_in_generate=True,
            output_logits=True,
        )
        # Keep the size of the images of each chat for `post_process_grounding`.
        conversations = messages if isinstance(messages[0], list) else [messages]
        inputs["target_sizes"] = [
            [
                load_image(block["url"]).size[::-1]
                for message in conversation
                if not isinstance(message["content"], str)
                for block in message["content"]
                if block["type"] == "image"
            ]
            for conversation in conversations
        ]
        generated_ids = output.sequences[:, inputs["input_ids"].shape[1] :]
        return output, generated_ids, inputs

    def post_process_grounding(self, generated_ids, output, inputs):
        return self.processor.post_process_grounding(
            generated_ids, output.grounding, inputs, target_sizes=inputs["target_sizes"]
        )

    def test_text(self):
        messages = [
            {
                "role": "user",
                "content": [{"type": "text", "text": "Explain in one sentence why the sky is usually blue."}],
            }
        ]
        output, generated_ids, inputs = self._generate(messages, max_new_tokens=20)

        EXPECTED_LOGITS = Expectations(
            {
                ("cuda", 8): [[-11.4375, -10.875, -12.6875, -13.8125, -14.5625]],
                ("cuda", 9): [[-11.375, -10.875, -12.625, -13.75, -14.5625]],
                ("xpu", 5): [[-11.375, -10.9375, -12.6875, -13.8125, -14.5625]],
                ("tpu", None): [[-11.3750, -10.8750, -12.6250, -13.8125, -14.5625]],
            }
        )  # fmt: skip
        expected_logits = torch.tensor(EXPECTED_LOGITS.get_expectation(), device=torch_device)
        torch.testing.assert_close(output.logits[0][:, :5].float(), expected_logits, atol=1e-4, rtol=0)

        EXPECTED_DECODED_TEXT = Expectations(
            {
                ("cuda", 9): (
                    "The sky is usually blue because molecules in the Earth's atmosphere scatter shorter wavelengths of "
                    "light (blue)"
                ),
                ("xpu", 5): (
                    "The sky is usually blue because molecules in the Earth's atmosphere scatter shorter wavelengths of "
                    "light (blue)"
                ),
                ("tpu", None): (
                    "The sky is usually blue because molecules in the Earth's atmosphere scatter shorter wavelengths of "
                    "light (blue)"
                ),
            }
        )  # fmt: skip
        decoded_text = self.processor.decode(generated_ids[0], skip_special_tokens=False)
        self.assertEqual(decoded_text, EXPECTED_DECODED_TEXT.get_expectation())

    def test_caption(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "url": url_to_local_path(
                            "https://huggingface.co/datasets/hf-internal-testing/test-images/resolve/main/skimage/astronaut.png"
                        ),
                    },
                    {"type": "text", "text": "Describe this image."},
                ],
            }
        ]
        output, generated_ids, inputs = self._generate(messages, max_new_tokens=20)

        EXPECTED_LOGITS = Expectations(
            {
                ("cuda", 8): [[-10.5, -7.125, -10.875, -10.6875, -15.6875]],
                ("cuda", 9): [[-10.4375, -7.125, -10.875, -10.6875, -15.625]],
                ("xpu", 5): [[-10.5, -7.21875, -10.875, -10.6875, -15.6875]],
                ("tpu", None): [[-10.5000, -7.2500, -10.9375, -10.6875, -15.6875]],
            }
        )  # fmt: skip
        expected_logits = torch.tensor(EXPECTED_LOGITS.get_expectation(), device=torch_device)
        torch.testing.assert_close(output.logits[0][:, :5].float(), expected_logits, atol=1e-4, rtol=0)

        EXPECTED_DECODED_TEXT = Expectations(
            {
                ("cuda", 9): (
                    "This is a detailed photograph of a smiling Caucasian woman with short, light brown hair, wearing "
                    "an orange"
                ),
                ("xpu", 5): (
                    "This is a detailed photograph of a smiling Caucasian woman with short, light brown hair, wearing "
                    "an orange"
                ),
                ("tpu", None): (
                    "This is a detailed photograph of a smiling Caucasian woman with short, light brown hair, wearing "
                    "an orange"
                ),
            }
        )  # fmt: skip
        decoded_text = self.processor.decode(generated_ids[0], skip_special_tokens=False)
        self.assertEqual(decoded_text, EXPECTED_DECODED_TEXT.get_expectation())

    def test_pointing(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "url": url_to_local_path(
                            "https://huggingface.co/datasets/hf-internal-testing/test-images/resolve/main/skimage/coffee.png"
                        ),
                    },
                    {"type": "text", "text": "Point to the spoon."},
                ],
            }
        ]
        output, generated_ids, inputs = self._generate(messages, max_new_tokens=20)

        EXPECTED_LOGITS = Expectations(
            {
                ("cuda", 8): [[-17.625, -15.25, -15.375, -14.875, -17.25]],
                ("cuda", 9): [[-17.75, -15.3125, -15.375, -14.9375, -17.25]],
                ("xpu", 5): [[-17.625, -15.25, -15.3125, -14.875, -17.25]],
                ("tpu", None): [[-17.7500, -15.2500, -15.3125, -14.8125, -17.2500]],
            }
        )  # fmt: skip
        expected_logits = torch.tensor(EXPECTED_LOGITS.get_expectation(), device=torch_device)
        torch.testing.assert_close(output.logits[0][:, :5].float(), expected_logits, atol=1e-4, rtol=0)

        EXPECTED_DECODED_TEXT = Expectations(
            {
                ("cuda", 9): '<points coords="<|POINT_PATCH|><|POINT_SUBPATCH|><|POINT_LOC|>1<|POINT_PATCH|>">spoon</points><|im_end|>',
                ("xpu", 5): '<points coords="<|POINT_PATCH|><|POINT_SUBPATCH|><|POINT_LOC|>1<|POINT_PATCH|>">spoon</points><|im_end|>',
                ("tpu", None): '<points coords="<|POINT_PATCH|><|POINT_SUBPATCH|><|POINT_LOC|>1<|POINT_PATCH|>">spoon</points><|im_end|>',
            }
        )  # fmt: skip
        decoded_text = self.processor.decode(generated_ids[0], skip_special_tokens=False)
        self.assertEqual(decoded_text, EXPECTED_DECODED_TEXT.get_expectation())
        self.assertEqual(point_indices(output.grounding[0]), [[578, 0, 1]])

        element = self.post_process_grounding(generated_ids, output, inputs)[0][0]
        self.assertEqual((element["type"], element["label"]), ("points", "spoon"))
        self.assertEqual(element["image_index"].tolist(), [0])
        torch.testing.assert_close(element["points"], torch.tensor([[366.8, 281.5]]), atol=1.0, rtol=0)

    def test_counting(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "url": url_to_local_path(
                            "https://huggingface.co/datasets/hf-internal-testing/test-images/resolve/main/skimage/astronaut.png"
                        ),
                    },
                    {"type": "text", "text": "How many patches are on the suit? Point to them."},
                ],
            }
        ]
        output, generated_ids, inputs = self._generate(messages, max_new_tokens=32)

        EXPECTED_LOGITS = Expectations(
            {
                ("cuda", 8): [[-14.8125, -13.3125, -14.0625, -11.5625, -15.375]],
                ("cuda", 9): [[-14.6875, -13.25, -13.9375, -11.4375, -15.25]],
                ("xpu", 5): [[-14.8125, -13.3125, -14.0, -11.5625, -15.375]],
                ("tpu", None): [[-14.7500, -13.2500, -14.0000, -11.5000, -15.3125]],
            }
        )  # fmt: skip
        expected_logits = torch.tensor(EXPECTED_LOGITS.get_expectation(), device=torch_device)
        torch.testing.assert_close(output.logits[0][:, :5].float(), expected_logits, atol=1e-4, rtol=0)
        self.assertEqual(point_indices(output.grounding[0]), [[554, 3, 7], [594, 1, 5]])

        EXPECTED_DECODED_TEXT = Expectations(
            {
                ("cuda", 9): 'Counting the <points coords="12">patches on the suit</points> shows a total of 2.',
                ("xpu", 5): 'Counting the <points coords="12">patches on the suit</points> shows a total of 2.',
                ("tpu", None): 'Counting the <points coords="12">patches on the suit</points> shows a total of 2.',
            }
        )  # fmt: skip
        decoded_text = self.processor.decode(generated_ids[0], skip_special_tokens=True)
        self.assertEqual(decoded_text, EXPECTED_DECODED_TEXT.get_expectation())
        element = self.post_process_grounding(generated_ids, output, inputs)[0][0]
        self.assertEqual((element["type"], element["label"]), ("points", "patches on the suit"))
        torch.testing.assert_close(element["points"], torch.tensor([[304.7, 354.8], [171.1, 382.6]]), atol=1.0, rtol=0)

    def test_segmentation(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "url": url_to_local_path(
                            "https://huggingface.co/datasets/hf-internal-testing/test-images/resolve/main/skimage/chelsea.png"
                        ),
                    },
                    {"type": "text", "text": "Cut out the cat."},
                ],
            }
        ]
        output, generated_ids, inputs = self._generate(messages, max_new_tokens=20)

        EXPECTED_LOGITS = Expectations(
            {
                ("cuda", 9): [[-17.5, -15.4375, -16.5, -15.625, -17.75]],
                ("xpu", 5): [[-17.5, -15.4375, -16.5, -15.625, -17.75]],
                ("tpu", None): [[-17.5, -15.4375, -16.5, -15.625, -17.75]],
            }
        )  # fmt: skip
        expected_logits = torch.tensor(EXPECTED_LOGITS.get_expectation(), device=torch_device)
        torch.testing.assert_close(output.logits[0][:, :5].float(), expected_logits, atol=1e-4, rtol=0)

        EXPECTED_DECODED_TEXT = Expectations(
            {
                ("cuda", 9): '<seg coords="<|POINT_PATCH|><|SEG_MASK|><|POINT_PATCH|>">cat</seg><|im_end|>',
                ("xpu", 5): '<seg coords="<|POINT_PATCH|><|SEG_MASK|><|POINT_PATCH|>">cat</seg><|im_end|>',
                ("tpu", None): '<seg coords="<|POINT_PATCH|><|SEG_MASK|><|POINT_PATCH|>">cat</seg><|im_end|>',
            }
        )  # fmt: skip
        decoded_text = self.processor.decode(generated_ids[0], skip_special_tokens=False)
        self.assertEqual(decoded_text, EXPECTED_DECODED_TEXT.get_expectation())
        self.assertEqual(mask_indices(output.grounding[0]), [389])

        element = self.post_process_grounding(generated_ids, output, inputs)[0][0]
        self.assertEqual((element["type"], element["label"]), ("segmentation", "cat"))
        self.assertEqual(element["image_index"].tolist(), [0])
        (mask,) = element["masks"]
        self.assertEqual(mask.shape, (300, 451))
        # 105192 pixels for the standalone implementation
        # TODO: check why delta so high
        self.assertAlmostEqual(int(mask.sum()), 105192, delta=500)

    def test_multi_image_pointing(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "url": url_to_local_path(
                            "https://huggingface.co/datasets/hf-internal-testing/test-images/resolve/main/skimage/chelsea.png"
                        ),
                    },
                    {
                        "type": "image",
                        "url": url_to_local_path(
                            "https://huggingface.co/datasets/hf-internal-testing/test-images/resolve/main/skimage/coffee.png"
                        ),
                    },
                    {"type": "text", "text": "Point to the cat's eyes and the cup."},
                ],
            }
        ]
        output, generated_ids, inputs = self._generate(messages, max_new_tokens=30)

        EXPECTED_LOGITS = Expectations(
            {
                ("cuda", 8): [[-11.875, -10.0, -10.3125, -8.9375, -11.75]],
                ("cuda", 9): [[-11.8125, -10.0, -10.3125, -8.875, -11.75]],
                ("xpu", 5): [[-11.8125, -10.0, -10.25, -8.9375, -11.75]],
                ("tpu", None): [[-11.8125, -10.0000, -10.2500, -8.9375, -11.7500]],
            }
        )  # fmt: skip
        expected_logits = torch.tensor(EXPECTED_LOGITS.get_expectation(), device=torch_device)
        torch.testing.assert_close(output.logits[0][:, :5].float(), expected_logits, atol=1e-4, rtol=0)
        self.assertEqual(point_indices(output.grounding[0]), [[319, 1, 5], [350, 0, 0], [1001, 3, 1]])

        element = self.post_process_grounding(generated_ids, output, inputs)[0][0]
        self.assertEqual(element["image_index"].tolist(), [0, 0, 1])
        torch.testing.assert_close(
            element["points"], torch.tensor([[170.4, 115.3], [315.0, 134.7], [301.6, 220.7]]), atol=1.0, rtol=0
        )

    def test_input_points_depth(self):
        points = {
            "type": "points",
            "coordinates": [{"mm_ix": 0, "x_norm": x, "y_norm": y} for x, y in [(0.4, 0.25), (0.9, 0.2), (0.4, 0.9)]],
        }
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "url": url_to_local_path(
                            "https://huggingface.co/datasets/hf-internal-testing/test-images/resolve/main/skimage/astronaut.png"
                        ),
                    },
                    {"type": "text", "text": "How far are these points from the camera? "},
                    points,
                ],
            }
        ]
        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        )
        output, generated_ids, inputs = self._generate(messages, max_new_tokens=42)

        EXPECTED_LOGITS = Expectations(
            {
                ("cuda", 8): [[-17.75, -15.0625, -16.625, -15.5, -17.625]],
                ("cuda", 9): [[-17.75, -15.125, -16.625, -15.5, -17.625]],
                ("xpu", 5): [[-17.875, -15.125, -16.625, -15.4375, -17.625]],
                ("tpu", None): [[-17.8750, -15.0625, -16.6250, -15.5000, -17.6250]],
            }
        )  # fmt: skip
        expected_logits = torch.tensor(EXPECTED_LOGITS.get_expectation(), device=torch_device)
        torch.testing.assert_close(output.logits[0][:, :5].float(), expected_logits, atol=1e-4, rtol=0)
        self.assertEqual(point_indices(output.grounding[0]), [[308, 3, 4], [320, 2, 6], [665, 2, 5]])

        element = self.post_process_grounding(generated_ids, output, inputs)[0][0]
        self.assertEqual(element["type"], "points_3d")
        torch.testing.assert_close(
            element["points"], torch.tensor([[460.5, 101.6], [204.5, 129.4], [204.5, 460.5]]), atol=1.0, rtol=0
        )
        # SDPA generates slightly different results over multiple runs, which changes the generated depth digits
        torch.testing.assert_close(element["depth"], torch.tensor([2.33, 1.17, 1.14]), atol=1.0, rtol=0)

    @require_deterministic_for_xpu
    def test_multi_turn(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "url": url_to_local_path(
                            "https://huggingface.co/datasets/hf-internal-testing/test-images/resolve/main/skimage/chelsea.png"
                        ),
                    },
                    {"type": "text", "text": "Cut out the cat."},
                ],
            }
        ]
        output, generated_ids, inputs = self._generate(messages, max_new_tokens=20)
        self.assertEqual(mask_indices(output.grounding[0]), [389])

        prompt_ids = output.sequences[0, : -generated_ids.shape[1]]
        answer = self.processor.parse_response(generated_ids[0], prefix=prompt_ids, grounding=output.grounding[0])
        self.assertEqual(answer["grounding"], {"point_indices": [], "mask_indices": [389]})
        messages += [answer, {"role": "user", "content": "Now point to its nose."}]
        output, generated_ids, inputs = self._generate(messages, max_new_tokens=20)

        EXPECTED_LOGITS = Expectations(
            {
                ("cuda", 8): [[-17.875, -15.3125, -16.0, -15.5625, -17.25]],
                ("cuda", 9): [[-18.0, -15.375, -16.0, -15.5625, -17.25]],
                ("xpu", 5): [[-17.875, -15.375, -16.0, -15.5625, -17.25]],
                ("tpu", None): [[-17.8750, -15.3750, -16.0000, -15.5000, -17.1250]],
            }
        )  # fmt: skip
        expected_logits = torch.tensor(EXPECTED_LOGITS.get_expectation(), device=torch_device)
        torch.testing.assert_close(output.logits[0][:, :5].float(), expected_logits, atol=1e-4, rtol=0)
        # The location within the subpatch is a near-tie (2 / 3) that flips between runs on the same GPU
        self.assertEqual([point[:2] for point in point_indices(output.grounding[0])], [[439, 3]])

        element = self.post_process_grounding(generated_ids, output, inputs)[0][0]
        self.assertEqual(element["label"], "its nose")
        torch.testing.assert_close(element["points"], torch.tensor([[265.9, 240.3]]), atol=3.0, rtol=0)

    def test_video_pointing(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "video",
                        "url": url_to_local_path(
                            "https://huggingface.co/datasets/hf-internal-testing/fixtures_videos/resolve/main/archery.mp4"
                        ),
                    },
                    {"type": "text", "text": "Point to the archers."},
                ],
            }
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"return_metadata": True},
        )
        video_metadata = inputs.pop("video_metadata")
        inputs = inputs.to(torch_device)
        output = self.model.generate(
            **inputs, max_new_tokens=24, do_sample=False, return_dict_in_generate=True, output_logits=True
        )
        generated_ids = output.sequences[:, inputs["input_ids"].shape[1] :]

        EXPECTED_LOGITS = Expectations(
            {
                ("cuda", 8): [[-18.125, -15.25, -15.9375, -15.25, -17.375]],
                ("cuda", 9): [[-18.125, -15.1875, -15.9375, -15.1875, -17.375]],
                ("xpu", 5): [[-18.125, -15.1875, -15.9375, -15.1875, -17.375]],
                ("tpu", None): [[-18.1250, -15.2500, -16.0000, -15.1875, -17.3750]],
            }
        )  # fmt: skip
        expected_logits = torch.tensor(EXPECTED_LOGITS.get_expectation(), device=torch_device)
        torch.testing.assert_close(output.logits[0][:, :5].float(), expected_logits, atol=1e-4, rtol=0)
        self.assertEqual(point_indices(output.grounding[0]), [[37, 2, 13], [40, 1, 8]])

        metadata = video_metadata[0]
        element = self.processor.post_process_grounding(
            generated_ids,
            output.grounding,
            inputs,
            target_sizes=[[(metadata.height, metadata.width)]],
            video_metadata=video_metadata,
        )[0][0]
        self.assertEqual((element["type"], element["label"]), ("video_points", "archers"))
        self.assertEqual(element["timestamps"].tolist(), [0.0, 0.0])
        torch.testing.assert_close(element["points"], torch.tensor([[69.6, 110.0], [161.5, 107.8]]), atol=1.0, rtol=0)

    def test_batched(self):
        conversations = [
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "url": url_to_local_path(
                                "https://huggingface.co/datasets/hf-internal-testing/test-images/resolve/main/skimage/astronaut.png"
                            ),
                        },
                        {"type": "text", "text": "Describe this image."},
                    ],
                }
            ],
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "url": url_to_local_path(
                                "https://huggingface.co/datasets/hf-internal-testing/test-images/resolve/main/skimage/coffee.png"
                            ),
                        },
                        {"type": "text", "text": "Point to the spoon."},
                    ],
                }
            ],
        ]
        output, generated_ids, inputs = self._generate(
            conversations, max_new_tokens=20, processor_kwargs={"padding": True}
        )

        EXPECTED_LOGITS = Expectations(
            {
                ("cuda", 8): [
                    [-10.4375, -7.15625, -10.875, -10.6875, -15.6875],
                    [-17.75, -15.25, -15.375, -14.875, -17.25],
                ],
                ("cuda", 9): [
                    [-10.4375, -7.0625, -10.8125, -10.625, -15.625],
                    [-17.75, -15.3125, -15.375, -14.9375, -17.25],
                ],
                ("xpu", 5): [
                    [-10.5, -7.21875, -10.9375, -10.6875, -15.6875],
                    [-17.625, -15.3125, -15.375, -14.875, -17.375],
                ],
                ("tpu", None): [[-10.6250, -7.3438, -11.0625, -10.7500, -15.8125], [-17.7500, -15.2500, -15.3750, -14.8750, -17.3750]],
            }
        )  # fmt: skip
        expected_logits = torch.tensor(EXPECTED_LOGITS.get_expectation(), device=torch_device)
        torch.testing.assert_close(output.logits[0][:, :5].float(), expected_logits, atol=1e-4, rtol=0)

        EXPECTED_DECODED_TEXTS = Expectations(
            {
                ("cuda", 9): [
                    (
                        "This is a detailed photograph of a smiling Caucasian woman with short, light brown hair, "
                        "wearing an orange"
                    ),
                    '<points coords="<|POINT_PATCH|><|POINT_SUBPATCH|><|POINT_LOC|>1<|POINT_PATCH|>">spoon</points><|im_end|>',
                ],
                ("xpu", 5): [
                    (
                        "This is a detailed photograph of a smiling Caucasian woman with short, light brown hair, "
                        "wearing an orange"
                    ),
                    '<points coords="<|POINT_PATCH|><|POINT_SUBPATCH|><|POINT_LOC|>1<|POINT_PATCH|>">spoon</points><|im_end|>',
                ],
                ("tpu", None): [
                    (
                        "This is a detailed photograph of a smiling Caucasian woman with short, light brown hair, "
                        "wearing an orange"
                    ),
                    '<points coords="<|POINT_PATCH|><|POINT_SUBPATCH|><|POINT_LOC|>1<|POINT_PATCH|>">spoon</points><|im_end|>',
                ],
            }
        )  # fmt: skip
        expected_decoded_texts = EXPECTED_DECODED_TEXTS.get_expectation()
        decoded_texts = self.processor.batch_decode(generated_ids, skip_special_tokens=False)
        self.assertTrue(decoded_texts[0].startswith(expected_decoded_texts[0]), decoded_texts[0])
        self.assertEqual(decoded_texts[1].split("<|endoftext|>")[0], expected_decoded_texts[1])
        self.assertEqual(point_indices(output.grounding[1]), [[578, 0, 1]])
