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

import os
import unittest

import numpy as np
from parameterized import parameterized

from transformers import (
    AutoProcessor,
    Molmo3Config,
    Molmo3ForConditionalGeneration,
    Molmo3Model,
    is_torch_available,
    is_vision_available,
)
from transformers.models.molmo3.configuration_molmo3 import (
    Molmo3AdapterConfig,
    Molmo3TextConfig,
    Molmo3VisionConfig,
)
from transformers.testing_utils import (
    Expectations,
    require_torch,
    require_torch_accelerator,
    require_vision,
    slow,
    torch_device,
)

from ...generation.test_utils import assert_similar_generate_outputs
from ...test_memory_cleanup_mixin import MemoryCleanupMixin
from ...test_modeling_common import floats_tensor
from ...vlm_tester import VLMModelTest, VLMModelTester


if is_torch_available():
    import torch

    from transformers.models.molmo3.generation_molmo3 import (
        Molmo3GroundingLogitsProcessor,
        Molmo3GroundingState,
    )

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
        "image_col_id": 7,
        "low_res_image_start_token_id": 8,
        "frame_start_token_id": 9,
        "frame_end_token_id": 10,
        "point_patch_id": 11,
        "point_subpatch_id": 12,
        "point_loc_id": 13,
        "seg_mask_id": 14,
        "center_patch_id": 15,
        "corresponding_patch_id": 16,
    }

    @classmethod
    def get_small_config_defaults(cls, **kwargs):
        # Alias so base helpers (special-token clearing, mismatch tests) protect image patch tokens.
        kwargs.setdefault("image_token_id", kwargs.get("image_patch_id", cls.small_config_overrides["image_patch_id"]))
        return super().get_small_config_defaults(**kwargs)

    def create_pixel_values(self, batch_size: int | None = None):
        batch_size = batch_size if batch_size is not None else self.batch_size
        num_patches = (self.image_size // self.patch_size) ** 2
        return floats_tensor([batch_size, num_patches, self.patch_size * self.patch_size * self.num_channels])

    def place_image_tokens(self, input_ids, config):
        input_ids = input_ids.clone()
        input_ids[:, -1] = self.pad_token_id
        # No vision or grounding tokens outside of the image
        input_ids[(input_ids >= self.image_start_token_id) & (input_ids <= self.corresponding_patch_id)] = (
            self.pad_token_id
        )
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

    def get_config(self):
        text_config = Molmo3TextConfig(
            bos_token_id=self.bos_token_id,
            eos_token_id=self.eos_token_id,
            pad_token_id=self.pad_token_id,
            hidden_act=self.hidden_act,
            head_dim=self.head_dim,
            hidden_size=self.hidden_size,
            vocab_size=self.vocab_size,
            intermediate_size=self.intermediate_size,
            max_position_embeddings=self.max_position_embeddings,
            num_attention_heads=self.num_attention_heads,
            num_hidden_layers=self.num_hidden_layers,
            num_key_value_heads=self.num_key_value_heads,
            rope_theta=10000.0,
            tie_word_embeddings=self.tie_word_embeddings,
            rms_norm_eps=1e-6,
        )
        vision_config = Molmo3VisionConfig(
            hidden_size=32,
            intermediate_size=37,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=8,
            hidden_act="gelu_pytorch_tanh",
            layer_norm_eps=1e-6,
            image_size=[self.image_size, self.image_size],
            patch_size=self.patch_size,
            attention_dropout=0.0,
        )
        adapter_config = Molmo3AdapterConfig(
            vision_feature_layer=[1, 0],
            hidden_size=32,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=8,
            intermediate_size=37,
            text_hidden_size=self.hidden_size,
            hidden_act="silu",
        )
        return Molmo3Config(
            text_config=text_config,
            vision_config=vision_config,
            adapter_config=adapter_config,
            image_start_token_id=self.image_start_token_id,
            image_end_token_id=self.image_end_token_id,
            image_patch_id=self.image_patch_id,
            image_low_res_id=self.image_low_res_id,
            image_col_id=self.image_col_id,
            low_res_image_start_token_id=self.low_res_image_start_token_id,
            frame_start_token_id=self.frame_start_token_id,
            frame_end_token_id=self.frame_end_token_id,
            point_patch_id=self.point_patch_id,
            point_subpatch_id=self.point_subpatch_id,
            point_loc_id=self.point_loc_id,
            seg_mask_id=self.seg_mask_id,
            center_patch_id=self.center_patch_id,
            corresponding_patch_id=self.corresponding_patch_id,
            point_query_dims=[16, 16, 8],
            subpatch_hidden_size=16,
            patch_position_embedding_size=16,
            tie_word_embeddings=self.tie_word_embeddings,
        )


@require_torch
class Molmo3ModelTest(VLMModelTest, unittest.TestCase):
    """
    Model tester for `Molmo3ForConditionalGeneration`.
    """

    model_tester_class = Molmo3VisionText2TextModelTester
    additional_model_inputs = ["mm_token_type_ids"]
    # The grounding head only runs during generation
    test_all_params_have_gradient = False

    @unittest.skip(
        "With images, `generate` keeps a grounding state per batch row: beam search, `num_return_sequences > 1`, "
        "assisted decoding and decoding without cache are not supported"
    )
    def test_assisted_decoding_matches_greedy_search_0_random(self):
        pass

    @unittest.skip(
        "With images, `generate` keeps a grounding state per batch row: beam search, `num_return_sequences > 1`, "
        "assisted decoding and decoding without cache are not supported"
    )
    def test_assisted_decoding_matches_greedy_search_1_same(self):
        pass

    @unittest.skip(
        "With images, `generate` keeps a grounding state per batch row: beam search, `num_return_sequences > 1`, "
        "assisted decoding and decoding without cache are not supported"
    )
    def test_generate_from_inputs_embeds_1_beam_search(self):
        pass

    @unittest.skip(
        "With images, `generate` needs `input_ids` along with `inputs_embeds` (the grounding head reads the image "
        "token positions from them), and this test generates from `inputs_embeds` alone"
    )
    def test_generate_from_inputs_embeds_with_static_cache(self):
        pass

    def test_generate_from_inputs_embeds_0_greedy(self):
        """Generating from `inputs_embeds` with their `input_ids` matches generating from `input_ids`, grounding
        included. With images, `inputs_embeds` alone are rejected: the grounding head reads the image token positions
        from `input_ids`."""
        config, inputs_dict = self.prepare_config_and_inputs_for_generate()
        model = Molmo3ForConditionalGeneration(config).to(torch_device).eval()
        input_ids = inputs_dict.pop("input_ids")
        generation_kwargs = {
            "return_dict_in_generate": True,
            "output_scores": True,
            "do_sample": False,
            "max_new_tokens": 5,
            "min_new_tokens": 5,
        }
        outputs_from_ids = model.generate(input_ids=input_ids, **generation_kwargs, **inputs_dict)
        inputs_embeds = model.get_input_embeddings()(input_ids)
        outputs_from_embeds = model.generate(
            input_ids=input_ids, inputs_embeds=inputs_embeds, **generation_kwargs, **inputs_dict
        )
        assert_similar_generate_outputs(outputs_from_ids, outputs_from_embeds)
        # The grounding head constrains the logits of every step (it rules out the grounding tokens that need a
        # selection first), whichever tokens are generated
        torch.testing.assert_close(torch.stack(outputs_from_ids.scores), torch.stack(outputs_from_embeds.scores))
        for from_ids, from_embeds in zip(outputs_from_ids.grounding, outputs_from_embeds.grounding, strict=True):
            torch.testing.assert_close(vars(from_ids), vars(from_embeds), rtol=0, atol=0)

        with self.assertRaisesRegex(ValueError, "needs `input_ids` along with `inputs_embeds`"):
            model.generate(inputs_embeds=inputs_embeds, **generation_kwargs, **inputs_dict)

    @unittest.skip(
        "With images, `generate` keeps a grounding state per batch row: beam search, `num_return_sequences > 1`, "
        "assisted decoding and decoding without cache are not supported"
    )
    def test_assisted_decoding_sample(self):
        pass

    @unittest.skip(
        "With images, `generate` keeps a grounding state per batch row: beam search, `num_return_sequences > 1`, "
        "assisted decoding and decoding without cache are not supported"
    )
    def test_beam_sample_generate(self):
        pass

    @unittest.skip(
        "With images, `generate` keeps a grounding state per batch row: beam search, `num_return_sequences > 1`, "
        "assisted decoding and decoding without cache are not supported"
    )
    def test_beam_sample_generate_dict_output(self):
        pass

    @unittest.skip(
        "With images, `generate` keeps a grounding state per batch row: beam search, `num_return_sequences > 1`, "
        "assisted decoding and decoding without cache are not supported"
    )
    def test_beam_search_generate(self):
        pass

    @unittest.skip(
        "With images, `generate` keeps a grounding state per batch row: beam search, `num_return_sequences > 1`, "
        "assisted decoding and decoding without cache are not supported"
    )
    def test_beam_search_generate_dict_output(self):
        pass

    @unittest.skip(
        "With images, `generate` keeps a grounding state per batch row: beam search, `num_return_sequences > 1`, "
        "assisted decoding and decoding without cache are not supported"
    )
    def test_beam_search_generate_dict_outputs_use_cache(self):
        pass

    @unittest.skip(
        "With images, `generate` keeps a grounding state per batch row: beam search, `num_return_sequences > 1`, "
        "assisted decoding and decoding without cache are not supported"
    )
    def test_greedy_generate_dict_outputs(self):
        pass

    @unittest.skip(
        "With images, `generate` keeps a grounding state per batch row: beam search, `num_return_sequences > 1`, "
        "assisted decoding and decoding without cache are not supported"
    )
    def test_cached_decode_matches_cacheless(self):
        pass

    @unittest.skip(
        "With images, `generate` keeps a grounding state per batch row: beam search, `num_return_sequences > 1`, "
        "assisted decoding and decoding without cache are not supported"
    )
    def test_sample_generate_dict_output(self):
        pass

    @unittest.skip(
        "The test slices every input tensor in half along dim 0, but `image_token_pooling` has no batch "
        "dimension: pooled patches of all images are concatenated along one axis."
    )
    def test_generate_compile_model_forward_fullgraph(self):
        pass

    @unittest.skip(
        reason="Molmo3 always builds an attention mask in the forward (block-sequence mask for images), and SDPA "
        "cannot dispatch masked attention to the flash kernel"
    )
    def test_sdpa_can_dispatch_on_flash(self):
        pass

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

    @parameterized.expand([("greedy", 1), ("beam_search", 2)])
    def test_generate_from_inputs_embeds_textonly(self, _, num_beams):
        """Pure-LLM path: drop the image inputs so generation runs from plain text `inputs_embeds`."""
        for model_class in self.all_generative_model_classes:
            config, inputs_dict = self.prepare_config_and_inputs_for_generate()
            config.is_decoder = True
            model = model_class(config).to(torch_device).eval()
            input_ids = inputs_dict.pop("input_ids")
            for key in ("pixel_values", "image_token_pooling", "image_grids", "image_num_crops"):
                inputs_dict.pop(key, None)
            inputs_dict.pop("image_position_ids", None)
            inputs_dict.pop("mm_token_type_ids", None)
            gen_kwargs = {
                "return_dict_in_generate": True,
                "output_scores": True,
                "num_beams": num_beams,
                "do_sample": False,
                "max_new_tokens": 5,
                "min_new_tokens": 5,
                "use_cache": True,
            }
            inputs_embeds = model.get_input_embeddings()(input_ids)
            out = model.generate(inputs_embeds=inputs_embeds, **gen_kwargs, **inputs_dict)
            # inputs_embeds-only generation returns only the newly generated tokens
            self.assertEqual(out.sequences.shape[0], input_ids.shape[0])
            self.assertEqual(out.sequences.shape[1], 5)

    def test_mismatching_num_image_tokens(self):
        """A batch of one image works, and a mismatch between image tokens and image features raises."""
        config, input_dict = self.model_tester.prepare_config_and_inputs_for_common()
        num_image_tokens = self.model_tester.num_image_tokens
        for model_class in self.all_model_classes:
            model = model_class(config).to(torch_device).eval()
            _ = model(**input_dict)
            single = {
                "input_ids": input_dict["input_ids"][:1],
                "attention_mask": input_dict["attention_mask"][:1],
                "pixel_values": input_dict["pixel_values"][:1],
                "image_token_pooling": input_dict["image_token_pooling"][:num_image_tokens],
                "image_grids": input_dict["image_grids"][:1],
                "image_num_crops": input_dict["image_num_crops"][:1],
                "image_position_ids": input_dict["image_position_ids"][:1],
                "mm_token_type_ids": input_dict["mm_token_type_ids"][:1],
            }
            _ = model(**single)
            with self.assertRaises((ValueError, RuntimeError)):
                _ = model(**{**single, "image_token_pooling": single["image_token_pooling"][:-1]})

    def test_generate_static_cache_matches_dynamic(self):
        """With a static cache, `generate` prepares the prefill mask itself, which must keep the image tokens
        attending to each other bidirectionally."""
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = Molmo3ForConditionalGeneration(config).to(torch_device).eval()
        generation_kwargs = {
            "do_sample": False,
            "max_new_tokens": 5,
            "min_new_tokens": 5,
            "return_dict_in_generate": True,
            "output_scores": True,
        }
        dynamic = model.generate(**inputs_dict, **generation_kwargs)
        static = model.generate(**inputs_dict, cache_implementation="static", **generation_kwargs)
        torch.testing.assert_close(torch.stack(static.scores), torch.stack(dynamic.scores))

    def test_generate_returns_grounding(self):
        """Generation resolves one point per sequence as it decodes the subpatch and location tokens."""
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        model = Molmo3ForConditionalGeneration(config).to(torch_device).eval()
        input_ids = inputs["input_ids"]
        input_ids[:, -1] = config.center_patch_id
        continuation = [config.point_subpatch_id, config.point_loc_id, config.text_config.eos_token_id]

        def allowed_tokens(batch_idx, sequence):
            return [continuation[sequence.shape[0] - input_ids.shape[1]]]

        output = model.generate(
            **inputs,
            max_new_tokens=3,
            do_sample=False,
            prefix_allowed_tokens_fn=allowed_tokens,
            return_dict_in_generate=True,
        )
        self.assertEqual(len(output.grounding), input_ids.shape[0])
        for grounding in output.grounding:
            self.assertEqual(len(grounding.point_indices), 1)
            self.assertEqual(grounding.mask_indices, [])

    def test_grounding_mixed_batch(self):
        """Decode a center point, a mask and an empty point list side by side."""
        tester = self.model_tester_class(self, batch_size=3)
        config, inputs = tester.prepare_config_and_inputs_for_common()
        model = Molmo3ForConditionalGeneration(config).to(torch_device).eval()
        with torch.no_grad():
            # Zero queries tie every pointable patch with the end-of-list choice. The first patch wins the tie.
            patch_query = model.model.grounding.head.pooled_patch_q_proj
            patch_query.weight.zero_()
            patch_query.bias.zero_()
            input_ids = inputs["input_ids"]
            input_ids[:, : tester.num_image_tokens] = config.image_low_res_id
            input_ids[0, 3] = input_ids[1, 5] = config.image_patch_id
            input_ids[:, -1] = input_ids.new_tensor(
                [config.center_patch_id, config.point_patch_id, config.corresponding_patch_id]
            )

            state = Molmo3GroundingState()
            logits_processor = Molmo3GroundingLogitsProcessor(config, state, device=input_ids.device)
            output = model(**inputs, use_cache=True, grounding_state=state)
            self.assertIsNone(state.last_input_ids)
            self.assertIsNone(state.image_encoder_output)
            self.assertIsNotNone(output.grounding_outputs.image_encoder_output)
            model.update_grounding_state(output, state)
            self.assertIs(state.image_encoder_output, output.grounding_outputs.image_encoder_output)
            scores = logits_processor(input_ids, output.logits[:, -1])
            self.assertEqual(state.last_grounding_indices.tolist(), [[3, -1, -1], [5, -1, -1], [-1, -1, -1]])
            self.assertIsNone(state.grounding[0].grounding_end_prob)
            self.assertEqual([g.grounding_end_prob.item() for g in state.grounding[1:]], [0.5, 1.0])
            self.assertEqual(state.rotate_by.tolist(), [0, 5, 0])
            self.assertEqual(scores[:2, config.text_config.eos_token_id].tolist(), [-torch.inf, -torch.inf])
            self.assertEqual(scores[2, config.point_patch_id].item(), -torch.inf)

            # Force a subpatch even on the unresolved third row. It must not feed back an embedding.
            input_ids = input_ids.new_tensor(
                [[config.point_subpatch_id], [config.seg_mask_id], [config.point_subpatch_id]]
            )
            output = model(input_ids=input_ids, cache=output.cache, grounding_state=state)
            self.assertIsNone(output.grounding_outputs.image_encoder_output)
            model.update_grounding_state(output, state)
            scores = logits_processor(input_ids, output.logits[:, -1])
            self.assertEqual(state.last_grounding_indices[0].tolist(), [3, state.subpatch_index[0].item(), -1])
            self.assertEqual(state.last_grounding_indices[1:].tolist(), [[-1, -1, -1], [-1, -1, -1]])
            self.assertEqual(scores[[0, 2]].softmax(-1)[:, config.point_loc_id].tolist(), [1.0, 1.0])
            self.assertEqual([mask_indices(g) for g in state.grounding], [[], [5], []])
            self.assertEqual(len(state.grounding[1].mask_scores), 1)

            input_ids = input_ids.new_tensor(
                [[config.point_loc_id], [config.point_patch_id], [config.text_config.eos_token_id]]
            )
            output = model(input_ids=input_ids, cache=output.cache, grounding_state=state)
            model.update_grounding_state(output, state)
            scores = logits_processor(input_ids, output.logits[:, -1])
            self.assertEqual(point_indices(state.grounding[0]), [state.last_grounding_indices[0].tolist()])
            self.assertEqual(point_indices(state.grounding[1]), [])
            self.assertEqual(point_indices(state.grounding[2]), [])
            self.assertEqual(scores[0, config.center_patch_id].item(), -torch.inf)
            self.assertEqual(scores[2, config.seg_mask_id].item(), -torch.inf)

    def test_prompt_points_and_masks(self):
        """The selection of each grounding token of the prompt, from `grounding_indices` at the position after it, is
        added to the embedding of that position."""
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = Molmo3ForConditionalGeneration(config).to(torch_device).eval()
        num_image_tokens = self.model_tester.num_image_tokens
        inputs = {
            "input_ids": inputs_dict["input_ids"][:1],
            "attention_mask": inputs_dict["attention_mask"][:1],
            "pixel_values": inputs_dict["pixel_values"][:1],
            "image_token_pooling": inputs_dict["image_token_pooling"][:num_image_tokens],
            "image_grids": inputs_dict["image_grids"][:1],
            "image_num_crops": inputs_dict["image_num_crops"][:1],
            "image_position_ids": inputs_dict["image_position_ids"][:1],
            "mm_token_type_ids": inputs_dict["mm_token_type_ids"][:1],
        }
        # A mask, then a point, then the end of the points
        grounding = [config.point_patch_id, config.seg_mask_id]
        grounding += [config.point_patch_id, config.point_subpatch_id, config.point_loc_id, config.point_patch_id]
        grounding = torch.tensor([grounding], device=torch_device)
        inputs["input_ids"] = torch.cat([inputs["input_ids"], grounding], -1)
        inputs["attention_mask"] = torch.cat([inputs["attention_mask"], torch.ones_like(grounding)], -1)
        inputs["mm_token_type_ids"] = torch.cat([inputs["mm_token_type_ids"], torch.zeros_like(grounding)], -1)
        grounding_indices = torch.full((*inputs["input_ids"].shape, 3), -1, device=torch_device)
        grounding_indices[0, -5] = torch.tensor([3, -1, -1])
        grounding_indices[0, -3] = torch.tensor([1, -1, -1])
        grounding_indices[0, -2] = torch.tensor([1, 0, -1])
        grounding_indices[0, -1] = torch.tensor([1, 0, 2])
        other_mask = grounding_indices.clone()
        other_mask[0, -5, 0] = 4
        with torch.no_grad():
            logits = model(**inputs, grounding_indices=grounding_indices).logits
            other = model(**inputs, grounding_indices=other_mask).logits
            # The image token selected by the mask's patch token is added to the mask token
            torch.testing.assert_close(logits[0, :-5], other[0, :-5])
            self.assertFalse(torch.allclose(logits[0, -5], other[0, -5]))


# TODO: use url_to_local_path
IMAGE_URL = "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.19.3/skimage/data/{}"

# TODO: the public checkpoint once released. Until then the prerelease checkpoint, whose `transformers-molmo3` branch
# holds the config and processor of `convert_molmo3_to_hf.py --no_weights`; `MOLMO3_CHECKPOINT` can point to a local
# conversion instead
MOLMO3_CHECKPOINT = os.environ.get("MOLMO3_CHECKPOINT", "mm-hf/molmo3-hf-prelease-v11")
MOLMO3_REVISION = None


# TODO: switch tests to use real video
def point_indices(grounding) -> list[list[int]]:
    """The point indices of a `Molmo3GroundingOutput`, which `generate` leaves on the device, as lists of ints."""
    return [point.tolist() for point in grounding.point_indices]


def mask_indices(grounding) -> list[int]:
    """The mask anchors of a `Molmo3GroundingOutput` as ints."""
    return [int(index) for index in grounding.mask_indices]


def pan_video(image, seconds=10, fps=2):
    """A slow left-to-right pan across `image`, as `seconds * fps` frames."""
    array = np.asarray(image.resize((image.width * 2, image.height * 2)))
    height, width = array.shape[:2]
    frame_width, frame_height = width // 2, height * 3 // 4
    num_frames = seconds * fps
    top = (height - frame_height) // 2
    frames = [
        array[top : top + frame_height, int((width - frame_width) * i / (num_frames - 1)) :][:, :frame_width]
        for i in range(num_frames)
    ]
    return np.stack(frames)


@slow
@require_torch_accelerator
@require_vision
class Molmo3IntegrationTest(MemoryCleanupMixin, unittest.TestCase):
    r"""Greedy completions, first-step logits and groundings of the standalone implementation (allenai/molmo3-hf,
    Transformers 5.2, bfloat16, SDPA, one H100) on its own preprocessing. The Transformers processor resizes in float
    and rounds, which changes some pixels by one level, hence the tolerance on the logits.

    Run on a GPU with at least 24 GiB::

        RUN_SLOW=1 pytest tests/models/molmo3/test_modeling_molmo3.py::Molmo3IntegrationTest
    """

    model_id = MOLMO3_CHECKPOINT

    @classmethod
    def setUpClass(cls):
        cls.model = Molmo3ForConditionalGeneration.from_pretrained(
            cls.model_id, revision=MOLMO3_REVISION, dtype=torch.bfloat16, device_map=torch_device
        ).eval()
        cls.processor = AutoProcessor.from_pretrained(cls.model_id, revision=MOLMO3_REVISION)

    # TODO: cleanup
    @staticmethod
    def image(name):
        return load_image(IMAGE_URL.format(name))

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
                (block["image"].height, block["image"].width)
                for message in conversation
                if not isinstance(message["content"], str)
                for block in message["content"]
                if "image" in block
            ]
            for conversation in conversations
        ]
        generated_ids = output.sequences[:, inputs["input_ids"].shape[1] :]
        return output, generated_ids, inputs

    def post_process_grounding(self, generated_ids, output, inputs):
        return self.processor.post_process_grounding(
            generated_ids, output.grounding, inputs, target_sizes=inputs["target_sizes"]
        )

    # TODO: inline
    def assert_logits(self, output, expected, atol):
        expected = torch.tensor(expected, device=torch_device)
        torch.testing.assert_close(output.logits[0][:, :5].float(), expected, atol=atol, rtol=0)

    def assert_points(self, element, expected, atol=1.0):
        """`expected` holds the `(x, y)` pixel coordinates of the points of `element`."""
        torch.testing.assert_close(element["points"], torch.tensor(expected), atol=atol, rtol=0)

    def test_text(self):
        messages = [
            {
                "role": "user",
                "content": [{"type": "text", "text": "Explain in one sentence why the sky is usually blue."}],
            }
        ]
        output, generated_ids, inputs = self._generate(messages, max_new_tokens=40)

        EXPECTED_LOGITS = Expectations(
            {("cuda", 9): [[-10.9375, -10.8125, -12.5625, -13.9375, -15.0625]]}
        )  # fmt: skip
        self.assert_logits(output, EXPECTED_LOGITS.get_expectation(), atol=1e-4)

        EXPECTED_COMPLETION = Expectations(
            {
                ("cuda", 9): (
                    "The sky is usually blue because molecules in the Earth's atmosphere scatter shorter wavelengths of "
                    "light (blue) more effectively than longer wavelengths (red) when sunlight passes through.<|im_end|>"
                ),
            }
        )  # fmt: skip
        completion = self.processor.decode(generated_ids[0], skip_special_tokens=False)
        self.assertEqual(completion, EXPECTED_COMPLETION.get_expectation())

    # TODO: check tolerances in tests below are so high
    def test_caption(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "url": IMAGE_URL.format("astronaut.png")},
                    {"type": "text", "text": "Describe this image."},
                ],
            }
        ]
        # The 12th token is a near-tie ("likely" / "identified") that flips between runs on the same GPU
        output, generated_ids, inputs = self._generate(messages, max_new_tokens=11)

        EXPECTED_LOGITS = Expectations(
            {("cuda", 9): [[-10.75, -7.21875, -11.25, -10.5625, -16.375]]}
        )  # fmt: skip
        self.assert_logits(output, EXPECTED_LOGITS.get_expectation(), atol=0.3)

        EXPECTED_COMPLETION = Expectations(
            {("cuda", 9): "This is a detailed photograph of a smiling Caucasian woman,"}
        )  # fmt: skip
        completion = self.processor.decode(generated_ids[0], skip_special_tokens=False)
        self.assertEqual(completion, EXPECTED_COMPLETION.get_expectation())

    def test_pointing(self):
        image = self.image("coffee.png")
        messages = [
            {
                "role": "user",
                "content": [{"type": "image", "image": image}, {"type": "text", "text": "Point to the spoon."}],
            }
        ]
        output, generated_ids, inputs = self._generate(messages, max_new_tokens=64)

        EXPECTED_LOGITS = Expectations(
            {("cuda", 9): [[-17.75, -15.0, -15.8125, -14.9375, -17.5]]}
        )  # fmt: skip
        self.assert_logits(output, EXPECTED_LOGITS.get_expectation(), atol=0.3)

        EXPECTED_COMPLETION = Expectations(
            {
                ("cuda", 9): '<points coords="<|POINT_PATCH|><|POINT_SUBPATCH|><|POINT_LOC|>1<|POINT_PATCH|>">spoon.</points><|im_end|>',
            }
        )  # fmt: skip
        self.assertEqual(
            self.processor.decode(generated_ids[0], skip_special_tokens=False), EXPECTED_COMPLETION.get_expectation()
        )
        self.assertEqual(point_indices(output.grounding[0]), [[578, 0, 1]])

        (element,) = self.post_process_grounding(generated_ids, output, inputs)[0]
        self.assertEqual((element["type"], element["label"]), ("points", "spoon."))
        self.assertEqual(element["image_index"].tolist(), [0])
        self.assert_points(element, [[366.8, 281.5]])

    def test_counting(self):
        image = self.image("astronaut.png")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": "How many patches are on the suit? Point to them."},
                ],
            }
        ]
        output, generated_ids, inputs = self._generate(messages, max_new_tokens=128)

        EXPECTED_LOGITS = Expectations(
            {("cuda", 9): [[-15.25, -13.125, -14.0625, -12.0625, -15.6875]]}
        )  # fmt: skip
        self.assert_logits(output, EXPECTED_LOGITS.get_expectation(), atol=0.3)
        self.assertEqual(point_indices(output.grounding[0]), [[554, 3, 7], [594, 1, 5]])

        self.assertEqual(
            self.processor.decode(generated_ids[0], skip_special_tokens=True),
            'Counting the <points coords="12">patches on the suit</points> shows a total of 2.',
        )
        (element,) = self.post_process_grounding(generated_ids, output, inputs)[0]
        self.assertEqual((element["type"], element["label"]), ("points", "patches on the suit"))
        self.assert_points(element, [[304.7, 354.8], [171.1, 382.6]])

    def test_segmentation(self):
        image = self.image("chelsea.png")
        messages = [
            {
                "role": "user",
                "content": [{"type": "image", "image": image}, {"type": "text", "text": "Cut out the cat."}],
            }
        ]
        output, generated_ids, inputs = self._generate(messages, max_new_tokens=64)

        EXPECTED_LOGITS = Expectations(
            {("cuda", 9): [[-17.5, -15.375, -16.125, -15.375, -17.875]]}
        )  # fmt: skip
        self.assert_logits(output, EXPECTED_LOGITS.get_expectation(), atol=0.3)

        EXPECTED_COMPLETION = Expectations(
            {("cuda", 9): '<seg coords="<|POINT_PATCH|><|SEG_MASK|><|POINT_PATCH|>">cat</seg><|im_end|>'}
        )  # fmt: skip
        self.assertEqual(
            self.processor.decode(generated_ids[0], skip_special_tokens=False), EXPECTED_COMPLETION.get_expectation()
        )
        self.assertEqual(mask_indices(output.grounding[0]), [276])

        (element,) = self.post_process_grounding(generated_ids, output, inputs)[0]
        self.assertEqual((element["type"], element["label"]), ("segmentation", "cat"))
        self.assertEqual(element["image_index"].tolist(), [0])
        (mask,) = element["masks"]
        self.assertEqual(mask.shape, (300, 451))
        # 103516 pixels for the standalone implementation
        # TODO: check why delta so high
        self.assertAlmostEqual(int(mask.sum()), 103516, delta=500)

    def test_multi_image_pointing(self):
        images = [self.image("chelsea.png"), self.image("coffee.png")]
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": images[0]},
                    {"type": "image", "image": images[1]},
                    {"type": "text", "text": "Point to the cat's eyes and the cup."},
                ],
            }
        ]
        output, generated_ids, inputs = self._generate(messages, max_new_tokens=128)

        EXPECTED_LOGITS = Expectations(
            {("cuda", 9): [[-11.9375, -9.25, -10.5625, -9.1875, -11.75]]}
        )  # fmt: skip
        self.assert_logits(output, EXPECTED_LOGITS.get_expectation(), atol=0.3)
        self.assertEqual(point_indices(output.grounding[0]), [[319, 1, 5], [350, 0, 1], [1024, 0, 4]])

        element = self.post_process_grounding(generated_ids, output, inputs)[0][0]
        self.assertEqual(element["image_index"].tolist(), [0, 0, 1])
        self.assert_points(element, [[170.4, 115.3], [315.0, 137.5], [291.8, 227.2]])

    def test_input_points_depth(self):
        image = self.image("astronaut.png")
        points = {
            "type": "points",
            "coordinates": [{"mm_ix": 0, "x_norm": x, "y_norm": y} for x, y in [(0.4, 0.25), (0.9, 0.2), (0.4, 0.9)]],
        }
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": "How far are these points from the camera? "},
                    points,
                ],
            }
        ]
        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        )
        is_location = inputs["input_ids"][0] == self.processor.tokenizer.convert_tokens_to_ids("<|POINT_LOC|>")
        self.assertEqual(
            inputs["grounding_indices"][0][1:][is_location[:-1]].tolist(), [[308, 3, 4], [320, 2, 6], [665, 2, 5]]
        )
        output, generated_ids, inputs = self._generate(messages, max_new_tokens=64)

        EXPECTED_LOGITS = Expectations(
            {("cuda", 9): [[-18.125, -15.0625, -16.375, -15.625, -17.75]]}
        )  # fmt: skip
        self.assert_logits(output, EXPECTED_LOGITS.get_expectation(), atol=0.3)
        self.assertEqual(point_indices(output.grounding[0]), [[308, 3, 4], [320, 2, 6], [665, 2, 5]])

        (element,) = self.post_process_grounding(generated_ids, output, inputs)[0]
        self.assertEqual(element["type"], "points_3d")
        self.assert_points(element, [[460.5, 101.6], [204.5, 129.4], [204.5, 460.5]])
        # The digits of the depths are generated, and vary between runs on the same GPU
        torch.testing.assert_close(element["depth"], torch.tensor([1.98, 1.13, 1.05]), atol=1.0, rtol=0)

    def test_multi_turn(self):
        image = self.image("chelsea.png")
        messages = [
            {
                "role": "user",
                "content": [{"type": "image", "image": image}, {"type": "text", "text": "Cut out the cat."}],
            }
        ]
        output, generated_ids, inputs = self._generate(messages, max_new_tokens=64)
        self.assertEqual(mask_indices(output.grounding[0]), [276])

        prompt_ids = output.sequences[0, : -generated_ids.shape[1]]
        answer = self.processor.parse_response(generated_ids[0], prefix=prompt_ids, grounding=output.grounding[0])
        self.assertEqual(answer["grounding"], {"point_indices": [], "mask_indices": [276]})
        messages += [answer, {"role": "user", "content": "Now point to its nose."}]
        output, generated_ids, inputs = self._generate(messages, max_new_tokens=64)

        EXPECTED_LOGITS = Expectations(
            {("cuda", 9): [[-18.0, -15.0625, -15.8125, -15.125, -17.25]]}
        )  # fmt: skip
        self.assert_logits(output, EXPECTED_LOGITS.get_expectation(), atol=0.3)
        self.assertEqual(point_indices(output.grounding[0]), [[439, 3, 3]])

        (element,) = self.post_process_grounding(generated_ids, output, inputs)[0]
        self.assertEqual(element["label"], "its nose")
        self.assert_points(element, [[265.9, 243.1]])

    def test_video_pointing(self):
        frames = pan_video(self.image("rocket.jpg"))
        video_metadata = {
            "total_num_frames": len(frames),
            "fps": 2.0,
            "width": frames.shape[2],
            "height": frames.shape[1],
            "frames_indices": list(range(len(frames))),
        }
        messages = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": "Point to the towers."}]}]
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.processor(
            text=prompt, videos=[frames], video_metadata=[video_metadata], return_metadata=True, return_tensors="pt"
        ).to(torch_device)
        video_metadata = inputs.pop("video_metadata")
        output = self.model.generate(
            **inputs, max_new_tokens=128, do_sample=False, return_dict_in_generate=True, output_logits=True
        )
        generated_ids = output.sequences[:, inputs["input_ids"].shape[1] :]

        EXPECTED_LOGITS = Expectations(
            {("cuda", 9): [[-18.0, -14.5, -15.5, -14.9375, -17.75]]}
        )  # fmt: skip
        self.assert_logits(output, EXPECTED_LOGITS.get_expectation(), atol=0.3)
        self.assertEqual(point_indices(output.grounding[0]), [[37, 7, 7], [50, 7, 3]])

        ((element,),) = self.processor.post_process_grounding(
            generated_ids,
            output.grounding,
            inputs,
            target_sizes=[[frames.shape[1:3]]],
            video_metadata=video_metadata,
        )
        self.assertEqual((element["type"], element["label"]), ("video_points", "towers"))
        self.assertEqual(element["timestamps"].tolist(), [0.0, 0.0])
        self.assert_points(element, [[103.7, 352.6], [382.2, 423.7]])

    def test_batched(self):
        images = [self.image("astronaut.png"), self.image("coffee.png")]
        conversations = [
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": images[0]},
                        {"type": "text", "text": "Describe this image."},
                    ],
                }
            ],
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": images[1]},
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
                ("cuda", 9): [
                    [-10.75, -7.25, -11.3125, -10.5625, -16.375],
                    [-17.75, -15.0, -15.8125, -14.9375, -17.5],
                ],
            }
        )  # fmt: skip
        self.assert_logits(output, EXPECTED_LOGITS.get_expectation(), atol=0.3)

        # The 12th token of the caption is a near-tie ("likely" / "identified") that flips between runs on the same GPU
        EXPECTED_COMPLETIONS = Expectations(
            {
                ("cuda", 9): [
                    "This is a detailed photograph of a smiling Caucasian woman,",
                    '<points coords="<|POINT_PATCH|><|POINT_SUBPATCH|><|POINT_LOC|>1<|POINT_PATCH|>">spoon.</points><|im_end|>',
                ],
            }
        )  # fmt: skip
        expected = EXPECTED_COMPLETIONS.get_expectation()
        caption = self.processor.decode(generated_ids[0], skip_special_tokens=False)
        self.assertTrue(caption.startswith(expected[0]), caption)
        pointing = self.processor.decode(generated_ids[1], skip_special_tokens=False).split("<|endoftext|>")[0]
        self.assertEqual(pointing, expected[1])
        self.assertEqual(point_indices(output.grounding[1]), [[578, 0, 1]])
