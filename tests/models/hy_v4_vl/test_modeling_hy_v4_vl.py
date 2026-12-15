# Copyright 2026 Tencent HunYuan Team and The HuggingFace Inc. team. All rights reserved.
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
"""Testing suite for the PyTorch HY4-VL model."""

import copy
import unittest

from parameterized import parameterized

from transformers import (
    AutoProcessor,
    HYV4VLConfig,
    HYV4VLForConditionalGeneration,
    HYV4VLModel,
    is_torch_available,
)
from transformers.testing_utils import Expectations, require_torch, slow, torch_device

from ..._helpers import floats_tensor
from ...test_memory_cleanup_mixin import MemoryCleanupMixin
from ...test_processing_common import url_to_local_path
from ...vlm_tester import VLMModelTest, VLMModelTester


if is_torch_available():
    import torch


class HYV4VLVisionText2TextModelTester(VLMModelTester):
    config_class = HYV4VLConfig
    base_model_class = HYV4VLModel
    conditional_generation_class = HYV4VLForConditionalGeneration

    small_config_overrides = {
        "batch_size": 2,
        "vocab_size": 256,
        "hidden_size": 48,
        "intermediate_size": 96,
        "moe_intermediate_size": 32,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "head_dim": 16,
        "qk_nope_head_dim": 16,
        "qk_rope_head_dim": 16,
        "v_head_dim": 16,
        "q_lora_rank": 32,
        "kv_lora_rank": 16,
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "index_head_dim": 16,
        "index_n_heads": 2,
        "index_topk": 16,
        "hc_mult": 2,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [4, 2, 2]},
        "video_token_id": 4,
        "image_size": 16,
        "spatial_merge_size": 2,
        "num_image_tokens": 6,
        "vision_hidden_size": 32,
        "vision_intermediate_size": 64,
        "vision_num_attention_heads": 2,
        "vision_num_key_value_heads": None,
        "vision_num_hidden_layers": 2,
        "vision_hidden_act": "gelu",
        "vision_max_image_size": 64,
        # The vision output projects into the text width (hidden_size).
        "vision_out_hidden_size": 48,
        # image_size // patch_size (VLMModelTester's 4), and its square.
        "grid_hw": 4,
        "num_image_patches": 16,
    }

    @property
    def _special_token_ids(self):
        return super()._special_token_ids | {self.video_token_id}

    def create_attention_mask(self, input_ids):
        return torch.ones_like(input_ids)

    def create_pixel_values(self, batch_size: int | None = None):
        batch_size = batch_size if batch_size is not None else self.batch_size
        return floats_tensor([batch_size * self.num_image_patches, self.num_channels * self.patch_size**2]).to(
            torch_device
        )

    def get_additional_inputs(self, config, input_ids, modality_inputs, batch_size: int | None = None):
        batch_size = batch_size if batch_size is not None else self.batch_size
        return {
            "image_grid_thw": torch.tensor([[1, self.grid_hw, self.grid_hw]] * batch_size, device=torch_device),
            "mm_token_type_ids": (input_ids == self.image_token_id).long(),
        }

    def prepare_multimodal_inputs(self, image_grid=None, video_grid=None):
        """Text, then optionally one image and one video, each followed by a text token."""
        input_ids, token_types = [10, 11, 12], [0, 0, 0]

        inputs = {}
        for grid, token_id, modality, pixel_key, grid_key in (
            (image_grid, self.image_token_id, 1, "pixel_values", "image_grid_thw"),
            (video_grid, self.video_token_id, 2, "pixel_values_videos", "video_grid_thw"),
        ):
            if grid is None:
                continue
            frames, height, width = grid
            # One newline token per merged row
            num_tokens = frames * (height // self.spatial_merge_size) * (width // self.spatial_merge_size + 1)
            input_ids.extend([token_id] * num_tokens + [13])
            token_types.extend([modality] * num_tokens + [0])
            inputs[pixel_key] = floats_tensor([frames * height * width, self.num_channels * self.patch_size**2]).to(
                torch_device
            )
            inputs[grid_key] = torch.tensor([grid], device=torch_device)

        inputs["input_ids"] = torch.tensor([input_ids], device=torch_device)
        inputs["mm_token_type_ids"] = torch.tensor([token_types], device=torch_device)
        inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
        return inputs


@require_torch
class HYV4VLModelTest(VLMModelTest, unittest.TestCase):
    model_tester_class = HYV4VLVisionText2TextModelTester
    # HYV4 routes each token to a subset of experts, so not every expert receives a gradient.
    test_all_params_have_gradient = False
    is_compression_based = True
    # Packed vision features have a leading singleton dimension and one newline token per merged row
    skip_test_image_features_output_shape = True
    skip_test_video_features_output_shape = True
    model_split_percents = [0.5, 0.9]

    def _check_hidden_states_for_generate(
        self, batch_size, hidden_states, prompt_length, output_length, config, use_cache=False
    ):
        """Override to account for the difference in MHC and the final state shapes"""
        self.assertIsInstance(hidden_states, tuple)
        self.assertEqual(len(hidden_states), output_length - prompt_length)
        for generated_length, iter_hidden_states in enumerate(hidden_states):
            model_input_length = 1 if use_cache and generated_length > 0 else prompt_length + generated_length
            # We have raw MHC shapes until the final one which is collapsed
            mhc_shape = (batch_size, model_input_length, config.hc_mult, config.hidden_size)
            final_shape = (batch_size, model_input_length, config.hidden_size)
            expected_shapes = [mhc_shape] * (len(iter_hidden_states) - 1) + [final_shape]
            self.assertListEqual([state.shape for state in iter_hidden_states], expected_shapes)

    def test_hidden_states_output(self):
        """Override to account for the difference in MHC and the final state shapes"""
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        text_config = config.text_config
        for model_class in self.all_model_classes:
            model = model_class(copy.deepcopy(config)).to(torch_device).eval()
            with torch.no_grad():
                hidden_states = model(**inputs, output_hidden_states=True).hidden_states

            self.assertEqual(len(hidden_states), text_config.num_hidden_layers + 1)
            batch_size, seq_len = inputs["input_ids"].shape
            for state in hidden_states[:-1]:
                self.assertEqual(state.shape, (batch_size, seq_len, text_config.hc_mult, text_config.hidden_size))
            self.assertEqual(hidden_states[-1].shape, (batch_size, seq_len, text_config.hidden_size))

    @unittest.skip("The text attention (sinks + DSA) is eager-only, so the top-level model cannot switch to SDPA")
    def test_can_set_attention_dynamically_composite_model(self):
        pass

    @unittest.skip("Packed vision attention returns no attention matrix")
    def test_get_image_features_attentions(self):
        pass

    @unittest.skip("Packed vision attention returns no attention matrix")
    def test_get_video_features_attentions(self):
        pass

    def test_reverse_loading_mapping(self, check_keys_were_modified=True, skip_base_model=True):
        # Source prefixes describe the complete checkpoint, including the model wrapper
        return super().test_reverse_loading_mapping(check_keys_were_modified, skip_base_model)

    @parameterized.expand([((1, 4, 6), None), (None, (2, 4, 4)), ((1, 4, 6), (2, 4, 4))])
    def test_image_video_and_mixed_forward(self, image_grid, video_grid):
        config = self.model_tester.get_config()
        inputs = self.model_tester.prepare_multimodal_inputs(image_grid, video_grid)
        model = HYV4VLForConditionalGeneration(config).to(torch_device).eval()
        with torch.no_grad():
            logits = model(**inputs).logits
        self.assertEqual(logits.shape, (*inputs["input_ids"].shape, config.text_config.vocab_size))
        self.assertTrue(torch.isfinite(logits).all())

    def test_rope_index_with_newline_and_video_frames(self):
        """Each frame is a `(H, W + 1)` block, all three axes start after the previous block."""
        model = HYV4VLModel(self.model_tester.get_config()).to(torch_device)
        inputs = self.model_tester.prepare_multimodal_inputs((1, 4, 6), (2, 4, 4))
        positions, deltas = model.get_rope_index(**inputs)
        expected = torch.tensor(
            [
                [0, 1, 2, 3, 3, 3, 3, 3, 3, 3, 3, 7, 8, 8, 8, 8, 8, 8, 11, 11, 11, 11, 11, 11, 14],
                [0, 1, 2, 3, 3, 3, 3, 4, 4, 4, 4, 7, 8, 8, 8, 9, 9, 9, 11, 11, 11, 12, 12, 12, 14],
                [0, 1, 2, 3, 4, 5, 6, 3, 4, 5, 6, 7, 8, 9, 10, 8, 9, 10, 11, 12, 13, 11, 12, 13, 14],
            ],
            device=torch_device,
        ).unsqueeze(1)
        torch.testing.assert_close(positions, expected)
        torch.testing.assert_close(deltas, torch.tensor([[-10]], device=torch_device))

        # A text token between the two frames advances the second frame by one on all axes.
        for key in ("input_ids", "attention_mask", "mm_token_type_ids"):
            tokens = inputs[key]
            inputs[key] = torch.cat([tokens[:, :18], tokens[:, -1:], tokens[:, 18:]], dim=1)
        split_positions, split_deltas = model.get_rope_index(**inputs)
        torch.testing.assert_close(split_positions[:, :, 19:], expected[:, :, 18:] + 1)
        torch.testing.assert_close(split_deltas, deltas)

    @parameterized.expand([("batch",), ("boundaries",)])
    def test_video_tokens_cannot_cross_boundaries(self, layout):
        config = self.model_tester.get_config()
        config.video_start_token_id, config.video_end_token_id = 10, 11
        model = HYV4VLModel(config).to(torch_device).eval()
        video = config.video_token_id
        # Both grids require four tokens. The first video's second frame must not move to the next video.
        ids = (
            [[video] * 2 + [0] * 4, [video] * 6]
            if layout == "batch"
            else [[10, video, video, 11, 10] + [video] * 6 + [11]]
        )
        input_ids = torch.tensor(ids, device=torch_device)
        inputs = {
            "input_ids": input_ids,
            "attention_mask": input_ids.ne(0).long(),
            "mm_token_type_ids": input_ids.eq(video).long() * 2,
            "video_grid_thw": torch.tensor([[2, 2, 2], [1, 2, 6]], device=torch_device),
        }
        with self.assertRaisesRegex(ValueError, "Video"):
            model.get_rope_index(**inputs)
        pixels = self.model_tester.create_pixel_values(2)[:20]
        position_ids = torch.zeros_like(input_ids).expand(3, -1, -1)
        for positions in (None, position_ids):
            with self.assertRaisesRegex(ValueError, "Video"):
                model(**inputs, pixel_values_videos=pixels, position_ids=positions)
        features = model.get_video_features(pixels, inputs.pop("video_grid_thw"), return_dict=True)
        with self.assertRaisesRegex(ValueError, "Video"):
            model(**inputs, mm_encoder_outputs={"video": features}, position_ids=position_ids)

    def _video_generation_inputs(self, rows, grids, fixed_expert_batches=False):
        config = self.model_tester.get_config()
        config.video_start_token_id, config.video_end_token_id = 10, 11
        config.text_config.index_topk = 64
        if fixed_expert_batches:
            # Avoid changing the expert matmul shapes when perturbing just one sample.
            config.text_config.num_experts_per_tok = config.text_config.n_routed_experts
        model = HYV4VLForConditionalGeneration(config).to(torch_device).eval()
        ids = torch.tensor(rows, device=torch_device)
        return model, {
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids),
            "mm_token_type_ids": ids.eq(config.video_token_id).long() * 2,
            "video_grid_thw": torch.tensor(grids, device=torch_device),
            "pixel_values_videos": self.model_tester.create_pixel_values(2)[: sum(t * h * w for t, h, w in grids)],
            "max_new_tokens": 2,
            "do_sample": False,
        }

    @parameterized.expand([("static", None), ("dynamic", 2), ("dynamic", 3), ("dynamic", 999)])
    def test_video_prefill(self, cache, chunk_size):
        v = self.model_tester.video_token_id
        model, inputs = self._video_generation_inputs([[10, v, v, 11, 9], [10, v, v, 11, 8]], [[1, 2, 2]] * 2)
        inputs.update(return_dict_in_generate=True, output_logits=True, disable_compile=True)
        expected = model.generate(**inputs)
        actual = model.generate(**inputs, cache_implementation=cache, prefill_chunk_size=chunk_size)
        torch.testing.assert_close(actual.sequences, expected.sequences)
        torch.testing.assert_close(actual.logits, expected.logits)

    @parameterized.expand([("full", 2), ("explicit", 3), ("encoded", 999), ("new", None), ("suffix", 2)])
    def test_video_prefill_with_past(self, mode, chunk_size):
        v = self.model_tester.video_token_id
        rows = [[10, v, v, 11, 9], [10, v, v, 11, 8]]
        model, first = self._video_generation_inputs(rows, [[1, 2, 2]] * 2, fixed_expert_batches=True)
        first.update(return_dict_in_generate=True, output_logits=True)
        old_a, old_b = first["pixel_values_videos"].chunk(2)
        new = self.model_tester.create_pixel_values(1)[:8]
        for perturb in (False, True):
            previous = model.generate(**first, prefix_allowed_tokens_fn=lambda batch, ids: [12])
            ids = torch.cat([previous.sequences, first["input_ids"]], dim=1)
            if perturb:
                new[:4] += 50
            inputs = dict(
                first,
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                mm_token_type_ids=ids.eq(v).long() * 2,
                pixel_values_videos=torch.cat([old_a, new[:4], old_b, new[4:]]),
                video_grid_thw=first["video_grid_thw"].repeat(2, 1),
            )
            reference = model.generate(**inputs)
            if mode != "full":
                inputs["position_ids"] = model.model.get_rope_index(**inputs)[0]
            if mode == "encoded":
                video = model.model.get_video_features(inputs.pop("pixel_values_videos"), inputs.pop("video_grid_thw"))
                inputs["mm_encoder_outputs"] = {"video": video}
            if mode in ("new", "suffix"):
                inputs.update(pixel_values_videos=new, video_grid_thw=first["video_grid_thw"])
            if mode == "suffix":
                for key in ("input_ids", "position_ids", "mm_token_type_ids"):
                    inputs[key] = inputs[key][..., previous.cache.get_seq_length() :]
            actual = model.generate(**inputs, cache=previous.cache, prefill_chunk_size=chunk_size)
            torch.testing.assert_close(actual.logits, reference.logits)
            torch.testing.assert_close(actual.sequences[:, -2:], reference.sequences[:, -2:])
            if not perturb:
                baseline = actual.logits[0]
            else:
                self.assertFalse(torch.equal(actual.logits[0][0], baseline[0]))
                self.assertTrue(torch.equal(actual.logits[0][1], baseline[1]))

    @parameterized.expand([("suffix", None), ("suffix", 2), ("explicit", 3), ("explicit_suffix", 2)])
    def test_video_prefill_three_turn_positions(self, mode, chunk_size):
        v = self.model_tester.video_token_id
        model, inputs = self._video_generation_inputs([[10] + [v] * 6 + [11, 9]], [[1, 4, 4]])
        inputs.update(return_dict_in_generate=True, prefix_allowed_tokens_fn=lambda batch, ids: [12])
        first = model.generate(**inputs)
        ids = torch.cat([first.sequences, inputs["input_ids"]], dim=1)
        types = ids.eq(v).long() * 2
        expected, delta = model.model.get_rope_index(ids, types, video_grid_thw=inputs["video_grid_thw"].repeat(2, 1))
        past = first.cache.get_seq_length()
        start = past if mode.endswith("suffix") else 0
        inputs.update(
            input_ids=ids[:, start:], attention_mask=torch.ones_like(ids), mm_token_type_ids=types[:, start:]
        )
        if mode.startswith("explicit"):
            inputs["position_ids"] = expected[..., start:]

        observed = []

        def capture_positions(module, args, kwargs):
            observed.append(kwargs["position_ids"].expand(3, -1, -1))

        with model.model.language_model.rotary_emb.register_forward_pre_hook(capture_positions, with_kwargs=True):
            second = model.generate(**inputs, cache=first.cache, prefill_chunk_size=chunk_size)
            # Exclude the decode step; a locally numbered suffix or a text-only offset is not sufficient.
            torch.testing.assert_close(torch.cat(observed[:-1], dim=-1), expected[..., past:])
            torch.testing.assert_close(model.model.rope_deltas, delta)
            history = torch.cat([ids, second.sequences[:, -2:], ids[:, -1:]], dim=1)
            observed.clear()
            model.generate(history, cache=second.cache, max_new_tokens=1, do_sample=False)
            self.assertEqual(observed[0].tolist(), [[[15, 16]]] * 3)

    @parameterized.expand([(None,), (2,)])
    def test_video_prefill_explicit_text_suffix(self, chunk_size):
        v = self.model_tester.video_token_id
        model, inputs = self._video_generation_inputs([[10] + [v] * 6 + [11, 9]], [[1, 4, 4]])
        first = model.generate(
            **inputs, return_dict_in_generate=True, prefix_allowed_tokens_fn=lambda batch, ids: [12]
        )
        suffix = first.sequences.new_tensor([[12, 24]])
        second = model.generate(
            suffix,
            cache=first.cache,
            attention_mask=suffix.new_ones((1, 12)),
            position_ids=suffix.new_tensor([[7, 8]]).expand(3, -1, -1),
            prefill_chunk_size=chunk_size,
            max_new_tokens=2,
            do_sample=False,
            return_dict_in_generate=True,
        )
        self.assertEqual(model.model.rope_deltas.item(), -3)
        history = torch.cat([first.sequences[:, :-1], second.sequences, suffix[:, -1:]], dim=1)
        positions = model._prepare_position_ids_for_generation(
            history, {"attention_mask": torch.ones_like(history), "cache": second.cache}
        )
        self.assertEqual(positions[0, 0, -2:].tolist(), [10, 11])

    def test_video_prefill_cropped_cache(self):
        v = self.model_tester.video_token_id
        model, inputs = self._video_generation_inputs([[12, 13, 14, 10] + [v] * 6 + [11, 9]], [[1, 4, 4]])
        first = model.generate(**inputs, return_dict_in_generate=True)
        cache = first.cache
        cache.crop(3 - cache.get_seq_length())
        torch.testing.assert_close(model.generate(**inputs, cache=cache), first.sequences)
        cache.crop(3 - cache.get_seq_length())
        positions, _ = model.model.get_rope_index(**inputs)
        for key in ("input_ids", "mm_token_type_ids"):
            inputs[key] = inputs[key][:, 3:]
        with self.assertRaisesRegex(ValueError, "position_ids"):
            model.generate(**inputs, cache=cache)
        model.generate(**inputs, cache=cache, position_ids=positions[..., 3:])
        self.assertEqual(model.model.rope_deltas.item(), -3)

    def test_video_prefill_with_past_and_beams(self):
        i, v = self.model_tester.image_token_id, self.model_tester.video_token_id
        rows = [[i, i, 10, v, v, 11, 9], [i, i, 10, v, v, 11, 8]]
        model, inputs = self._video_generation_inputs(rows, [[1, 2, 2]] * 2)
        inputs.update(
            pixel_values=self.model_tester.create_pixel_values(1)[:8], image_grid_thw=inputs["video_grid_thw"]
        )
        inputs["mm_token_type_ids"] += inputs["input_ids"].eq(i)
        previous = model.generate(
            **inputs, return_dict_in_generate=True, prefix_allowed_tokens_fn=lambda batch, ids: [12]
        )
        previous.cache.batch_repeat_interleave(2)
        ids = torch.cat([previous.sequences, inputs["input_ids"]], dim=1)
        inputs.update(input_ids=ids, attention_mask=torch.ones_like(ids), num_beams=2, return_dict_in_generate=True)
        inputs["mm_token_type_ids"] = ids.eq(i).long() + ids.eq(v).long() * 2
        for key in ("pixel_values", "pixel_values_videos"):
            a, b = inputs[key].chunk(2)
            inputs[key] = torch.cat([a, b, b, a])
        for key in ("image_grid_thw", "video_grid_thw"):
            inputs[key] = inputs[key].repeat(2, 1)
        reference = model.generate(**inputs, output_logits=True)
        actual = model.generate(**inputs, cache=previous.cache, prefill_chunk_size=2, output_logits=True)
        torch.testing.assert_close(actual.logits, reference.logits)
        torch.testing.assert_close(actual.sequences, reference.sequences)

    def test_video_prefill_rejects_partial_cached_video(self):
        v = self.model_tester.video_token_id
        model, inputs = self._video_generation_inputs([[10, v, v, 11, 9]], [[1, 2, 2]])
        cache = model.generate(**inputs, return_dict_in_generate=True).cache
        cache.crop(2 - cache.get_seq_length())
        with self.assertRaisesRegex(ValueError, "Video .*cache boundary"):
            model.generate(**inputs, cache=cache, prefill_chunk_size=2)

    def test_rope_index_requires_uncompressed_mask(self):
        v = self.model_tester.video_token_id
        model, inputs = self._video_generation_inputs([[0, 0, 10, v, v, 11, 9]], [[1, 2, 2]])
        inputs["attention_mask"] = {"indexed_attention": None}
        with self.assertRaisesRegex(ValueError, "2D attention mask"):
            model.model.get_rope_index(**inputs)

    def test_video_prefill_mixed_delimiters_without_cache(self):
        v = self.model_tester.video_token_id
        model, inputs = self._video_generation_inputs([[10, v, v, 11, 8, v, v]], [[1, 2, 2]] * 2)
        # A generated video start token is not part of the original prompt.
        generated = model.generate(**inputs, use_cache=False, prefix_allowed_tokens_fn=lambda batch, ids: [10])
        self.assertEqual(generated[0, -2:].tolist(), [10, 10])

    @parameterized.expand([("batch", 2), ("boundaries", 8), ("frame", None)])
    def test_video_prefill_checks_explicit_positions(self, layout, chunk_size):
        v = self.model_tester.video_token_id
        grids = [[2, 2, 2], [1, 2, 6]]
        if layout == "batch":
            rows = [[v, v] + [8] * 6, [9, 9] + [v] * 6]
        elif layout == "boundaries":
            rows = [[10, v, v, 11, 8, 8, 8, 8, 10] + [v] * 6 + [11]]
        else:
            rows, grids = [[10, v, 8, v, 11]], [[1, 2, 2]]
        model, inputs = self._video_generation_inputs(rows, grids)
        positions = torch.arange(len(rows[0]), device=torch_device).expand(3, len(rows), -1)
        with self.assertRaisesRegex(ValueError, "Video"):
            model.generate(**inputs, position_ids=positions, prefill_chunk_size=chunk_size)
        if layout != "frame":
            features = model.model.get_video_features(
                inputs.pop("pixel_values_videos"), inputs.pop("video_grid_thw"), return_dict=True
            )
            with self.assertRaisesRegex(ValueError, "Video"):
                model.generate(
                    **inputs,
                    position_ids=positions,
                    prefill_chunk_size=chunk_size,
                    mm_encoder_outputs={"video": features},
                )


@slow
@require_torch
class HYV4VLIntegrationTest(MemoryCleanupMixin, unittest.TestCase):
    # Tiny randomly initialized model with the real tokenizer, chat template and processors
    model_id = "hf-internal-testing/tiny-random-HYV4VLForCausalLM"
    image_url = (
        "https://huggingface.co/datasets/hf-internal-testing/fixtures_image_utils/resolve/main/pipeline-cat-chonk.jpeg"
    )
    video_url = "https://huggingface.co/datasets/hf-internal-testing/fixtures_videos/resolve/main/tennis.mp4"

    def setUp(self):
        super().setUp()
        self.processor = AutoProcessor.from_pretrained(self.model_id)

    def prepare_inputs(self, modality, media, **processor_kwargs):
        item = {"url": url_to_local_path(media)} if isinstance(media, str) else {modality: media}
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": modality, **item},
                    {"type": "text", "text": f"Describe this {modality}."},
                ],
            }
        ]
        return self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            reasoning_effort="no_think",
            return_dict=True,
            return_tensors="pt",
            processor_kwargs=processor_kwargs,
        ).to(torch_device)

    def check_logits_and_generation(self, inputs, *, num_input_tokens, expected_logits, expected_ids):
        model = HYV4VLForConditionalGeneration.from_pretrained(self.model_id).to(torch_device)
        self.assertEqual(inputs["input_ids"].shape[1], num_input_tokens)

        with torch.no_grad():
            logits = model(**inputs).logits
        torch.testing.assert_close(
            logits[0, -1, :10].float().cpu(), torch.tensor(expected_logits), atol=1e-4, rtol=1e-4
        )

        generated = model.generate(**inputs, max_new_tokens=10, do_sample=False)
        self.assertEqual(generated[0, num_input_tokens:].tolist(), expected_ids)

    def test_small_model_integration_test_image(self):
        inputs = self.prepare_inputs("image", self.image_url)
        expected_logits = Expectations(
            {
                ("cpu", None): [-0.0391, 0.0135, 0.0313, -0.0234, 0.0115, -0.0174, 0.0262, 0.0399, 0.0332, -0.0241],
                ("cuda", None): [-0.0391, 0.0135, 0.0313, -0.0234, 0.0115, -0.0174, 0.0262, 0.0399, 0.0332, -0.0241],
                ("xpu", None): [-0.0391, 0.0135, 0.0313, -0.0234, 0.0115, -0.0174, 0.0262, 0.0399, 0.0332, -0.0241],
            }
        ).get_expectation()  # fmt: skip
        expected_ids = Expectations(
            {
                ("cpu", None): [16079, 84189, 20392, 17356, 59944, 48231, 55278, 119971, 84746, 97572],
                ("cuda", None): [16079, 84189, 20392, 17356, 59944, 8939, 92382, 9537, 2002, 109634],
                ("xpu", None): [16079, 84189, 20392, 17356, 59944, 8939, 92382, 9537, 2002, 109634],
            }
        ).get_expectation()  # fmt: skip
        self.check_logits_and_generation(
            inputs, num_input_tokens=681, expected_logits=expected_logits, expected_ids=expected_ids
        )

    def test_small_model_integration_test_video(self):
        inputs = self.prepare_inputs(
            "video", self.video_url, videos_kwargs={"do_sample_frames": True, "num_frames": 4, "fps": None}
        )
        self.assertEqual(inputs.input_ids.shape[1], 3670)
        self.assertEqual((inputs.mm_token_type_ids == 2).sum().item(), 4 * 22 * 41)

        # Use fixed RGB frames for numerical checks, independent of decoder color conversion.
        frames = torch.randint(256, (4, 3, 64, 64), dtype=torch.uint8, generator=torch.Generator().manual_seed(0))
        metadata = {"total_num_frames": 182, "frames_indices": [0, 60, 121, 181], "fps": 30}
        inputs = self.prepare_inputs("video", frames, video_metadata=metadata)
        expected_logits = [-0.0373, 0.0150, 0.0267, -0.0206, 0.0177, -0.0166, 0.0288, 0.0344, 0.0326, -0.0218]
        expected_ids = [16079, 84189, 20392, 17356, 59944, 48231, 55278, 78759, 16958, 114686]
        self.check_logits_and_generation(
            inputs, num_input_tokens=86, expected_logits=expected_logits, expected_ids=expected_ids
        )
