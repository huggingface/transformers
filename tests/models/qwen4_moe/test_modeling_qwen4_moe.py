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
"""Testing suite for the PyTorch Qwen4 Moe model (essentially the same as Qwen4 Exp so barebones variation compared to that)."""

import copy
import os
import tempfile
import unittest
from unittest.mock import patch

from parameterized import parameterized

from transformers import Cache, DataCollatorWithFlattening, is_torch_available
from transformers.cache_utils import LinearAttentionLayer
from transformers.testing_utils import require_kernels, require_torch, require_torch_accelerator, torch_device

from ..._helpers import floats_tensor
from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester
from ...unittest_compat import UnittestCompatMixin
from ...vlm_tester import VLMModelTest, VLMModelTester


if is_torch_available():
    import torch

    from transformers import (
        Qwen4MoeConfig,
        Qwen4MoeForCausalLM,
        Qwen4MoeForConditionalGeneration,
        Qwen4MoeModel,
        Qwen4MoeTextModel,
    )
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextGatedDeltaNet


class Qwen4MoeTextModelTester(CausalLMModelTester):
    base_model_class = Qwen4MoeTextModel
    causal_lm_class = Qwen4MoeForCausalLM

    small_config_overrides = {
        "hidden_act": "silu",
        "rope_parameters": {"rope_type": "default", "partial_rotary_factor": 0.25, "mrope_section": [1, 1, 1]},
        "layer_types": ["linear_attention", "indexed_attention"],
        "linear_conv_kernel_dim": 2,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "linear_num_key_heads": 4,
        "linear_num_value_heads": 8,
        "hc_count": 2,
        "hc_lowrank": 8,
        "ple_layer_ids": [1],
        "ple_embed_dim": 16,
        "ple_conv_kernel_size": 2,
        "ngram_size": 3,
        "heads_per_ngram": 2,
        "ngram_vocab_size_base": 31,
        "make_ngram_vocab_size_divisible_by": 8,
        "split_ngram_parts": 4,
        "indexer_n_heads": 2,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 8,
        "indexer_budget": 4,
        "indexer_compress_ratio": 2,
        "moe_intermediate_size": 8,
        "shared_expert_intermediate_size": 8,
        "num_experts": 4,
        "num_mtp_layers": 1,
    }


@require_torch
class Qwen4MoeTextModelTest(CausalLMModelTest, UnittestCompatMixin):
    model_tester_class = Qwen4MoeTextModelTester
    model_split_percents = [0.5, 0.8, 0.9]
    # QSA indexer parameters are trained through a separate objective rather than the causal-LM loss.
    test_all_params_have_gradient = False
    is_compression_based = True
    test_torch_exportable = False  # TODO(vasqu): Needs investigation on what fails

    def prepare_config_and_inputs_for_generate(self, batch_size=2):
        config, inputs = super().prepare_config_and_inputs_for_generate(batch_size)
        # Override as it's needed inside the model... But use a value way outside vocab to avoid using/generating it
        config.eos_token_id = self.model_tester.vocab_size + 100000
        return config, inputs

    def _get_conv_state_shape(self, batch_size: int, config):
        intermediate_size_conv0 = (
            2 * config.linear_num_key_heads * config.linear_key_head_dim
            + config.linear_num_value_heads * config.linear_value_head_dim
        )
        shape_conv0 = (batch_size, intermediate_size_conv0, config.linear_conv_kernel_dim)

        short_conv_state_len = (config.ple_conv_kernel_size - 1) * config.ngram_size
        intermediate_size_conv1 = config.hidden_size * config.hc_count
        shape_conv1 = (batch_size, intermediate_size_conv1, short_conv_state_len)

        shape_conv2 = (batch_size, config.ngram_size - 1)

        return [shape_conv0, shape_conv1, shape_conv2]

    def _get_recurrent_state_shape(self, batch_size: int, config):
        return (batch_size, config.linear_num_value_heads, config.linear_key_head_dim, config.linear_value_head_dim)

    def _check_hidden_states_for_generate(
        self, batch_size, hidden_states, prompt_length, output_length, config, use_cache=False
    ):
        self.assertIsInstance(hidden_states, tuple)
        self.assertEqual(len(hidden_states), output_length - prompt_length)
        hidden_sizes = [config.hc_count * config.hidden_size] * config.num_hidden_layers + [config.hidden_size]

        for generated_length, iteration_hidden_states in enumerate(hidden_states):
            seq_len = 1 if use_cache and generated_length > 0 else prompt_length + generated_length
            expected_shapes = [(batch_size, seq_len, hidden_size) for hidden_size in hidden_sizes]
            self.assertListEqual([state.shape for state in iteration_hidden_states], expected_shapes)

    def test_attention_outputs(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        config._attn_implementation = "eager"
        config.return_dict = True
        seq_len = self.model_tester.seq_length

        for model_class in self.all_model_classes:
            model = model_class._from_config(config, attn_implementation="eager").to(torch_device).eval()
            with torch.no_grad():
                outputs = model(
                    **self._prepare_for_class(inputs_dict, model_class),
                    output_attentions=True,
                )

            self.assertEqual(
                len(outputs.attentions),
                sum(layer != "linear_attention" for layer in config.layer_types),
            )
            self.assertListEqual(
                list(outputs.attentions[0].shape[-3:]),
                [config.num_attention_heads, seq_len, seq_len],
            )

    def test_hidden_states_output(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        config.output_hidden_states = True
        batch_size, seq_len = inputs_dict["input_ids"].shape
        expected_shapes = [(batch_size, seq_len, config.hc_count * config.hidden_size)] * config.num_hidden_layers
        expected_shapes.append((batch_size, seq_len, config.hidden_size))

        for model_class in self.all_model_classes:
            model = model_class(config).to(torch_device).eval()
            with torch.no_grad():
                hidden_states = model(**inputs_dict).hidden_states
            self.assertListEqual([state.shape for state in hidden_states], expected_shapes)

    @require_torch_accelerator
    @require_kernels
    def test_padding_free_matches_padded(self):
        torch.manual_seed(0)
        config = self.model_tester.get_config()
        config._attn_implementation = "sdpa"
        model = Qwen4MoeForCausalLM(config).to(torch_device).eval()
        model.use_kernels = True
        with torch.no_grad():
            # Zero at init, which would skip the PLE short conv
            model.model.layers[0].ple.conv1d.weight.normal_(mean=0.0, std=0.2)

        data_collator = DataCollatorWithFlattening(
            return_tensors="pt", return_seq_idx=True, return_flash_attn_kwargs=True
        )
        test_cases = [
            (
                torch.tensor([[0, 0, 0, 1, 2, 3], [0, 0, 0, 0, 4, 5]], device=torch_device),
                torch.tensor([[0, 0, 0, 1, 1, 1], [0, 0, 0, 0, 1, 1]], dtype=torch.long, device=torch_device),
                [{"input_ids": [1, 2, 3]}, {"input_ids": [4, 5]}],
            ),
            (
                torch.tensor([[0, 1, 2, 3, 4, 5], [0, 0, 0, 0, 0, 6]], device=torch_device),
                torch.tensor([[0, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 1]], dtype=torch.long, device=torch_device),
                [{"input_ids": [1, 2, 3, 4, 5]}, {"input_ids": [6]}],
            ),
        ]

        for padded_input_ids, attention_mask, features in test_cases:
            position_ids = ((attention_mask == 1).long().cumsum(dim=1) - 1) * (attention_mask == 1).long()
            padding_free_batch = data_collator(features)
            padding_free_batch = {
                key: value.to(torch_device) if torch.is_tensor(value) else value
                for key, value in padding_free_batch.items()
            }

            with torch.no_grad():
                res_padded = model(
                    input_ids=padded_input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    use_cache=False,
                )
                res_padfree = model(**padding_free_batch, use_cache=False)

            logits_padded = res_padded.logits[attention_mask.bool()]
            logits_padfree = res_padfree.logits[0]

            torch.testing.assert_close(logits_padded, logits_padfree, atol=1e-5, rtol=1e-5)

    @unittest.skip(
        "Cannot generate from random embeds since the ple embedding needs to revert them if input_ids are not provided"
    )
    def test_generate_from_random_inputs_embeds(self):
        pass

    @unittest.skip("Qwen4 needs the eos token explicitly inside the modeling for the ple embedding")
    def test_model_forward_default_config_values(self):
        pass

    def test_ple_no_placement_params_single_gpu_device_map(self):
        from transformers.integrations.accelerate import _get_device_map, compute_module_sizes, expand_device_map

        config = self.model_tester.get_config()
        config.num_hidden_layers = 6
        config.layer_types = ["linear_attention"] * 6
        config.ple_layer_ids = [2]  # 1-indexed -> model.layers.1
        config.ngram_vocab_size_base = 20_000

        with torch.device("meta"):
            model = Qwen4MoeForCausalLM(config)

        sizes, _ = compute_module_sizes(model, only_modules=False)
        ple_key = "model.layers.1.ple.ple_embedding.ngram_embedding.weight"
        total_bytes = sizes[""]
        ple_bytes = sizes[ple_key]
        backbone_bytes = total_bytes - ple_bytes

        # Budget mirrors 1x80GB with Qwen4-35B-A3B: backbone fits on GPU 0, backbone + PLE does not.
        gpu_budget = backbone_bytes + (ple_bytes // 2)
        device_map = _get_device_map(
            model, "auto", max_memory={0: gpu_budget, "cpu": total_bytes * 4}, hf_quantizer=None
        )
        self.assertEqual(set(device_map.values()), {0})

        all_keys = list(model.state_dict().keys())
        expanded = expand_device_map(device_map, all_keys)
        self.assertEqual(expanded[ple_key], "cpu")
        for key in all_keys:
            if key != ple_key:
                self.assertEqual(expanded[key], 0, f"Expected {key} on GPU 0, got {expanded[key]}")

    @require_torch_accelerator
    def test_ple_no_placement_params_from_pretrained_single_accelerator(self):
        from transformers.integrations.accelerate import compute_module_sizes

        torch.manual_seed(0)
        config = self.model_tester.get_config()
        config.num_hidden_layers = 4
        config.layer_types = ["linear_attention"] * 4
        config.ple_layer_ids = [2]
        config.ngram_vocab_size_base = 8_000

        ref_model = Qwen4MoeForCausalLM(config).eval()
        with torch.no_grad():
            ref_model.model.layers[1].ple.conv1d.weight.normal_(mean=0.0, std=0.2)

        sizes, _ = compute_module_sizes(ref_model, only_modules=False)
        ple_key = "model.layers.1.ple.ple_embedding.ngram_embedding.weight"
        total_bytes = sizes[""]
        ple_bytes = sizes[ple_key]
        backbone_bytes = total_bytes - ple_bytes

        target_type = torch.device(torch_device).type
        accel_key = "mps" if target_type == "mps" else 0
        max_memory = {accel_key: backbone_bytes + (ple_bytes // 2), "cpu": total_bytes * 8}

        with tempfile.TemporaryDirectory() as tmpdirname:
            ref_model.save_pretrained(tmpdirname)
            with patch.dict(os.environ, {"HF_DEACTIVATE_ASYNC_LOAD": "1"} if target_type == "mps" else {}):
                loaded = Qwen4MoeForCausalLM.from_pretrained(
                    tmpdirname,
                    device_map="auto",
                    max_memory=max_memory,
                    use_kernels=False,
                ).eval()

        ple_emb = loaded.model.layers[1].ple.ple_embedding
        self.assertEqual(ple_emb.ngram_embedding.weight.device.type, "cpu")
        self.assertEqual(ple_emb.layer_multipliers.device.type, target_type)
        for idx in range(config.num_hidden_layers):
            self.assertEqual(loaded.model.layers[idx].mlp.shared_expert_gate.weight.device.type, target_type)
        self.assertEqual(loaded.lm_head.weight.device.type, target_type)

        input_ids = torch.tensor([[1, 5, 9, 12, 3]])
        with torch.no_grad():
            expected = ref_model(input_ids, use_cache=False).logits
            actual = loaded(input_ids.to(torch_device), use_cache=False).logits.cpu()
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


class Qwen4MoeVisionText2TextModelTester(VLMModelTester):
    base_model_class = Qwen4MoeModel
    config_class = Qwen4MoeConfig
    conditional_generation_class = Qwen4MoeForConditionalGeneration

    small_config_overrides = {
        "num_key_value_heads": 1,
        "head_dim": 24,
        "hidden_act": "silu",
        "layer_types": ["linear_attention", "indexed_attention"],
        "linear_conv_kernel_dim": 2,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "linear_num_key_heads": 4,
        "linear_num_value_heads": 8,
        "hc_count": 2,
        "hc_lowrank": 8,
        "ple_layer_ids": [1],
        "ple_embed_dim": 16,
        "ple_conv_kernel_size": 2,
        "ngram_size": 3,
        "heads_per_ngram": 2,
        "ngram_vocab_size_base": 31,
        "make_ngram_vocab_size_divisible_by": 8,
        "split_ngram_parts": 4,
        "indexer_n_heads": 2,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 8,
        "indexer_budget": 4,
        "indexer_compress_ratio": 2,
        "moe_intermediate_size": 8,
        "shared_expert_intermediate_size": 8,
        "num_experts": 4,
        "num_mtp_layers": 1,
        "bos_token_id": 0,
        "eos_token_id": 1,
        "pad_token_id": 2,
        "video_token_id": 4,
        "vision_start_token_id": 5,
        "vision_end_token_id": 6,
        "image_size": 16,
        "patch_size": 16,
        "depth": 1,
        "vision_hidden_act": "gelu_pytorch_tanh",
        "num_heads": 4,
        "spatial_merge_size": 1,
        "temporal_patch_size": 2,
        "num_position_embeddings": 16,
        "rope_parameters": {
            "rope_type": "default",
            "partial_rotary_factor": 0.25,
            "mrope_section": [1, 1, 1],
            "mrope_interleaved": True,
        },
        # Preserve the sequence dimensions previously derived before overriding image_size and patch_size.
        "num_image_tokens": 4,
        "seq_length": 11,
    }

    @classmethod
    def get_small_config_defaults(cls, **kwargs):
        values = super().get_small_config_defaults(**kwargs)
        values["in_channels"] = values["num_channels"]
        values["out_hidden_size"] = values["hidden_size"]
        values["vision_hidden_size"] = values["hidden_size"]
        values["vision_intermediate_size"] = values["hidden_size"]
        values["expected_num_hidden_layers"] = values["depth"] + 1
        return values

    @property
    def _special_token_ids(self):
        return super()._special_token_ids | {self.video_token_id, self.vision_start_token_id, self.vision_end_token_id}

    def create_pixel_values(self, batch_size: int | None = None):
        # Override to 5D for patch-based models
        batch_size = batch_size if batch_size is not None else self.batch_size
        return floats_tensor(
            [
                batch_size * (self.image_size // self.patch_size) ** 2,
                self.num_channels * self.patch_size**2 * self.temporal_patch_size,
            ]
        )

    def place_image_tokens(self, input_ids, config):
        input_ids = input_ids.clone()
        input_ids[:, -1] = self.pad_token_id
        input_ids[:, 0] = self.vision_start_token_id
        input_ids[:, 1] = self.image_token_id
        return input_ids

    def get_additional_inputs(self, config, input_ids, pixel_values, batch_size: int | None = None):
        batch_size = batch_size if batch_size is not None else self.batch_size
        mm_token_type_ids = torch.zeros_like(input_ids)
        mm_token_type_ids[input_ids == self.image_token_id] = 1
        return {
            "image_grid_thw": torch.tensor([[1, 1, 1]] * batch_size, device=torch_device),
            "mm_token_type_ids": mm_token_type_ids,
        }


@require_torch
class Qwen4MoeVisionText2TextModelTest(VLMModelTest, unittest.TestCase):
    model_tester_class = Qwen4MoeVisionText2TextModelTester
    model_split_percents = [0.5, 0.8, 0.9]
    test_all_params_have_gradient = False
    is_compression_based = True
    test_torch_exportable = False  # TODO(vasqu): Needs investigation on what fails

    def prepare_config_and_inputs_for_generate(self, batch_size=2):
        config, inputs = super().prepare_config_and_inputs_for_generate(batch_size)
        # Override as it's needed inside the model... But use a value way outside vocab to avoid using/generating it
        config.text_config.eos_token_id = self.model_tester.vocab_size + 100000
        return config, inputs

    def _get_conv_state_shape(self, batch_size: int, config):
        intermediate_size_conv0 = (
            2 * config.linear_num_key_heads * config.linear_key_head_dim
            + config.linear_num_value_heads * config.linear_value_head_dim
        )
        shape_conv0 = (batch_size, intermediate_size_conv0, config.linear_conv_kernel_dim)

        short_conv_state_len = (config.ple_conv_kernel_size - 1) * config.ngram_size
        intermediate_size_conv1 = config.hidden_size * config.hc_count
        shape_conv1 = (batch_size, intermediate_size_conv1, short_conv_state_len)

        shape_conv2 = (batch_size, config.ngram_size - 1)

        return [shape_conv0, shape_conv1, shape_conv2]

    def _get_recurrent_state_shape(self, batch_size: int, config):
        return (batch_size, config.linear_num_value_heads, config.linear_key_head_dim, config.linear_value_head_dim)

    def _check_hidden_states_for_generate(
        self, batch_size, hidden_states, prompt_length, output_length, config, use_cache=False
    ):
        self.assertIsInstance(hidden_states, tuple)
        self.assertEqual(len(hidden_states), output_length - prompt_length)
        hidden_sizes = [config.hc_count * config.hidden_size] * config.num_hidden_layers + [config.hidden_size]

        for generated_length, iteration_hidden_states in enumerate(hidden_states):
            seq_length = 1 if use_cache and generated_length > 0 else prompt_length + generated_length
            expected_shapes = [(batch_size, seq_length, hidden_size) for hidden_size in hidden_sizes]
            self.assertListEqual([state.shape for state in iteration_hidden_states], expected_shapes)

    def test_attention_outputs(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        config._attn_implementation = "eager"
        expected_num_attentions = sum(
            layer_type != "linear_attention" for layer_type in config.text_config.layer_types
        )

        for model_class in self.all_model_classes:
            model = model_class._from_config(config, attn_implementation="eager").to(torch_device).eval()
            with torch.no_grad():
                outputs = model(
                    **self._prepare_for_class(inputs_dict, model_class),
                    output_attentions=True,
                )

            self.assertEqual(len(outputs.attentions), expected_num_attentions)
            self.assertListEqual(
                list(outputs.attentions[0].shape[-3:]),
                [config.text_config.num_attention_heads, self.model_tester.seq_length, self.model_tester.seq_length],
            )

    def test_hidden_states_output(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        batch_size, seq_length = inputs_dict["input_ids"].shape
        expected_shapes = [
            (batch_size, seq_length, config.text_config.hc_count * config.text_config.hidden_size)
        ] * config.text_config.num_hidden_layers
        expected_shapes.append((batch_size, seq_length, config.text_config.hidden_size))

        for model_class in self.all_model_classes:
            model = model_class(copy.deepcopy(config)).to(torch_device).eval()
            with torch.no_grad():
                outputs = model(
                    **self._prepare_for_class(inputs_dict, model_class),
                    output_hidden_states=True,
                )
            self.assertListEqual([hidden_state.shape for hidden_state in outputs.hidden_states], expected_shapes)

    @unittest.skip(
        "Cannot generate from random embeds since the ple embedding needs to revert them if input_ids are not provided"
    )
    def test_generate_from_random_inputs_embeds(self):
        pass

    @unittest.skip("Qwen4 needs the eos token explicitly inside the modeling for the ple embedding")
    def test_model_forward_default_config_values(self):
        pass

    def test_video_forward(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        inputs["input_ids"][inputs["input_ids"] == config.image_token_id] = config.video_token_id
        inputs["mm_token_type_ids"][inputs["mm_token_type_ids"] == 1] = 2
        inputs["pixel_values_videos"] = inputs.pop("pixel_values")
        inputs["video_grid_thw"] = inputs.pop("image_grid_thw")

        for model_class in self.all_model_classes:
            model = model_class(config).to(torch_device).eval()
            with torch.no_grad():
                model(**inputs)

    @parameterized.expand([(1, 1), (3, 0), (3, 1), (3, 2), (3, 3)])
    def test_recurrent_state_rollback(self, num_drafts, num_rejected):
        """Check that rejecting speculative tokens restores the correct recurrent state."""
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        config = config.get_text_config()

        layer = Qwen4MoeTextGatedDeltaNet(config, layer_idx=0).eval()

        batch_size, seq_length = inputs_dict["input_ids"].shape
        prefix_length = max(seq_length, config.linear_conv_kernel_dim)

        prefix = floats_tensor([batch_size, prefix_length, config.hidden_size]).cpu()
        verification = floats_tensor([batch_size, num_drafts + 1, config.hidden_size]).cpu()
        next_token = floats_tensor([batch_size, 1, config.hidden_size]).cpu()

        reference_cache = Cache(layers=[LinearAttentionLayer()])
        speculative_cache = Cache(layers=[LinearAttentionLayer()])

        # Initialize both caches with the same prefix
        for cache in (reference_cache, speculative_cache):
            cache.activate_past_recording(recurrent_states_to_keep=0)
            layer(prefix, cache=cache)
            cache.crop(0)

        # Only process the accepted tokens in the reference cache
        num_accepted = verification.shape[1] - num_rejected
        layer(verification[:, :num_accepted], cache=reference_cache)
        reference_cache.crop(0)

        # Process all speculative tokens, then reject the unwanted ones
        speculative_cache.activate_past_recording(recurrent_states_to_keep=num_drafts + 1)
        layer(verification, cache=speculative_cache)
        speculative_cache.crop(-num_rejected)

        self.assertEqual(reference_cache.get_seq_length(), prefix_length + num_accepted)
        self.assertEqual(speculative_cache.get_seq_length(), reference_cache.get_seq_length())

        torch.testing.assert_close(
            speculative_cache.get_conv_state(0),
            reference_cache.get_conv_state(0),
            atol=1e-6,
            rtol=1e-5,
        )
        torch.testing.assert_close(
            speculative_cache.get_recurrent_state(0),
            reference_cache.get_recurrent_state(0),
            atol=1e-6,
            rtol=1e-5,
        )

        # Both caches should produce the same output on the next token
        expected = layer(next_token, cache=reference_cache)
        actual = layer(next_token, cache=speculative_cache)

        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
