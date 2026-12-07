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
"""Testing suite for the PyTorch Qwen4-Exp model."""

import copy
import os
import tempfile
import unittest

from huggingface_hub.errors import StrictDataclassClassValidationError

from transformers import DataCollatorWithFlattening, is_torch_available
from transformers.testing_utils import require_kernels, require_torch, require_torch_accelerator, torch_device

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester
from ...test_modeling_common import floats_tensor
from ...vlm_tester import VLMModelTest, VLMModelTester


if is_torch_available():
    import torch
    from safetensors.torch import save_file

    from transformers import (
        AutoModelForCausalLM,
        DynamicCache,
        FineGrainedFP8Config,
        Qwen4ExpConfig,
        Qwen4ExpForCausalLM,
        Qwen4ExpForConditionalGeneration,
        Qwen4ExpModel,
        Qwen4ExpTextConfig,
        Qwen4ExpTextModel,
        StaticCache,
    )
    from transformers.distributed.fsdp import ALL_FSDP_STYLES
    from transformers.integrations import FP8Embedding
    from transformers.quantizers.quantizer_finegrained_fp8 import FineGrainedFP8HfQuantizer


class Qwen4ExpTextModelTester(CausalLMModelTester):
    base_model_class = Qwen4ExpTextModel
    causal_lm_class = Qwen4ExpForCausalLM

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
    }


@require_torch
class Qwen4ExpTextModelTest(CausalLMModelTest, unittest.TestCase):
    model_tester_class = Qwen4ExpTextModelTester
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

    def test_eager_attention_with_left_padding(self):
        """Regression for #49888: overlapping float masks must not cause NaNs for left-padding queries."""
        config = self.model_tester.get_config()
        model = Qwen4ExpTextModel._from_config(config, attn_implementation="eager").to(torch_device).eval()
        input_ids = torch.tensor([[config.pad_token_id, config.pad_token_id, 5, 6, 7]], device=torch_device)
        attention_mask = torch.tensor([[0, 0, 1, 1, 1]], device=torch_device)

        with torch.no_grad():
            outputs = model(input_ids, attention_mask=attention_mask, output_attentions=True, use_cache=False)

        self.assertTrue(torch.isfinite(outputs.attentions[0]).all())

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

    @unittest.skip(
        "Cannot generate from random embeds since the ple embedding needs to revert them if input_ids are not provided"
    )
    def test_generate_from_random_inputs_embeds(self):
        pass

    @unittest.skip("Qwen4 needs the eos token explicitly inside the modeling for the ple embedding")
    def test_model_forward_default_config_values(self):
        pass

    def test_ple_layers_must_use_linear_attention(self):
        with self.assertRaisesRegex(
            StrictDataclassClassValidationError, "PLE is only supported on linear_attention layers"
        ):
            _ = Qwen4ExpTextConfig(
                ple_layer_ids=[2],
                layer_types=["linear_attention", "indexed_attention"],
            )

    def test_finegrained_fp8_embedding_conversion(self):
        config = self.model_tester.get_config()
        with torch.device("meta"):
            model = Qwen4ExpForCausalLM(config)

        quantization_config = FineGrainedFP8Config(
            modules_to_convert=["ple.ple_embedding.ngram_embedding"], modules_to_not_convert=[]
        )
        FineGrainedFP8HfQuantizer(quantization_config).preprocess_model(model)

        self.assertIsInstance(model.model.layers[0].ple.ple_embedding.ngram_embedding, FP8Embedding)

    def test_ple_padding_and_static_cache_match_unpadded_sequence(self):
        torch.manual_seed(0)
        config = self.model_tester.get_config()
        config._attn_implementation = "sdpa"
        model = Qwen4ExpForCausalLM(config).to(torch_device).eval()
        with torch.no_grad():
            model.model.layers[0].ple.norm_conv.weight.fill_(1)
            model.model.layers[0].ple.conv1d.weight.normal_(mean=0.0, std=0.2)

        padded_ids = torch.tensor([[config.pad_token_id, config.pad_token_id, 5, 6, 7]], device=torch_device)
        attention_mask = torch.tensor([[0, 0, 1, 1, 1]], device=torch_device)
        static_cache = StaticCache(config=config, max_cache_len=padded_ids.shape[1])
        static_inputs = model.prepare_inputs_for_generation(
            padded_ids,
            cache=static_cache,
            attention_mask=attention_mask,
            is_first_iteration=True,
        )

        with torch.no_grad():
            expected = model(padded_ids[:, -3:], use_cache=False).logits
            outputs = [model(padded_ids, attention_mask=attention_mask, use_cache=False).logits[:, -3:]]
            static_output = model(**static_inputs).logits[:, -3:]
            dynamic_output = model(
                input_ids=padded_ids, attention_mask=attention_mask, cache=DynamicCache(config=config)
            ).logits[:, -3:]
            outputs.append(static_output)
            outputs.append(dynamic_output)

        for actual in outputs:
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    @require_torch_accelerator
    @require_kernels
    def test_padding_free_matches_padded(self):
        torch.manual_seed(0)
        config = self.model_tester.get_config()
        config._attn_implementation = "sdpa"
        model = Qwen4ExpForCausalLM(config).to(torch_device).eval()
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

    def test_all_layer_types_cached_forward_match_full_forward(self):
        torch.manual_seed(0)
        config = self.model_tester.get_config()
        config._attn_implementation = "eager"
        model = Qwen4ExpTextModel(config).to(torch_device).eval()
        with torch.no_grad():
            for layer in model.layers:
                if layer.ple is not None:
                    layer.ple.conv1d.weight.normal_(mean=0.0, std=0.02)

        input_ids = torch.tensor(
            [[5, 6, config.eos_token_id, 7, 8, 9, 10], [11, 12, 13, 14, 15, 16, 17]],
            device=torch_device,
        )

        split_idx = (input_ids.shape[1] + 1) // 2
        with torch.no_grad():
            expected = model(input_ids, use_cache=False).last_hidden_state
            chunk_cache = DynamicCache(config=model.config)
            actual_outputs = [
                torch.cat(
                    [
                        model(input_ids[:, :split_idx], cache=chunk_cache, use_cache=True).last_hidden_state,
                        model(input_ids[:, split_idx:], cache=chunk_cache, use_cache=True).last_hidden_state,
                    ],
                    dim=1,
                )
            ]
            decode_caches = [DynamicCache(config=model.config)]
            decode_caches.append(StaticCache(config=model.config, max_cache_len=input_ids.shape[1]))
            for cache in decode_caches:
                actual_outputs.append(
                    torch.cat(
                        [
                            model(
                                input_ids[:, token_idx : token_idx + 1],
                                cache=cache,
                                use_cache=True,
                            ).last_hidden_state
                            for token_idx in range(input_ids.shape[1])
                        ],
                        dim=1,
                    )
                )

        for actual in actual_outputs:
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    def test_ple_sharded_checkpoint_loads_and_forwards(self):
        config = self.model_tester.get_config()
        config.split_ngram_parts = 12
        model = Qwen4ExpForCausalLM(config)
        state_dict = model.state_dict()
        checkpoint_state_dict = {key: tensor.detach().clone() for key, tensor in state_dict.items()}
        embedding_key = next(key for key in state_dict if key.endswith("ngram_embedding.weight"))
        embedding_weight = checkpoint_state_dict.pop(embedding_key)
        for shard_idx, shard in enumerate(torch.chunk(embedding_weight, config.split_ngram_parts, dim=0)):
            shard_key = embedding_key.replace("ngram_embedding.weight", f"ngram_embedding.shard_{shard_idx}.weight")
            checkpoint_state_dict[shard_key] = shard.contiguous()

        with tempfile.TemporaryDirectory() as tmpdirname:
            config.save_pretrained(tmpdirname)
            save_file(checkpoint_state_dict, os.path.join(tmpdirname, "model.safetensors"))
            loaded_model, loading_info = Qwen4ExpForCausalLM.from_pretrained(
                tmpdirname,
                output_loading_info=True,
            )

        self.assertFalse(loading_info["missing_keys"])
        self.assertFalse(loading_info["unexpected_keys"])
        loaded_state_dict = loaded_model.state_dict()
        for key, expected_weight in state_dict.items():
            torch.testing.assert_close(loaded_state_dict[key], expected_weight)
        input_ids = torch.tensor([[5, 6, 7, 8]])
        with torch.no_grad():
            expected = model.eval()(input_ids, use_cache=False).logits
            actual = loaded_model.eval()(input_ids, use_cache=False).logits
        torch.testing.assert_close(actual, expected)

    def test_generate_with_ple_and_inputs_embeds(self):
        config = self.model_tester.get_config()
        model = Qwen4ExpForCausalLM(config).to(torch_device).eval()
        model.generation_config.eos_token_id = None
        input_ids = torch.tensor([[5, 6, 7]], device=torch_device)
        inputs_embeds = model.get_input_embeddings()(input_ids)
        with torch.no_grad():
            expected = model.generate(input_ids, max_new_tokens=2, do_sample=False)
            actual = model.generate(
                inputs_embeds=inputs_embeds,
                max_new_tokens=2,
                do_sample=False,
            )
        torch.testing.assert_close(actual, expected[:, input_ids.shape[1] :])


class Qwen4ExpVisionText2TextModelTester(VLMModelTester):
    config_class = Qwen4ExpConfig
    base_model_class = Qwen4ExpModel
    conditional_generation_class = Qwen4ExpForConditionalGeneration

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
class Qwen4ExpVisionText2TextModelTest(VLMModelTest, unittest.TestCase):
    model_tester_class = Qwen4ExpVisionText2TextModelTester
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

    def test_fsdp_plan_has_no_unused_rules(self):
        with torch.device("meta"):
            model = Qwen4ExpForConditionalGeneration(self.model_tester.get_config())
        with self.assertNoLogs("transformers.distributed.mixin", level="WARNING"):
            model._validate_parallel_plan(model.fsdp_plan, ALL_FSDP_STYLES, "fsdp_plan")

    def test_generate_with_ple_and_inputs_embeds(self):
        config = self.model_tester.get_config()
        model = Qwen4ExpForConditionalGeneration(config).to(torch_device).eval()
        model.generation_config.eos_token_id = None
        input_ids = torch.tensor([[7, 8, 9, 10]], device=torch_device)
        inputs_embeds = model.get_input_embeddings()(input_ids)
        with torch.no_grad():
            expected = model.generate(input_ids, max_new_tokens=2, do_sample=False)
            actual = model.generate(
                inputs_embeds=inputs_embeds,
                max_new_tokens=2,
                do_sample=False,
            )
        torch.testing.assert_close(actual, expected[:, input_ids.shape[1] :])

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

    def test_composite_checkpoint_loads_as_causal_lm(self):
        config = self.model_tester.get_config()
        composite_model = Qwen4ExpForConditionalGeneration(config).eval()

        with tempfile.TemporaryDirectory() as tmpdirname:
            composite_model.save_pretrained(tmpdirname)
            causal_model, loading_info = AutoModelForCausalLM.from_pretrained(
                tmpdirname,
                output_loading_info=True,
            )

        self.assertIsInstance(causal_model, Qwen4ExpForCausalLM)
        self.assertFalse(loading_info["missing_keys"])
        self.assertFalse(loading_info["unexpected_keys"])
        input_ids = torch.tensor([[7, 8, 9, 10]])
        with torch.no_grad():
            expected = composite_model(input_ids=input_ids, use_cache=False).logits
            actual = causal_model(input_ids=input_ids, use_cache=False).logits
        torch.testing.assert_close(actual, expected)

    def test_base_model_checkpoint_loads_as_conditional_generation(self):
        config = self.model_tester.get_config()
        base_model = Qwen4ExpModel(config).eval()

        with tempfile.TemporaryDirectory() as tmpdirname:
            base_model.save_pretrained(tmpdirname)
            conditional_model, loading_info = Qwen4ExpForConditionalGeneration.from_pretrained(
                tmpdirname,
                output_loading_info=True,
            )

        self.assertEqual(loading_info["missing_keys"], {"lm_head.weight"})
        self.assertFalse(loading_info["unexpected_keys"])
        input_ids = torch.tensor([[7, 8, 9, 10]])
        with torch.no_grad():
            expected = base_model(input_ids=input_ids, use_cache=False).last_hidden_state
            actual = conditional_model.model(input_ids=input_ids, use_cache=False).last_hidden_state
        torch.testing.assert_close(actual, expected)

    def test_qsa_indexer_chunked_matches_unchunked(self):
        from transformers.cache_utils import DynamicCache, StaticCache
        from transformers.masking_utils import create_compression_mask
        from transformers.models.qwen4_exp.modeling_qwen4_exp import (
            Qwen4ExpTextQSAIndexer,
            Qwen4ExpTextRotaryEmbedding,
        )

        config = self.model_tester.get_config().text_config
        layer_idx = next(i for i, lt in enumerate(config.layer_types) if lt != "linear_attention")
        indexer = Qwen4ExpTextQSAIndexer(config, layer_idx=layer_idx).to(torch_device).eval()
        rotary = Qwen4ExpTextRotaryEmbedding(config).to(torch_device)

        def run_both(hidden_states, position_ids, attention_mask, cache_ref=None, cache_opt=None):
            pos_3d = position_ids.unsqueeze(0).expand(3, -1, -1)
            pe = rotary(hidden_states, pos_3d)
            ref = indexer(
                hidden_states,
                pe,
                attention_mask,
                cache=cache_ref,
                max_chunk_queries=10**9,
                target_score_elements=10**12,
            )
            opt = indexer(
                hidden_states,
                pe,
                attention_mask,
                cache=cache_opt,
                max_chunk_queries=16,
                target_score_elements=10**12,
            )
            return ref, opt

        with torch.no_grad():
            # 1. Unpadded and left-padded prefill crossing multiple chunks
            bsz, seq_len = 2, 67
            hs = torch.randn(bsz, seq_len, config.hidden_size, device=torch_device)
            for attn_2d in [
                torch.ones(bsz, seq_len, device=torch_device, dtype=torch.long),
                torch.cat(
                    [
                        torch.ones(1, seq_len, device=torch_device, dtype=torch.long),
                        torch.cat(
                            [
                                torch.zeros(1, 13, device=torch_device, dtype=torch.long),
                                torch.ones(1, seq_len - 13, device=torch_device, dtype=torch.long),
                            ],
                            dim=1,
                        ),
                    ],
                    dim=0,
                ),
            ]:
                pos = (attn_2d.cumsum(-1) - 1).clamp_min(0)
                mask = create_compression_mask(config=config, inputs_embeds=hs, attention_mask=attn_2d)
                ref, opt = run_both(hs, pos, mask)
                self.assertTrue(torch.equal(opt, ref))

            # 2. DynamicCache prefill + chunked prefill + decode
            c_ref, c_opt = DynamicCache(config=config), DynamicCache(config=config)
            full_attn = None
            for step_len in (35, 29, 1, 1, 1):
                hs_step = torch.randn(bsz, step_len, config.hidden_size, device=torch_device)
                step_m = torch.ones(bsz, step_len, device=torch_device, dtype=torch.long)
                full_attn = step_m if full_attn is None else torch.cat([full_attn, step_m], dim=1)
                pos = (full_attn.cumsum(-1) - 1).clamp_min(0)[:, -step_len:]
                m_ref = create_compression_mask(
                    config=config, inputs_embeds=hs_step, attention_mask=full_attn, cache=c_ref, layer_idx=layer_idx
                )
                m_opt = create_compression_mask(
                    config=config, inputs_embeds=hs_step, attention_mask=full_attn, cache=c_opt, layer_idx=layer_idx
                )
                self.assertTrue(torch.equal(m_ref, m_opt))
                ref, opt = run_both(hs_step, pos, m_ref, cache_ref=c_ref, cache_opt=c_opt)
                self.assertTrue(torch.equal(opt, ref))

            # 3. StaticCache (negative prefix mask)
            s_ref = StaticCache(config=config, max_cache_len=64)
            s_opt = StaticCache(config=config, max_cache_len=64)
            full_attn = None
            for step_len in (45, 1, 1):
                hs_step = torch.randn(bsz, step_len, config.hidden_size, device=torch_device)
                step_m = torch.ones(bsz, step_len, device=torch_device, dtype=torch.long)
                full_attn = step_m if full_attn is None else torch.cat([full_attn, step_m], dim=1)
                pos = (full_attn.cumsum(-1) - 1).clamp_min(0)[:, -step_len:]
                m_ref = create_compression_mask(
                    config=config, inputs_embeds=hs_step, attention_mask=full_attn, cache=s_ref, layer_idx=layer_idx
                )
                m_opt = create_compression_mask(
                    config=config, inputs_embeds=hs_step, attention_mask=full_attn, cache=s_opt, layer_idx=layer_idx
                )
                ref, opt = run_both(hs_step, pos, m_ref, cache_ref=s_ref, cache_opt=s_opt)
                self.assertTrue(torch.equal(opt, ref))

            # 4. Varlen packed sequences crossing chunk boundaries
            cu = torch.tensor([0, 3, 21, 47, 67], device=torch_device, dtype=torch.int32)
            hs_var = torch.randn(1, int(cu[-1]), config.hidden_size, device=torch_device)
            pos_var = torch.cat(
                [torch.arange(int(cu[i + 1] - cu[i]), device=torch_device) for i in range(len(cu) - 1)]
            ).unsqueeze(0)
            m_var = create_compression_mask(
                config=config,
                inputs_embeds=hs_var,
                attention_mask=None,
                cu_seq_lens_q=cu,
                group_size=config.indexer_compress_ratio,
            )
            ref, opt = run_both(hs_var, pos_var, m_var)
            self.assertTrue(torch.equal(opt, ref))
