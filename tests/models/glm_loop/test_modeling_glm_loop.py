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
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from transformers import (
    AutoConfig,
    AutoModelForImageTextToText,
    AutoProcessor,
    GlmLoopConfig,
    GlmLoopForCausalLM,
    GlmLoopForConditionalGeneration,
    GlmLoopModel,
    GlmLoopTextConfig,
    GlmLoopTextModel,
    GlmLoopVisionConfig,
)
from transformers.testing_utils import require_torch, require_torch_accelerator, require_vision, slow, torch_device

from ..._helpers import floats_tensor
from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester
from ...vlm_tester import VLMModelTest, VLMModelTester


_GLM_5_4_CHECKPOINT = "zai-org/GLM-5.4"


def _expected_num_hidden_layers(values):
    return values["num_hidden_layers"] + (values["loop_cycles"] - 1) * values["loop_layers"] + 1


class GlmLoopTextModelTester(CausalLMModelTester):
    base_model_class = GlmLoopTextModel
    causal_lm_class = GlmLoopForCausalLM

    small_config_overrides = {
        "hidden_size": 48,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "intermediate_size": 32,
        "moe_intermediate_size": 16,
        "n_routed_experts": 8,
        "num_experts_per_tok": 2,
        "q_lora_rank": 32,
        "kv_lora_rank": 16,
        "qk_nope_head_dim": 16,
        "qk_rope_head_dim": 8,
        "v_head_dim": 16,
        "index_head_dim": 16,
        "index_n_heads": 2,
        # Include all valid keys in common equivalence tests to avoid hard Top-K tie sensitivity.
        "index_topk": 64,
        "first_k_dense_replace": 1,
        "loop_prelude_layers": 1,
        "loop_layers": 1,
        "loop_cycles": 2,
        "loop_coda_layers": 0,
        "rope_parameters": {"rope_type": "default", "rope_theta": 1000000, "mrope_section": [1, 1, 2]},
    }

    @classmethod
    def get_small_config_defaults(cls, **kwargs):
        values = super().get_small_config_defaults(**kwargs)
        values["expected_num_hidden_layers"] = _expected_num_hidden_layers(values)
        return values


class GlmLoopOutputTesterMixin:
    def _check_loop_attention_shapes(self, attentions, config, batch_size, query_length, key_length, split=False):
        doubled_banks = [False] * config.loop_prelude_layers
        for cycle in range(config.loop_cycles):
            doubled_banks.extend([cycle > 0] * config.loop_layers)
        doubled_banks.extend([False] * config.loop_coda_layers)
        self.assertEqual(len(attentions), len(doubled_banks))
        for attention, doubled in zip(attentions, doubled_banks):
            self.assertEqual(
                attention.shape,
                (
                    batch_size,
                    config.num_attention_heads,
                    query_length,
                    key_length * (2 if doubled and not split else 1),
                ),
            )

    def test_attention_outputs(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        config._attn_implementation = "eager"
        for model_class in self.all_model_classes:
            model = model_class(config).to(torch_device).eval()
            with torch.no_grad():
                outputs = model(**inputs, output_attentions=True)
            self._check_loop_attention_shapes(
                outputs.attentions,
                config.get_text_config(),
                self.model_tester.batch_size,
                self.model_tester.seq_length,
                self.model_tester.seq_length,
            )

    def _check_attentions_for_generate(
        self, batch_size, attentions, prompt_length, output_length, config, decoder_cache
    ):
        self.assertIsInstance(attentions, tuple)
        self.assertEqual(len(attentions), output_length - prompt_length)
        # Assisted generation splits each step's attentions and crops every KV axis to the token count.
        split = decoder_cache is not None and decoder_cache.is_recording_past(0)
        for generated_length, layer_attentions in enumerate(attentions):
            key_length = prompt_length + generated_length
            query_length = 1 if decoder_cache is not None and generated_length else key_length
            self._check_loop_attention_shapes(
                layer_attentions, config, batch_size, query_length, key_length, split=split
            )

    def _check_cache_for_generate(self, batch_size, cache, seq_length, config):
        config = config.get_text_config()
        effective_layers = config.num_hidden_layers + (config.loop_cycles - 1) * config.loop_layers
        self.assertEqual(len(cache.layers), effective_layers)
        for layer in cache.layers:
            self.assertEqual(layer.keys.shape, (batch_size, 1, seq_length, config.kv_lora_rank))
            self.assertEqual(layer.values.shape, (batch_size, 1, seq_length, config.qk_rope_head_dim))


@require_torch
class GlmLoopTextModelTest(GlmLoopOutputTesterMixin, CausalLMModelTest, unittest.TestCase):
    model_tester_class = GlmLoopTextModelTester
    test_all_params_have_gradient = False


class GlmLoopVisionText2TextModelTester(VLMModelTester):
    base_model_class = GlmLoopModel
    conditional_generation_class = GlmLoopForConditionalGeneration
    config_class = GlmLoopConfig
    text_config_class = GlmLoopTextConfig
    vision_config_class = GlmLoopVisionConfig

    defaults = {**VLMModelTester.defaults, **GlmLoopTextModelTester.small_config_overrides}
    small_config_overrides = {
        "image_size": 28,
        "patch_size": 14,
        "depth": 2,
        "out_hidden_size": 48,
        "num_heads": 2,
        "spatial_merge_size": 1,
        "temporal_patch_size": 2,
        "projection_intermediate_size": 64,
        "num_image_tokens": 4,
        "seq_length": 11,
        "video_start_token_id": 3,
        "video_end_token_id": 4,
        "image_start_token_id": 5,
        "image_end_token_id": 6,
        "image_token_id": 7,
        "video_token_id": 8,
    }

    @classmethod
    def get_small_config_defaults(cls, **kwargs):
        values = super().get_small_config_defaults(**kwargs)
        values["expected_num_hidden_layers"] = _expected_num_hidden_layers(values)
        values["vision_config"] = {"num_hidden_layers": values["depth"]}
        return values

    @property
    def _special_token_ids(self):
        return super()._special_token_ids | {
            self.video_token_id,
            self.image_start_token_id,
            self.image_end_token_id,
            self.video_start_token_id,
            self.video_end_token_id,
        }

    def create_attention_mask(self, input_ids):
        return torch.ones_like(input_ids)

    def create_pixel_values(self, batch_size=None):
        batch_size = batch_size if batch_size is not None else self.batch_size
        return floats_tensor(
            [
                batch_size * self.num_image_tokens,
                self.num_channels * self.patch_size**2 * self.temporal_patch_size,
            ]
        )

    def place_image_tokens(self, input_ids, config):
        input_ids = input_ids.clone()
        for token_id in (
            self.image_token_id,
            self.video_token_id,
            self.image_start_token_id,
            self.image_end_token_id,
            self.video_start_token_id,
            self.video_end_token_id,
        ):
            input_ids[input_ids == token_id] = self._safe_token_id()
        input_ids[:, 0] = self.image_start_token_id
        input_ids[:, 1 : 1 + self.num_image_tokens] = self.image_token_id
        input_ids[:, 1 + self.num_image_tokens] = self.image_end_token_id
        return input_ids

    def get_additional_inputs(self, config, input_ids, pixel_values, batch_size=None):
        batch_size = batch_size if batch_size is not None else self.batch_size
        mm_token_type_ids = torch.zeros_like(input_ids)
        mm_token_type_ids[:, 1 : 1 + self.num_image_tokens] = 1
        patches_per_side = self.image_size // self.patch_size
        return {
            "image_grid_thw": torch.tensor(
                [[1, patches_per_side, patches_per_side]] * batch_size, device=torch_device
            ),
            "mm_token_type_ids": mm_token_type_ids,
        }

    def get_config(self):
        return self.config_class(
            text_config=self._build_sub_config(self.text_config_class, prefix="text"),
            vision_config=self._build_sub_config(self.vision_config_class, prefix="vision"),
            **{
                name: getattr(self, name)
                for name in (
                    "image_token_id",
                    "video_token_id",
                    "image_start_token_id",
                    "image_end_token_id",
                    "video_start_token_id",
                    "video_end_token_id",
                )
            },
        )


@require_torch
class GlmLoopModelTest(GlmLoopOutputTesterMixin, VLMModelTest, unittest.TestCase):
    model_tester_class = GlmLoopVisionText2TextModelTester
    test_all_params_have_gradient = False

    def _video_features_get_expected_num_attentions(self, model_tester=None):
        return self.model_tester.depth

    def test_reverse_loading_mapping(self):
        # The GLM-5.4 checkpoint's damp gate names include the head-model prefix.
        super().test_reverse_loading_mapping(skip_base_model=True)


@require_torch
class GlmLoopLoadingTest(unittest.TestCase):
    def get_config(self):
        text = GlmLoopTextConfig(
            hidden_size=48,
            intermediate_size=32,
            moe_intermediate_size=16,
            vocab_size=128,
            pad_token_id=0,
            eos_token_id=2,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            q_lora_rank=32,
            kv_lora_rank=16,
            qk_nope_head_dim=16,
            qk_rope_head_dim=8,
            v_head_dim=16,
            index_head_dim=16,
            index_n_heads=2,
            index_topk=8,
            n_routed_experts=8,
            num_experts_per_tok=2,
            mlp_layer_types=["dense", "sparse"],
            first_k_dense_replace=1,
            indexer_types=["full", "shared"],
            loop_prelude_layers=1,
            loop_layers=1,
            loop_coda_layers=0,
            rope_parameters={"rope_type": "default", "rope_theta": 1000000, "mrope_section": [1, 1, 2]},
        )
        vision = GlmLoopVisionConfig(
            depth=1,
            hidden_size=48,
            intermediate_size=32,
            projection_intermediate_size=64,
            out_hidden_size=48,
            num_heads=2,
            image_size=28,
            patch_size=14,
            spatial_merge_size=1,
        )
        return GlmLoopConfig(
            text_config=text,
            vision_config=vision,
            architectures=["GlmLoopForConditionalGeneration"],
        )

    def test_auto_config_preserves_rope_and_physical_layout(self):
        config = self.get_config()
        with tempfile.TemporaryDirectory() as directory:
            config.save_pretrained(directory)
            loaded = AutoConfig.from_pretrained(directory)
        self.assertIsInstance(loaded, GlmLoopConfig)
        self.assertIsInstance(loaded.text_config, GlmLoopTextConfig)
        self.assertIsInstance(loaded.vision_config, GlmLoopVisionConfig)
        self.assertEqual(loaded.text_config.qk_rope_head_dim, 8)
        self.assertEqual(loaded.text_config.rope_parameters["rope_theta"], 1000000)
        self.assertEqual(loaded.text_config.rope_parameters["mrope_section"], [1, 1, 2])
        self.assertEqual(loaded.text_config.num_hidden_layers, 2)
        self.assertEqual(loaded.text_config.first_k_dense_replace, 1)
        self.assertEqual(loaded.text_config.indexer_types, ["full", "shared"])
        self.assertNotIn("swiglu_limit", loaded.text_config.to_dict())
        self.assertIsNone(loaded.vision_config.swiglu_limit)

    def test_model_uses_nested_checkpoint_dtype(self):
        payload = self.get_config().to_dict()
        payload["text_config"]["dtype"] = "bfloat16"
        for overrides, expected in (({}, torch.bfloat16), ({"dtype": "float32"}, torch.float32)):
            with self.subTest(overrides=overrides):
                config = GlmLoopConfig.from_dict({**payload, **overrides})
                saved = config.to_diff_dict()
                self.assertEqual(saved.get("dtype"), overrides.get("dtype"))
                self.assertEqual(saved["text_config"]["dtype"], "bfloat16")
                model = AutoModelForImageTextToText.from_config(config)
                self.assertEqual(model.get_input_embeddings().weight.dtype, expected)
                self.assertEqual(model.model.visual.patch_embed.proj.weight.dtype, expected)

    def test_rope_defaults_fill_partial_config(self):
        for rope_parameters in (None, {}, {"rope_type": "default"}):
            with self.subTest(rope_parameters=rope_parameters):
                config = GlmLoopTextConfig(rope_parameters=rope_parameters)
                self.assertEqual(config.rope_parameters["rope_theta"], 8_000_000)
                self.assertEqual(config.rope_parameters["mrope_section"], [8, 12, 12])

    def test_glm_mrope_matches_checkpoint_lane_order(self):
        from transformers.models.glm_loop.modeling_glm_loop import GlmLoopRotaryEmbedding

        config = GlmLoopTextConfig()
        rotary = GlmLoopRotaryEmbedding(config)
        # GLM-5.4 uses this lane order after the temporal section is exhausted.
        axes = torch.tensor([0, 1, 2] * 8 + [1, 1, 2, 1, 1, 2, 2, 2])
        positions = torch.stack((torch.arange(4), torch.arange(4) + 3, torch.arange(4) + 7)).unsqueeze(1)
        x = torch.zeros(1, 4, config.hidden_size)
        inv_freq = 1 / (8_000_000 ** (torch.arange(0, 64, 2).float() / 64))
        for position_ids in (positions, positions[0]):
            with self.subTest(position_shape=position_ids.shape):
                frequencies = position_ids.expand(3, -1, -1)[..., None].float() * inv_freq
                selected = frequencies.gather(0, axes.view(1, 1, 1, -1).expand(1, 1, 4, -1)).squeeze(0)
                expected = torch.cat((selected, selected), dim=-1)
                cos, sin = rotary(x, position_ids)
                torch.testing.assert_close(cos, expected.cos(), atol=0, rtol=0)
                torch.testing.assert_close(sin, expected.sin(), atol=0, rtol=0)

    def test_loop_mrope_differs_from_glm46v_on_spatial_positions(self):
        from transformers.models.deepseek_v3.modeling_deepseek_v3 import apply_rotary_pos_emb_interleave
        from transformers.models.glm4v.modeling_glm4v import Glm4vTextRotaryEmbedding, apply_rotary_pos_emb
        from transformers.models.glm_loop.modeling_glm_loop import GlmLoopRotaryEmbedding

        config = GlmLoopTextConfig()
        loop_rotary = GlmLoopRotaryEmbedding(config)
        glm46v_rotary = Glm4vTextRotaryEmbedding(config)
        query = torch.linspace(-1, 1, 256).reshape(1, 1, 4, 64)
        key = query.flip(-1)
        for positions in (
            torch.arange(4).unsqueeze(0),
            torch.tensor([[[0, 0, 0, 0]], [[0, 0, 1, 1]], [[0, 1, 0, 1]]]),
        ):
            loop_query, loop_key = apply_rotary_pos_emb_interleave(query, key, *loop_rotary(query, positions))
            # MLA stores real/imaginary halves; normalize the representation before comparing.
            loop_query = torch.stack(loop_query.chunk(2, dim=-1), dim=-1).flatten(-2)
            loop_key = torch.stack(loop_key.chunk(2, dim=-1), dim=-1).flatten(-2)
            reference_query, reference_key = apply_rotary_pos_emb(query, key, *glm46v_rotary(query, positions))
            if positions.ndim == 2:
                torch.testing.assert_close(loop_query, reference_query, atol=0, rtol=0)
                torch.testing.assert_close(loop_key, reference_key, atol=0, rtol=0)
            else:
                loop_scores = loop_query @ loop_key.transpose(-1, -2)
                reference_scores = reference_query @ reference_key.transpose(-1, -2)
                self.assertGreater((loop_scores - reference_scores).abs().max().item(), 0.1)

    def test_defaults_match_glm_5_4_checkpoint(self):
        config = GlmLoopConfig()
        text = config.text_config
        self.assertEqual(text.max_position_embeddings, 1_048_576)
        self.assertEqual([i for i, mode in enumerate(text.indexer_types) if mode == "full"], [0, 1, *range(2, 78, 4)])
        self.assertEqual(text.pad_token_id, 154820)
        self.assertEqual(text.eos_token_id, [154820, 154827, 154829])
        self.assertEqual(config.eos_token_id, text.eos_token_id)
        self.assertEqual(config.vision_config.image_size, 448)
        self.assertEqual(config.vision_config.out_hidden_size, text.hidden_size)
        for name, expected in {
            "image_token_id": 154854,
            "video_token_id": 154855,
            "image_start_token_id": 154830,
            "image_end_token_id": 154831,
            "video_start_token_id": 154832,
            "video_end_token_id": 154833,
        }.items():
            self.assertEqual(getattr(config, name), expected)

    @slow
    def test_glm_5_4_hub_config(self):
        config = AutoConfig.from_pretrained(_GLM_5_4_CHECKPOINT)
        self.assertIsInstance(config, GlmLoopConfig)
        self.assertIsInstance(config.text_config, GlmLoopTextConfig)
        self.assertIsInstance(config.vision_config, GlmLoopVisionConfig)
        self.assertEqual(config.quantization_config["quant_method"], "mxfp8")
        self.assertEqual(config.quantization_config["weight_block_size"], [1, 32])

    @slow
    @require_vision
    def test_glm_5_4_hub_processor(self):
        config = AutoConfig.from_pretrained(_GLM_5_4_CHECKPOINT)
        processor = AutoProcessor.from_pretrained(_GLM_5_4_CHECKPOINT)
        self.assertEqual(processor.image_token_id, config.image_token_id)
        self.assertEqual(processor.video_token_id, config.video_token_id)
        self.assertEqual(processor.video_start_id, config.video_start_token_id)
        self.assertEqual(processor.video_end_id, config.video_end_token_id)

    def test_mixed_image_video_placeholders_use_video_spans(self):
        config = self.get_config()
        config.image_token_id, config.video_token_id = 7, 8
        config.video_start_token_id, config.video_end_token_id = 3, 4
        model = GlmLoopForConditionalGeneration(config).eval()
        input_ids = torch.tensor([[1, 7, 7, 3, 7, 7, 4, 2]])
        embeddings = model.get_input_embeddings()(input_ids)
        for ids in (input_ids, None):
            image_mask, video_mask = model.model.get_placeholder_mask(ids, embeddings)
            self.assertEqual(image_mask.squeeze(-1).tolist(), [[False, True, True, False, False, False, False, False]])
            self.assertEqual(video_mask.squeeze(-1).tolist(), [[False, False, False, False, True, True, False, False]])

    def test_mixed_image_video_features_expand_per_sample(self):
        from transformers.modeling_outputs import BaseModelOutputWithPooling

        config = self.get_config()
        config.image_token_id, config.video_token_id = 7, 8
        config.video_start_token_id, config.video_end_token_id = 3, 4
        model = GlmLoopForConditionalGeneration(config).eval()
        input_ids = torch.tensor([[1, 7, 7, 3, 7, 7, 4, 2], [1, 7, 3, 7, 7, 7, 4, 2]])
        for use_embeddings in (False, True):
            images = [torch.full((count, 48), value) for count, value in ((2, 1.0), (1, 2.0))]
            videos = [torch.full((count, 48), value) for count, value in ((2, 3.0), (3, 4.0))]
            encoder_outputs = {
                "image": BaseModelOutputWithPooling(pooler_output=images),
                "video": BaseModelOutputWithPooling(pooler_output=videos),
            }
            expanded = model._expand_multimodal_outputs(
                None if use_embeddings else input_ids,
                encoder_outputs,
                expand_size=2,
                inputs_embeds=model.get_input_embeddings()(input_ids) if use_embeddings else None,
            )
            for modality, features in (("image", images), ("video", videos)):
                torch.testing.assert_close(expanded[modality].pooler_output, [features[0]] * 2 + [features[1]] * 2)

    def test_multimodal_wrapper_preserves_router_outputs_and_auxiliary_loss(self):
        config = self.get_config()
        config.text_config.output_router_logits = True
        self.assertEqual(config.text_config.router_aux_loss_coef, 0.001)
        config.text_config.router_aux_loss_coef = 0.1
        model = GlmLoopForConditionalGeneration(config).eval()
        input_ids = torch.tensor([[1, 2, 3, 4]])
        outputs = model(input_ids, labels=input_ids)
        self.assertEqual(len(outputs.router_logits), config.text_config.loop_cycles)
        self.assertTrue(torch.isfinite(outputs.aux_loss))
        self.assertTrue(torch.isfinite(outputs.loss))
        with torch.no_grad():
            loss_without_aux = model(input_ids, labels=input_ids, output_router_logits=False).loss
        torch.testing.assert_close(
            outputs.loss, loss_without_aux + config.text_config.router_aux_loss_coef * outputs.aux_loss
        )
        outputs.loss.backward()
        self.assertIsNotNone(model.model.language_model.layers[1].mlp.gate.weight.grad)

    def test_left_padding_keeps_logits_finite_and_preserves_valid_tokens(self):
        for backend in ("eager", "sdpa"):
            with self.subTest(backend=backend):
                config = self.get_config().text_config
                config._attn_implementation = backend
                config.loop_swa_window = 2
                model = GlmLoopForCausalLM(config).eval()
                with torch.no_grad():
                    padded = model(
                        torch.tensor([[0, 0, 1, 2, 3]]), attention_mask=torch.tensor([[0, 0, 1, 1, 1]])
                    ).logits
                    unpadded = model(torch.tensor([[1, 2, 3]])).logits
                self.assertTrue(torch.isfinite(padded).all())
                torch.testing.assert_close(padded[:, -3:], unpadded, atol=1e-5, rtol=1e-5)

    def test_legacy_swiglu_limit_only_enables_vision_clamping(self):
        config_dict = self.get_config().to_dict()
        config_dict["text_config"]["swiglu_limit"] = 10.0
        config_dict["vision_config"].update(model_type="glm5_next_vision", swiglu_limit=10.0)
        config = GlmLoopConfig.from_dict(config_dict)
        self.assertNotIn("swiglu_limit", config.text_config.to_dict())
        self.assertEqual(config.vision_config.swiglu_limit, 10.0)
        with tempfile.TemporaryDirectory() as directory:
            config.save_pretrained(directory)
            loaded = AutoConfig.from_pretrained(directory)
        self.assertEqual(loaded.vision_config.swiglu_limit, 10.0)

    def test_text_mlps_and_experts_preserve_large_swiglu_activations(self):
        """Dense, shared, and routed experts must preserve projections above 10."""
        model = AutoModelForImageTextToText.from_config(self.get_config())
        layers = model.model.language_model.layers
        hidden_states = torch.ones(2, model.config.text_config.hidden_size)
        for mlp in (layers[0].mlp, layers[1].mlp.shared_experts):
            mlp.load_state_dict({name: torch.full_like(weight, 0.5) for name, weight in mlp.state_dict().items()})
            gate = torch.nn.functional.linear(hidden_states, mlp.gate_proj.weight)
            up = torch.nn.functional.linear(hidden_states, mlp.up_proj.weight)
            self.assertGreater(gate.min().item(), 10)
            self.assertGreater(up.min().item(), 10)
            expected = torch.nn.functional.linear(torch.nn.functional.silu(gate) * up, mlp.down_proj.weight)
            torch.testing.assert_close(mlp(hidden_states), expected, atol=0, rtol=0)

        experts = layers[1].mlp.experts
        experts.load_state_dict({name: torch.full_like(weight, 0.5) for name, weight in experts.state_dict().items()})
        indices = torch.tensor([[0, 1], [1, 0]])
        routing_weights = torch.tensor([[0.25, 0.75], [0.25, 0.75]])
        gate, up = torch.nn.functional.linear(hidden_states, experts.gate_up_proj[0]).chunk(2, dim=-1)
        self.assertGreater(gate.min().item(), 10)
        self.assertGreater(up.min().item(), 10)
        expected = torch.nn.functional.linear(torch.nn.functional.silu(gate) * up, experts.down_proj[0])
        torch.testing.assert_close(experts(hidden_states, indices, routing_weights), expected, atol=0, rtol=0)

    def test_vision_mlps_apply_checkpoint_swiglu_limit(self):
        """Vision blocks and the patch merger clamp only when the configured limit is positive."""
        model = AutoModelForImageTextToText.from_config(self.get_config())
        visual = model.model.visual
        hidden_states = torch.ones(2, model.config.vision_config.hidden_size)
        for limit in (None, 0.0, -1.0, 10.0):
            for mlp in (visual.blocks[0].mlp, visual.merger):
                with self.subTest(limit=limit, mlp=type(mlp).__name__):
                    mlp.swiglu_limit = limit
                    mlp.load_state_dict(
                        {name: torch.full_like(weight, 0.5) for name, weight in mlp.state_dict().items()}
                    )
                    with torch.no_grad():
                        mlp.gate_proj.weight.fill_(2.0)
                        mlp.up_proj.weight.fill_(-2.0)
                    projected = hidden_states
                    if mlp is visual.merger:
                        projected = mlp.act1(mlp.post_projection_norm(mlp.proj(projected)))
                    gate = mlp.gate_proj(projected)
                    up = mlp.up_proj(projected)
                    self.assertGreater(gate.min().item(), 10)
                    self.assertLess(up.max().item(), -10)
                    if limit is not None and limit > 0:
                        gate = gate.clamp(max=limit)
                        up = up.clamp(min=-limit, max=limit)
                    expected = mlp.down_proj(torch.nn.functional.silu(gate) * up)
                    torch.testing.assert_close(mlp(hidden_states), expected, atol=0, rtol=0)

    def test_vision_norms_use_checkpoint_epsilon(self):
        from transformers import GlmLoopVisionModel

        config = self.get_config().vision_config
        config.rms_norm_eps = 3e-4
        config.swiglu_limit = 10.0
        visual = GlmLoopVisionModel(config)
        for block in visual.blocks:
            for norm in (block.norm1, block.norm2, block.attn.q_norm, block.attn.k_norm):
                self.assertEqual(norm.variance_epsilon, config.rms_norm_eps)
            self.assertEqual(block.mlp.swiglu_limit, config.swiglu_limit)
        self.assertEqual(visual.post_layernorm.variance_epsilon, config.rms_norm_eps)
        self.assertEqual(visual.merger.post_projection_norm.eps, config.rms_norm_eps)
        self.assertEqual(visual.merger.swiglu_limit, config.swiglu_limit)

    def test_indexer_hadamard_preserves_bf16_output(self):
        from scipy.linalg import hadamard

        from transformers.models.glm_loop.modeling_glm_loop import normalized_hadamard

        values = torch.linspace(-1, 1, 64).reshape(2, 2, 16).bfloat16()
        matrix = torch.tensor(hadamard(16), dtype=torch.float32) / 4
        expected = (values.float() @ matrix).bfloat16()
        actual = normalized_hadamard(values)
        self.assertEqual(actual.dtype, torch.bfloat16)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_indexer_head_weights_keep_fp32_projection_before_topk(self):
        from transformers.cache_utils import DynamicCache
        from transformers.models.glm_loop.modeling_glm_loop import GlmLoopIndexer, normalized_hadamard

        config = self.get_config().text_config
        config.index_topk = 1
        indexer = GlmLoopIndexer(config, layer_idx=0).bfloat16()
        with torch.no_grad():
            for parameter in indexer.parameters():
                parameter.zero_()
            indexer.wq_b.weight[0, 0] = 1
            indexer.wq_b.weight[config.index_head_dim, 0] = -1
            indexer.weights_proj.weight[:, 0] = 1
            indexer.weights_proj.weight[0, 1] = 1
        hidden_states = torch.zeros(1, 1, config.hidden_size, dtype=torch.bfloat16)
        hidden_states[..., 0] = 1
        hidden_states[..., 1] = 2**-9
        q_resid = torch.zeros(1, 1, config.q_lora_rank, dtype=torch.bfloat16)
        q_resid[..., 0] = 1
        keys = torch.zeros(1, 2, config.index_head_dim, dtype=torch.bfloat16)
        keys[0, 0, 0] = -1
        keys[0, 1, 0] = 1
        cache = DynamicCache(config=config)
        cache.update_compressed_states(normalized_hadamard(keys), 0, torch.arange(3).unsqueeze(0), 2)
        positions = (
            torch.ones(1, 1, config.qk_rope_head_dim, dtype=torch.bfloat16),
            torch.zeros(1, 1, config.qk_rope_head_dim, dtype=torch.bfloat16),
        )
        rounded_weights = torch.nn.functional.linear(hidden_states, indexer.weights_proj.weight)
        self.assertEqual(rounded_weights[..., 0].item(), rounded_weights[..., 1].item())
        indices = indexer(
            hidden_states,
            q_resid,
            positions,
            torch.zeros(1, 1, 3),
            compression_mask=torch.arange(4).unsqueeze(0),
            cache=cache,
        )
        # FP32 projection distinguishes 1 + 2**-9 from 1 and selects the positive key.
        self.assertEqual(indices.item(), 1)

    def test_loading_bf16_indexer_keeps_head_projection_and_fp32_norm(self):
        model = AutoModelForImageTextToText.from_config(self.get_config())
        with tempfile.TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            loaded = AutoModelForImageTextToText.from_pretrained(directory, dtype=torch.bfloat16)
        indexer = loaded.model.language_model.layers[0].self_attn.indexer
        self.assertEqual(indexer.weights_proj.weight.dtype, torch.bfloat16)
        self.assertEqual(indexer.k_norm.weight.dtype, torch.float32)
        self.assertEqual(indexer.k_norm.bias.dtype, torch.float32)
        hidden_states = torch.ones(1, indexer.hidden_size, dtype=torch.bfloat16)
        self.assertEqual(indexer.weights_proj(hidden_states).dtype, torch.float32)
        with torch.no_grad():
            logits = loaded(torch.tensor([[1, 2, 3]], device=loaded.device)).logits
        self.assertTrue(torch.isfinite(logits).all())

    def test_indexer_layernorm_computes_fp32_with_bf16_projections(self):
        from transformers.models.glm_loop.modeling_glm_loop import GlmLoopIndexerLayerNorm

        for parameter_dtype in (torch.float32, torch.bfloat16):
            norm = GlmLoopIndexerLayerNorm(16, eps=1e-6).to(device=torch_device, dtype=parameter_dtype)
            values = torch.linspace(-1, 1, 32, device=torch_device, dtype=torch.bfloat16).reshape(2, 16)
            expected = torch.nn.functional.layer_norm(
                values.float(), (16,), norm.weight.float(), norm.bias.float(), norm.eps
            ).bfloat16()
            torch.testing.assert_close(norm(values), expected, atol=0, rtol=0)

    def test_fp8_replacement_preserves_independent_indexer_projections(self):
        from transformers.integrations.finegrained_fp8 import FP8Linear, replace_with_fp8_linear
        from transformers.utils.quantization_config import FineGrainedFP8Config

        model = AutoModelForImageTextToText.from_config(self.get_config()).bfloat16()
        replace_with_fp8_linear(
            model,
            modules_to_not_convert=["model.visual", "lm_head"],
            quantization_config=FineGrainedFP8Config(),
            pre_quantized=True,
        )
        indexer = model.model.language_model.layers[0].self_attn.indexer
        self.assertIsInstance(indexer.wk, FP8Linear)
        self.assertIsInstance(indexer.wq_b, FP8Linear)
        self.assertEqual(indexer.wk.weight.dtype, torch.float8_e4m3fn)
        self.assertEqual(indexer.wq_b.weight.dtype, torch.float8_e4m3fn)
        self.assertEqual(indexer.weights_proj.weight.dtype, torch.bfloat16)
        self.assertFalse(hasattr(indexer.weights_proj, "weight_scale_inv"))
        hidden_states = torch.ones(1, indexer.hidden_size, dtype=torch.bfloat16)
        self.assertEqual(indexer.weights_proj(hidden_states).dtype, torch.float32)

    def test_router_preserves_configured_projection_precision(self):
        from transformers.models.glm_loop.modeling_glm_loop import GlmLoopTopkRouter

        config = self.get_config().text_config
        for router_dtype in ("float32", "bfloat16"):
            with self.subTest(router_dtype=router_dtype):
                config.moe_router_dtype = router_dtype
                router = GlmLoopTopkRouter(config).bfloat16()
                with torch.no_grad():
                    router.weight.fill_(1)
                hidden_states = torch.zeros(1, config.hidden_size, dtype=torch.bfloat16)
                hidden_states[:, 0] = 1
                hidden_states[:, 1] = 2**-9
                logits, weights, _ = router(hidden_states)
                self.assertEqual(logits.dtype, getattr(torch, router_dtype))
                self.assertEqual(logits[0, 0].item(), 1 + 2**-9 if router_dtype == "float32" else 1)
                self.assertEqual(weights.dtype, torch.float32)

    def test_cached_decode_matches_full_forward_for_both_attention_backends(self):
        from transformers import GlmLoopForCausalLM

        input_ids = torch.tensor([[1, 2, 3, 4, 5]])
        for backend in ("eager", "sdpa"):
            with self.subTest(backend=backend):
                config = self.get_config().text_config
                config._attn_implementation = backend
                config.loop_swa_window = 2
                model = GlmLoopForCausalLM(config).eval()
                with torch.no_grad():
                    full = model(input_ids, use_cache=False).logits
                    prefix = model(input_ids[:, :-1], use_cache=True)
                    decoded = model(input_ids[:, -1:], cache=prefix.cache, use_cache=True)
                self.assertEqual(len(prefix.cache.layers), model.model.effective_num_hidden_layers)
                torch.testing.assert_close(decoded.logits, full[:, -1:], atol=1e-5, rtol=1e-5)

    def test_vision_layout_preserves_glm5next_outputs_below_clamp(self):
        """Removing clamping must preserve the remaining vision computation."""
        from transformers import Glm5NextVisionConfig, Glm5NextVisionModel, GlmLoopVisionModel

        config = self.get_config().vision_config
        reference_config = config.to_dict()
        reference_config["swiglu_limit"] = 10.0
        reference = Glm5NextVisionModel(Glm5NextVisionConfig(**reference_config)).eval()
        model = GlmLoopVisionModel(config).eval()
        model.load_state_dict(reference.state_dict())
        patch_dim = config.in_channels * config.temporal_patch_size * config.patch_size**2
        pixel_values = torch.linspace(-1, 1, 4 * patch_dim).reshape(4, patch_dim)
        grid_thw = torch.tensor([[1, 2, 2]])
        with torch.no_grad():
            expected = reference(pixel_values, grid_thw).pooler_output
            actual = model(pixel_values, grid_thw).pooler_output
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_loading_roundtrip_has_no_mhc_kpool_or_missing_weights(self):
        model = AutoModelForImageTextToText.from_config(self.get_config())
        state = model.state_dict()
        self.assertFalse(any("kpool" in name or "_hc." in name for name in state))
        self.assertIn("model.visual.blocks.0.attn.q_norm.weight", state)
        indexer_key = "model.language_model.layers.0.self_attn.indexer.weights_proj.weight"
        self.assertIn(indexer_key, state)
        for cycle in range(2):
            self.assertEqual(state[f"model.language_model.loop_damp_gates.{cycle}.weight"].shape, (1, 48))
        with tempfile.TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            with safe_open(Path(directory) / "model.safetensors", framework="pt") as checkpoint:
                self.assertIn(indexer_key, checkpoint.keys())
            loaded, info = AutoModelForImageTextToText.from_pretrained(directory, output_loading_info=True)
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
            self.assertFalse(info.get(key), msg=str(info))
        torch.testing.assert_close(loaded.state_dict(), state, atol=0, rtol=0)
        torch.testing.assert_close(
            dict(loaded.model.language_model.rotary_emb.named_buffers()),
            dict(model.model.language_model.rotary_emb.named_buffers()),
            atol=0,
            rtol=0,
        )

    def test_loading_checkpoint_damp_gates(self):
        model = AutoModelForImageTextToText.from_config(self.get_config())
        expected_state = model.state_dict()
        checkpoint_state = dict(expected_state)
        for cycle in range(model.config.text_config.loop_cycles):
            for parameter, offset in (("weight", 0.25), ("bias", -0.75)):
                target_key = f"model.language_model.loop_damp_gates.{cycle}.{parameter}"
                expected_state[target_key] = torch.full_like(expected_state[target_key], cycle + offset)
                del checkpoint_state[target_key]
                checkpoint_state[f"loop_region_gate_1_{cycle}.{parameter}"] = expected_state[target_key]

        with tempfile.TemporaryDirectory() as directory:
            model.config.save_pretrained(directory)
            save_file(checkpoint_state, Path(directory) / "model.safetensors", metadata={"format": "pt"})
            loaded, info = AutoModelForImageTextToText.from_pretrained(directory, output_loading_info=True)

        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
            self.assertFalse(info.get(key), msg=str(info))
        torch.testing.assert_close(loaded.state_dict(), expected_state, atol=0, rtol=0)

    def test_multimodal_generation_position_ids(self):
        model = AutoModelForImageTextToText.from_config(self.get_config())
        input_ids = torch.tensor([[1, 2, 2, 2, 2, 3]])
        for modality, grid_name in ((1, "image_grid_thw"), (2, "video_grid_thw")):
            with self.subTest(modality=modality):
                model_kwargs = {
                    "input_ids": input_ids,
                    "attention_mask": torch.ones_like(input_ids),
                    "mm_token_type_ids": torch.tensor([[0, modality, modality, modality, modality, 0]]),
                    grid_name: torch.tensor([[1, 2, 2]]),
                }
                position_ids = model._prepare_position_ids_for_generation(input_ids, model_kwargs)
                self.assertEqual(position_ids.shape, (4, 1, 6))
                self.assertNotEqual(position_ids[2, 0, 1].item(), position_ids[2, 0, 3].item())

    def test_fp8_expert_replacement_preserves_unclipped_swiglu(self):
        from transformers.integrations.finegrained_fp8 import replace_with_fp8_linear
        from transformers.utils.quantization_config import FineGrainedFP8Config

        model = AutoModelForImageTextToText.from_config(self.get_config())
        replace_with_fp8_linear(
            model,
            modules_to_not_convert=["model.visual", "lm_head"],
            quantization_config=FineGrainedFP8Config(),
            pre_quantized=True,
        )
        experts = model.model.language_model.layers[1].mlp.experts
        gate_up = torch.full((2, 2 * model.config.text_config.moe_intermediate_size), 24.0)
        gate, up = gate_up.chunk(2, dim=-1)
        self.assertIsNone(experts.limit)
        self.assertIsNone(experts.swiglu_alpha)
        torch.testing.assert_close(experts._apply_gate(gate_up), torch.nn.functional.silu(gate) * up, atol=0, rtol=0)


@slow
@require_torch_accelerator
@require_vision
class GlmLoopIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if torch.cuda.device_count() < 8:
            raise unittest.SkipTest("This checkpoint integration test requires eight large CUDA GPUs.")
        cls.model, loading_info = GlmLoopForConditionalGeneration.from_pretrained(
            _GLM_5_4_CHECKPOINT,
            device_map="auto",
            dtype=torch.bfloat16,
            attn_implementation="eager",
            max_memory=dict.fromkeys(range(torch.cuda.device_count()), "160GiB"),
            output_loading_info=True,
        )
        cls.model.eval()
        cls.loading_info = loading_info
        cls.processor = AutoProcessor.from_pretrained(_GLM_5_4_CHECKPOINT)

    @classmethod
    def tearDownClass(cls):
        del cls.model
        torch.cuda.empty_cache()

    def check_logits_and_generation(self, inputs):
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
            self.assertFalse(self.loading_info.get(key), msg=str(self.loading_info))
        with torch.inference_mode():
            logits = self.model(**inputs, logits_to_keep=1).logits[0, -1].float().cpu()
            self.assertTrue(torch.isfinite(logits).all())
            generation_kwargs = {"min_new_tokens": 2, "max_new_tokens": 2, "do_sample": False}
            cached = self.model.generate(**inputs, use_cache=True, **generation_kwargs)
            uncached = self.model.generate(**inputs, use_cache=False, **generation_kwargs)
            torch.testing.assert_close(cached, uncached)

    def test_text_logits_and_generation(self):
        for prompt in ("The capital of France is", "Hi, introduce yourself."):
            with self.subTest(prompt=prompt):
                inputs = self.processor.tokenizer(prompt, return_tensors="pt").to(
                    self.model.get_input_embeddings().weight.device
                )
                self.check_logits_and_generation(inputs)

    def test_image_logits_and_generation(self):
        from PIL import Image

        image = Image.new("RGB", (112, 112), color=(85, 140, 110))
        messages = [
            {
                "role": "user",
                "content": [{"type": "image", "image": image}, {"type": "text", "text": "Describe this image."}],
            }
        ]
        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        ).to(self.model.get_input_embeddings().weight.device, dtype=torch.bfloat16)
        self.check_logits_and_generation(inputs)
