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

import unittest

import torch

from transformers import (
    AutoProcessor,
    GlmLoopConfig,
    GlmLoopForCausalLM,
    GlmLoopForConditionalGeneration,
    GlmLoopModel,
    GlmLoopTextConfig,
    GlmLoopTextModel,
    GlmLoopVisionModel,
)
from transformers.testing_utils import (
    require_torch,
    require_torch_accelerator_memory,
    require_vision,
    slow,
    torch_device,
)

from ..._helpers import floats_tensor
from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester
from ...test_memory_cleanup_mixin import MemoryCleanupMixin
from ...vlm_tester import VLMModelTest, VLMModelTester


class GlmLoopTextModelTester(CausalLMModelTester):
    base_model_class = GlmLoopTextModel
    causal_lm_class = GlmLoopForCausalLM

    small_config_overrides = {
        "hidden_size": 48,
        "hidden_act": "silu",
        "moe_intermediate_size": 16,
        "n_routed_experts": 8,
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
        # One prelude layer, two visits to the loop layer and the final hidden state.
        "expected_num_hidden_layers": 4,
        "rope_parameters": {"rope_type": "default", "rope_theta": 1000000, "mrope_section": [1, 1, 2]},
    }


class GlmLoopOutputTesterMixin:
    is_compression_based = True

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
        self.assertEqual(len(cache.layers), config.effective_num_hidden_layers)
        for layer in cache.layers:
            self.assertEqual(layer.keys.shape, (batch_size, 1, seq_length, config.kv_lora_rank))
            self.assertEqual(layer.values.shape, (batch_size, 1, seq_length, config.qk_rope_head_dim))


@require_torch
class GlmLoopTextModelTest(GlmLoopOutputTesterMixin, CausalLMModelTest, unittest.TestCase):
    model_tester_class = GlmLoopTextModelTester
    test_all_params_have_gradient = False

    def test_loop_prefix_gradients_with_activation_checkpointing(self):
        tester = self.model_tester_class(self, num_hidden_layers=3, loop_layers=2, loop_cycles=3)
        config, inputs = tester.prepare_config_and_inputs_for_common()
        model = GlmLoopForCausalLM(config).to(torch_device).train()
        loop_layers = model.model.layers[config.loop_prelude_layers : config.loop_prelude_layers + config.loop_layers]
        kv_weights = [layer.self_attn.kv_a_proj_with_mqa.weight for layer in loop_layers]

        def prefix_gradients():
            loss = model(**inputs, labels=inputs["input_ids"], use_cache=False).loss
            return torch.autograd.grad(loss, kv_weights)

        expected = prefix_gradients()
        model.activation_checkpointing_enable()
        torch.testing.assert_close(prefix_gradients(), expected)

    @torch.no_grad()
    def test_packed_attention_receives_indices_without_mask(self):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        model = GlmLoopTextModel(config).to(torch_device).eval()
        input_ids = inputs["input_ids"][:1, :5]
        position_ids = torch.tensor([[0, 1, 0, 1, 2]], device=torch_device)
        calls = []

        def packed_attention(module, query, key, value, attention_mask, *, indices, **kwargs):
            self.assertIsNone(attention_mask)
            torch.testing.assert_close((indices >= 0).sum(-1), position_ids + 1)
            calls.append((key.shape[-2], indices))
            return value[:, :, : query.shape[-2]].transpose(1, 2), None

        model.config._attn_implementation = "flash_packed_test"
        ALL_ATTENTION_FUNCTIONS["flash_packed_test"] = packed_attention
        self.addCleanup(ALL_ATTENTION_FUNCTIONS.pop, "flash_packed_test")
        model(input_ids, position_ids=position_ids, use_cache=False)

        # Later cycles append the sliding-window keys but reuse the first cycle's indices.
        self.assertEqual([length for length, _ in calls], [5, 5, 10])
        torch.testing.assert_close(calls[1][1], calls[2][1])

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

    @torch.no_grad()
    def test_left_padded_cached_decode_matches_full_forward(self):
        # Exercise the sparse prefix and sliding window in the second cycle, then reuse indices in the coda.
        tester = self.model_tester_class(
            self,
            num_hidden_layers=3,
            loop_coda_layers=1,
            indexer_types=["full", "full", "shared"],
            index_n_heads=16,  # Avoid tied zero scores after the indexer's ReLU.
            index_topk=2,
            loop_swa_window=2,
        )
        input_ids = torch.tensor([[0, 0, 1, 2, 3, 4, 5]], device=torch_device)
        attention_mask = input_ids.ne(tester.pad_token_id).long()
        for backend in ("eager", "sdpa"):
            with self.subTest(backend=backend):
                config = tester.get_config()
                config._attn_implementation = backend
                model = GlmLoopForCausalLM(config).to(torch_device).eval()
                full = model(input_ids, attention_mask=attention_mask, use_cache=False)
                prefix = model(input_ids[:, :-1], attention_mask=attention_mask[:, :-1], use_cache=True)
                decoded = model(input_ids[:, -1:], attention_mask=attention_mask, cache=prefix.cache)
                self.assertTrue(torch.isfinite(full.logits).all())
                torch.testing.assert_close(decoded.logits, full.logits[:, -1:], atol=1e-5, rtol=1e-5)


class GlmLoopVisionText2TextModelTester(VLMModelTester):
    base_model_class = GlmLoopModel
    conditional_generation_class = GlmLoopForConditionalGeneration
    config_class = GlmLoopConfig

    small_config_overrides = {
        **GlmLoopTextModelTester.small_config_overrides,
        "image_size": 28,
        "patch_size": 14,
        "depth": 2,
        "out_hidden_size": 48,
        "num_heads": 2,
        "spatial_merge_size": 1,
        "temporal_patch_size": 2,
        "projection_intermediate_size": 64,
        "video_start_token_id": 3,
        "video_end_token_id": 4,
        "image_start_token_id": 5,
        "image_end_token_id": 6,
        "image_token_id": 7,
        "video_token_id": 8,
    }

    @property
    def _special_token_ids(self):
        return super()._special_token_ids | {
            self.video_token_id,
            self.image_start_token_id,
            self.image_end_token_id,
            self.video_start_token_id,
            self.video_end_token_id,
        }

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


@require_torch
class GlmLoopModelTest(GlmLoopOutputTesterMixin, VLMModelTest, unittest.TestCase):
    model_tester_class = GlmLoopVisionText2TextModelTester
    test_all_params_have_gradient = False

    def _image_features_get_expected_num_attentions(self, model_tester=None):
        return self.model_tester.depth

    def _video_features_get_expected_num_attentions(self, model_tester=None):
        return self.model_tester.depth

    def test_reverse_loading_mapping(self):
        # The GLM-5.4 checkpoint's damp gate names include the head-model prefix.
        super().test_reverse_loading_mapping(skip_base_model=True)

    @torch.no_grad()
    def test_packed_text_respects_position_resets(self):
        # Padding-free collators can pass only 2D positions, without explicit sequence boundaries.
        model = GlmLoopForConditionalGeneration(self.model_tester.get_config()).to(torch_device).eval()
        input_ids = torch.arange(9, 17, device=torch_device).unsqueeze(0)
        position_ids = torch.tensor([[0, 1, 2, 0, 1, 2, 3, 4]], device=torch_device)
        packed = model(input_ids, position_ids=position_ids, use_cache=False).logits
        separate = model(input_ids[:, 3:], use_cache=False).logits
        torch.testing.assert_close(packed[:, 3:], separate, atol=1e-5, rtol=1e-5)

    def test_mixed_image_video_features_expand_per_sample(self):
        from transformers.modeling_outputs import BaseModelOutputWithPooling

        config = self.model_tester.get_config()
        model = GlmLoopForConditionalGeneration(config).to(torch_device).eval()
        # Inside the video span, image placeholders represent video frames.
        input_ids = torch.tensor([[1, 7, 7, 3, 7, 7, 4, 2], [1, 7, 3, 7, 7, 7, 4, 2]], device=torch_device)
        hidden_size = config.text_config.hidden_size
        for use_embeddings in (False, True):
            images = [
                torch.full((count, hidden_size), value, device=torch_device) for count, value in ((2, 1.0), (1, 2.0))
            ]
            videos = [
                torch.full((count, hidden_size), value, device=torch_device) for count, value in ((2, 3.0), (3, 4.0))
            ]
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
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        config.text_config.output_router_logits = True
        self.assertEqual(config.text_config.router_aux_loss_coef, 0.001)
        config.text_config.router_aux_loss_coef = 0.1
        model = GlmLoopForConditionalGeneration(config).to(torch_device).eval()
        outputs = model(**inputs, labels=inputs["input_ids"], use_cache=False)
        self.assertEqual(len(outputs.router_logits), config.text_config.loop_cycles)
        self.assertTrue(torch.isfinite(outputs.aux_loss))
        with torch.no_grad():
            loss_without_aux = model(
                **inputs, labels=inputs["input_ids"], use_cache=False, output_router_logits=False
            ).loss
        torch.testing.assert_close(
            outputs.loss, loss_without_aux + config.text_config.router_aux_loss_coef * outputs.aux_loss
        )
        outputs.loss.backward()
        self.assertIsNotNone(model.model.language_model.layers[1].mlp.gate.weight.grad)
        for gate in model.model.language_model.loop_damp_gates:
            self.assertIsNotNone(gate.weight.grad)

    @torch.no_grad()
    def test_vision_mlps_apply_checkpoint_swiglu_limit(self):
        """Vision blocks and the patch merger clamp only when the configured limit is positive."""
        config = self.model_tester.get_config().vision_config
        hidden_states = torch.ones(2, config.hidden_size)
        for limit in (None, 0.0, -1.0, 10.0):
            config.swiglu_limit = limit
            visual = GlmLoopVisionModel(config)
            for mlp in (visual.blocks[0].mlp, visual.merger):
                with self.subTest(limit=limit, mlp=type(mlp).__name__):
                    for parameter in mlp.parameters():
                        parameter.fill_(0.5)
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


@slow
@require_torch_accelerator_memory(memory=800)  # ~727 GiB of MXFP8 weights plus room for generation.
@require_vision
class GlmLoopIntegrationTest(MemoryCleanupMixin, unittest.TestCase):
    model_id = "zai-org/GLM-5.4"

    @classmethod
    def setUpClass(cls):
        cls.model, cls.loading_info = GlmLoopForConditionalGeneration.from_pretrained(
            cls.model_id,
            device_map="auto",
            dtype=torch.bfloat16,
            attn_implementation="eager",
            output_loading_info=True,
        )
        cls.processor = AutoProcessor.from_pretrained(cls.model_id)

    def test_full_checkpoint_loading(self):
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
            self.assertFalse(self.loading_info.get(key), msg=str(self.loading_info))
        self.assertEqual(self.model.get_input_embeddings().weight.shape, (154880, 6144))
        self.assertEqual(len(self.model.model.language_model.layers), 78)
        self.assertEqual(self.model.model.language_model.effective_num_hidden_layers, 106)
        self.assertEqual(len(self.model.model.visual.blocks), 24)

    def check_logits_and_generation(self, inputs):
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
