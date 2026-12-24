# Copyright 2026 Zyphra and the HuggingFace Inc. team. All rights reserved.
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
"""Testing suite for the PyTorch ZAYA model."""

import unittest

from huggingface_hub.errors import StrictDataclassClassValidationError
from parameterized import parameterized

from transformers import is_torch_available
from transformers.testing_utils import Expectations, cleanup, require_torch, slow, torch_device


if is_torch_available():
    import torch

    from transformers import AutoTokenizer, ZayaConfig, ZayaForCausalLM, ZayaModel
    from transformers.cache_utils import (
        DynamicCache,
        LinearAttentionAndFullAttentionLayer,
        LinearAttentionAndSlidingWindowAttentionLayer,
    )
    from transformers.models.zaya.modeling_zaya import ZayaCCAProjection, ZayaQKNorm

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester
from ...unittest_compat import UnittestCompatMixin


class ZayaModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = ZayaModel

    small_config_overrides = {
        "num_hidden_layers": 2,
        "moe_intermediate_size": 32,
        "num_experts_per_tok": 1,
        "layer_types": ["hybrid", "hybrid_sliding"],
        "sliding_window": 64,
    }


@require_torch
class ZayaModelTest(CausalLMModelTest, UnittestCompatMixin):
    model_tester_class = ZayaModelTester

    def _get_conv_state_shape(self, batch_size: int, config):
        conv_state_size = config.num_key_value_heads * config.head_dim + config.num_attention_heads * config.head_dim
        conv_kernel_size = config.cca_time0 + config.cca_time1 - 2
        return (batch_size, conv_state_size, conv_kernel_size)

    def _get_recurrent_state_shape(self, batch_size: int, config):
        return (batch_size, config.num_key_value_heads * config.head_dim // 2)

    def _check_cache_for_generate(self, batch_size, cache, seq_length, config):
        if not isinstance(cache, DynamicCache):
            raise ValueError("The cache does not use the correct Cache")

        config = config.get_text_config(decoder=True)
        self.assertEqual(config.num_hidden_layers, len(cache))
        attention_shape = (batch_size, config.num_key_value_heads, seq_length, config.head_dim)
        conv_shape = self._get_conv_state_shape(batch_size, config)
        recurrent_shape = self._get_recurrent_state_shape(batch_size, config)

        for layer_type, layer in zip(config.layer_types, cache.layers):
            expected_layer_class = (
                LinearAttentionAndSlidingWindowAttentionLayer
                if layer_type == "hybrid_sliding"
                else LinearAttentionAndFullAttentionLayer
            )
            self.assertIs(type(layer), expected_layer_class)
            self.assertEqual(layer.keys.shape, attention_shape)
            self.assertEqual(layer.values.shape, attention_shape)
            self.assertEqual(layer.conv_states[0].shape, conv_shape)
            self.assertEqual(layer.recurrent_states[0].shape, recurrent_shape)

    def test_attention_outputs(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        config.return_dict = True
        config._attn_implementation = "eager"

        for model_class in self.all_model_classes:
            model = model_class._from_config(config, attn_implementation="eager")
            model.to(torch_device)
            model.eval()

            with torch.no_grad():
                outputs = model(**self._prepare_for_class({**inputs_dict, "output_attentions": True}, model_class))

            expected_attn_layers = config.num_hidden_layers
            self.assertEqual(len(outputs.attentions), expected_attn_layers)
            self.assertEqual(
                outputs.attentions[0].shape,
                (
                    self.model_tester.batch_size,
                    config.num_attention_heads,
                    self.model_tester.seq_length,
                    self.model_tester.seq_length,
                ),
            )

    @parameterized.expand([("linear",), ("dynamic",), ("yarn",)])
    @unittest.skip(
        "RoPE-scaling-from-config test doesn't match ZAYA's nested per-layer-type rope_parameters (same as e.g. Laguna, Gemma3)."
    )
    def test_model_rope_scaling_from_config(self, scaling_type):
        pass

    def test_model_rope_scaling_frequencies(self):
        """
        Tests the frequency properties of the different RoPE scaling types on the model RoPE layer.
        Copied from Laguna to adapt to per-layer-type rope configs.
        """
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        partial_rotary_factor = config.rope_parameters["hybrid"]["partial_rotary_factor"]

        def set_rope_params(rope_params):
            config.rope_parameters = {
                "hybrid": {**rope_params, "partial_rotary_factor": partial_rotary_factor},
                "hybrid_sliding": {**rope_params, "partial_rotary_factor": partial_rotary_factor},
            }

        set_rope_params({"rope_type": "default", "rope_theta": 10_000.0})

        base_model = self.model_tester.base_model_class(config)
        possible_rope_attributes = [
            "pos_emb",
            "rotary_emb",
            "global_rotary_emb",
            "local_rotary_emb",
        ]
        for name, module in base_model.named_modules():
            if any(potential_name in name for potential_name in possible_rope_attributes):
                rope_class = type(module)
                break

        scaling_factor = 10
        short_input_length = 10
        long_input_length = int(config.max_position_embeddings * 1.5)

        x = torch.randn(1, dtype=torch.float32, device=torch_device)
        position_ids_short = torch.arange(short_input_length, dtype=torch.long, device=torch_device).unsqueeze(0)
        position_ids_long = torch.arange(long_input_length, dtype=torch.long, device=torch_device).unsqueeze(0)

        set_rope_params({"rope_type": "default", "rope_theta": 10_000.0})
        original_rope = rope_class(config=config).to(torch_device)
        original_cos_short, original_sin_short = original_rope(x, position_ids_short, layer_type="hybrid_sliding")
        original_cos_long, original_sin_long = original_rope(x, position_ids_long, layer_type="hybrid_sliding")
        torch.testing.assert_close(original_cos_short, original_cos_long[:, :short_input_length, :])
        torch.testing.assert_close(original_sin_short, original_sin_long[:, :short_input_length, :])

        set_rope_params({"rope_type": "linear", "factor": scaling_factor, "rope_theta": 10_000.0})
        linear_scaling_rope = rope_class(config=config).to(torch_device)
        linear_cos_short, linear_sin_short = linear_scaling_rope(x, position_ids_short, layer_type="hybrid_sliding")
        linear_cos_long, linear_sin_long = linear_scaling_rope(x, position_ids_long, layer_type="hybrid_sliding")
        torch.testing.assert_close(linear_cos_short, linear_cos_long[:, :short_input_length, :])
        torch.testing.assert_close(linear_sin_short, linear_sin_long[:, :short_input_length, :])
        for new_position in range(0, long_input_length, scaling_factor):
            original_position = int(new_position // scaling_factor)
            torch.testing.assert_close(linear_cos_long[:, new_position, :], original_cos_long[:, original_position, :])
            torch.testing.assert_close(linear_sin_long[:, new_position, :], original_sin_long[:, original_position, :])

        set_rope_params({"rope_type": "dynamic", "factor": scaling_factor, "rope_theta": 10_000.0})
        ntk_scaling_rope = rope_class(config=config).to(torch_device)
        ntk_cos_short, ntk_sin_short = ntk_scaling_rope(x, position_ids_short, layer_type="hybrid_sliding")
        ntk_cos_long, ntk_sin_long = ntk_scaling_rope(x, position_ids_long, layer_type="hybrid_sliding")
        torch.testing.assert_close(ntk_cos_short, original_cos_short)
        torch.testing.assert_close(ntk_sin_short, original_sin_short)
        with self.assertRaises(AssertionError):
            torch.testing.assert_close(ntk_cos_long, original_cos_long)
        with self.assertRaises(AssertionError):
            torch.testing.assert_close(ntk_sin_long, original_sin_long)
        self.assertTrue((ntk_scaling_rope.hybrid_sliding_inv_freq <= original_rope.hybrid_sliding_inv_freq).all())

        set_rope_params({"rope_type": "yarn", "factor": scaling_factor, "rope_theta": 10_000.0})
        yarn_scaling_rope = rope_class(config=config).to(torch_device)
        yarn_cos_short, yarn_sin_short = yarn_scaling_rope(x, position_ids_short, layer_type="hybrid_sliding")
        yarn_cos_long, yarn_sin_long = yarn_scaling_rope(x, position_ids_long, layer_type="hybrid_sliding")
        torch.testing.assert_close(yarn_cos_short, yarn_cos_long[:, :short_input_length, :])
        torch.testing.assert_close(yarn_sin_short, yarn_sin_long[:, :short_input_length, :])
        with self.assertRaises(AssertionError):
            torch.testing.assert_close(yarn_cos_short, original_cos_short)
        with self.assertRaises(AssertionError):
            torch.testing.assert_close(yarn_sin_short, original_sin_short)
        with self.assertRaises(AssertionError):
            torch.testing.assert_close(yarn_cos_long, original_cos_long)
        with self.assertRaises(AssertionError):
            torch.testing.assert_close(yarn_sin_long, original_sin_long)

    def test_num_experts_per_tok_validation(self):
        with self.assertRaisesRegex(StrictDataclassClassValidationError, "num_experts_per_tok=1"):
            ZayaConfig(num_experts_per_tok=2)

    def test_sliding_attention_mask_is_used(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        config.layer_types = ["hybrid_sliding"] + ["hybrid"] * (config.num_hidden_layers - 1)
        config.sliding_window = 3
        config._attn_implementation = "eager"

        model = ZayaModel._from_config(config, attn_implementation="eager").to(torch_device)
        model.eval()

        with torch.no_grad():
            outputs = model(input_ids=inputs_dict["input_ids"].to(torch_device), output_attentions=True)

        sliding_attention = outputs.attentions[0]
        self.assertTrue(torch.all(sliding_attention[:, :, -1, : -config.sliding_window] == 0))

    def test_cca_cache_matches_full_forward_multi_token(self):
        config = ZayaConfig(
            vocab_size=128,
            hidden_size=32,
            moe_intermediate_size=32,
            num_hidden_layers=1,
            num_experts=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            router_hidden_size=4,
            tie_word_embeddings=False,
        )
        torch.manual_seed(0)
        cca = ZayaCCAProjection(config, layer_idx=0).to(torch_device)
        cca.eval()
        hidden_states = torch.randn(1, 5, config.hidden_size, device=torch_device)

        with torch.no_grad():
            # Compare full CCA projection against a cached continuation. The second chunk must recover the same
            # q/k/v states from the cached convolution tail and delayed recurrent value state.
            full = cca(hidden_states, None, None)
            cache = DynamicCache(config=config)
            cca(hidden_states[:, :3], cache, None)
            cached = cca(hidden_states[:, 3:], cache, None)

        for full_states, cached_states in zip(full, cached):
            torch.testing.assert_close(full_states[:, 3:], cached_states, rtol=1e-5, atol=1e-5)

    def test_zaya_cache_reorder_and_reset(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        cache = DynamicCache(config=config)
        conv_state_size = config.num_key_value_heads * config.head_dim + config.num_attention_heads * config.head_dim
        cache.update_conv_state(
            torch.arange(2 * conv_state_size * 2, device=torch_device, dtype=torch.float32).view(
                2, conv_state_size, 2
            ),
            0,
        )
        cache.update_recurrent_state(
            torch.arange(
                2 * config.num_key_value_heads * config.head_dim // 2, device=torch_device, dtype=torch.float32
            ).view(2, config.num_key_value_heads * config.head_dim // 2),
            0,
        )
        cache.update(torch.rand(2, 2, 2, 2, device=torch_device), torch.rand(2, 2, 2, 2, device=torch_device), 0)
        self.assertEqual(
            cache.layers[0].recurrent_states[0].shape[-1], config.num_key_value_heads * config.head_dim // 2
        )

        cache.reorder_cache(torch.tensor([1, 0], device=torch_device))
        self.assertEqual(cache.layers[0].conv_states[0].shape[0], 2)

        cache.reset()
        self.assertFalse(cache.has_previous_state(0))
        self.assertEqual(cache.layers[0].conv_states[0].sum().item(), 0)
        self.assertEqual(cache.layers[0].recurrent_states[0].sum().item(), 0)


@require_torch
class ZayaQKNormTest(unittest.TestCase):
    def test_fp16_norm_does_not_overflow(self):
        config = ZayaConfig(
            hidden_size=32, num_attention_heads=4, num_key_value_heads=2, head_dim=8, num_hidden_layers=1
        )
        qk_norm = ZayaQKNorm(config).half()
        qk_norm.temp.data.fill_(1.0)
        # L2 norm of each head is ~1.6e5 in fp32, which overflows fp16.
        query = torch.full((1, 3, 4, 8), 6e4, dtype=torch.float16)
        key = torch.full((1, 3, 2, 8), 6e4, dtype=torch.float16)
        out_q, out_k = qk_norm(query, key)
        self.assertEqual(out_q.dtype, torch.float16)
        self.assertEqual(out_k.dtype, torch.float16)
        ref_q, ref_k = qk_norm.float()(query.float(), key.float())
        torch.testing.assert_close(out_q.float(), ref_q, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(out_k.float(), ref_k, atol=1e-2, rtol=1e-2)
        self.assertTrue((out_k != 0).all())

    def test_fp16_norm_backward_is_finite(self):
        config = ZayaConfig(
            hidden_size=32, num_attention_heads=4, num_key_value_heads=2, head_dim=8, num_hidden_layers=1
        )
        qk_norm = ZayaQKNorm(config).half()
        qk_norm.temp.data.copy_(torch.tensor([0.75, -1.25]))
        head = torch.tensor([60000, -55000, 50000, -42000, 20000, -34000, 47000, -61000], dtype=torch.float32)
        query = head.expand(1, 3, 4, 8).to(torch.float16).requires_grad_()
        key = (-0.75 * head).expand(1, 3, 2, 8).to(torch.float16).requires_grad_()
        weight = torch.tensor([1, -0.25, 0.5, 0.75, -0.5, 0.3, -0.7, -1], dtype=torch.float16)
        out_q, out_k = qk_norm(query, key)
        ((out_q.float() * weight.float()).sum() + (out_k.float() * weight.float()).sum()).backward()
        self.assertTrue(torch.isfinite(query.grad).all())
        self.assertTrue(torch.isfinite(key.grad).all())
        self.assertTrue(torch.isfinite(qk_norm.temp.grad).all())

    def test_float64_input_keeps_float64_precision(self):
        config = ZayaConfig(
            hidden_size=32, num_attention_heads=4, num_key_value_heads=2, head_dim=8, num_hidden_layers=1
        )
        qk_norm = ZayaQKNorm(config).double()
        qk_norm.temp.data.fill_(1.0)
        query = torch.randn(1, 3, 4, 8, dtype=torch.float64)
        key = torch.randn(1, 3, 2, 8, dtype=torch.float64)
        out_q, out_k = qk_norm(query, key)
        self.assertEqual(out_q.dtype, torch.float64)
        ref_q = query * (qk_norm.head_dim_scale / query.norm(p=2, dim=-1, keepdim=True))
        ref_k = key * (qk_norm.head_dim_scale / key.norm(p=2, dim=-1, keepdim=True))
        torch.testing.assert_close(out_q, ref_q, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(out_k, ref_k, atol=1e-12, rtol=1e-12)


@require_torch
class ZayaIntegrationTest(unittest.TestCase):
    model = None
    model_id = "Zyphra/ZAYA1-8B"

    @classmethod
    def get_model(cls):
        if cls.model is None:
            cls.model = ZayaForCausalLM.from_pretrained(cls.model_id, device_map="auto", dtype=torch.bfloat16)
        return cls.model

    @classmethod
    def tearDownClass(cls):
        if cls.model is not None:
            del cls.model
        cleanup(torch_device, gc_collect=True)

    def tearDown(self):
        cleanup(torch_device, gc_collect=True)

    def get_inputs(self):
        tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        inputs = tokenizer("Hello! How can I assist you today?", return_tensors="pt")
        self.assertEqual(
            inputs.input_ids.tolist(),
            [[2, 9259, 236888, 2088, 740, 564, 6361, 611, 3124, 236881, 106]],
        )
        return inputs

    @slow
    def test_model_logits(self):
        model = self.get_model()
        inputs = self.get_inputs().to(model.model.embed_tokens.weight.device)

        with torch.no_grad():
            logits = model(**inputs, use_cache=False, return_dict=True).logits.float().cpu()

        self.assertEqual(logits.shape, (1, inputs.input_ids.shape[-1], model.config.vocab_size))
        self.assertTrue(torch.isfinite(logits).all().item())

        EXPECTED_LOGITS = Expectations(
            {
                (None, None): [
                    [0.1279, 0.1289, 0.1299],
                    [-1.5078, -1.5078, -1.5000],
                    [-2.9375, -2.9375, -2.9375],
                ],
                ("xpu", None): [
                    [0.3203, 0.3203, 0.3203],
                    [-1.4766, -1.4766, -1.4766],
                    [-2.9375, -2.9375, -2.9375],
                ],
            }
        )  # fmt: skip
        expected_slice = torch.tensor(EXPECTED_LOGITS.get_expectation(), dtype=logits.dtype)
        torch.testing.assert_close(logits[0, -3:, -3:], expected_slice, rtol=1e-3, atol=1e-3)

        expected_argmax = Expectations(
            {
                (None, None): [[105, 9731, 107, 740, 564, 1601, 611, 3124, 236881, 107, 107]],
                ("xpu", None): [[105, 9731, 107, 740, 564, 1601, 611, 236881, 236881, 107, 107]],
            }
        )
        torch.testing.assert_close(logits.argmax(-1), torch.tensor(expected_argmax.get_expectation()))

    @slow
    def test_model_cache_matches_full_forward(self):
        model = self.get_model()
        inputs = self.get_inputs().to(model.model.embed_tokens.weight.device)

        with torch.no_grad():
            full_logits = model(**inputs, use_cache=False).logits[:, -1]
            prefill_outputs = model(
                input_ids=inputs.input_ids[:, :-1],
                attention_mask=inputs.attention_mask[:, :-1],
                use_cache=True,
                return_dict=True,
            )
            cached_logits = model(
                input_ids=inputs.input_ids[:, -1:],
                attention_mask=inputs.attention_mask,
                cache=prefill_outputs.cache,
                use_cache=True,
                return_dict=True,
            ).logits[:, -1]

        torch.testing.assert_close(cached_logits.float().cpu(), full_logits.float().cpu(), rtol=1e-2, atol=0.5)

    @slow
    def test_model_generation(self):
        model = self.get_model()
        inputs = self.get_inputs().to(model.model.embed_tokens.weight.device)

        with torch.no_grad():
            generated_ids = model.generate(**inputs, do_sample=False, max_new_tokens=16, top_k=None, top_p=None)

        expected_generated_ids = Expectations(
            {
                (None, None): [
                    107, 262146, 108, 9259, 236888, 564, 236789, 236757,
                    1590, 531, 1601, 611, 607, 822, 4137, 236761,
                ],
                ("xpu", None): [
                    107, 262146, 108, 9259, 236888, 2088, 740, 564,
                    6361, 611, 3124, 236881, 108, 2859, 611, 735,
                ],
            }
        )  # fmt: skip
        self.assertEqual(
            generated_ids[0, inputs.input_ids.shape[-1] :].tolist(), expected_generated_ids.get_expectation()
        )
