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
"""Testing suite for the PyTorch Olmicro model."""

import unittest

from transformers import AutoTokenizer, OlmicroConfig, is_torch_available
from transformers.testing_utils import require_torch, slow, torch_device

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester
from ...test_memory_cleanup_mixin import MemoryCleanupMixin
from ...test_modeling_common import ids_tensor


if is_torch_available():
    import torch

    from transformers import DynamicCache, OlmicroForCausalLM, OlmicroModel


class OlmicroModelTester(CausalLMModelTester):
    if is_torch_available():
        config_class = OlmicroConfig
        base_model_class = OlmicroModel
        causal_lm_class = OlmicroForCausalLM

    # `num_attention_heads * head_dim != hidden_size` and fewer key/value heads than query heads, as in the
    # larger Olmicro checkpoints
    small_config_overrides = {
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "layer_types": ["linear_attention", "full_attention"],
        "linear_num_key_heads": 4,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 16,
        "linear_conv_kernel_dim": 4,
        "hidden_act": "silu",
    }


@require_torch
class OlmicroModelTest(CausalLMModelTest, unittest.TestCase):
    model_tester_class = OlmicroModelTester

    def _get_conv_state_shape(self, batch_size: int, config):
        conv_kernel = config.linear_conv_kernel_dim
        key_dim = config.linear_key_head_dim * config.linear_num_key_heads
        value_dim = config.linear_value_head_dim * config.linear_num_value_heads
        return (batch_size, key_dim * 2 + value_dim, conv_kernel)

    def _get_recurrent_state_shape(self, batch_size: int, config):
        return (batch_size, config.linear_num_value_heads, config.linear_key_head_dim, config.linear_value_head_dim)

    @unittest.skip("Float8 quantization + TP numerical noise exceeds match threshold")
    def test_tp_generation_quantized(self):
        pass

    def test_linear_attention_multi_token_cached_forward_matches_single_token(self):
        """
        A token's output must not depend on whether it is fed alone after the prompt, or as the first token of a
        multi-token chunk after the prompt (chunked prefill, speculative decoding).
        """
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        config._attn_implementation = "eager"
        model = OlmicroModel._from_config(config)
        model.to(torch_device)
        model.eval()

        prompt = ids_tensor((1, 8), config.vocab_size).to(torch_device)
        next_token = ids_tensor((1, 1), config.vocab_size).to(torch_device)
        distractors = ids_tensor((1, 7), config.vocab_size).to(torch_device)

        with torch.no_grad():
            cache_single = DynamicCache(config=config)
            model(input_ids=prompt, cache=cache_single, use_cache=True)
            single_out = model(input_ids=next_token, cache=cache_single, use_cache=True)

            cache_multi = DynamicCache(config=config)
            model(input_ids=prompt, cache=cache_multi, use_cache=True)
            multi_out = model(input_ids=torch.cat([next_token, distractors], dim=1), cache=cache_multi, use_cache=True)

        torch.testing.assert_close(
            multi_out.last_hidden_state[:, 0, :], single_out.last_hidden_state[:, 0, :], rtol=1e-4, atol=1e-4
        )

    def test_attention_outputs(self):
        """Overwritten because only the full attention layers return attention weights."""
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        config._attn_implementation = "eager"
        seq_len = self.model_tester.seq_length
        num_attention_layers = sum(layer == "full_attention" for layer in config.layer_types)

        for model_class in self.all_model_classes:
            inputs_dict["output_attentions"] = True
            inputs_dict["output_hidden_states"] = False
            model = model_class._from_config(config, attn_implementation="eager").to(torch_device).eval()
            with torch.no_grad():
                outputs = model(**self._prepare_for_class(inputs_dict, model_class))
            self.assertEqual(len(outputs.attentions), num_attention_layers)
            self.assertListEqual(
                list(outputs.attentions[0].shape[-3:]), [config.num_attention_heads, seq_len, seq_len]
            )
            out_len = len(outputs)

            # Attentions come last, after the hidden states
            inputs_dict["output_hidden_states"] = True
            with torch.no_grad():
                outputs = model(**self._prepare_for_class(inputs_dict, model_class))
            self.assertEqual(out_len + 1, len(outputs))
            self.assertEqual(len(outputs.attentions), num_attention_layers)


@require_torch
class OlmicroIntegrationTest(MemoryCleanupMixin, unittest.TestCase):
    checkpoint = "allenai/olmicro-275m-base"

    # Expected values computed on CPU in float32. They match the original remote code to 2e-5.
    @slow
    def test_model_275m_logits(self):
        model = OlmicroForCausalLM.from_pretrained(self.checkpoint, dtype=torch.float32).to(torch_device)
        tokenizer = AutoTokenizer.from_pretrained(self.checkpoint)
        input_ids = tokenizer("The capital of France is", return_tensors="pt").input_ids.to(torch_device)
        self.assertEqual(input_ids.tolist(), [[791, 6864, 315, 9822, 374]])

        logits = model(input_ids).logits.float().cpu()

        expected_mean = torch.tensor([[-5.2572, -6.7078, -5.9223, -8.9224, -6.9527]])
        torch.testing.assert_close(logits.mean(-1), expected_mean, rtol=1e-3, atol=1e-3)

        # fmt: off
        expected_slice = torch.tensor(
            [-1.8040, -1.6090, -3.4516, -4.7927, -2.8807, -5.4406, -2.2116, -2.0219, -2.6341, -0.6763,
             -1.5631, 1.1148, 1.3636, 0.6169, -1.4852, -4.1738, -3.3000, -3.7816, -3.8493, -3.7788,
             -3.8360, -4.1483, -3.7208, -3.1835, -4.1334, -0.3551, -3.0891, -3.9618, -3.4422, -3.6777]
        )
        # fmt: on
        torch.testing.assert_close(logits[0, 0, :30], expected_slice, rtol=1e-3, atol=1e-3)

    @slow
    def test_model_275m_greedy_generation(self):
        model = OlmicroForCausalLM.from_pretrained(self.checkpoint, dtype=torch.float32).to(torch_device)
        tokenizer = AutoTokenizer.from_pretrained(self.checkpoint)
        input_ids = tokenizer("Simply put, the theory of relativity states that", return_tensors="pt").input_ids
        generated_ids = model.generate(input_ids.to(torch_device), max_new_tokens=32, do_sample=False)
        text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)

        expected_text = (
            "Simply put, the theory of relativity states that the laws of physics are the same in all inertial "
            "frames of reference. This means that the laws of physics are the same in all inertial frames of "
            "reference"
        )
        self.assertEqual(text, expected_text)
