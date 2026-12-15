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

from transformers import is_torch_available
from transformers.testing_utils import require_torch, slow, torch_device

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester
from ...unittest_compat import UnittestCompatMixin


if is_torch_available():
    import torch

    from transformers import AutoModelForCausalLM, AutoTokenizer, BasedForCausalLM, BasedModel
    from transformers.models.based.convert_based_weights_to_hf import convert_checkpoint
    from transformers.models.based.modeling_based import BasedLinearAttention


class BasedModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = BasedModel

    small_config_overrides = {
        "num_hidden_layers": 2,
        "layer_types": ["linear_attention", "sliding_attention"],
        "feature_dim": 4,
        "sliding_window": 32,
    }


@require_torch
class BasedModelTest(CausalLMModelTest, UnittestCompatMixin):
    model_tester_class = BasedModelTester
    _torch_compile_train_cls = BasedForCausalLM if is_torch_available() else None

    def _check_cache_for_generate(self, batch_size, cache, seq_length, config):
        self.assertEqual(len(cache.layers), config.num_hidden_layers)
        width = 1 + config.feature_dim + config.feature_dim**2
        for layer_type, layer in zip(config.layer_types, cache.layers):
            if layer_type == "conv":
                self.assertEqual(
                    layer.conv_states[0].shape, (batch_size, config.conv_hidden_size, config.conv_kernel_size)
                )
            elif layer_type == "linear_attention":
                self.assertEqual(layer.conv_states[0].shape, (batch_size, config.num_attention_heads, width, 1))
                self.assertEqual(
                    layer.recurrent_states[0].shape,
                    (batch_size, config.num_attention_heads, width, config.hidden_size // config.num_attention_heads),
                )
            else:
                shape = (
                    batch_size,
                    config.num_key_value_heads,
                    min(seq_length, config.sliding_window - 1),
                    config.head_dim,
                )
                self.assertEqual(layer.keys.shape, shape)
                self.assertEqual(layer.values.shape, shape)

    def test_attention_outputs(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        for model_class in self.all_model_classes:
            model = model_class._from_config(config, attn_implementation="eager").to(torch_device).eval()
            with torch.no_grad():
                outputs = model(**inputs, output_attentions=True, output_hidden_states=True)
            self.assertEqual(len(outputs.attentions), config.layer_types.count("sliding_attention"))
            self.assertEqual(len(outputs.hidden_states), config.num_hidden_layers + 1)

    def test_cached_chunks_match_whole_sequence(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        config.num_hidden_layers = 3
        config.layer_types = ["conv", "linear_attention", "sliding_attention"]
        model = BasedForCausalLM(config).to(torch_device).eval()
        tokens = torch.randint(1, config.vocab_size, (2, 135), device=torch_device)
        mask = torch.ones_like(tokens)
        mask[0, :3] = 0
        with torch.no_grad():
            expected = model(tokens, attention_mask=mask, use_cache=False).logits
            prefix = model(tokens[:, :127], attention_mask=mask[:, :127], use_cache=True)
            chunk = model(tokens[:, 127:-1], attention_mask=mask[:, :-1], cache=prefix.cache)
            step = model(tokens[:, -1:], attention_mask=mask, cache=chunk.cache)
        torch.testing.assert_close(chunk.logits, expected[:, 127:-1], atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(step.logits, expected[:, -1:], atol=1e-5, rtol=1e-4)
        self.assertEqual(step.cache.get_seq_length(), tokens.shape[1])

    def test_linear_attention_matches_explicit_taylor_kernel(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        mixer = BasedLinearAttention(config, layer_idx=0).to(torch_device).eval()
        inputs = torch.randn(2, 135, config.hidden_size, device=torch_device)
        shape = (2, 135, config.num_attention_heads, -1)
        with torch.no_grad():
            q = mixer.q_proj(inputs).view(shape).transpose(1, 2)
            k = mixer.k_proj(inputs).view(shape).transpose(1, 2)
            v = mixer.v_proj(inputs).view(shape).transpose(1, 2)
            scores = q @ k.transpose(-1, -2) / config.feature_dim**0.5
            weights = (1 + scores + scores.square() / 2).tril()
            output = (weights / weights.sum(-1, keepdim=True)) @ v
            expected = mixer.o_proj(output.transpose(1, 2).reshape_as(inputs))
            torch.testing.assert_close(mixer(inputs), expected, rtol=1e-4, atol=1e-5)


@slow
@require_torch
class BasedIntegrationTest(unittest.TestCase):
    def test_convert_and_generate_360m(self):
        with tempfile.TemporaryDirectory() as output_dir:
            convert_checkpoint("hazyresearch/based-360m", output_dir)
            model = AutoModelForCausalLM.from_pretrained(
                output_dir, dtype=torch.float32, attn_implementation="eager"
            ).eval()
            # Reference logits after crossing both the local attention window and a linear attention chunk.
            with torch.no_grad():
                logits = model(torch.arange(135).unsqueeze(0)).logits[0, -1, :5]
            expected = torch.tensor([3.172845, 6.018882, 7.024012, 6.967100, 5.373896])
            torch.testing.assert_close(logits, expected, rtol=1e-4, atol=1e-4)
            tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")
            prompt = tokenizer("I'm a language", return_tensors="pt")
            generated = model.generate(**prompt, do_sample=False, max_new_tokens=6)
            self.assertEqual(tokenizer.decode(generated[0]), "I'm a language expert, so I'm not")
