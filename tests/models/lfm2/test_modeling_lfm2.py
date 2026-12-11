# Copyright 2022 The HuggingFace Inc. team. All rights reserved.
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
"""Testing suite for the PyTorch LLaMA model."""

import unittest

from transformers import is_torch_available
from transformers.testing_utils import (
    require_torch,
    require_torch_accelerator,
    slow,
    torch_device,
)

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester


if is_torch_available():
    import torch

    from transformers import Lfm2Config, Lfm2ForCausalLM, Lfm2Model


class Lfm2ModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = Lfm2Model

    small_config_overrides = {
        "layer_types": ["full_attention", "conv"],
    }


@require_torch
class Lfm2ModelTest(CausalLMModelTest, unittest.TestCase):
    model_tester_class = Lfm2ModelTester
    # used in `test_torch_compile_for_training`
    _torch_compile_train_cls = Lfm2ForCausalLM if is_torch_available() else None

    def _get_conv_state_shape(self, batch_size: int, config):
        return (batch_size, config.hidden_size, config.conv_L_cache)

    def test_eager_attention_fp32_retains_output_dtype_and_improves_reference_error(self):
        from types import SimpleNamespace

        from transformers.models.lfm2.modeling_lfm2 import eager_attention_forward, lfm2_eager_attention_fp32

        generator = torch.Generator().manual_seed(17)
        q, k, v = [torch.randn(1, 2, 48, 64, generator=generator).bfloat16() for _ in range(3)]
        mask = torch.zeros(1, 1, 48, 48).masked_fill_(torch.ones(48, 48).triu(1).bool(), -torch.inf)
        module = SimpleNamespace(num_key_value_groups=1, training=False)
        scaling = 64**-0.5
        expected = ((q.double() @ k.double().transpose(-1, -2) * scaling + mask).softmax(-1) @ v.double())
        expected = expected.transpose(1, 2)

        native, _ = eager_attention_forward(module, q, k, v, mask.bfloat16(), scaling)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            actual, weights = lfm2_eager_attention_fp32(module, q, k, v, mask.bfloat16(), scaling)

        self.assertEqual(actual.dtype, q.dtype)
        self.assertEqual(weights.dtype, q.dtype)
        self.assertLess((actual.double() - expected).norm(), (native.double() - expected).norm())
        self.assertIsNone(Lfm2Config().eager_attention_fp32_layers)
        config = Lfm2Config.from_dict(Lfm2Config(eager_attention_fp32_layers=[0]).to_dict())
        self.assertEqual(config.eager_attention_fp32_layers, [0])

    def test_attention_outputs(self):
        """Lfm2Moe alternates between attention and short-conv layers."""
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        config.return_dict = True
        # force eager attention to support output attentions
        config._attn_implementation = "eager"
        seq_len = getattr(self.model_tester, "seq_length", None)

        for model_class in self.all_model_classes:
            inputs_dict["output_attentions"] = True
            inputs_dict["output_hidden_states"] = False
            config.return_dict = True
            model = model_class._from_config(config, attn_implementation="eager").to(torch_device).eval()
            config = model.config
            with torch.no_grad():
                outputs = model(**self._prepare_for_class(inputs_dict, model_class))
            attentions = outputs.attentions
            self.assertEqual(len(attentions), sum(layer == "full_attention" for layer in config.layer_types))

            # check that output_attentions also work using config
            del inputs_dict["output_attentions"]
            config.output_attentions = True
            model = model_class(config).to(torch_device).eval()
            with torch.no_grad():
                outputs = model(**self._prepare_for_class(inputs_dict, model_class))
            attentions = outputs.attentions
            self.assertEqual(len(attentions), sum(layer == "full_attention" for layer in config.layer_types))
            self.assertListEqual(list(attentions[0].shape[-3:]), [config.num_attention_heads, seq_len, seq_len])
            out_len = len(outputs)

            # Check attention is always last and order is fine
            inputs_dict["output_attentions"] = True
            inputs_dict["output_hidden_states"] = True
            model = model_class(config).to(torch_device).eval()
            with torch.no_grad():
                outputs = model(**self._prepare_for_class(inputs_dict, model_class))
                self_attentions = outputs.attentions

            self.assertEqual(out_len + 1, len(outputs))
            self.assertEqual(len(self_attentions), sum(layer == "full_attention" for layer in config.layer_types))
            self.assertListEqual(list(self_attentions[0].shape[-3:]), [config.num_attention_heads, seq_len, seq_len])


@require_torch_accelerator
@slow
class Lfm2IntegrationTest(unittest.TestCase):
    pass
