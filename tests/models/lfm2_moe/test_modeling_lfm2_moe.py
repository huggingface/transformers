# Copyright 2025 the HuggingFace Team. All rights reserved.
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

from transformers import AutoTokenizer, is_torch_available
from transformers.testing_utils import (
    Expectations,
    cleanup,
    require_deterministic_for_xpu,
    require_torch,
    require_torch_accelerator,
    slow,
    torch_device,
)

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester
from ...unittest_compat import UnittestCompatMixin


if is_torch_available():
    import torch

    from transformers import Lfm2MoeConfig, Lfm2MoeForCausalLM, Lfm2MoeModel


class Lfm2MoeModelTester(CausalLMModelTester):
    if is_torch_available():
        config_class = Lfm2MoeConfig
        base_model_class = Lfm2MoeModel
        causal_lm_class = Lfm2MoeForCausalLM

    small_config_overrides = {
        "num_dense_layers": 1,
        "num_hidden_layers": 2,
        "layer_types": ["full_attention", "conv"],
    }


@require_torch
class Lfm2MoeModelTest(CausalLMModelTest, UnittestCompatMixin):
    all_model_classes = (Lfm2MoeModel, Lfm2MoeForCausalLM) if is_torch_available() else ()
    pipeline_model_mapping = (
        {
            "feature-extraction": Lfm2MoeModel,
            "text-generation": Lfm2MoeForCausalLM,
        }
        if is_torch_available()
        else {}
    )
    model_tester_class = Lfm2MoeModelTester
    # used in `test_torch_compile_for_training`
    _torch_compile_train_cls = Lfm2MoeForCausalLM if is_torch_available() else None
    model_split_percents = [0.5, 0.8, 0.9]

    def _get_conv_state_shape(self, batch_size: int, config):
        return (batch_size, config.hidden_size, config.conv_L_cache)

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
class Lfm2MoeIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = None

    @classmethod
    def tearDownClass(cls):
        del cls.model
        cleanup(torch_device, gc_collect=True)

    def tearDown(self):
        cleanup(torch_device, gc_collect=True)

    @classmethod
    def get_model(cls):
        if cls.model is None:
            cls.model = Lfm2MoeForCausalLM.from_pretrained(
                "LiquidAI/LFM2-8B-A1B",
                device_map="auto",
                dtype=torch.bfloat16,
                experts_implementation="eager",
            )
        return cls.model

    def test_model_1a8b_logits(self):
        input_ids = [1, 22998, 768, 1947, 797, 22017, 811, 6332, 928, 5743, 797, 779, 48123, 772, 33551, 60996, 523]
        model = self.get_model()
        input_ids = torch.tensor([input_ids]).to(model.device)
        with torch.no_grad():
            out = model(input_ids).logits.float().cpu()
        # fmt: off
        # Expected mean on dim = -1
        EXPECTED_MEANS = Expectations(
            {
                ("cuda", None): torch.tensor([[-1.3860, -0.4783, -1.3262, -1.3255, -1.0911, -1.2327, -1.4554, -0.6795, -0.6239, -1.2616, -1.1753, -0.9708, -1.0130, -0.8823, -1.5871, -1.7426, -1.5803]]),
                ("rocm", (12, 0)): torch.tensor([[-1.3878, -0.6041, -1.3144, -1.3264, -1.0875, -1.2525, -1.4707, -0.7720, -0.6577, -1.2390, -1.1408, -0.9749, -1.0148, -0.8797, -1.5909, -1.7469, -1.5979]]),
                ("xpu", None): torch.tensor([[-1.3879, -0.4730, -1.3193, -1.3139, -1.0826, -1.2129, -1.4744, -0.7485, -0.6004, -1.2353, -1.1602, -1.0432, -1.0180, -0.9099, -1.5949, -1.7487, -1.5991]]),
                ("tpu", None): torch.tensor([[-1.3913, -0.5664, -1.3245, -1.2096, -1.0739, -1.2033, -1.4628, -0.7485, -0.6080, -1.2336, -1.1553, -1.0189, -0.9866, -0.8775, -1.5853, -1.7345, -1.6106]]),
            }
        )
        # fmt: on
        EXPECTED_MEAN = EXPECTED_MEANS.get_expectation()
        out_mean = out.mean(-1)
        torch.testing.assert_close(out_mean, EXPECTED_MEAN, rtol=1e-2, atol=1e-2)
        # fmt: off
        # Expected portion of the logits
        EXPECTED_SLICES = Expectations(
            {
                ("cuda", None): torch.tensor([-1.2656, 2.4375, 5.4375, -1.3438, -1.3203, -1.3438, 1.9219, 5.7812, -0.6719, -1.3203]),
                ("rocm", (12, 0)): torch.tensor([-1.2656, 2.4688, 5.4688, -1.3438, -1.3203, -1.3516, 1.9375, 5.8125, -0.6602, -1.2969]),
                ("xpu", None): torch.tensor([-1.2734,  2.4531, 5.4688, -1.3438, -1.3281, -1.3516, 1.9297, 5.7812, -0.6719, -1.3125]),
                ("tpu", None): torch.tensor([-1.2734, 2.4688, 5.5000, -1.3438, -1.3281, -1.3516, 1.9375, 5.8438, -0.6680, -1.2969]),
            }
        )
        # fmt: on
        EXPECTED_SLICE = EXPECTED_SLICES.get_expectation()
        out_slice = out[0, 0, :10]
        torch.testing.assert_close(out_slice, EXPECTED_SLICE, rtol=1e-4, atol=1e-4)

    def test_model_1a8b_generation(self):
        EXPECTED_TEXT_COMPLETION = Expectations(
            {
                ("cuda", 8): [
                    "In 1st century A.D., the Roman Empire controlled much of Europe, North Africa, and parts of Western Asia. Which"
                ],
                ("xpu", 5): [
                    "In 1st century A.D., the Roman Empire controlled much of Europe, North Africa, and parts of the Middle East."
                ],
                ("tpu", None): [
                    "In 1st century A.D., the Roman Empire controlled much of Europe, North Africa, and parts of Western Asia. Which"
                ],
            }
        )
        EXPECTED_TEXT_COMPLETION = EXPECTED_TEXT_COMPLETION.get_expectation()[0]
        prompt = "In 1st century A.D., the Roman Empire"
        tokenizer = AutoTokenizer.from_pretrained("LiquidAI/LFM2-8B-A1B", use_fast=False)
        model = self.get_model()
        input_ids = tokenizer.encode(prompt, return_tensors="pt", add_special_tokens=True).to(model.device)
        generated_ids = model.generate(input_ids, max_new_tokens=15, do_sample=False)
        text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
        self.assertEqual(EXPECTED_TEXT_COMPLETION, text)

    @require_deterministic_for_xpu
    def test_model_1a8b_batched_chat_generation(self):
        prompts = ["Who are you?", "Complete the text: Lorem ipsum dolor ", "The Meji Restoration in Japan ended"]
        EXPECTED_TEXT_COMPLETIONS = Expectations(
            {
                ("cuda", (8, 0)): [
                    "Who are you?, a language model designed to assist with complex problem-solving and creative exploration?",
                    "Complete the text: Lorem ipsum dolor ipsum dolor ipsum dolor ipsum dolor ipsum.",
                    "The Meji Restoration in Japan ended** was a pivotal period in Japanese history that marked the transition from feudal rule",
                ],
                ("cuda", (8, 6)): [
                    "Who are you? (as AI) created by?  \nI am an artificial intelligence designed to",
                    "Complete the text: Lorem ipsum dolor ipsum dolor ipsum dolor ipsum dolor ipsum dolor",
                    "The Meji Restoration in Japan ended, which occurred in 1868, marked the:  \nA) Establish",
                ],
                ("rocm", (12, 0)): [
                    "Who are you? (AI) designed to assist?  \nI am an AI assistant developed to",
                    "Complete the text: Lorem ipsum dolor ipsum dolor ipsum dolor ipsum dolor ipsum.",
                    "The Meji Restoration in Japan ended (1868) marked the:  \nA) Overthrow of the Tok",
                ],
                ("xpu", None): [
                    "Who are you? (AI) designed to assist?  \nI am an AI language model developed",
                    "Complete the text: Lorem ipsum dolor ipsum dolor ipsum dolor ipsum dolor ipsum dolor",
                    "The Meji Restoration in Japan ended, which occurred in 1868, marked the:  \nA) Establish",
                ],
                ("tpu", None): [
                    "Who are you? (as AI) created by?  \nI am an artificial intelligence designed to",
                    "Complete the text: Lorem ipsum dolor ipsum dolor ipsum dolor ipsum dolor ipsum.",
                    "The Meji Restoration in Japan ended (1868) marked the:  \nA) Overthrow of the Tok",
                ],
            }
        )
        EXPECTED_TEXT_COMPLETION = EXPECTED_TEXT_COMPLETIONS.get_expectation()

        tokenizer = AutoTokenizer.from_pretrained("LiquidAI/LFM2-8B-A1B", use_fast=False)
        model = self.get_model()
        batched_input_ids = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        generated_ids = model.generate(**batched_input_ids, max_new_tokens=15, do_sample=False)
        text = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        self.assertEqual(EXPECTED_TEXT_COMPLETION, text)
