# Copyright 2026 Microsoft and the HuggingFace Inc. team. All rights reserved.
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
"""Testing suite for the PyTorch AionInstruct model."""

import unittest

from transformers import AutoTokenizer, is_torch_available
from transformers.testing_utils import cleanup, require_torch, require_torch_accelerator, slow, torch_device

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester


if is_torch_available():
    import torch

    from transformers import AionInstructForCausalLM, AionInstructModel


class AionInstructModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = AionInstructModel

    small_config_overrides = {
        # Both attention types, each with its own RoPE: YaRN in the full-attention layers, un-scaled RoPE in the
        # sliding-window ones
        "layer_types": ["sliding_attention", "full_attention"],
        "rope_parameters": {
            "full_attention": {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 128},
            "sliding_attention": {"rope_type": "default"},
        },
        "tie_word_embeddings": True,
    }


@require_torch
class AionInstructModelTest(CausalLMModelTest, unittest.TestCase):
    model_tester_class = AionInstructModelTester


@slow
@require_torch_accelerator
class AionInstructIntegrationTest(unittest.TestCase):
    checkpoint = "microsoft/Aion-1.0-Instruct-2.3B"

    def setUp(self):
        cleanup(torch_device, gc_collect=True)

    def tearDown(self):
        cleanup(torch_device, gc_collect=True)

    def _chat_input_ids(self, tokenizer, content):
        # The chat template writes the current date into the system prompt unless it is given one
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            add_generation_prompt=True,
            current_date="2026-12-16",
            return_dict=True,
            return_tensors="pt",
        )["input_ids"].to(torch_device)

    def test_model_2_3b_logits_and_generation(self):
        tokenizer = AutoTokenizer.from_pretrained(self.checkpoint)
        model = AionInstructForCausalLM.from_pretrained(self.checkpoint, dtype=torch.bfloat16, device_map=torch_device)

        input_ids = self._chat_input_ids(
            tokenizer, "What is the largest planet in the solar system? Answer in one word."
        )
        with torch.no_grad():
            logits = model(input_ids).logits[0, -1, :8].float().cpu()
        expected_logits = torch.tensor([5.4062, 11.4375, 9.5000, 8.1250, 5.5000, 6.7812, 6.9688, 9.5625])
        torch.testing.assert_close(logits, expected_logits, rtol=1e-2, atol=1e-1)

        output = model.generate(input_ids, max_new_tokens=16, do_sample=False)
        self.assertEqual(tokenizer.decode(output[0, input_ids.shape[1] :], skip_special_tokens=True), "Jupiter")

    def test_model_2_3b_long_prompt_generation(self):
        # The prompt is longer than both the sliding window and the context YaRN extends in the full-attention layers
        tokenizer = AutoTokenizer.from_pretrained(self.checkpoint)
        model = AionInstructForCausalLM.from_pretrained(self.checkpoint, dtype=torch.bfloat16, device_map=torch_device)

        paragraph = (
            "The lighthouse keeper logged the weather every evening: wind direction, cloud cover, the height of the "
            "swell, and the names of the ships that passed. Over forty years the logbooks filled a whole shelf, and "
            "together they record how the storms of the northern coast grew more frequent in the later decades. "
        )
        input_ids = self._chat_input_ids(
            tokenizer, paragraph * 60 + "\nAnswer in one word: what did the lighthouse keeper log every evening?"
        )
        self.assertGreater(input_ids.shape[1], model.config.sliding_window)

        output = model.generate(input_ids, max_new_tokens=24, do_sample=False)
        self.assertEqual(
            tokenizer.decode(output[0, input_ids.shape[1] :], skip_special_tokens=True),
            "wind direction, cloud cover, the height of the swell, and the names of the ships that passed.",
        )
