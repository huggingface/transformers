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

from transformers import AutoTokenizer, JevaConfig, is_torch_available
from transformers.testing_utils import require_torch

from ...test_decision_head_common import tiny_qwen2


if is_torch_available():
    import torch

    from transformers import JevaForDecision, JevaProcessor


@require_torch
class JevaProcessorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5")
        config = JevaConfig(text_config=tiny_qwen2(tokenizer).config, projection_dim=16, decision_num_heads=2)
        cls.tokenizer = tokenizer
        cls.processor = JevaProcessor(tokenizer, JevaForDecision(config).decision_config)

    def test_nullable_and_named_targets(self):
        request = {
            "state": "My card was charged twice.",
            "questions": {
                "intent": {"type": "choice", "criteria": {"refund": None, "delivery": None}, "allow_null": True},
                "urgency": {"type": "score", "criteria": ["Low", "Medium", "High"]},
            },
        }
        self.assertNotIn("labels", self.processor(request))
        batch = self.processor(request, targets=[[0.2, 0.3, 0.5], {"2": 0.6, "0": 0.1, "1": 0.3}])
        self.assertEqual(batch.num_options.tolist(), [2, 3])
        self.assertEqual(batch.allow_null.tolist(), [True, False])
        self.assertEqual(batch.option_mask.tolist(), [[True, True, False], [True, True, True]])
        torch.testing.assert_close(batch.labels, torch.tensor([[0.2, 0.3, 0.5, 0.0], [0.0, 0.1, 0.3, 0.6]]))

    def test_option_padding_preserves_full_descriptions(self):
        criteria = {"A": "Short", "B": "A longer description with a distinct final word."}
        request = {"state": "Route this question.", "questions": {"route": {"type": "choice", "criteria": criteria}}}
        expected = self.tokenizer(
            [f"Option for choice: {key}: {text}" for key, text in criteria.items()],
            add_special_tokens=False,
            padding=True,
            return_tensors="pt",
        )
        width = expected.input_ids.shape[1]
        batch = self.processor(request, pad_token_id=self.tokenizer.pad_token_id, max_option_length=width)
        torch.testing.assert_close(batch.option_input_ids, expected.input_ids)
        torch.testing.assert_close(batch.option_attention_mask, expected.attention_mask)

        with self.assertRaisesRegex(ValueError, "Decision span exceeds"):
            self.processor(request, max_option_length=width - 1)
