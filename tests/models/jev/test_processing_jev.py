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

from transformers import AutoTokenizer, DecisionConfig, JevProcessor, is_torch_available
from transformers.decision import Question
from transformers.testing_utils import require_torch


if is_torch_available():
    import torch


@require_torch
class JevProcessorTest(unittest.TestCase):
    def test_packed_question_targets(self):
        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
        config = DecisionConfig(
            chat_template="{% for question in questions %}{{ question.name }}<|mark|>{% endfor %}{{ state }}"
        )
        processor = JevProcessor(tokenizer, config)
        request = {
            "state": "My card was charged twice.",
            "questions": {
                "intent": {"type": "choice", "criteria": {"refund": None, "tracking": None}},
                "urgency": {"type": "score", "criteria": ["Low", "Medium", "High"]},
            },
        }

        self.assertNotIn("labels", processor(request))
        batch = processor(request, targets=[[0.0, 1.0, 0.0], [0.0, 0.25, 0.75, 0.0]])

        self.assertEqual(batch.num_options.tolist(), [[2, 3]])
        self.assertEqual(
            batch.question_type_ids.tolist(), [[Question.questions_types.index(kind) for kind in ("choice", "score")]]
        )
        torch.testing.assert_close(batch.labels, torch.tensor([[1.0, 0.0, 0.25, 0.75, 0.0]]))

        named = processor(request, targets=[{"tracking": 0.42, "refund": 0.58}, [0.0, 0.25, 0.75, 0.0]])
        torch.testing.assert_close(named.labels, torch.tensor([[0.58, 0.42, 0.25, 0.75, 0.0]]))
        sparse = processor(request, targets=[{"refund": 1.0}, [0.0, 0.25, 0.75, 0.0]])
        torch.testing.assert_close(sparse.labels, batch.labels)

        for target in ({"typo": 1.0}, {"refund": 0.5}, {"refund": -0.1, "tracking": 1.1}, {"refund": float("nan")}):
            with self.subTest(target=target), self.assertRaises(ValueError):
                processor(request, targets=[target, [0.0, 0.25, 0.75, 0.0]])
