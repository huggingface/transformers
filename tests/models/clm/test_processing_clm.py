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

from transformers import AutoTokenizer, ClmConfig, is_torch_available
from transformers.testing_utils import require_torch

from ...test_decision_head_common import tiny_qwen2


if is_torch_available():
    import torch

    from transformers import ClmForDecision, ClmProcessor


@require_torch
class ClmProcessorTest(unittest.TestCase):
    def test_shared_candidates_with_named_targets(self):
        tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5")
        config = ClmConfig(
            text_config=tiny_qwen2(tokenizer).config, hidden_size=24, projection_dim=8, num_hidden_layers=3
        )
        processor = ClmProcessor(tokenizer, ClmForDecision(config).decision_config)
        requests = [
            {"state": state, "questions": {"team": {"type": "choice", "criteria": dict.fromkeys(options)}}}
            for state, options in (("An invoice", ["billing", "delivery"]), ("A parcel", ["delivery", "returns"]))
        ]
        self.assertNotIn("labels", processor(requests))
        batch = processor(requests, targets=[{"delivery": 0.25, "billing": 0.75}, {"returns": 1.0}])
        self.assertEqual(batch.num_options.tolist(), [[2, 1]])
        self.assertEqual(batch.option_mask.tolist(), [[True, True, False], [False, True, True]])
        torch.testing.assert_close(batch.labels, torch.tensor([[0.75, 0.25, 0.0], [0.0, 0.0, 1.0]]))
