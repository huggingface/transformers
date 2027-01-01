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

from transformers import AutoModelForSeq2SeqLM, AutoModelForSequenceClassification, CodeReviewerConfig
from transformers.testing_utils import require_torch, slow, torch_device
from transformers.utils import is_torch_available


if is_torch_available():
    import torch

    from transformers import CodeReviewerForConditionalGeneration, CodeReviewerForSequenceClassification


@require_torch
class CodeReviewerTest(unittest.TestCase):
    def setUp(self):
        self.config = CodeReviewerConfig(vocab_size=40, d_model=16, num_layers=1, num_heads=2, d_kv=8, d_ff=32)
        self.ids = torch.tensor([[1, 4, 6, 2], [1, 3, 7, 2]], device=torch_device)

    def test_change_quality(self):
        model = AutoModelForSequenceClassification.from_config(self.config).to(torch_device).eval()
        self.assertIsInstance(model, CodeReviewerForSequenceClassification)
        labels = torch.tensor([0, 1], device=torch_device)
        output = model(self.ids, labels=labels)
        expected = model.cls_head(model.encoder(self.ids).last_hidden_state[:, 0])
        torch.testing.assert_close(output.logits, expected)
        torch.testing.assert_close(output.loss, torch.nn.functional.cross_entropy(expected, labels))
        output.loss.backward()
        self.assertIsNotNone(model.cls_head.weight.grad)

    def test_diff_tag_loss(self):
        model = AutoModelForSeq2SeqLM.from_config(self.config).to(torch_device).eval()
        self.assertIsInstance(model, CodeReviewerForConditionalGeneration)
        tags = torch.full_like(self.ids, -100)
        labels = self.ids[:, 1:].contiguous()
        baseline = model(self.ids, labels=labels)
        ignored = model(self.ids, labels=labels, encoder_labels=tags)
        torch.testing.assert_close(ignored.loss, baseline.loss)
        tags[:, 1] = 15
        outputs = model(self.ids, labels=labels, encoder_labels=tags)
        scores = baseline.encoder_last_hidden_state[:, 1] @ model.shared.weight.T
        torch.testing.assert_close(outputs.loss, baseline.loss + torch.nn.functional.cross_entropy(scores, tags[:, 1]))
        torch.testing.assert_close(outputs.logits, baseline.logits)
        outputs.loss.backward()
        self.assertIsNotNone(model.shared.weight.grad)

    @slow
    def test_pretrained_generation(self):
        model = (
            CodeReviewerForConditionalGeneration.from_pretrained("microsoft/codereviewer", use_kernels=False)
            .to(torch_device)
            .eval()
        )
        ids = torch.tensor([[1, 32101, 101, 102, 2]], device=torch_device)
        labels = torch.tensor([[72, 19, 2]], device=torch_device)
        with torch.no_grad():
            result = model(ids, labels=labels)
            expected = torch.tensor([7.39125, 7.46018, 16.69453, -4.11074, -2.04363], device=torch_device)
            torch.testing.assert_close(result.logits[0, 0, :5], expected, atol=1e-4, rtol=1e-4)
            self.assertEqual(model.generate(ids, max_new_tokens=3).tolist(), [[0, 32205, 2503, 353]])
