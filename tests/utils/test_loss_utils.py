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
from types import SimpleNamespace

import torch

from transformers.loss.loss_utils import ForCausalLMLoss, ForMaskedLMLoss, ForTokenClassification
from transformers.testing_utils import require_torch


@require_torch
class LossUtilsDtypeTest(unittest.TestCase):
    def test_causal_lm_loss_preserves_fp64_and_upcasts_low_precision(self):
        for dtype in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                logits = torch.tensor(
                    [[[0.2, 0.1, 0.8], [0.1, -0.4, 0.5], [0.4, 0.5, -0.2]]],
                    dtype=dtype,
                )
                labels = torch.tensor([[0, 2, 1]])
                count = torch.tensor(2)

                loss = ForCausalLMLoss(logits, labels, vocab_size=3, num_items_in_batch=count)
                expected_dtype = torch.float64 if dtype == torch.float64 else torch.float32
                expected = (
                    torch.nn.functional.cross_entropy(
                        logits[0, :-1].to(expected_dtype), labels[0, 1:], reduction="sum"
                    )
                    / count
                )

                self.assertEqual(loss.dtype, expected_dtype)
                torch.testing.assert_close(loss, expected, rtol=0, atol=0)

    def test_masked_lm_loss_preserves_fp64_and_upcasts_low_precision(self):
        for dtype in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                logits = torch.tensor([[[0.2, -0.3, 0.7], [-0.1, 0.6, 0.4]]], dtype=dtype)
                labels = torch.tensor([[2, 1]])

                loss = ForMaskedLMLoss(logits, labels, vocab_size=3)
                expected_dtype = torch.float64 if dtype == torch.float64 else torch.float32
                expected = torch.nn.functional.cross_entropy(logits[0].to(expected_dtype), labels[0])

                self.assertEqual(loss.dtype, expected_dtype)
                torch.testing.assert_close(loss, expected, rtol=0, atol=0)

    def test_token_classification_loss_preserves_fp64_and_upcasts_low_precision(self):
        config = SimpleNamespace(num_labels=3)
        for dtype in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                logits = torch.tensor([[[0.2, -0.3, 0.7], [-0.1, 0.6, 0.4]]], dtype=dtype)
                labels = torch.tensor([[2, 1]])

                loss = ForTokenClassification(logits, labels, config)
                expected_dtype = torch.float64 if dtype == torch.float64 else torch.float32
                expected = torch.nn.functional.cross_entropy(logits[0].to(expected_dtype), labels[0])

                self.assertEqual(loss.dtype, expected_dtype)
                torch.testing.assert_close(loss, expected, rtol=0, atol=0)
