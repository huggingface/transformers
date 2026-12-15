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

from transformers import is_torch_available
from transformers.testing_utils import require_torch


if is_torch_available():
    import torch

    from transformers.loss.loss_utils import ForCausalLMLoss, ForMaskedLMLoss, fixed_cross_entropy


@require_torch
class TestLossUtils(unittest.TestCase):
    def test_fixed_cross_entropy_zero_tensor_num_items(self):
        for zero in (torch.tensor(0), torch.tensor(0.0)):
            logits = torch.randn(4, 16, dtype=torch.float32, requires_grad=True)
            labels = torch.full((4,), -100, dtype=torch.long)

            loss = fixed_cross_entropy(logits, labels, num_items_in_batch=zero)
            self.assertEqual(loss.item(), 0.0)
            self.assertTrue(loss.requires_grad)

            loss.backward()
            self.assertIsNotNone(logits.grad)
            self.assertTrue(torch.isfinite(logits.grad).all())
            self.assertEqual(logits.grad.abs().max().item(), 0.0)

    def test_fixed_cross_entropy_zero_scalar_num_items(self):
        for zero in (0, 0.0):
            logits = torch.randn(4, 16, dtype=torch.float32, requires_grad=True)
            labels = torch.full((4,), -100, dtype=torch.long)

            loss = fixed_cross_entropy(logits, labels, num_items_in_batch=zero)
            self.assertEqual(loss.item(), 0.0)
            self.assertTrue(loss.requires_grad)

            loss.backward()
            self.assertIsNotNone(logits.grad)
            self.assertTrue(torch.isfinite(logits.grad).all())
            self.assertEqual(logits.grad.abs().max().item(), 0.0)

    def test_fixed_cross_entropy_tensor_matches_scalar_nonzero(self):
        torch.manual_seed(0)
        base_logits = torch.randn(4, 16, dtype=torch.float32)
        labels = torch.tensor([1, 3, -100, 7], dtype=torch.long)

        for value in (0.5, 4, -2.0):
            logits_scalar = base_logits.clone().requires_grad_(True)
            logits_tensor = base_logits.clone().requires_grad_(True)

            loss_scalar = fixed_cross_entropy(logits_scalar, labels, num_items_in_batch=value)
            loss_tensor = fixed_cross_entropy(logits_tensor, labels, num_items_in_batch=torch.tensor(value))
            torch.testing.assert_close(loss_tensor, loss_scalar)

            loss_scalar.backward()
            loss_tensor.backward()
            torch.testing.assert_close(logits_tensor.grad, logits_scalar.grad)

    def test_causal_lm_loss_non_contiguous_float32_slice(self):
        torch.manual_seed(0)
        full = torch.randn(2, 9, 32, dtype=torch.float32, requires_grad=True)
        sliced_logits = full[:, :-1, :]
        self.assertFalse(sliced_logits.is_contiguous())

        full_labels = torch.randint(0, 32, (2, 9), dtype=torch.long)
        sliced_shift_labels = full_labels[:, :-1]
        self.assertFalse(sliced_shift_labels.is_contiguous())

        ref_logits = sliced_logits.detach().contiguous().requires_grad_(True)
        loss = ForCausalLMLoss(
            sliced_logits, labels=None, vocab_size=32, shift_labels=sliced_shift_labels, num_items_in_batch=16
        )
        ref_loss = ForCausalLMLoss(
            ref_logits,
            labels=None,
            vocab_size=32,
            shift_labels=sliced_shift_labels.contiguous(),
            num_items_in_batch=16,
        )
        torch.testing.assert_close(loss, ref_loss)

        loss.backward()
        ref_loss.backward()
        torch.testing.assert_close(full.grad[:, :-1, :], ref_logits.grad)

    def test_masked_lm_loss_non_contiguous_float32_slice(self):
        torch.manual_seed(0)
        full = torch.randn(2, 9, 32, dtype=torch.float32, requires_grad=True)
        sliced_logits = full[:, :-1, :]
        self.assertFalse(sliced_logits.is_contiguous())

        full_labels = torch.randint(0, 32, (2, 9), dtype=torch.long)
        sliced_labels = full_labels[:, :-1]
        self.assertFalse(sliced_labels.is_contiguous())

        ref_logits = sliced_logits.detach().contiguous().requires_grad_(True)
        loss = ForMaskedLMLoss(sliced_logits, sliced_labels, vocab_size=32, num_items_in_batch=16)
        ref_loss = ForMaskedLMLoss(ref_logits, sliced_labels.contiguous(), vocab_size=32, num_items_in_batch=16)
        torch.testing.assert_close(loss, ref_loss)

        loss.backward()
        ref_loss.backward()
        torch.testing.assert_close(full.grad[:, :-1, :], ref_logits.grad)
