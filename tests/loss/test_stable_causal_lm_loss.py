import unittest

import torch

from transformers.loss.loss_utils import ForCausalLMLoss


class StableCausalLMLossTest(unittest.TestCase):
    def test_stable_cross_entropy_preserves_small_residual_for_saturated_target(self):
        logits = torch.tensor([[[20.0, 0.0, -5.0], [18.0, -2.0, -3.0]]], dtype=torch.float32)
        labels = torch.tensor([[0, 0]], dtype=torch.long)

        expected = torch.nn.functional.softplus(
            torch.logsumexp(logits[0, 0:1, 1:].double(), dim=-1) - logits[0, 0:1, 0].double()
        ).mean().float()
        stable_loss = ForCausalLMLoss(logits, labels, vocab_size=3, stable_cross_entropy=True)
        self.assertGreater(stable_loss.item(), 0.0)
        torch.testing.assert_close(stable_loss, expected, rtol=1e-5, atol=1e-12)

    def test_default_behavior_unchanged(self):
        logits = torch.randn(2, 5, 11)
        labels = torch.randint(0, 11, (2, 5))
        default_loss = ForCausalLMLoss(logits, labels, vocab_size=11)
        explicit_false = ForCausalLMLoss(logits, labels, vocab_size=11, stable_cross_entropy=False)
        torch.testing.assert_close(default_loss, explicit_false, rtol=0, atol=0)
