# Copyright 2026 The HuggingFace Inc. team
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

from transformers.utils import is_torch_available


if is_torch_available():
    import torch

    from transformers.generation.continuous_batching.model_runner import ModelRunner


@unittest.skipUnless(is_torch_available(), "Test requires PyTorch")
class ContinuousBatchingSamplingTest(unittest.TestCase):
    def setUp(self):
        self.scores = torch.tensor(
            [
                [
                    [0.5, 1.5, -0.5, 2.0],
                    [2.0, -1.0, 0.5, 1.0],
                    [-0.5, 0.5, 3.0, 1.0],
                ]
            ],
            dtype=torch.float32,
        )

    def sample(self, do_sample, return_logprobs):
        runner = SimpleNamespace(
            do_sample=do_sample,
            return_logprobs=return_logprobs,
        )
        output_ids = torch.empty(
            (2 if return_logprobs else 1, self.scores.shape[1]),
            dtype=torch.int32,
        )

        ModelRunner._sample(runner, self.scores, output_ids)

        return output_ids

    def test_default_sampling_matches_multinomial(self):
        probs = self.scores[0].softmax(dim=-1)

        with torch.random.fork_rng(devices=[]):
            for return_logprobs in (False, True):
                with self.subTest(return_logprobs=return_logprobs):
                    torch.manual_seed(42)
                    expected = torch.multinomial(probs, num_samples=1).squeeze(-1)

                    torch.manual_seed(42)
                    actual = self.sample(
                        do_sample=True,
                        return_logprobs=return_logprobs,
                    )

                    torch.testing.assert_close(
                        actual[0].long(),
                        expected,
                    )

                    if return_logprobs:
                        expected_logprobs = probs.gather(1, expected.unsqueeze(-1)).squeeze(-1).log()

                        torch.testing.assert_close(
                            actual[1].view(torch.float32),
                            expected_logprobs,
                        )

    def test_greedy_sampling_matches_argmax(self):
        expected = self.scores[0].argmax(dim=-1)

        for return_logprobs in (False, True):
            with self.subTest(return_logprobs=return_logprobs):
                actual = self.sample(
                    do_sample=False,
                    return_logprobs=return_logprobs,
                )

                torch.testing.assert_close(
                    actual[0].long(),
                    expected,
                )

                if return_logprobs:
                    probs = self.scores[0].softmax(dim=-1)
                    expected_logprobs = probs.gather(1, expected.unsqueeze(-1)).squeeze(-1).log()

                    torch.testing.assert_close(
                        actual[1].view(torch.float32),
                        expected_logprobs,
                    )

    def test_greedy_sampling_preserves_rng_state(self):
        with torch.random.fork_rng(devices=[]):
            for return_logprobs in (False, True):
                with self.subTest(return_logprobs=return_logprobs):
                    torch.manual_seed(42)
                    before = torch.random.get_rng_state()

                    self.sample(
                        do_sample=False,
                        return_logprobs=return_logprobs,
                    )

                    after = torch.random.get_rng_state()

                    self.assertTrue(torch.equal(before, after))


if __name__ == "__main__":
    unittest.main()
