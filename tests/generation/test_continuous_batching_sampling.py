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
    from transformers.generation.continuous_batching.requests import RequestState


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


@unittest.skipUnless(is_torch_available(), "Test requires PyTorch")
class RequestLocalSamplingStateTest(unittest.TestCase):
    def test_default_sampling_state(self):
        request = RequestState(
            request_id="default",
            initial_tokens=[1, 2, 3],
        )

        self.assertIsNone(request.sampling_seed)
        self.assertEqual(request.sampling_counter, 0)

    def test_explicit_sampling_seed(self):
        for seed in (0, 1, 42, 123456789):
            with self.subTest(seed=seed):
                request = RequestState(
                    request_id="seeded",
                    initial_tokens=[1, 2, 3],
                    sampling_seed=seed,
                )

                self.assertEqual(request.sampling_seed, seed)
                self.assertEqual(request.sampling_counter, 0)

    def test_sampling_state_is_request_local(self):
        first = RequestState(
            request_id="first",
            initial_tokens=[1, 2],
            sampling_seed=42,
        )

        second = RequestState(
            request_id="second",
            initial_tokens=[1, 2],
            sampling_seed=42,
        )

        first.sampling_counter = 17

        self.assertEqual(first.sampling_counter, 17)
        self.assertEqual(second.sampling_counter, 0)

    def test_request_config_preserves_seed(self):
        for seed in (None, 0, 42):
            with self.subTest(seed=seed):
                request = RequestState(
                    request_id="original",
                    initial_tokens=[1, 2, 3],
                    sampling_seed=seed,
                )

                request.sampling_counter = 11
                config = request.get_request_config()

                self.assertEqual(config["sampling_seed"], seed)
                self.assertNotIn("sampling_counter", config)

                reconstructed = RequestState(
                    request_id="reconstructed",
                    initial_tokens=[1, 2, 3],
                    **config,
                )

                self.assertEqual(reconstructed.sampling_seed, seed)
                self.assertEqual(reconstructed.sampling_counter, 0)

    def test_equivalent_request_preserves_sampling_state(self):
        request = RequestState(
            request_id="original",
            initial_tokens=[1, 2, 3],
            sampling_seed=42,
            max_new_tokens=20,
        )

        request.generated_tokens = [4, 5]
        request.sampling_counter = 17

        reconstructed = request.create_equivalent_initial_request()

        self.assertEqual(reconstructed.request_id, request.request_id)
        self.assertEqual(reconstructed.sampling_seed, 42)
        self.assertEqual(reconstructed.sampling_counter, 17)
        self.assertEqual(reconstructed.initial_tokens, [1, 2, 3, 4, 5])
        self.assertEqual(reconstructed.generated_tokens, [])
        self.assertEqual(reconstructed.max_new_tokens, 18)

    def test_repeated_reconstruction_preserves_sampling_state(self):
        request = RequestState(
            request_id="original",
            initial_tokens=[1, 2, 3],
            sampling_seed=0,
            max_new_tokens=20,
        )

        request.generated_tokens = [4, 5]
        request.sampling_counter = 2

        first_reset = request.create_equivalent_initial_request()

        first_reset.generated_tokens = [6, 7, 8]
        first_reset.sampling_counter = 5

        second_reset = first_reset.create_equivalent_initial_request()

        self.assertEqual(first_reset.sampling_counter, 5)
        self.assertEqual(second_reset.sampling_seed, 0)
        self.assertEqual(second_reset.sampling_counter, 5)
        self.assertEqual(
            second_reset.initial_tokens,
            [1, 2, 3, 4, 5, 6, 7, 8],
        )

        output = second_reset.to_generation_output()

        self.assertEqual(output.prompt_ids, [1, 2, 3])
        self.assertEqual(output.generated_tokens, [4, 5, 6, 7, 8])

    def test_fork_copies_sampling_state(self):
        parent = RequestState(
            request_id="parent",
            initial_tokens=[1, 2, 3],
            sampling_seed=42,
        )

        parent.sampling_counter = 17

        child = parent.fork("child")

        self.assertEqual(child.request_id, "child")
        self.assertEqual(child.sampling_seed, parent.sampling_seed)
        self.assertEqual(child.sampling_counter, 17)

        child.sampling_counter = 18

        self.assertEqual(parent.sampling_counter, 17)
        self.assertEqual(child.sampling_counter, 18)

    def test_unseeded_reconstruction(self):
        request = RequestState(
            request_id="unseeded",
            initial_tokens=[1, 2, 3],
        )

        request.generated_tokens = [4, 5]

        reconstructed = request.create_equivalent_initial_request()
        child = reconstructed.fork("child")

        for state in (request, reconstructed, child):
            self.assertIsNone(state.sampling_seed)
            self.assertEqual(state.sampling_counter, 0)

    def test_request_creation_preserves_global_rng_state(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            before = torch.random.get_rng_state()

            request = RequestState(
                request_id="seeded",
                initial_tokens=[1, 2, 3],
                sampling_seed=123,
            )

            request.generated_tokens = [4]
            request.sampling_counter = 1

            reconstructed = request.create_equivalent_initial_request()
            reconstructed.fork("child")

            after = torch.random.get_rng_state()

            self.assertTrue(torch.equal(before, after))


if __name__ == "__main__":
    unittest.main()
