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
    from transformers.generation.continuous_batching.sampling import (
        _philox4x32,
        _request_uniform,
        _sample_from_uniform,
        sample_request_local,
    )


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


@unittest.skipUnless(is_torch_available(), "Test requires PyTorch")
class RequestLocalSamplerTest(unittest.TestCase):
    @staticmethod
    def scalar_philox(seed, counter):
        """Independent reference using Python arbitrary-precision integers."""
        mask = (1 << 32) - 1

        words = [
            counter & mask,
            (counter >> 32) & mask,
            0,
            0,
        ]

        keys = [
            seed & mask,
            (seed >> 32) & mask,
        ]

        for _ in range(10):
            first = words[0] * 0xD2511F53
            second = words[2] * 0xCD9E8D57

            words = [
                (second >> 32) ^ words[1] ^ keys[0],
                second & mask,
                (first >> 32) ^ words[3] ^ keys[1],
                first & mask,
            ]

            keys[0] = (keys[0] + 0x9E3779B9) & mask
            keys[1] = (keys[1] + 0xBB67AE85) & mask

        return words

    def test_philox_known_answers(self):
        seeds = torch.zeros(2, dtype=torch.int64)
        counters = torch.tensor([0, 1], dtype=torch.int64)

        expected = torch.tensor(
            [
                [0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8],
                [0xF8E4CCA4, 0x5CB200DB, 0xB1A574EB, 0x097EFF67],
            ],
            dtype=torch.int64,
        )

        actual = _philox4x32(seeds, counters)

        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_philox_scalar_reference(self):
        seed_values = [
            0,
            1,
            42,
            2**32 - 1,
            2**32,
            2**48 + 17,
            2**63 - 1,
            -(2**63),
            -1,
        ]

        counter_values = [
            0,
            1,
            2,
            17,
            2**16,
            2**32 - 1,
            2**32,
            2**48,
            2**63 - 1,
        ]

        pairs = [(seed, counter) for seed in seed_values for counter in counter_values]

        seeds = torch.tensor(
            [seed for seed, _ in pairs],
            dtype=torch.int64,
        )

        counters = torch.tensor(
            [counter for _, counter in pairs],
            dtype=torch.int64,
        )

        expected = torch.tensor(
            [self.scalar_philox(seed, counter) for seed, counter in pairs],
            dtype=torch.int64,
        )

        actual = _philox4x32(seeds, counters)

        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_uniform_matches_scalar_reference(self):
        seeds = torch.arange(256, dtype=torch.int64)
        counters = torch.arange(256, dtype=torch.int64) * 17

        expected = []

        for seed, counter in zip(seeds.tolist(), counters.tolist()):
            words = self.scalar_philox(seed, counter)

            mantissa = ((words[0] >> 5) << 26) | (words[1] >> 6)

            expected.append(mantissa * (2.0**-53))

        actual = _request_uniform(seeds, counters)

        torch.testing.assert_close(
            actual,
            torch.tensor(expected, dtype=torch.float64),
            rtol=0,
            atol=0,
        )

    def test_uniform_range(self):
        counters = torch.arange(4096, dtype=torch.int64)
        seeds = torch.full_like(counters, 42)

        uniforms = _request_uniform(seeds, counters)

        self.assertEqual(uniforms.dtype, torch.float64)
        self.assertTrue(torch.all(uniforms >= 0).item())
        self.assertTrue(torch.all(uniforms < 1).item())

    def test_seed_and_counter_are_independent_inputs(self):
        seeds = torch.arange(256, dtype=torch.int64)
        counters = torch.arange(256, dtype=torch.int64)

        original = _philox4x32(seeds, counters)

        shifted = _philox4x32(
            seeds + 1,
            counters - 1 + (counters == 0).long(),
        )

        collisions = (original == shifted).all(dim=-1)

        self.assertFalse(collisions.any().item())

    def test_inverse_cdf_boundaries(self):
        probs = torch.tensor(
            [
                [0.0, 0.25, 0.0, 0.75, 0.0],
                [0.0, 0.25, 0.0, 0.75, 0.0],
                [0.0, 0.25, 0.0, 0.75, 0.0],
                [0.0, 0.25, 0.0, 0.75, 0.0],
            ],
            dtype=torch.float64,
        )

        uniforms = torch.tensor(
            [
                0.0,
                0.25 - 2.0**-53,
                0.25,
                1.0 - 2.0**-53,
            ],
            dtype=torch.float64,
        )

        expected = torch.tensor([[1], [1], [3], [3]])

        actual = _sample_from_uniform(probs, uniforms)

        torch.testing.assert_close(actual, expected)

    def test_unnormalized_weights(self):
        probs = torch.tensor(
            [[1.0, 3.0], [1.0, 3.0]],
            dtype=torch.float32,
        )

        uniforms = torch.tensor(
            [0.2, 0.5],
            dtype=torch.float64,
        )

        actual = _sample_from_uniform(probs, uniforms)

        expected = torch.tensor([[0], [1]])

        torch.testing.assert_close(actual, expected)

    def test_one_hot_probabilities(self):
        seeds = torch.arange(32, dtype=torch.int64)
        counters = torch.arange(32, dtype=torch.int64)

        indices = torch.arange(32) % 7

        probs = torch.nn.functional.one_hot(
            indices,
            num_classes=7,
        ).float()

        actual = sample_request_local(
            probs,
            seeds,
            counters,
        )

        torch.testing.assert_close(
            actual.squeeze(-1),
            indices,
        )

    def test_sample_matches_independent_cdf_reference(self):
        probs = torch.tensor(
            [[0.0, 0.125, 0.25, 0.625, 0.0]],
            dtype=torch.float64,
        ).expand(256, -1)

        seeds = torch.arange(256, dtype=torch.int64)
        counters = seeds * 19

        expected = []

        for seed, counter in zip(seeds.tolist(), counters.tolist()):
            words = self.scalar_philox(seed, counter)

            uniform = (((words[0] >> 5) << 26) | (words[1] >> 6)) * (2.0**-53)

            if uniform < 0.125:
                token = 1
            elif uniform < 0.375:
                token = 2
            else:
                token = 3

            expected.append(token)

        actual = sample_request_local(
            probs,
            seeds,
            counters,
        ).squeeze(-1)

        torch.testing.assert_close(
            actual,
            torch.tensor(expected),
        )

    def test_batch_permutation_invariance(self):
        generator = torch.Generator().manual_seed(123)

        probs = torch.rand(
            32,
            257,
            generator=generator,
        ).softmax(dim=-1)

        seeds = torch.arange(32, dtype=torch.int64)
        counters = seeds * 13

        expected = sample_request_local(
            probs,
            seeds,
            counters,
        )

        for _ in range(16):
            permutation = torch.randperm(
                32,
                generator=generator,
            )

            actual = sample_request_local(
                probs[permutation],
                seeds[permutation],
                counters[permutation],
            )

            torch.testing.assert_close(
                actual,
                expected[permutation],
            )

    def test_singleton_and_batched_sampling_match(self):
        generator = torch.Generator().manual_seed(123)

        probs = torch.rand(
            8,
            257,
            generator=generator,
        ).softmax(dim=-1)

        seeds = torch.arange(8, dtype=torch.int64)
        counters = seeds * 7

        batched = sample_request_local(
            probs,
            seeds,
            counters,
        )

        singleton = torch.cat(
            [
                sample_request_local(
                    probs[i : i + 1],
                    seeds[i : i + 1],
                    counters[i : i + 1],
                )
                for i in range(8)
            ],
            dim=0,
        )

        torch.testing.assert_close(
            batched,
            singleton,
        )

    def test_dynamic_batch_composition(self):
        probs = torch.arange(
            1,
            65,
            dtype=torch.float64,
        )

        target_seed = 42
        actual = []
        expected = []

        for step in range(32):
            seeds = torch.tensor(
                [target_seed, 100 + step, 200 + step],
                dtype=torch.int64,
            )

            counters = torch.tensor(
                [step, step * 2, step * 3],
                dtype=torch.int64,
            )

            rows = torch.stack(
                [
                    probs,
                    probs.flip(0),
                    torch.ones_like(probs),
                ]
            )

            if step % 3 == 0:
                order = torch.tensor([2, 0, 1])
            elif step % 3 == 1:
                order = torch.tensor([1, 0])
            else:
                order = torch.tensor([0])

            result = sample_request_local(
                rows[order],
                seeds[order],
                counters[order],
            )

            target_index = (order == 0).nonzero().item()

            actual.append(result[target_index, 0].item())

            expected.append(
                sample_request_local(
                    probs.unsqueeze(0),
                    torch.tensor([target_seed]),
                    torch.tensor([step]),
                ).item()
            )

        self.assertEqual(actual, expected)

    def test_sampling_preserves_inputs_and_global_rng(self):
        probs = torch.tensor(
            [[0.1, 0.2, 0.7]],
            dtype=torch.float32,
        )

        seeds = torch.tensor([42])
        counters = torch.tensor([17])

        original_inputs = [value.clone() for value in (probs, seeds, counters)]

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(123)

            before = torch.random.get_rng_state()

            first = sample_request_local(
                probs,
                seeds,
                counters,
            )

            after = torch.random.get_rng_state()

            self.assertTrue(torch.equal(before, after))

            # Unrelated global draws must not affect the result.
            torch.rand(4096)

            second = sample_request_local(
                probs,
                seeds,
                counters,
            )

            torch.testing.assert_close(first, second)

        for actual, original in zip(
            (probs, seeds, counters),
            original_inputs,
        ):
            torch.testing.assert_close(actual, original)

    def test_probability_dtypes(self):
        seeds = torch.arange(128, dtype=torch.int64)
        counters = seeds * 11

        for dtype in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
        ):
            with self.subTest(dtype=dtype):
                probs = torch.tensor(
                    [[0.125, 0.25, 0.0, 0.625]],
                    dtype=dtype,
                ).expand(128, -1)

                actual = sample_request_local(
                    probs,
                    seeds,
                    counters,
                )

                expected = sample_request_local(
                    probs.double(),
                    seeds,
                    counters,
                )

                torch.testing.assert_close(actual, expected)

    def test_sampling_distribution(self):
        num_samples = 16384

        expected_probs = torch.tensor(
            [0.05, 0.15, 0.30, 0.50],
            dtype=torch.float64,
        )

        probs = expected_probs.unsqueeze(0).expand(
            num_samples,
            -1,
        )

        counters = torch.arange(
            num_samples,
            dtype=torch.int64,
        )

        seeds = torch.full_like(counters, 42)

        samples = sample_request_local(
            probs,
            seeds,
            counters,
        ).squeeze(-1)

        counts = torch.bincount(
            samples,
            minlength=4,
        ).double()

        expected_counts = num_samples * expected_probs

        std = torch.sqrt(num_samples * expected_probs * (1.0 - expected_probs))

        z_scores = (counts - expected_counts).abs() / std

        self.assertTrue(
            (z_scores < 6.0).all().item(),
            msg=f"Unexpected sampling frequencies: {counts}",
        )


if __name__ == "__main__":
    unittest.main()
