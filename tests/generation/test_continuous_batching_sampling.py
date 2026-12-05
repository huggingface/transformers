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
    from transformers.generation.continuous_batching.requests import FutureRequestState, RequestState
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


@unittest.skipUnless(is_torch_available(), "Test requires PyTorch")
class RequestLocalModelRunnerTest(unittest.TestCase):
    def make_request(self, request_id, seed=None, counter=0):
        state = RequestState(
            request_id=request_id,
            initial_tokens=[1, 2, 3],
            sampling_seed=seed,
        )
        state.sampling_counter = counter
        return state

    def compute(
        self,
        requests,
        scores,
        do_sample=True,
        return_logprobs=False,
        indices=None,
        pad_inputs=False,
        fail_forward=False,
        processor=None,
    ):
        """Exercise the real ModelRunner with controlled model logits."""
        if indices is None:
            indices = list(range(scores.shape[0]))

        futures = [
            FutureRequestState(
                state=state,
                has_new_token=has_new_token,
                complete_blocks={},
                query_length=1,
            )
            for state, has_new_token in requests
        ]

        output_ids = torch.full(
            (2 if return_logprobs else 1, len(indices)),
            -1,
            dtype=torch.int32,
            device=scores.device,
        )

        io = SimpleNamespace(
            requests_in_batch=futures,
            compute_stream=None,
            use_block_table=False,
            get_cb_kwargs=lambda: (
                output_ids,
                output_ids,
                output_ids,
            ),
            carry_over_tokens=lambda *args: None,
        )

        runner = ModelRunner.__new__(ModelRunner)
        runner.inputs_and_outputs = io
        runner.do_sample = do_sample
        runner.return_logprobs = return_logprobs
        runner.pad_inputs = pad_inputs
        runner._model_supports_logits_to_keep = False
        runner._compiled_varlen = None
        runner._compiled_decode = None
        runner.use_cuda_graph_varlen = False
        runner.use_cuda_graph_decode = False
        runner.logit_processor = SimpleNamespace(do_processing=False) if processor is None else processor

        def model(**kwargs):
            if fail_forward:
                raise RuntimeError("Intentional forward failure")
            return SimpleNamespace(logits=scores.unsqueeze(0))

        batch_data = {
            "input_ids": torch.zeros(
                (1, scores.shape[0]),
                dtype=torch.long,
                device=scores.device,
            ),
            "logits_indices": torch.tensor(
                indices,
                dtype=torch.long,
                device=scores.device,
            ),
            "logits_processor_args": torch.empty(
                0,
                device=scores.device,
            ),
        }

        runner.compute_batch(model, batch_data)

        return output_ids

    def test_seeded_model_runner_matches_reference(self):
        first = self.make_request("a", 42, 7)
        second = self.make_request("b", 123, 11)

        scores = torch.tensor([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])

        expected = sample_request_local(
            scores.softmax(dim=-1),
            torch.tensor([42, 123]),
            torch.tensor([7, 11]),
        ).squeeze(-1)

        actual = self.compute(
            [(first, True), (second, True)],
            scores,
        )

        torch.testing.assert_close(actual[0].long(), expected)

        self.assertEqual(first.sampling_counter, 8)
        self.assertEqual(second.sampling_counter, 12)

    def test_seeded_logprobs(self):
        state = self.make_request("a", 42, 7)
        scores = torch.tensor([[1.0, 2.0, 3.0, 4.0]])

        actual = self.compute(
            [(state, True)],
            scores,
            return_logprobs=True,
        )

        token = actual[0].long().unsqueeze(-1)

        expected_logprobs = scores.softmax(dim=-1).gather(1, token).squeeze(-1).log()

        torch.testing.assert_close(
            actual[1].view(torch.float32),
            expected_logprobs,
        )

    def test_seeded_sampling_uses_processed_logits(self):
        state = self.make_request("a", 42)

        class ForceLastToken:
            do_processing = True

            def __call__(self, input_ids, scores, args):
                processed = torch.full_like(scores, -float("inf"))
                processed[:, -1] = 0.0
                return processed

        output = self.compute(
            [(state, True)],
            torch.tensor([[100.0, 0.0, -100.0]]),
            processor=ForceLastToken(),
        )

        self.assertEqual(output[0, 0].item(), 2)
        self.assertEqual(state.sampling_counter, 1)

    def test_seeded_only_batch_preserves_global_rng(self):
        state = self.make_request("a", 42)

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(123)
            before = torch.random.get_rng_state()

            self.compute(
                [(state, True)],
                torch.zeros(1, 64),
            )

            after = torch.random.get_rng_state()

            self.assertTrue(torch.equal(before, after))

    def test_unseeded_model_runner_preserves_default_behavior(self):
        states = [
            self.make_request("a"),
            self.make_request("b"),
        ]

        scores = torch.tensor([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)

            expected = torch.multinomial(
                scores.softmax(dim=-1),
                num_samples=1,
            ).squeeze(-1)

            expected_rng = torch.random.get_rng_state()

            torch.manual_seed(42)

            actual = self.compute(
                [(state, True) for state in states],
                scores,
            )

            actual_rng = torch.random.get_rng_state()

            torch.testing.assert_close(
                actual[0].long(),
                expected,
            )

            self.assertTrue(torch.equal(actual_rng, expected_rng))

        for state in states:
            self.assertEqual(state.sampling_counter, 0)

    def test_mixed_batch_routes_only_unseeded_rows_to_global_rng(self):
        first = self.make_request("seeded-a", 42, 3)
        second = self.make_request("unseeded")
        third = self.make_request("seeded-b", 123, 7)

        scores = torch.tensor(
            [
                [1.0, 2.0, 3.0],
                [3.0, 2.0, 1.0],
                [2.0, 3.0, 1.0],
            ]
        )

        probs = scores.softmax(dim=-1)

        seeded_expected = sample_request_local(
            probs[[0, 2]],
            torch.tensor([42, 123]),
            torch.tensor([3, 7]),
        ).squeeze(-1)

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2026)

            unseeded_expected = torch.multinomial(
                probs[1:2],
                num_samples=1,
            ).item()

            expected_rng = torch.random.get_rng_state()

            torch.manual_seed(2026)

            output = self.compute(
                [(first, True), (second, True), (third, True)],
                scores,
            )

            actual_rng = torch.random.get_rng_state()

            self.assertEqual(output[0, 1].item(), unseeded_expected)

            torch.testing.assert_close(
                output[0, [0, 2]].long(),
                seeded_expected,
            )

            self.assertTrue(torch.equal(actual_rng, expected_rng))

        self.assertEqual(first.sampling_counter, 4)
        self.assertEqual(second.sampling_counter, 0)
        self.assertEqual(third.sampling_counter, 8)

    def test_partial_prefill_does_not_shift_sampling_metadata(self):
        first = self.make_request("a", 42, 5)
        partial = self.make_request("prefill", 99, 7)
        second = self.make_request("b", 123, 11)

        scores = torch.tensor(
            [
                [1.0, 2.0, 3.0],
                [99.0, 0.0, 0.0],
                [3.0, 2.0, 1.0],
            ]
        )

        expected = sample_request_local(
            scores[[0, 2]].softmax(dim=-1),
            torch.tensor([42, 123]),
            torch.tensor([5, 11]),
        ).squeeze(-1)

        output = self.compute(
            [
                (first, True),
                (partial, False),
                (second, True),
            ],
            scores,
            indices=[0, 2, 0],
        )

        torch.testing.assert_close(
            output[0, :2].long(),
            expected,
        )

        self.assertEqual(first.sampling_counter, 6)
        self.assertEqual(partial.sampling_counter, 7)
        self.assertEqual(second.sampling_counter, 12)

    def test_partial_prefill_only_does_not_advance_counter(self):
        state = self.make_request("prefill", 42, 9)

        self.compute(
            [(state, False)],
            torch.zeros(1, 64),
        )

        self.assertEqual(state.sampling_counter, 9)

    def test_greedy_seeded_request_does_not_advance_counter(self):
        state = self.make_request("a", 42, 9)

        scores = torch.tensor([[0.0, 5.0, 1.0]])

        with torch.random.fork_rng(devices=[]):
            before = torch.random.get_rng_state()

            output = self.compute(
                [(state, True)],
                scores,
                do_sample=False,
            )

            after = torch.random.get_rng_state()

            self.assertTrue(torch.equal(before, after))

        self.assertEqual(output[0, 0].item(), 1)
        self.assertEqual(state.sampling_counter, 9)

    def test_dynamic_model_runner_batch_composition(self):
        target = self.make_request("target", 42)
        reference = self.make_request("reference", 42)

        target_scores = torch.linspace(-1.0, 1.0, 64)
        other_scores = target_scores.flip(0)

        target_tokens = []
        reference_tokens = []

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(123)

            for step in range(32):
                other = self.make_request(
                    f"other-{step}",
                    None if step % 2 else 123 + step,
                )

                if step % 3 == 0:
                    states = [(target, True), (other, True)]
                    scores = torch.stack([target_scores, other_scores])
                    target_row = 0
                elif step % 3 == 1:
                    states = [(other, True), (target, True)]
                    scores = torch.stack([other_scores, target_scores])
                    target_row = 1
                else:
                    states = [(target, True)]
                    scores = target_scores.unsqueeze(0)
                    target_row = 0

                output = self.compute(states, scores)

                target_tokens.append(output[0, target_row].item())

                torch.rand(17)

                baseline = self.compute(
                    [(reference, True)],
                    target_scores.unsqueeze(0),
                )

                reference_tokens.append(baseline[0, 0].item())

        self.assertEqual(target_tokens, reference_tokens)
        self.assertEqual(target.sampling_counter, 32)
        self.assertEqual(reference.sampling_counter, 32)

    def test_reconstructed_request_continues_sampling_stream(self):
        state = self.make_request("target", 42)

        scores = torch.zeros(1, 64)

        for _ in range(3):
            output = self.compute([(state, True)], scores)
            state.generated_tokens.append(output[0, 0].item())

        reconstructed = state.create_equivalent_initial_request()

        self.assertEqual(reconstructed.sampling_counter, 3)

        original_next = self.compute([(state, True)], scores)
        reconstructed_next = self.compute([(reconstructed, True)], scores)

        torch.testing.assert_close(original_next, reconstructed_next)

        self.assertEqual(state.sampling_counter, 4)
        self.assertEqual(reconstructed.sampling_counter, 4)

    def test_uint64_seed_normalization(self):
        signed = self.make_request("signed", -1)
        unsigned = self.make_request("unsigned", 2**64 - 1)

        scores = torch.zeros(2, 64)

        output = self.compute(
            [(signed, True), (unsigned, True)],
            scores,
        )

        self.assertEqual(
            output[0, 0].item(),
            output[0, 1].item(),
        )

    def test_invalid_seed_is_rejected(self):
        for seed in (True, 1.5, -(2**63) - 1, 2**64):
            with self.subTest(seed=seed):
                state = self.make_request("a", seed)

                with self.assertRaises(ValueError):
                    self.compute(
                        [(state, True)],
                        torch.zeros(1, 64),
                    )

                self.assertEqual(state.sampling_counter, 0)

    def test_invalid_counter_is_rejected(self):
        for counter in (-1, 2**63 - 1):
            with self.subTest(counter=counter):
                state = self.make_request("a", 42, counter)

                with self.assertRaises(ValueError):
                    self.compute(
                        [(state, True)],
                        torch.zeros(1, 64),
                    )

                self.assertEqual(state.sampling_counter, counter)

    def test_failed_forward_does_not_advance_counter(self):
        state = self.make_request("a", 42, 7)

        with self.assertRaisesRegex(
            RuntimeError,
            "Intentional forward failure",
        ):
            self.compute(
                [(state, True)],
                torch.zeros(1, 64),
                fail_forward=True,
            )

        self.assertEqual(state.sampling_counter, 7)

    def test_unsupported_padded_seeded_path_fails_explicitly(self):
        state = self.make_request("a", 42, 7)

        with self.assertRaises(NotImplementedError):
            self.compute(
                [(state, True)],
                torch.zeros(1, 64),
                pad_inputs=True,
            )

        self.assertEqual(state.sampling_counter, 7)


if __name__ == "__main__":
    unittest.main()
