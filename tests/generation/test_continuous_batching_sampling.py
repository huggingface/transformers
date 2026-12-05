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

import queue
import threading
import time
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

from transformers.utils import is_torch_available


if is_torch_available():
    import torch

    from transformers import (
        CompileConfig,
        ContinuousBatchingConfig,
        GenerationConfig,
        LlamaConfig,
        LlamaForCausalLM,
    )
    from transformers.generation.continuous_batching.continuous_api import ContinuousBatchingManager
    from transformers.generation.continuous_batching.input_outputs import ContinuousBatchingIOs
    from transformers.generation.continuous_batching.model_runner import ModelRunner
    from transformers.generation.continuous_batching.offloading_manager import OffloadingManager
    from transformers.generation.continuous_batching.requests import FutureRequestState, RequestState
    from transformers.generation.continuous_batching.sampling import (
        _philox4x32,
        _request_uniform,
        _sample_from_uniform,
        sample_request_local,
    )
    from transformers.generation.continuous_batching.scheduler import Scheduler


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

    def test_padded_seeded_path_ignores_unused_rows(self):
        state = self.make_request("a", 42, 7)

        scores = torch.zeros(1, 64)

        with torch.random.fork_rng(devices=[]):
            before = torch.random.get_rng_state()

            output = self.compute(
                [(state, True)],
                scores,
                indices=[0, 0, 0, 0],
                pad_inputs=True,
            )

            after = torch.random.get_rng_state()

            self.assertTrue(torch.equal(before, after))

        expected = sample_request_local(
            scores.softmax(dim=-1),
            torch.tensor([42]),
            torch.tensor([7]),
        ).item()

        self.assertEqual(output[0, 0].item(), expected)
        self.assertEqual(output[0, 1:].tolist(), [0, 0, 0])
        self.assertEqual(state.sampling_counter, 8)


@unittest.skipUnless(is_torch_available(), "Test requires PyTorch")
class RequestLocalAdmissionTest(unittest.TestCase):
    def make_manager(self, prefix_sharing=False):
        manager = ContinuousBatchingManager.__new__(ContinuousBatchingManager)

        manager.is_tp_driver = True
        manager._request_counter = 0
        manager._request_lock = threading.Lock()
        manager._wake_up_loop = threading.Event()
        manager.input_queue = queue.Queue()
        manager.num_return_sequences = 1
        manager._use_prefix_sharing = prefix_sharing

        manager.background_thread_status = SimpleNamespace(can_accept_new_requests=lambda: None)
        manager.distributed_helper = SimpleNamespace(tp_size=1)
        manager.generation_config = SimpleNamespace(
            max_new_tokens=8,
            eos_token_id=-1,
        )
        manager.model = SimpleNamespace(config=SimpleNamespace(eos_token_id=-1))
        manager.continuous_batching_config = ContinuousBatchingConfig(
            use_async_batching=False,
            use_cuda_graph=False,
        )

        return manager

    def test_single_request_seed_is_stored(self):
        manager = self.make_manager()

        request_id = manager.add_request(
            [1, 2, 3],
            sampling_seed=42,
            temperature=0.7,
        )

        state = manager.input_queue.get_nowait()

        self.assertEqual(state.request_id, request_id)
        self.assertEqual(state.sampling_seed, 42)
        self.assertEqual(state.sampling_counter, 0)
        self.assertEqual(
            state.logit_processor_kwargs,
            {"temperature": 0.7},
        )

    def test_unseeded_request_default(self):
        manager = self.make_manager()

        manager.add_request([1, 2, 3])

        state = manager.input_queue.get_nowait()

        self.assertIsNone(state.sampling_seed)
        self.assertEqual(state.sampling_counter, 0)
        self.assertEqual(state.logit_processor_kwargs, {})

    def test_seed_zero_is_not_treated_as_unseeded(self):
        manager = self.make_manager()

        manager.add_request([1, 2, 3], sampling_seed=0)

        state = manager.input_queue.get_nowait()

        self.assertEqual(state.sampling_seed, 0)

    def test_batch_seed_alignment(self):
        for prefix_sharing in (False, True):
            with self.subTest(prefix_sharing=prefix_sharing):
                manager = self.make_manager(prefix_sharing)

                prompts = [[1, 2], [9, 8], [4, 5], [9, 8]]
                seeds = [42, None, 0, 123]

                request_ids = manager.add_requests(
                    prompts,
                    sampling_seeds=seeds,
                )

                actual = {}

                for _ in prompts:
                    state = manager.input_queue.get_nowait()

                    actual[state.request_id] = (
                        state.initial_tokens,
                        state.sampling_seed,
                    )

                expected = dict(
                    zip(
                        request_ids,
                        zip(prompts, seeds),
                    )
                )

                self.assertEqual(actual, expected)

    def test_default_batch_api(self):
        manager = self.make_manager()

        manager.add_requests([[1, 2], [3, 4]])

        for _ in range(2):
            state = manager.input_queue.get_nowait()
            self.assertIsNone(state.sampling_seed)

    def test_invalid_seed_rejected_before_admission(self):
        manager = self.make_manager()

        for seed in (True, 1.25, "42", 2**64, -(2**63) - 1):
            with self.subTest(seed=seed):
                with self.assertRaises(ValueError):
                    manager.add_request(
                        [1, 2],
                        sampling_seed=seed,
                    )

        self.assertTrue(manager.input_queue.empty())
        self.assertEqual(manager._request_counter, 0)
        self.assertFalse(manager._wake_up_loop.is_set())

    def test_full_batch_validation_precedes_admission(self):
        manager = self.make_manager()

        for seeds in ([42], [42, "invalid"], [42, 123, 456]):
            with self.subTest(seeds=seeds):
                with self.assertRaises(ValueError):
                    manager.add_requests(
                        [[1, 2], [3, 4]],
                        sampling_seeds=seeds,
                    )

                self.assertTrue(manager.input_queue.empty())
                self.assertEqual(manager._request_counter, 0)

    def test_supported_seed_boundaries(self):
        manager = self.make_manager()

        seeds = [-(2**63), -1, 0, 2**63, 2**64 - 1]

        manager.add_requests(
            [[1, 2] for _ in seeds],
            sampling_seeds=seeds,
        )

        for seed in seeds:
            state = manager.input_queue.get_nowait()
            self.assertEqual(state.sampling_seed, seed)

    def test_seeded_multiple_return_sequences_rejected(self):
        manager = self.make_manager()
        manager.num_return_sequences = 2

        with self.assertRaisesRegex(
            ValueError,
            "num_return_sequences=1",
        ):
            manager.add_request(
                [1, 2],
                sampling_seed=42,
            )

        self.assertTrue(manager.input_queue.empty())

    def test_seeded_tensor_parallelism_rejected(self):
        manager = self.make_manager()
        manager.distributed_helper.tp_size = 2

        with self.assertRaisesRegex(
            ValueError,
            "tensor parallelism",
        ):
            manager.add_request(
                [1, 2],
                sampling_seed=42,
            )

        self.assertTrue(manager.input_queue.empty())

    def test_async_and_graph_admission(self):
        for async_mode in (False, True):
            for graph_mode in (False, True):
                manager = self.make_manager()

                manager.continuous_batching_config = ContinuousBatchingConfig(
                    use_async_batching=async_mode,
                    use_cuda_graph=graph_mode,
                )

                manager.add_request([1, 2], sampling_seed=42)
                state = manager.input_queue.get_nowait()

                self.assertEqual(state.sampling_seed, 42)

    def test_compiled_seeded_admission_is_rejected(self):
        for field_name in ("varlen_compile_config", "decode_compile_config"):
            manager = self.make_manager()

            setattr(
                manager.continuous_batching_config,
                field_name,
                CompileConfig(),
            )

            with self.assertRaisesRegex(ValueError, "torch.compile"):
                manager.add_request([1, 2], sampling_seed=42)

            self.assertTrue(manager.input_queue.empty())

    def test_unseeded_requests_keep_existing_modes(self):
        manager = self.make_manager()

        manager.num_return_sequences = 2
        manager.distributed_helper.tp_size = 2
        manager.continuous_batching_config.use_cuda_graph = True
        manager.continuous_batching_config.use_async_batching = True

        manager.add_request([1, 2])

        state = manager.input_queue.get_nowait()

        self.assertIsNone(state.sampling_seed)
        self.assertEqual(state.num_children, 1)


@unittest.skipUnless(is_torch_available(), "Test requires PyTorch")
class RequestLocalSchedulerTest(unittest.TestCase):
    def make_model(self):
        # A genuine Llama model with controlled output logits.
        # Zeroing the output projection makes the distribution
        # exactly independent of numerical batch-shape effects.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2026)

            config = LlamaConfig(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=256,
                bos_token_id=1,
                eos_token_id=2,
                pad_token_id=0,
                tie_word_embeddings=False,
            )

            config._attn_implementation = "sdpa"

            model = LlamaForCausalLM(config).eval()

            with torch.no_grad():
                model.lm_head.weight.zero_()

        return model

    def run_manager(
        self,
        prompts,
        seeds,
        prefix_sharing=False,
        max_batch_tokens=32,
        max_new_tokens=8,
        device="cpu",
        use_cuda_graph=False,
        use_async_batching=False,
        num_blocks=64,
        cpu_offload_space=0.0,
        safety_margin=None,
        admit_together=False,
    ):
        model = self.make_model().to(device)

        generation_config = GenerationConfig(
            do_sample=True,
            max_new_tokens=max_new_tokens,
            eos_token_id=-1,
            pad_token_id=0,
            top_k=0,
            top_p=1.0,
            temperature=1.0,
            num_return_sequences=1,
        )

        cb_config = ContinuousBatchingConfig(
            use_cuda_graph=use_cuda_graph,
            use_async_batching=use_async_batching,
            default_compile_level=0,
            q_padding_interval_size=8 if use_cuda_graph else 0,
            kv_padding_interval_size=16 if use_cuda_graph else 0,
            auto_switch_to_flash=False,
            page_size=16,
            num_blocks=num_blocks,
            cpu_offload_space=cpu_offload_space,
            safety_margin=safety_margin,
            max_batch_tokens=max_batch_tokens,
            max_requests_per_batch=8,
            max_blocks_per_request=0,
            allow_block_sharing=prefix_sharing,
            return_logprobs=True,
            seed=999,
        )

        results = {}

        with model.continuous_batching_context_manager(
            generation_config=generation_config,
            continuous_batching_config=cb_config,
            warmup=False,
            timeout=10,
        ) as manager:
            with manager.pause() if admit_together else nullcontext():
                request_ids = manager.add_requests(
                    prompts,
                    sampling_seeds=seeds,
                )

            deadline = time.monotonic() + 30

            while len(results) < len(request_ids):
                if time.monotonic() >= deadline:
                    self.fail("Timed out waiting for continuous batching results.")

                output = manager.get_result(timeout=1)

                if output is None:
                    if not manager.is_running():
                        self.fail("Continuous batching manager stopped unexpectedly.")
                    continue

                if output.is_finished():
                    self.assertIsNone(
                        output.error,
                        msg=str(output.error),
                    )
                    results[output.request_id] = output

        outputs = [results[key] for key in request_ids]

        for output, prompt in zip(outputs, prompts):
            self.assertEqual(output.prompt_ids, prompt)
            self.assertEqual(len(output.generated_tokens), max_new_tokens)
            self.assertEqual(len(output.logprobs), max_new_tokens)

        return outputs

    def expected_tokens(self, seed, count):
        # Normalize the public seed to a signed int64 tensor.
        seed = (seed + 2**63) % 2**64 - 2**63

        seeds = torch.full(
            (count,),
            seed,
            dtype=torch.int64,
        )

        counters = torch.arange(
            count,
            dtype=torch.int64,
        )

        probs = torch.full(
            (count, 64),
            1.0 / 64,
            dtype=torch.float32,
        )

        return (
            sample_request_local(
                probs,
                seeds,
                counters,
            )
            .squeeze(-1)
            .tolist()
        )

    def assert_matches_reference(self, output, seed):
        expected = self.expected_tokens(
            seed,
            len(output.generated_tokens),
        )

        self.assertEqual(
            output.generated_tokens,
            expected,
        )

        expected_logprobs = torch.full(
            (len(expected),),
            -torch.log(torch.tensor(64.0)).item(),
        )

        torch.testing.assert_close(
            torch.tensor(output.logprobs),
            expected_logprobs,
        )

    def test_actual_scheduler_single_request(self):
        outputs = self.run_manager(
            prompts=[[1, 3, 4, 5]],
            seeds=[42],
        )

        self.assert_matches_reference(outputs[0], 42)

    def test_actual_scheduler_mixed_batch(self):
        outputs = self.run_manager(
            prompts=[
                [1, 3, 4],
                [1, 7, 8, 9],
                [1, 11],
            ],
            seeds=[42, None, 123],
        )

        self.assert_matches_reference(outputs[0], 42)
        self.assert_matches_reference(outputs[2], 123)

    def test_actual_scheduler_reordering_and_prefix_sorting(self):
        prompts = [
            [1, 3, 4],
            [1, 7, 8, 9],
            [1, 11],
        ]

        seeds = [42, 123, 0]

        first = self.run_manager(
            prompts,
            seeds,
            prefix_sharing=False,
        )

        order = [2, 0, 1]

        reordered = self.run_manager(
            [prompts[i] for i in order],
            [seeds[i] for i in order],
            prefix_sharing=True,
        )

        for row, original_row in enumerate(order):
            self.assert_matches_reference(
                reordered[row],
                seeds[original_row],
            )

            self.assertEqual(
                reordered[row].generated_tokens,
                first[original_row].generated_tokens,
            )

    def test_actual_scheduler_long_prefill(self):
        # Prompt length exceeds the requested batch token budget.
        # Sampling must begin at counter zero after chunked prefill.
        prompts = [
            [1] + [3 + i % 20 for i in range(47)],
            [1, 5, 6, 7],
        ]

        outputs = self.run_manager(
            prompts,
            seeds=[42, 123],
            max_batch_tokens=16,
        )

        self.assert_matches_reference(outputs[0], 42)
        self.assert_matches_reference(outputs[1], 123)


@unittest.skipUnless(is_torch_available(), "Test requires PyTorch")
class RequestLocalRollbackTest(unittest.TestCase):
    def test_discarded_inflight_counter_is_restored(self):
        state = RequestState(
            request_id="a",
            initial_tokens=[1, 2, 3],
            sampling_seed=42,
        )

        state.generated_tokens = [4, 5, 6]
        state.sampling_counter = 4

        state.rollback_sampling_counter()

        self.assertEqual(state.sampling_counter, 3)

    def test_rollback_after_repeated_soft_reset(self):
        state = RequestState(
            request_id="a",
            initial_tokens=[1, 2, 3],
            sampling_seed=42,
        )

        state.generated_tokens = [4, 5]
        state.sampling_counter = 2

        state = state.create_equivalent_initial_request()
        state.generated_tokens = [6, 7]
        state.sampling_counter = 4

        state = state.create_equivalent_initial_request()
        state.generated_tokens = [8, 9]
        state.sampling_counter = 7

        state.rollback_sampling_counter()

        self.assertEqual(state.sampling_counter, 6)

        reconstructed = state.create_equivalent_initial_request()

        self.assertEqual(reconstructed.sampling_counter, 6)

        self.assertEqual(
            reconstructed.to_generation_output().generated_tokens,
            [4, 5, 6, 7, 8, 9],
        )

    def test_rollback_never_advances_rng(self):
        state = RequestState(
            request_id="greedy",
            initial_tokens=[1, 2, 3],
            sampling_seed=42,
        )

        state.generated_tokens = [4, 5, 6]
        state.sampling_counter = 0

        state.rollback_sampling_counter()

        self.assertEqual(state.sampling_counter, 0)


@unittest.skipUnless(
    is_torch_available() and torch.cuda.is_available(),
    "Test requires CUDA",
)
class RequestLocalCudaTest(unittest.TestCase):
    def test_fused_production_dispatch_and_exact_parity(self):
        from transformers.generation.continuous_batching import sampling
        from transformers.utils import is_triton_available

        if not is_triton_available("3.6.0"):
            self.skipTest("Requires compatible Triton.")

        device = torch.device("cuda:0")

        probe = torch.zeros(1, dtype=torch.int64, device=device)

        if not sampling._use_fused_philox(probe):
            self.skipTest("Fused Philox is unsupported on this device.")

        from transformers.generation.continuous_batching import _sampling_triton

        generator = torch.Generator().manual_seed(2026)

        comparisons = 0

        # Includes empty, partial and multiple Triton blocks.
        for n in (0, 1, 31, 127, 128, 129, 1024, 8192):
            low = torch.randint(
                0,
                2**32,
                (n,),
                generator=generator,
                dtype=torch.int64,
            )

            high = torch.randint(
                0,
                2**32,
                (n,),
                generator=generator,
                dtype=torch.int64,
            )

            seeds = (high << 32) | low

            counters = torch.randint(
                0,
                2**63 - 1,
                (n,),
                generator=generator,
                dtype=torch.int64,
            )

            expected = sampling._request_uniform(seeds, counters)

            with patch.object(
                _sampling_triton,
                "fused_uniform",
                wraps=_sampling_triton.fused_uniform,
            ) as fused:
                actual = sampling._sampling_uniform(
                    seeds.to(device),
                    counters.to(device),
                ).cpu()

                fused.assert_called_once()

            self.assertTrue(torch.equal(expected, actual))
            comparisons += n

        # Actual production sampling, including noncontiguous
        # seeds and counters.
        probs = (
            torch.rand(
                16,
                32768,
                generator=generator,
            )
            .softmax(dim=-1)
            .to(device)
        )

        seeds = torch.arange(32, dtype=torch.int64, device=device)[::2]

        counters = torch.arange(32, dtype=torch.int64, device=device)[1::2]

        expected = sampling._sample_from_uniform(
            probs,
            sampling._request_uniform(seeds, counters),
        )

        rng_before = torch.cuda.get_rng_state(device)

        actual = sampling.sample_request_local(probs, seeds, counters)

        self.assertTrue(torch.equal(expected, actual))

        self.assertTrue(
            torch.equal(
                rng_before,
                torch.cuda.get_rng_state(device),
            )
        )

        print(
            "Production fused uniform comparisons:",
            comparisons,
            flush=True,
        )

    def test_optional_triton_fallback(self):
        from transformers.generation.continuous_batching import sampling

        device = torch.device("cuda:0")

        seeds = torch.tensor(
            [0, 42, -1],
            dtype=torch.int64,
            device=device,
        )

        counters = torch.tensor(
            [0, 17, 2**32],
            dtype=torch.int64,
            device=device,
        )

        expected = sampling._request_uniform(seeds, counters)

        with (
            patch.object(
                sampling,
                "is_triton_available",
                return_value=False,
            ),
            patch.object(
                sampling,
                "_request_uniform",
                wraps=sampling._request_uniform,
            ) as reference,
        ):
            actual = sampling._sampling_uniform(seeds, counters)

            reference.assert_called_once()

        self.assertTrue(torch.equal(expected, actual))

    def test_stateless_sampler_actual_cuda_graph_replay(self):
        device = torch.device("cuda:0")

        static_probs = torch.full(
            (8, 257),
            1.0 / 257,
            dtype=torch.float32,
            device=device,
        )

        static_seeds = torch.arange(
            8,
            dtype=torch.int64,
            device=device,
        )

        static_counters = torch.zeros(
            8,
            dtype=torch.int64,
            device=device,
        )

        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))

        # Warm up all operators before capture.
        with torch.cuda.stream(stream):
            for _ in range(3):
                sample_request_local(
                    static_probs,
                    static_seeds,
                    static_counters,
                )

        stream.synchronize()

        graph = torch.cuda.CUDAGraph()

        with torch.cuda.graph(graph, stream=stream):
            output = sample_request_local(
                static_probs,
                static_seeds,
                static_counters,
            )

        generator = torch.Generator().manual_seed(2026)

        comparisons = 0

        for step in range(64):
            probs_cpu = torch.rand(
                (8, 257),
                generator=generator,
            ).softmax(dim=-1)

            seeds_cpu = (
                torch.arange(
                    8,
                    dtype=torch.int64,
                )
                + step * 17
            )

            counters_cpu = (
                torch.arange(
                    8,
                    dtype=torch.int64,
                )
                * 3
                + step
            )

            expected = sample_request_local(
                probs_cpu,
                seeds_cpu,
                counters_cpu,
            )

            with torch.cuda.stream(stream):
                static_probs.copy_(probs_cpu)
                static_seeds.copy_(seeds_cpu)
                static_counters.copy_(counters_cpu)

                graph.replay()

                actual = output.cpu()

            torch.testing.assert_close(
                actual,
                expected,
                rtol=0,
                atol=0,
            )

            comparisons += 8

        self.assertEqual(comparisons, 512)

        print(
            "Actual standalone CUDA graph replays: 64",
            flush=True,
        )

        print(
            "CPU/CUDA sampled-token parity: 512/512",
            flush=True,
        )

    def test_real_scheduler_cuda_execution_matrix(self):
        fixture = RequestLocalSchedulerTest()

        original_get_graph = ContinuousBatchingIOs.get_graph
        original_set_graph = ContinuousBatchingIOs.set_graph

        graph_stats = {
            "captures": 0,
            "cache_hits": 0,
        }

        def tracked_get_graph(io, *args, **kwargs):
            graph = original_get_graph(io, *args, **kwargs)

            if io.sampling_graph_key and graph is not None:
                graph_stats["cache_hits"] += 1

            return graph

        def tracked_set_graph(io, graph):
            original_set_graph(io, graph)

            if io.sampling_graph_key:
                graph_stats["captures"] += 1

        prompts = [
            [1, 3, 4],
            [1, 7, 8],
            [1, 11, 12],
        ]

        configurations = 0
        comparisons = 0

        with (
            patch.object(
                ContinuousBatchingIOs,
                "get_graph",
                tracked_get_graph,
            ),
            patch.object(
                ContinuousBatchingIOs,
                "set_graph",
                tracked_set_graph,
            ),
        ):
            for async_mode in (False, True):
                for graph_mode in (False, True):
                    captures_before = graph_stats["captures"]
                    hits_before = graph_stats["cache_hits"]

                    for seeds in (
                        [42, 0, 123],
                        [42, None, 123],
                    ):
                        for order in (
                            [0, 1, 2],
                            [2, 0, 1],
                        ):
                            ordered_prompts = [prompts[i] for i in order]

                            ordered_seeds = [seeds[i] for i in order]

                            outputs = fixture.run_manager(
                                prompts=ordered_prompts,
                                seeds=ordered_seeds,
                                prefix_sharing=True,
                                max_batch_tokens=32,
                                max_new_tokens=12,
                                device="cuda:0",
                                use_cuda_graph=graph_mode,
                                use_async_batching=async_mode,
                            )

                            for output, seed in zip(
                                outputs,
                                ordered_seeds,
                            ):
                                if seed is not None:
                                    fixture.assert_matches_reference(
                                        output,
                                        seed,
                                    )

                                    comparisons += len(output.generated_tokens)

                            configurations += 1

                            print(
                                "PASS",
                                {
                                    "async": async_mode,
                                    "cuda_graph": graph_mode,
                                    "seeds": ordered_seeds,
                                    "order": order,
                                },
                                flush=True,
                            )

                    mode_captures = graph_stats["captures"] - captures_before

                    mode_hits = graph_stats["cache_hits"] - hits_before

                    if graph_mode:
                        self.assertGreater(
                            mode_captures,
                            0,
                            "Requested graphs were not captured.",
                        )

                        self.assertGreater(
                            mode_hits,
                            0,
                            "Captured seeded graphs were never reused.",
                        )
                    else:
                        self.assertEqual(mode_captures, 0)
                        self.assertEqual(mode_hits, 0)

                    print(
                        "EXECUTION MODE",
                        {
                            "async": async_mode,
                            "cuda_graph": graph_mode,
                            "seeded_captures": mode_captures,
                            "seeded_graph_cache_hits": mode_hits,
                        },
                        flush=True,
                    )

        self.assertEqual(configurations, 16)
        self.assertEqual(comparisons, 480)

        print(
            "Real scheduler configurations: 16/16",
            flush=True,
        )

        print(
            "Exact real-scheduler token comparisons: 480/480",
            flush=True,
        )

        print(
            "Total seeded graph captures:",
            graph_stats["captures"],
            flush=True,
        )

        print(
            "Total seeded graph cache hits:",
            graph_stats["cache_hits"],
            flush=True,
        )


@unittest.skipUnless(
    is_torch_available() and torch.cuda.is_available(),
    "Test requires CUDA",
)
class RequestLocalLifecycleTest(unittest.TestCase):
    def test_real_cache_pressure(self):
        """Force real soft resets and CPU KV-cache restoration."""
        fixture = RequestLocalSchedulerTest()

        original_rollback = RequestState.rollback_sampling_counter
        original_reset = RequestState.create_equivalent_initial_request
        original_restore = OffloadingManager.restore_scheduled_requests

        prompts = [
            [1, 3, 4, 5, 6, 7],
            [1, 8, 9, 10, 11, 12],
            [1, 13, 14, 15, 16, 17],
        ]

        seeds = [0, 42, 2**64 - 1]

        total_configurations = 0
        total_comparisons = 0
        total_async_rollbacks = 0
        total_soft_resets = 0
        total_cpu_restores = 0

        for async_mode in (False, True):
            for graph_mode in (False, True):
                for cpu_swap in (False, True):
                    events = {
                        "offloaded": 0,
                        "rollback_positions": 0,
                        "soft_resets": 0,
                        "cpu_restores": 0,
                    }

                    def tracked_rollback(state):
                        before = state.sampling_counter

                        original_rollback(state)

                        after = state.sampling_counter

                        if state.sampling_seed is not None:
                            events["offloaded"] += 1
                            events["rollback_positions"] += before - after

                            if after > before:
                                raise AssertionError("Rollback advanced the RNG counter.")

                    def tracked_reset(state):
                        reconstructed = original_reset(state)

                        if state.sampling_seed is not None:
                            events["soft_resets"] += 1

                            if reconstructed.sampling_seed != state.sampling_seed:
                                raise AssertionError("Soft reset changed the sampling seed.")

                            if reconstructed.sampling_counter != state.sampling_counter:
                                raise AssertionError("Soft reset changed the logical counter.")

                        return reconstructed

                    def tracked_restore(offloader, future_states):
                        restoring = [
                            fs.state
                            for fs in future_states
                            if fs.state.is_cpu_offloaded and fs.state.sampling_seed is not None
                        ]

                        result = original_restore(
                            offloader,
                            future_states,
                        )

                        for state in restoring:
                            if not state.is_cpu_offloaded:
                                events["cpu_restores"] += 1

                        return result

                    with self.subTest(
                        async_mode=async_mode,
                        graph_mode=graph_mode,
                        cpu_swap=cpu_swap,
                    ):
                        with (
                            patch.object(
                                RequestState,
                                "rollback_sampling_counter",
                                tracked_rollback,
                            ),
                            patch.object(
                                RequestState,
                                "create_equivalent_initial_request",
                                tracked_reset,
                            ),
                            patch.object(
                                OffloadingManager,
                                "restore_scheduled_requests",
                                tracked_restore,
                            ),
                        ):
                            outputs = fixture.run_manager(
                                prompts=prompts,
                                seeds=seeds,
                                prefix_sharing=False,
                                max_batch_tokens=32,
                                max_new_tokens=24,
                                device="cuda:0",
                                use_cuda_graph=graph_mode,
                                use_async_batching=async_mode,
                                num_blocks=4,
                                cpu_offload_space=0.002 if cpu_swap else 0.0,
                                safety_margin=0.0,
                                admit_together=True,
                            )

                        # Configuration alone is not evidence
                        # of eviction. Require observed events.
                        self.assertGreater(
                            events["offloaded"],
                            0,
                            "Cache pressure did not trigger request offloading.",
                        )

                        if cpu_swap:
                            self.assertGreater(
                                events["cpu_restores"],
                                0,
                                "CPU KV-cache restoration was not exercised.",
                            )
                        else:
                            self.assertGreater(
                                events["soft_resets"],
                                0,
                                "Soft-reset path was not exercised.",
                            )

                            self.assertEqual(
                                events["cpu_restores"],
                                0,
                            )

                        if not async_mode:
                            self.assertEqual(
                                events["rollback_positions"],
                                0,
                                "Synchronous execution unexpectedly discarded RNG positions.",
                            )
                        else:
                            total_async_rollbacks += events["rollback_positions"]

                        # Full sequence comparison, including the
                        # tokens emitted after restoring the cache.
                        for output, seed in zip(outputs, seeds):
                            fixture.assert_matches_reference(
                                output,
                                seed,
                            )

                            total_comparisons += len(output.generated_tokens)

                        total_configurations += 1
                        total_soft_resets += events["soft_resets"]
                        total_cpu_restores += events["cpu_restores"]

                        print(
                            "CACHE PRESSURE PASS",
                            {
                                "async": async_mode,
                                "cuda_graph": graph_mode,
                                "cpu_swap": cpu_swap,
                                **events,
                            },
                            flush=True,
                        )

        self.assertEqual(total_configurations, 8)
        self.assertEqual(total_comparisons, 576)

        self.assertGreater(
            total_async_rollbacks,
            0,
            "No actual in-flight sampling positions were rolled back.",
        )

        self.assertGreater(total_soft_resets, 0)
        self.assertGreater(total_cpu_restores, 0)

        print(
            "Cache-pressure configurations: 8/8",
            flush=True,
        )
        print(
            "Exact post-preemption token comparisons: 576/576",
            flush=True,
        )
        print(
            "Actual async RNG rollback positions:",
            total_async_rollbacks,
            flush=True,
        )
        print(
            "Actual soft resets:",
            total_soft_resets,
            flush=True,
        )
        print(
            "Actual CPU cache restores:",
            total_cpu_restores,
            flush=True,
        )

    def test_cancellation_and_late_admission(self):
        """Inject real cancellation and admission between submitted batches."""
        fixture = RequestLocalSchedulerTest()

        original_compute = ModelRunner.compute_batch
        original_clear_cancelled = Scheduler.clear_cancelled_requests

        configurations = 0
        comparisons = 0

        for async_mode in (False, True):
            for graph_mode in (False, True):
                model = fixture.make_model().to("cuda:0")

                gen_config = GenerationConfig(
                    do_sample=True,
                    max_new_tokens=32,
                    eos_token_id=-1,
                    pad_token_id=0,
                    top_k=0,
                    top_p=1.0,
                    temperature=1.0,
                    num_return_sequences=1,
                )

                cb_config = ContinuousBatchingConfig(
                    use_cuda_graph=graph_mode,
                    use_async_batching=async_mode,
                    default_compile_level=0,
                    q_padding_interval_size=8 if graph_mode else 0,
                    kv_padding_interval_size=16 if graph_mode else 0,
                    auto_switch_to_flash=False,
                    page_size=16,
                    num_blocks=64,
                    max_batch_tokens=32,
                    max_requests_per_batch=8,
                    max_blocks_per_request=0,
                    allow_block_sharing=False,
                    return_logprobs=True,
                    seed=999,
                )

                events = {
                    "victim_sampled": False,
                    "cancellation_submitted": False,
                    "cancellation_observed": False,
                    "late_admission": False,
                }

                manager_ref = {}

                def tracked_compute(runner, model, batch_data):
                    io = runner.inputs_and_outputs

                    if hasattr(io, "io_pairs"):
                        request_io = io.io_pairs[io.current_pair].host_io
                    else:
                        request_io = io

                    sampled_ids = {fs.state.request_id for fs in request_io.requests_in_batch if fs.has_new_token}

                    result = original_compute(
                        runner,
                        model,
                        batch_data,
                    )

                    if "victim" in sampled_ids and not events["cancellation_submitted"]:
                        events["victim_sampled"] = True
                        events["cancellation_submitted"] = True

                        manager = manager_ref["manager"]

                        # This goes through the actual
                        # manager cancellation queue.
                        manager.cancel_request("victim")

                        # A fresh request joins after the
                        # victim has already sampled a token.
                        request_id = manager.add_request(
                            [1, 21, 22, 23],
                            request_id="late",
                            max_new_tokens=12,
                            sampling_seed=123,
                        )

                        events["late_admission"] = request_id == "late"

                    return result

                def tracked_clear_cancelled(scheduler):
                    cancelled = original_clear_cancelled(scheduler)

                    if any(state.request_id == "victim" for state in cancelled):
                        events["cancellation_observed"] = True

                    return cancelled

                expected_target = fixture.expected_tokens(
                    seed=42,
                    count=32,
                )

                expected_late = fixture.expected_tokens(
                    seed=123,
                    count=12,
                )

                finished = {}
                last_stream_length = 0
                stream_updates = 0

                with self.subTest(
                    async_mode=async_mode,
                    graph_mode=graph_mode,
                ):
                    with (
                        patch.object(
                            ModelRunner,
                            "compute_batch",
                            tracked_compute,
                        ),
                        patch.object(
                            Scheduler,
                            "clear_cancelled_requests",
                            tracked_clear_cancelled,
                        ),
                    ):
                        with model.continuous_batching_context_manager(
                            generation_config=gen_config,
                            continuous_batching_config=cb_config,
                            warmup=False,
                            timeout=10,
                        ) as manager:
                            manager_ref["manager"] = manager

                            # Admit both initial requests
                            # before letting the scheduler run.
                            with manager.pause():
                                manager.add_request(
                                    [1, 3, 4, 5],
                                    request_id="target",
                                    streaming=True,
                                    max_new_tokens=32,
                                    sampling_seed=42,
                                )

                                manager.add_request(
                                    [1, 7, 8, 9],
                                    request_id="victim",
                                    max_new_tokens=64,
                                    sampling_seed=987,
                                )

                            deadline = time.monotonic() + 60

                            while len(finished) < 2:
                                if time.monotonic() >= deadline:
                                    self.fail("Lifecycle test timed out.")

                                output = manager.get_result(timeout=1)

                                if output is None:
                                    if not manager.is_running():
                                        self.fail("Scheduler stopped unexpectedly.")
                                    continue

                                self.assertIsNone(
                                    output.error,
                                    msg=str(output.error),
                                )

                                if output.request_id == "target":
                                    tokens = output.generated_tokens

                                    self.assertEqual(
                                        tokens,
                                        expected_target[: len(tokens)],
                                    )

                                    self.assertGreaterEqual(
                                        len(tokens),
                                        last_stream_length,
                                    )

                                    last_stream_length = len(tokens)
                                    stream_updates += 1

                                if output.request_id == "victim":
                                    # The cancellation must remove
                                    # the request before its normal
                                    # generation limit.
                                    self.assertLess(
                                        len(output.generated_tokens),
                                        64,
                                    )

                                if output.is_finished() and output.request_id in (
                                    "target",
                                    "late",
                                ):
                                    finished[output.request_id] = output

                    self.assertTrue(events["victim_sampled"])

                    self.assertTrue(events["cancellation_submitted"])

                    self.assertTrue(events["cancellation_observed"])

                    self.assertTrue(events["late_admission"])

                    self.assertGreater(
                        stream_updates,
                        1,
                    )

                    self.assertEqual(
                        finished["target"].generated_tokens,
                        expected_target,
                    )

                    self.assertEqual(
                        finished["late"].generated_tokens,
                        expected_late,
                    )

                    fixture.assert_matches_reference(
                        finished["target"],
                        42,
                    )

                    fixture.assert_matches_reference(
                        finished["late"],
                        123,
                    )

                    configurations += 1
                    comparisons += 44

                    print(
                        "CANCELLATION AND ADMISSION PASS",
                        {
                            "async": async_mode,
                            "cuda_graph": graph_mode,
                            "stream_updates": stream_updates,
                            **events,
                        },
                        flush=True,
                    )

                del model

        self.assertEqual(configurations, 4)
        self.assertEqual(comparisons, 176)

        print(
            "Cancellation/admission configurations: 4/4",
            flush=True,
        )
        print(
            "Exact surviving/new request tokens: 176/176",
            flush=True,
        )


if __name__ == "__main__":
    unittest.main()
