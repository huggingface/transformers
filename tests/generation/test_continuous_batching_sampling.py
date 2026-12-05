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
from contextlib import contextmanager
from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

from transformers.utils import is_torch_available


if is_torch_available():
    import torch

    from transformers import CompileConfig, ContinuousBatchingConfig, GenerationConfig, LlamaConfig, LlamaForCausalLM
    from transformers.generation.continuous_batching import sampling
    from transformers.generation.continuous_batching.continuous_api import ContinuousBatchingManager
    from transformers.generation.continuous_batching.input_outputs import ContinuousBatchingIOs
    from transformers.generation.continuous_batching.model_runner import ModelRunner
    from transformers.generation.continuous_batching.offloading_manager import OffloadingManager
    from transformers.generation.continuous_batching.requests import RequestState
    from transformers.generation.continuous_batching.scheduler import Scheduler


@unittest.skipUnless(is_torch_available(), "Test requires PyTorch")
class RequestLocalSamplingTest(unittest.TestCase):
    def test_philox_and_cdf(self):
        seeds = torch.zeros(2, dtype=torch.int64)
        counters = torch.arange(2)
        expected = torch.tensor(
            [
                [0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8],
                [0xF8E4CCA4, 0x5CB200DB, 0xB1A574EB, 0x097EFF67],
            ]
        )
        torch.testing.assert_close(sampling._philox4x32(seeds, counters), expected)
        probs = torch.tensor([[0.0, 0.25, 0.0, 0.75, 0.0]]).expand(4, -1)
        uniforms = torch.tensor([0.0, 0.25 - 2**-53, 0.25, 1.0 - 2**-53], dtype=torch.float64)
        self.assertEqual(sampling._sample_from_uniform(probs, uniforms).flatten().tolist(), [1, 1, 3, 3])

    def test_default_sampling_and_greedy(self):
        scores = torch.tensor([[[1.0, 2.0, 3.0], [3.0, 1.0, 2.0]]])
        probs = scores[0].softmax(-1)
        with torch.random.fork_rng(devices=[]):
            for do_sample, logprobs in product((False, True), repeat=2):
                torch.manual_seed(42)
                before = torch.random.get_rng_state()
                expected = torch.multinomial(probs, 1) if do_sample else probs.argmax(-1, keepdim=True)
                after = torch.random.get_rng_state()
                torch.random.set_rng_state(before)
                runner = SimpleNamespace(do_sample=do_sample, return_logprobs=logprobs)
                output = torch.empty((2 if logprobs else 1, 2), dtype=torch.int32)
                ModelRunner._sample(runner, scores, output)
                torch.testing.assert_close(output[0].long(), expected.flatten())
                self.assertTrue(torch.equal(after, torch.random.get_rng_state()))
                if logprobs:
                    torch.testing.assert_close(
                        output[1].view(torch.float32), probs.gather(1, expected).flatten().log()
                    )

    def test_seeded_mixed_and_padded_sampling(self):
        scores = torch.tensor([[[1.0, 2.0, 3.0], [3.0, 1.0, 2.0], [2.0, 3.0, 1.0], [0.0, 0.0, 0.0]]])
        probs = scores[0].softmax(-1)
        runner = SimpleNamespace(do_sample=True, return_logprobs=True)
        for seeded, unseeded in (([0, 1, 2], []), ([0, 2], [1]), ([0, 1], [])):
            a = torch.tensor(seeded, dtype=torch.int64)
            b = torch.tensor(unseeded, dtype=torch.int64)
            seeds = torch.arange(len(a)) + 42
            counters = torch.arange(len(a)) + 7
            metadata = (a, b, seeds, counters)
            expected = torch.zeros((4, 1), dtype=torch.int64)
            expected[a] = sampling.sample_request_local(probs[a], seeds, counters)
            with torch.random.fork_rng(devices=[]):
                before = torch.random.get_rng_state()
                if len(b):
                    expected[b] = torch.multinomial(probs[b], 1)
                after = torch.random.get_rng_state()
                torch.random.set_rng_state(before)
                output = torch.empty((2, 4), dtype=torch.int32)
                ModelRunner._sample(runner, scores, output, metadata)
                torch.testing.assert_close(output[0].long(), expected.flatten())
                torch.testing.assert_close(output[1].view(torch.float32), probs.gather(1, expected).flatten().log())
                self.assertTrue(torch.equal(after, torch.random.get_rng_state()))

    def test_repeated_reset_and_rollback(self):
        state = RequestState(request_id="a", initial_tokens=[1, 2, 3], sampling_seed=42)
        for tokens, count in (([4, 5], 2), ([6, 7], 4), ([8, 9], 7)):
            state.generated_tokens = tokens
            state.sampling_counter = count
            state.rollback_sampling_counter()
            state = state.create_equivalent_initial_request()
        self.assertEqual(state.sampling_seed, 42)
        self.assertEqual(state.sampling_counter, 6)
        self.assertEqual(state.to_generation_output().generated_tokens, [4, 5, 6, 7, 8, 9])

    def test_admission_validation(self):
        manager = ContinuousBatchingManager.__new__(ContinuousBatchingManager)
        manager.is_tp_driver = True
        manager._request_counter = 0
        manager._request_lock = threading.Lock()
        manager._wake_up_loop = threading.Event()
        manager.input_queue = queue.Queue()
        manager.num_return_sequences = 1
        manager._use_prefix_sharing = True
        manager.background_thread_status = SimpleNamespace(can_accept_new_requests=lambda: None)
        manager.distributed_helper = SimpleNamespace(tp_size=1)
        manager.generation_config = SimpleNamespace(max_new_tokens=8, eos_token_id=-1)
        manager.model = SimpleNamespace(config=SimpleNamespace(eos_token_id=-1), device=torch.device("cpu"))
        manager.continuous_batching_config = ContinuousBatchingConfig(use_cuda_graph=False, use_async_batching=False)

        for seeds in ([42], [42, True], [42, 2**64], [42, -(2**63) - 1]):
            with self.assertRaises(ValueError):
                manager.add_requests([[1, 2], [3, 4]], sampling_seeds=seeds)
            self.assertTrue(manager.input_queue.empty())
            self.assertEqual(manager._request_counter, 0)

        restrictions = (
            (manager, "num_return_sequences", 2),
            (manager.distributed_helper, "tp_size", 2),
            (manager.model, "device", torch.device("mps")),
            (manager.continuous_batching_config, "varlen_compile_config", CompileConfig()),
        )
        for target, field, value in restrictions:
            with patch.object(target, field, value):
                with self.assertRaises(ValueError):
                    manager.add_request([1, 2], sampling_seed=42)
                self.assertTrue(manager.input_queue.empty())

        prompts = [[1, 2], [9, 8], [4, 5], [9, 8]]
        seeds = [0, None, -(2**63), 2**64 - 1]
        ids = manager.add_requests(prompts, sampling_seeds=seeds)
        states = [manager.input_queue.get_nowait() for _ in prompts]
        actual = {s.request_id: (s.initial_tokens, s.sampling_seed) for s in states}
        self.assertEqual(actual, dict(zip(ids, zip(prompts, seeds))))


class SchedulerFixture:
    @contextmanager
    def open_manager(
        self,
        device="cpu",
        asynchronous=False,
        graphs=False,
        blocks=64,
        cpu_swap=False,
        prefix=False,
        batch_tokens=32,
        new_tokens=12,
    ):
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

        generation = GenerationConfig(
            do_sample=True,
            max_new_tokens=new_tokens,
            eos_token_id=-1,
            pad_token_id=0,
            top_k=0,
            top_p=1.0,
            temperature=1.0,
            num_return_sequences=1,
        )
        batching = ContinuousBatchingConfig(
            use_cuda_graph=graphs,
            use_async_batching=asynchronous,
            default_compile_level=0,
            auto_switch_to_flash=False,
            q_padding_interval_size=8 if graphs else 0,
            kv_padding_interval_size=16 if graphs else 0,
            page_size=16,
            num_blocks=blocks,
            max_batch_tokens=batch_tokens,
            max_requests_per_batch=8,
            max_blocks_per_request=0,
            allow_block_sharing=prefix,
            return_logprobs=True,
            seed=999,
            cpu_offload_space=0.002 if cpu_swap else 0.0,
            safety_margin=0.0 if blocks == 4 else None,
        )
        with model.to(device).continuous_batching_context_manager(
            generation_config=generation,
            continuous_batching_config=batching,
            warmup=False,
            timeout=10,
        ) as manager:
            yield manager

    def collect(self, manager, ids, callback=None):
        results = {}
        deadline = time.monotonic() + 60
        while not set(ids).issubset(results):
            self.assertLess(time.monotonic(), deadline, "Generation timed out")
            output = manager.get_result(timeout=1)
            if output is None:
                self.assertTrue(manager.is_running())
                continue
            self.assertIsNone(output.error, msg=str(output.error))
            if callback is not None:
                callback(output)
            if output.is_finished():
                results[output.request_id] = output
        return [results[key] for key in ids]

    def expected(self, seed, count):
        seed = (seed + 2**63) % 2**64 - 2**63
        probs = torch.full((count, 64), 1 / 64)
        seeds = torch.full((count,), seed, dtype=torch.int64)
        return sampling.sample_request_local(probs, seeds, torch.arange(count)).flatten().tolist()

    def check_output(self, output, seed, count):
        self.assertEqual(len(output.generated_tokens), count)
        self.assertEqual(len(output.logprobs), count)
        if seed is not None:
            self.assertEqual(output.generated_tokens, self.expected(seed, count))
            torch.testing.assert_close(
                torch.tensor(output.logprobs),
                torch.full((count,), -torch.log(torch.tensor(64.0)).item()),
            )

    def run_requests(self, prompts, seeds, new_tokens=12, **kwargs):
        with self.open_manager(new_tokens=new_tokens, **kwargs) as manager:
            with manager.pause():
                ids = manager.add_requests(prompts, sampling_seeds=seeds)
            outputs = self.collect(manager, ids)
        for output, prompt, seed in zip(outputs, prompts, seeds):
            self.assertEqual(output.prompt_ids, prompt)
            self.check_output(output, seed, new_tokens)
        return outputs


@unittest.skipUnless(is_torch_available(), "Test requires PyTorch")
class RequestLocalSchedulerTest(SchedulerFixture, unittest.TestCase):
    def test_chunked_prefill_and_reordered_admission(self):
        prompts = [[1] + [3 + i % 20 for i in range(47)], [1, 7, 8], [1, 3, 4]]
        seeds = [42, None, 0]
        first = self.run_requests(prompts, seeds, batch_tokens=16)
        second = self.run_requests(prompts[::-1], seeds[::-1], batch_tokens=16, prefix=True)
        for i in (0, 2):
            self.assertEqual(first[i].generated_tokens, second[2 - i].generated_tokens)


@unittest.skipUnless(is_torch_available() and torch.cuda.is_available(), "Test requires CUDA")
class RequestLocalCudaTest(SchedulerFixture, unittest.TestCase):
    def test_fused_sampler_and_fallback(self):
        generator = torch.Generator().manual_seed(2026)
        low = torch.randint(0, 2**32, (129,), generator=generator)
        high = torch.randint(0, 2**32, (129,), generator=generator)
        seeds = (high << 32) | low
        counters = torch.randint(0, 2**63 - 1, (129,), generator=generator)
        expected = sampling._request_uniform(seeds, counters)
        gpu_seeds, gpu_counters = seeds.cuda(), counters.cuda()
        actual = sampling._sampling_uniform(gpu_seeds, gpu_counters).cpu()
        self.assertTrue(torch.equal(expected, actual))
        with patch.object(sampling, "is_triton_available", return_value=False):
            fallback = sampling._sampling_uniform(gpu_seeds, gpu_counters).cpu()
            self.assertTrue(torch.equal(expected, fallback))

    def test_real_scheduler_execution_modes(self):
        original_get = ContinuousBatchingIOs.get_graph
        original_set = ContinuousBatchingIOs.set_graph
        events = {"captures": 0, "replays": 0}

        def get_graph(io, *args, **kwargs):
            graph = original_get(io, *args, **kwargs)
            events["replays"] += int(graph is not None and bool(io.sampling_graph_key))
            return graph

        def set_graph(io, graph):
            events["captures"] += int(bool(io.sampling_graph_key))
            return original_set(io, graph)

        with (
            patch.object(ContinuousBatchingIOs, "get_graph", get_graph),
            patch.object(ContinuousBatchingIOs, "set_graph", set_graph),
        ):
            for asynchronous, graphs in product((False, True), repeat=2):
                for seeds in ([42, 0, 123], [42, None, 123]):
                    self.run_requests(
                        [[1, 3, 4], [1, 7, 8], [1, 11, 12]],
                        seeds,
                        device="cuda:0",
                        asynchronous=asynchronous,
                        graphs=graphs,
                        prefix=True,
                    )
        self.assertGreater(events["captures"], 0)
        self.assertGreater(events["replays"], 0)

    def test_actual_cache_preemption(self):
        rollback = RequestState.rollback_sampling_counter
        reset = RequestState.create_equivalent_initial_request
        restore = OffloadingManager.restore_scheduled_requests
        for asynchronous, cpu_swap in product((False, True), repeat=2):
            events = {"evictions": 0, "rolled_back": 0, "resets": 0, "restores": 0}

            def tracked_rollback(state):
                before = state.sampling_counter
                rollback(state)
                events["evictions"] += 1
                events["rolled_back"] += before - state.sampling_counter
                self.assertLessEqual(state.sampling_counter, before)

            def tracked_reset(state):
                result = reset(state)
                self.assertEqual(result.sampling_seed, state.sampling_seed)
                self.assertEqual(result.sampling_counter, state.sampling_counter)
                events["resets"] += 1
                return result

            def tracked_restore(offloader, states):
                pending = [fs.state for fs in states if fs.state.is_cpu_offloaded]
                result = restore(offloader, states)
                events["restores"] += sum(not state.is_cpu_offloaded for state in pending)
                return result

            with (
                patch.object(RequestState, "rollback_sampling_counter", tracked_rollback),
                patch.object(RequestState, "create_equivalent_initial_request", tracked_reset),
                patch.object(OffloadingManager, "restore_scheduled_requests", tracked_restore),
            ):
                self.run_requests(
                    [[1, 3, 4, 5, 6, 7], [1, 8, 9, 10, 11, 12], [1, 13, 14, 15, 16, 17]],
                    [0, 42, 2**64 - 1],
                    new_tokens=24,
                    device="cuda:0",
                    asynchronous=asynchronous,
                    graphs=asynchronous,
                    blocks=4,
                    cpu_swap=cpu_swap,
                )
            self.assertGreater(events["evictions"], 0)
            self.assertGreater(events["restores" if cpu_swap else "resets"], 0)
            if asynchronous:
                self.assertGreater(events["rolled_back"], 0)
            else:
                self.assertEqual(events["rolled_back"], 0)

    def test_cancellation_streaming_and_late_admission(self):
        compute = ModelRunner.compute_batch
        clear = Scheduler.clear_cancelled_requests
        for asynchronous in (False, True):
            events = {"submitted": False, "cancelled": False}
            lengths = []
            expected = self.expected(42, 32)

            def tracked_compute(runner, model, batch_data):
                io = runner.inputs_and_outputs
                io = io.io_pairs[io.current_pair].host_io if hasattr(io, "io_pairs") else io
                sampled = {fs.state.request_id for fs in io.requests_in_batch if fs.has_new_token}
                result = compute(runner, model, batch_data)
                if "victim" in sampled and not events["submitted"]:
                    events["submitted"] = True
                    manager.cancel_request("victim")
                    self.assertEqual(
                        manager.add_request([1, 21, 22, 23], request_id="late", max_new_tokens=12, sampling_seed=123),
                        "late",
                    )
                return result

            def tracked_clear(scheduler):
                cancelled = clear(scheduler)
                events["cancelled"] |= any(state.request_id == "victim" for state in cancelled)
                return cancelled

            def inspect_output(output):
                if output.request_id == "target":
                    tokens = output.generated_tokens
                    self.assertEqual(tokens, expected[: len(tokens)])
                    lengths.append(len(tokens))
                elif output.request_id == "victim":
                    self.assertLess(len(output.generated_tokens), 64)

            with (
                patch.object(ModelRunner, "compute_batch", tracked_compute),
                patch.object(Scheduler, "clear_cancelled_requests", tracked_clear),
                self.open_manager(
                    device="cuda:0", asynchronous=asynchronous, graphs=asynchronous, new_tokens=32
                ) as manager,
            ):
                with manager.pause():
                    manager.add_request(
                        [1, 3, 4, 5], request_id="target", streaming=True, max_new_tokens=32, sampling_seed=42
                    )
                    manager.add_request([1, 7, 8, 9], request_id="victim", max_new_tokens=64, sampling_seed=987)
                target, late = self.collect(manager, ["target", "late"], inspect_output)
            self.assertTrue(all(events.values()))
            self.assertGreater(len(lengths), 1)
            self.assertEqual(lengths, sorted(lengths))
            self.check_output(target, 42, 32)
            self.check_output(late, 123, 12)


if __name__ == "__main__":
    unittest.main()
