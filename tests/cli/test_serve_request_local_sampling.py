# Copyright 2022 The HuggingFace Inc. team.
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
import threading
import unittest
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from transformers import ContinuousBatchingConfig
from transformers.cli.serving import utils
from transformers.cli.serving.utils import CBGenerateRunner, GenerateRunner
from transformers.utils import is_torch_available


if is_torch_available():
    import torch


class RequestLocalServingTest(unittest.TestCase):
    def make_runner(self, enabled=False):
        runner = CBGenerateRunner.__new__(CBGenerateRunner)

        runner.request_local_sampling = enabled
        runner.lock = threading.Lock()
        runner.active_requests = {}
        runner.prompt_tokens = 0
        runner.generated_tokens = 0
        runner.send_results = MagicMock()

        runner.manager = MagicMock()
        runner.manager.background_thread_status.fatal_error = None
        runner.manager.logit_processor.supported_keys = {
            "temperature": float,
            "top_k": int,
            "top_p": float,
        }

        runner.manager.add_request.side_effect = lambda *args, **kwargs: kwargs["request_id"]

        return runner

    def kwargs(self, seed=None):
        return {
            "seed": seed,
            "do_sample": True,
            "temperature": 0.7,
            "top_k": 50,
            "top_p": 0.9,
            "max_new_tokens": 12,
            "eos_token_id": 2,
        }

    def submit(self, runner, seed=None, request_id=7, stream=False):
        runner.generate(
            request_id,
            {"input_ids": [1, 3, 4]},
            self.kwargs(seed),
            stream,
        )

    def test_config_defaults_to_shared_rng(self):
        self.assertFalse(ContinuousBatchingConfig().request_local_sampling)

    def test_config_serialization(self):
        config = ContinuousBatchingConfig(request_local_sampling=True)

        restored = ContinuousBatchingConfig(**asdict(config))

        self.assertTrue(restored.request_local_sampling)

    def test_runner_initialization_preserves_opt_in(self):
        for config, expected in (
            (None, False),
            (ContinuousBatchingConfig(), False),
            (
                ContinuousBatchingConfig(request_local_sampling=True),
                True,
            ),
        ):
            with self.subTest(expected=expected):
                with (
                    patch.object(
                        GenerateRunner,
                        "__init__",
                        return_value=None,
                    ),
                    patch.object(
                        CBGenerateRunner,
                        "_start_continuous_batching",
                    ),
                ):
                    runner = CBGenerateRunner(
                        None,
                        None,
                        MagicMock(),
                        cb_config=config,
                    )

                self.assertEqual(
                    runner.request_local_sampling,
                    expected,
                )

    def test_default_seed_routing_is_unchanged(self):
        runner = self.make_runner(enabled=False)

        with patch.object(utils, "set_torch_seed") as shared_seed:
            self.submit(runner, seed=42)

        shared_seed.assert_called_once_with(42)

        self.assertNotIn(
            "sampling_seed",
            runner.manager.add_request.call_args.kwargs,
        )

    def test_opt_in_seed_never_reseeds_global_rng(self):
        runner = self.make_runner(enabled=True)

        with patch.object(utils, "set_torch_seed") as shared_seed:
            self.submit(runner, seed=42)

        shared_seed.assert_not_called()

        self.assertEqual(
            runner.manager.add_request.call_args.kwargs["sampling_seed"],
            42,
        )

    def test_seed_zero_is_forwarded(self):
        runner = self.make_runner(enabled=True)

        with patch.object(utils, "set_torch_seed") as shared_seed:
            self.submit(runner, seed=0)

        shared_seed.assert_not_called()

        self.assertEqual(
            runner.manager.add_request.call_args.kwargs["sampling_seed"],
            0,
        )

    def test_missing_seed_keeps_default_behavior(self):
        for enabled in (False, True):
            runner = self.make_runner(enabled=enabled)

            with patch.object(utils, "set_torch_seed") as shared_seed:
                self.submit(runner, seed=None)

            shared_seed.assert_not_called()

            self.assertNotIn(
                "sampling_seed",
                runner.manager.add_request.call_args.kwargs,
            )

    def test_sampling_parameters_and_streaming_are_preserved(self):
        runner = self.make_runner(enabled=True)

        self.submit(runner, seed=42, stream=True)

        kwargs = runner.manager.add_request.call_args.kwargs

        self.assertEqual(kwargs["request_id"], "7")
        self.assertTrue(kwargs["streaming"])
        self.assertEqual(kwargs["sampling_seed"], 42)
        self.assertEqual(kwargs["temperature"], 0.7)
        self.assertEqual(kwargs["top_k"], 50)
        self.assertEqual(kwargs["top_p"], 0.9)
        self.assertEqual(kwargs["max_new_tokens"], 12)
        self.assertEqual(kwargs["eos_token_id"], 2)
        self.assertEqual(runner.prompt_tokens, 3)
        self.assertEqual(runner.active_requests[7], [True, 0])

    def test_distinct_requests_receive_distinct_seeds(self):
        runner = self.make_runner(enabled=True)

        with patch.object(utils, "set_torch_seed") as shared_seed:
            self.submit(runner, seed=42, request_id=7)
            self.submit(runner, seed=123, request_id=8)
            self.submit(runner, seed=None, request_id=9)

        shared_seed.assert_not_called()

        calls = runner.manager.add_request.call_args_list

        self.assertEqual(calls[0].kwargs["sampling_seed"], 42)
        self.assertEqual(calls[1].kwargs["sampling_seed"], 123)
        self.assertNotIn("sampling_seed", calls[2].kwargs)

    def test_rejected_seed_does_not_leak_active_request(self):
        runner = self.make_runner(enabled=True)

        # Other active requests must remain intact.
        runner.active_requests[8] = [True, 0]

        runner.manager.add_request.side_effect = ValueError("Invalid sampling seed")

        with self.assertRaisesRegex(
            ValueError,
            "Invalid sampling seed",
        ):
            self.submit(runner, seed=2**64)

        self.assertEqual(
            runner.active_requests,
            {8: [True, 0]},
        )

        self.assertEqual(runner.prompt_tokens, 0)

    def test_admission_returning_none_is_reported(self):
        runner = self.make_runner(enabled=True)

        runner.manager.add_request.side_effect = None
        runner.manager.add_request.return_value = None

        with self.assertRaisesRegex(RuntimeError, "rejected"):
            self.submit(runner, seed=42)

        self.assertFalse(runner.active_requests)
        self.assertEqual(runner.prompt_tokens, 0)

    def test_worker_failure_does_not_admit_request(self):
        runner = self.make_runner(enabled=True)

        runner.manager.background_thread_status.fatal_error = "Intentional worker failure"

        with patch.object(utils, "set_torch_seed") as shared_seed:
            self.submit(runner, seed=42)

        shared_seed.assert_not_called()
        runner.manager.add_request.assert_not_called()
        runner.send_results.assert_called_once()
        self.assertFalse(runner.active_requests)

    @unittest.skipUnless(
        is_torch_available(),
        "Test requires PyTorch",
    )
    def test_actual_global_rng_state_is_preserved(self):
        runner = self.make_runner(enabled=True)

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2026)

            before = torch.random.get_rng_state()

            for seed in (0, 42, 123, 2**64 - 1, None):
                self.submit(runner, seed=seed)

            after = torch.random.get_rng_state()

            self.assertTrue(torch.equal(before, after))

    def test_streaming_collection_preserves_request_identity(self):
        runner = self.make_runner(enabled=True)

        self.submit(
            runner,
            seed=42,
            request_id=7,
            stream=True,
        )

        self.submit(
            runner,
            seed=123,
            request_id=8,
            stream=True,
        )

        ids, tokens, finished = [], [], []

        for request_id, generated in (
            ("8", [4, 5]),
            ("7", [6]),
            ("8", [4, 5, 9]),
        ):
            output = SimpleNamespace(
                request_id=request_id,
                error=None,
                generated_tokens=generated,
                is_finished=lambda: False,
            )

            runner._collect_output(
                output,
                ids,
                tokens,
                finished,
            )

        self.assertEqual(ids, [8, 8, 7, 8])
        self.assertEqual(tokens, [4, 5, 6, 9])
        self.assertEqual(finished, [])


if __name__ == "__main__":
    unittest.main()
