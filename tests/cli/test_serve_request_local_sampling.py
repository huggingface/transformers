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
from itertools import product
from unittest.mock import MagicMock, patch

from transformers import ContinuousBatchingConfig
from transformers.cli.serving import utils
from transformers.cli.serving.utils import CBGenerateRunner


class RequestLocalServingTest(unittest.TestCase):
    def make_runner(self, enabled):
        runner = CBGenerateRunner.__new__(CBGenerateRunner)
        runner.request_local_sampling = enabled
        runner.lock = threading.Lock()
        runner.active_requests = {}
        runner.prompt_tokens = runner.generated_tokens = 0
        runner.send_results = MagicMock()
        runner.manager = MagicMock()
        runner.manager.background_thread_status.fatal_error = None
        runner.manager.logit_processor.supported_keys = {"temperature": float, "top_k": int, "top_p": float}
        runner.manager.add_request.side_effect = lambda *args, **kwargs: kwargs["request_id"]
        return runner

    def submit(self, runner, seed):
        runner.generate(
            7,
            {"input_ids": [1, 3, 4]},
            {
                "seed": seed,
                "do_sample": True,
                "temperature": 0.7,
                "top_k": 50,
                "top_p": 0.9,
                "max_new_tokens": 12,
                "eos_token_id": 2,
            },
            True,
        )

    def test_opt_in_seed_routing(self):
        self.assertFalse(ContinuousBatchingConfig().request_local_sampling)
        for enabled, seed in product((False, True), (None, 0, 42)):
            runner = self.make_runner(enabled)
            with patch.object(utils, "set_torch_seed") as shared_seed:
                self.submit(runner, seed)
            if not enabled and seed is not None:
                shared_seed.assert_called_once_with(seed)
            else:
                shared_seed.assert_not_called()
            kwargs = runner.manager.add_request.call_args.kwargs
            if enabled and seed is not None:
                self.assertEqual(kwargs["sampling_seed"], seed)
            else:
                self.assertNotIn("sampling_seed", kwargs)
            self.assertTrue(kwargs["streaming"])
            self.assertEqual(kwargs["temperature"], 0.7)
            self.assertEqual(kwargs["top_k"], 50)
            self.assertEqual(kwargs["top_p"], 0.9)
            self.assertEqual(runner.prompt_tokens, 3)

    def test_rejected_admission_cleans_registry(self):
        for failure in (ValueError("Invalid sampling seed"), None):
            runner = self.make_runner(True)
            runner.manager.add_request.side_effect = failure
            runner.manager.add_request.return_value = None
            with self.assertRaises(ValueError if failure else RuntimeError):
                self.submit(runner, 42)
            self.assertFalse(runner.active_requests)
            self.assertEqual(runner.prompt_tokens, 0)


if __name__ == "__main__":
    unittest.main()
