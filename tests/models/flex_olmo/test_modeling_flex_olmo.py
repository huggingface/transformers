# Copyright 2025 the HuggingFace Team. All rights reserved.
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
"""Testing suite for the PyTorch FlexOlmo model."""

import tempfile
import unittest

from transformers import is_torch_available
from transformers.models.auto.tokenization_auto import AutoTokenizer
from transformers.testing_utils import (
    Expectations,
    backend_device_count,
    get_cpu_ram_total_gib,
    require_torch,
    slow,
    torch_device,
)

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester
from ...test_memory_cleanup_mixin import MemoryCleanupMixin
from ...unittest_compat import UnittestCompatMixin


if is_torch_available():
    import torch

    from transformers import (
        FlexOlmoForCausalLM,
        FlexOlmoModel,
    )


class FlexOlmoModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = FlexOlmoModel

    small_config_overrides = {
        # NOTE(3outeille): must be 0.0 for TP backward tests. In train mode, non-zero dropout causes
        # different RNG states between the non-TP and TP model forward passes (they run sequentially),
        # leading to different dropout masks and mismatched losses.
        "attention_probs_dropout_prob": 0.0,
    }


@require_torch
class FlexOlmoModelTest(CausalLMModelTest, UnittestCompatMixin):
    model_tester_class = FlexOlmoModelTester

    # Need to use `0.8` instead of `0.9` for `test_cpu_offload`
    # This is because we are hitting edge cases with the causal_mask buffer
    model_split_percents = [0.5, 0.7, 0.8]

    # used in `test_torch_compile_for_training`
    _torch_compile_train_cls = FlexOlmoForCausalLM if is_torch_available() else None


@require_torch
class FlexOlmoIntegrationTest(MemoryCleanupMixin, unittest.TestCase):
    model_id = "shanearora/Flex-reddit-2x7B-1T"

    @classmethod
    def setUpClass(cls):
        cls.model = None
        cls.offload_dir = None

    @classmethod
    def get_model(cls):
        if cls.model is None:
            # In fp32, device_map="auto" filled GPU memory and left no room for the ~344 MiB
            # MergeModulelist buffer used while fusing expert shards, causing OOM. A 70% max_memory
            # cap fixed it. bfloat16 now provides enough headroom, but keep the cap as a reminder that
            # large MoE loads need reserved temporary memory; ideally the loader would handle this.
            n = backend_device_count(torch_device)
            if n > 0 and torch_device != "cpu":
                torch_accel = getattr(torch, torch_device)
                per_device = int(
                    min(torch_accel.get_device_properties(i).total_memory for i in range(n)) * 0.70 / 1024**3
                )
                max_memory = dict.fromkeys(range(n), f"{per_device}GiB")
                max_memory["cpu"] = f"{int(get_cpu_ram_total_gib())}GiB"
            else:
                max_memory = None
            # offload_folder is added for consistency with other MoE integration tests. For this model,
            # GPU + CPU already holds the full model so disk offloading won't actually be triggered.
            cls.offload_dir = tempfile.TemporaryDirectory()
            cls.model = FlexOlmoForCausalLM.from_pretrained(
                cls.model_id,
                device_map="auto",
                max_memory=max_memory,
                torch_dtype=torch.bfloat16,
                offload_folder=cls.offload_dir.name,
            )
        return cls.model

    @classmethod
    def tearDownClass(cls):
        if cls.offload_dir is not None:
            cls.offload_dir.cleanup()
        super().tearDownClass()

    @slow
    def test_model_7b_logits(self):
        input_ids = [[1, 306, 4658, 278, 6593, 310, 2834, 338]]
        model = self.get_model()
        out = model(torch.tensor(input_ids, device=model.device)).logits.float()
        # Expected mean on dim = -1
        expectations = Expectations(
            {
                ("cuda", 8): [[-5.4104, -5.3699, -2.3821, -2.1202, -5.9779, -5.4052, -5.4425, -5.8169]],
                ("xpu", 5): [[-5.4119, -5.4206, -2.3933, -2.1692, -6.0106, -5.4028, -5.4332, -5.8401]],
                ("tpu", None): [[-5.4104, -5.3699, -2.3821, -2.1202, -5.9779, -5.4052, -5.4425, -5.8169]],
            }
        )
        EXPECTED_MEAN = torch.tensor(expectations.get_expectation(), device=torch_device)
        torch.testing.assert_close(out.mean(-1), EXPECTED_MEAN, rtol=1e-2, atol=1e-2)
        # slicing logits[0, 0, 0:30]
        expectations = Expectations(
            {
                ("cuda", 8): [ 0.5234, -3.6094, -7.2500, -5.0000, -5.8750, -5.2813, -4.2813, -4.6563, -3.4219, -4.6563, -6.5625, -3.1406, -6.0625, -2.1094, -6.4688, -0.5078,  1.2422,  0.7344, -0.1953, -0.4160, -0.6992, -0.9609, -0.9688, -1.3359, -1.2656, -4.5625, -2.4375, -5.5938,  0.7734, -4.5625],
                ("xpu", 5): [0.53125, -3.625, -7.28125, -5.03125, -5.9375, -5.34375, -4.25, -4.6875, -3.4375, -4.65625, -6.59375, -3.140625, -6.09375, -2.09375, -6.5, -0.53125, 1.2578125, 0.7421875, -0.1953125, -0.421875, -0.703125, -0.97265625, -0.9765625, -1.34375, -1.25, -4.5625, -2.453125, -5.625, 0.7578125, -4.625],
                ("tpu", None): [0.5195, -3.6719, -7.3125, -5.0625, -5.9375, -5.3750, -4.3125, -4.7188, -3.4375, -4.6875, -6.6250, -3.1562, -6.1250, -2.1094, -6.5312, -0.5312, 1.2578, 0.7422, -0.1914, -0.4082, -0.6875, -0.9531, -0.9648, -1.3281, -1.2578, -4.5938, -2.4531, -5.6250, 0.7422, -4.6250],
            }
        )  # fmt: skip
        EXPECTED_SLICE = torch.tensor(expectations.get_expectation(), device=torch_device)
        torch.testing.assert_close(out[0, 0, :30], EXPECTED_SLICE, rtol=1e-2, atol=1e-2)

    @slow
    def test_model_7b_greedy_generation(self):
        EXPECTED_TEXT_COMPLETION = """Simply put, the theory of relativity states that 1) the laws of physics are the same in all inertial frames of reference, and 2) the speed of light is constant in all inertial frames of reference. The first statement is called the principle of relativity, and the second is called the constancy of the speed of light. The first statement is"""
        prompt = "Simply put, the theory of relativity states that "
        tokenizer = AutoTokenizer.from_pretrained("allenai/dolma2-tokenizer", device_map="auto")
        model = self.get_model()
        input_ids = tokenizer.encode(prompt, return_tensors="pt").to(model.device)

        # greedy generation outputs
        generated_ids = model.generate(input_ids, max_new_tokens=64, top_p=None, temperature=1, do_sample=False)
        text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
        self.assertEqual(EXPECTED_TEXT_COMPLETION, text)
