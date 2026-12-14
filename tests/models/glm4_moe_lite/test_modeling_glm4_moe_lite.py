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
"""Testing suite for the PyTorch GLM-4-MoE-Lite model."""

import tempfile
import unittest

import pytest
import torch

from transformers import is_torch_available
from transformers.testing_utils import (
    backend_device_count,
    get_cpu_ram_total_gib,
    require_torch,
    require_torch_accelerator,
    slow,
    torch_device,
)

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester
from ...test_memory_cleanup_mixin import MemoryCleanupMixin
from ...unittest_compat import UnittestCompatMixin


if is_torch_available():
    from transformers import AutoTokenizer, Glm4MoeLiteForCausalLM, Glm4MoeLiteModel


class Glm4MoeLiteModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = Glm4MoeLiteModel

    small_config_overrides = {
        "n_routed_experts": 8,
        "kv_lora_rank": 32,
        "q_lora_rank": 16,
        "qk_nope_head_dim": 64,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
    }


@require_torch
class Glm4MoeModelTest(CausalLMModelTest, UnittestCompatMixin):
    model_tester_class = Glm4MoeLiteModelTester
    model_split_percents = [0.5, 0.7, 0.8]

    @unittest.skip("MoE topk routing is too sensitive to Float8 quantization numerical noise")
    def test_tp_generation_quantized(self):
        pass


@require_torch_accelerator
@slow
class Glm4MoeIntegrationTest(MemoryCleanupMixin, unittest.TestCase):
    model_id = "zai-org/GLM-4.7-Flash"

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        # Assigned here rather than in the class body: `MemoryCleanupMixin` snapshots the class body and
        # protects it from teardown, so a checkpoint parked on a class-body `model` is never released.
        cls.model = None
        cls.offload_dir = None

    @staticmethod
    def get_max_memory():
        # The checkpoint is 31.2 GB of bfloat16 weights (~29.1 GiB), more than one CI accelerator holds, so it
        # has to be spread with `device_map="auto"`. The 70% per-GPU cap leaves room for the MergeModulelist
        # buffer that fuses the per-expert shards while loading.
        n = backend_device_count(torch_device)
        if n > 0 and torch_device != "cpu":
            torch_accel = getattr(torch, torch_device)
            per_device = int(min(torch_accel.get_device_properties(i).total_memory for i in range(n)) * 0.70 / 1024**3)
            max_memory = dict.fromkeys(range(n), f"{per_device}GiB")
            max_memory["cpu"] = f"{int(get_cpu_ram_total_gib() * 0.9)}GiB"
        else:
            max_memory = None
        return max_memory

    @classmethod
    def get_model(cls):
        if cls.model is None:
            cls.offload_dir = tempfile.TemporaryDirectory()
            cls.model = Glm4MoeLiteForCausalLM.from_pretrained(
                cls.model_id,
                dtype=torch.bfloat16,
                device_map="auto",
                max_memory=cls.get_max_memory(),
                offload_folder=cls.offload_dir.name,
            )
        return cls.model

    @classmethod
    def tearDownClass(cls):
        if cls.offload_dir is not None:
            cls.offload_dir.cleanup()
        super().tearDownClass()

    @slow
    @require_torch_accelerator
    @pytest.mark.torch_compile_test
    def test_compile_static_cache(self):
        NUM_TOKENS_TO_GENERATE = 40
        EXPECTED_TEXT_COMPLETION = [
            'hello, world!\'\'\')\nprint(\'hello, world!\')\nprint("hello, world!")\nprint("hello, world!")\nprint("hello, world!")\nprint("hello, world!")\nprint("hello, world!")\n',
            "tell me the story of the first Thanksgiving. commonly known as the Pilgrims, arrived in the autumn of 1620. They were seeking religious freedom and a new life in the Plymouth Colony. Their first",
        ]

        prompts = ["[gMASK]<sop>hello", "[gMASK]<sop>tell me"]
        tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        model = self.get_model()
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)

        # Dynamic Cache
        generated_ids = model.generate(**inputs, max_new_tokens=NUM_TOKENS_TO_GENERATE, do_sample=False)
        dynamic_text = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        self.assertEqual(EXPECTED_TEXT_COMPLETION, dynamic_text)

        # Static Cache
        generated_ids = model.generate(
            **inputs, max_new_tokens=NUM_TOKENS_TO_GENERATE, do_sample=False, cache_implementation="static"
        )
        static_text = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        self.assertEqual(EXPECTED_TEXT_COMPLETION, static_text)
