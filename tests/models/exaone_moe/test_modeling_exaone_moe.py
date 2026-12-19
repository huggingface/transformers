# Copyright 2026 The LG AI Research and The HuggingFace Inc. team. All rights reserved.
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
"""Testing suite for the PyTorch EXAONE MoE model."""

import unittest

from pytest import mark

from transformers import (
    AutoTokenizer,
    is_torch_available,
)
from transformers.testing_utils import (
    Expectations,
    require_flash_attn,
    require_torch,
    slow,
)

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester
from ...test_memory_cleanup_mixin import MemoryCleanupMixin
from ...unittest_compat import UnittestCompatMixin


if is_torch_available():
    import torch

    from transformers import (
        ExaoneMoeForCausalLM,
        ExaoneMoeModel,
    )


class ExaoneMoeModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = ExaoneMoeModel


@require_torch
class ExaoneMoeModelTest(CausalLMModelTest, UnittestCompatMixin):
    model_tester_class = ExaoneMoeModelTester
    model_split_percents = [0.5, 0.8, 0.9]

    @unittest.skip("ExaoneMoe TP + quantized generation test needs fixing")
    def test_tp_generation_quantized(self):
        pass


@slow
@require_torch
class ExaoneMoeIntegrationTest(MemoryCleanupMixin, unittest.TestCase):
    TEST_MODEL_ID = "hf-internal-testing/EXAONE-MoE-Dummy-7B-A1B"

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        # Dropped again by the mixin's `tearDownClass`.
        cls.model = None

    @classmethod
    def get_model(cls):
        if cls.model is None:
            cls.model = ExaoneMoeForCausalLM.from_pretrained(
                cls.TEST_MODEL_ID,
                device_map="auto",
                experts_implementation="eager",
            )

        return cls.model

    def test_model_logits(self):
        input_ids = [405, 7584, 36608, 892, 95714, 2907, 1492, 758, 373, 582]
        model = self.get_model()
        input_ids = torch.tensor([input_ids]).to(model.device)
        with torch.no_grad():
            out = model(input_ids).logits.float().cpu()

        # fmt: off
        EXPECTED_MEAN = Expectations(
            {
                ("xpu", 5): torch.tensor(
                    [[-2.2315, -3.0607, -3.0840, -3.2559, -3.1974, -3.3996, -3.1582, -3.2548, -3.8877, -0.6911]]
                ),
                ("cuda", None): torch.tensor(
                    [[-2.2491, -3.0824, -3.2191, -3.2712, -3.1991, -3.4087, -3.1384, -3.2601, -3.8869, -0.6940]]
                ),
                ("tpu", None): torch.tensor(
                    [[-2.2491, -3.0824, -3.2191, -3.2712, -3.1991, -3.4087, -3.1384, -3.2601, -3.8869, -0.6940]]
                ),
            }
        ).get_expectation()
        EXPECTED_SLICE = Expectations(
            {
                ("xpu", 5): torch.tensor(
                    [-2.3750, -3.0156, 2.6875, -3.0000, 0.5078, -1.4141, -1.8516, -2.6719, -1.7578, -2.0781]
                ),
                ("cuda", None): torch.tensor(
                    [-2.3906, -3.0469, 2.6875, -3.0156, 0.4941, -1.4219, -1.8672, -2.6719, -1.7656, -2.0938]
                ),
                ("tpu", None): torch.tensor([-2.3906, -3.0625, 2.7812, -3.0312, 0.5234, -1.4219, -1.8906, -2.6875, -1.7656, -2.0938]),
            }
        ).get_expectation()
        # fmt: on
        torch.testing.assert_close(out.mean(-1), EXPECTED_MEAN, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(out[0, 0, :10], EXPECTED_SLICE, atol=1e-4, rtol=1e-4)

    def test_model_generation_sdpa(self):
        EXPECTED_TEXT = "The deep learning is 100% accurate.\n\nThe 100% accurate is 100%"
        prompt = "The deep learning is "
        tokenizer = AutoTokenizer.from_pretrained(self.TEST_MODEL_ID)
        model = self.get_model()

        input_ids = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            generated_ids = model.generate(**input_ids, max_new_tokens=20, do_sample=False)
        text = tokenizer.decode(generated_ids[0], skip_special_tokens=False)
        self.assertEqual(EXPECTED_TEXT, text)

    @require_flash_attn
    @mark.flash_attn_test
    def test_model_generation_beyond_sliding_window_flash(self):
        EXPECTED_OUTPUT_TOKEN_IDS = [373, 686, 373, 115708, 373, 885]
        input_ids = [72861, 2711] + [21605, 2711] * 2048
        model = self.get_model()
        model.set_attn_implementation("flash_attention_2")
        input_ids = torch.tensor([input_ids]).to(model.device)

        with torch.no_grad():
            generated_ids = model.generate(input_ids, max_new_tokens=6, do_sample=False)
        self.assertEqual(EXPECTED_OUTPUT_TOKEN_IDS, generated_ids[0][-6:].tolist())


@slow
@require_torch
class ExaoneMoe2IntegrationTest(MemoryCleanupMixin, unittest.TestCase):
    # Random weights in the K-EXAONE 2.0 layout, in float32 as bfloat16 results are not reproducible with them
    TEST_MODEL_ID = "hf-internal-testing/K-EXAONE-2.0-Dummy"

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        # Dropped again by the mixin's `tearDownClass`.
        cls.model = None

    @classmethod
    def get_model(cls):
        if cls.model is None:
            cls.model = ExaoneMoeForCausalLM.from_pretrained(
                cls.TEST_MODEL_ID,
                dtype=torch.float32,
                device_map="auto",
                experts_implementation="eager",
            )

        return cls.model

    def test_model_logits(self):
        input_ids = [405, 7584, 36608, 892, 95714, 2907, 1492, 758, 373, 582]
        model = self.get_model()
        input_ids = torch.tensor([input_ids]).to(model.device)
        with torch.no_grad():
            out = model(input_ids).logits.float().cpu()

        # fmt: off
        EXPECTED_MEAN = Expectations(
            {
                ("cuda", None): torch.tensor(
                    [[-1.5456e-03, -5.6039e-04, -9.3315e-04, -6.5834e-04, 2.9704e-04, 7.5888e-05, -6.3255e-04, -1.0241e-03, 2.4511e-04, -5.8978e-04]]
                ),
            }
        ).get_expectation()
        EXPECTED_SLICE = Expectations(
            {
                ("cuda", None): torch.tensor(
                    [-0.5177, -0.1324, 0.0595, 0.5477, -0.3705, 0.6100, 0.4611, 0.7178, -0.9022, 1.2788]
                ),
            }
        ).get_expectation()
        # fmt: on
        torch.testing.assert_close(out.mean(-1), EXPECTED_MEAN, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(out[0, 0, :10], EXPECTED_SLICE, atol=1e-4, rtol=1e-4)

    def test_model_generation_beyond_sliding_windows(self):
        # fmt: off
        EXPECTED_OUTPUT_TOKEN_IDS = [101213, 122106, 93758, 117458, 95695, 11221, 106550, 142993, 140164, 136270, 89109, 46276, 80789, 124912, 8038, 105368]
        # fmt: on
        # Longer than every sliding window
        input_ids = [72861, 2711] + [21605, 2711] * 2048
        model = self.get_model()
        input_ids = torch.tensor([input_ids]).to(model.device)

        with torch.no_grad():
            generated_ids = model.generate(input_ids, max_new_tokens=16, do_sample=False)
        self.assertEqual(EXPECTED_OUTPUT_TOKEN_IDS, generated_ids[0][-16:].tolist())

    def test_static_cache_beyond_sliding_windows(self):
        # Static caches size each sliding layer by its own window
        input_ids = [72861, 2711] + [21605, 2711] * 2048
        model = self.get_model()
        input_ids = torch.tensor([input_ids]).to(model.device)

        with torch.no_grad():
            dynamic = model.generate(input_ids, max_new_tokens=16, do_sample=False)
            static = model.generate(input_ids, max_new_tokens=16, do_sample=False, cache_implementation="static")
        self.assertEqual(dynamic.tolist(), static.tolist())
