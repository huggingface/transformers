# Copyright 2026 The HyperNix Authors and The HuggingFace Inc. team. All rights reserved.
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
"""Testing suite for the PyTorch HyperNix0xV2 model."""

import unittest

from transformers import is_torch_available
from transformers.testing_utils import require_torch


if is_torch_available():
    from transformers import HyperNix0xV2Config, HyperNix0xV2Model


from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester


class HyperNix0xV2ModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = HyperNix0xV2Model


@require_torch
class HyperNix0xV2ModelTest(CausalLMModelTest, unittest.TestCase):
    model_tester_class = HyperNix0xV2ModelTester

    def is_pipeline_test_to_skip(
        self,
        pipeline_test_case_name,
        config_class,
        model_architecture,
        tokenizer_name,
        image_processor_name,
        feature_extractor_name,
        processor_name,
    ):
        return True

    def test_odd_layers_use_the_sliding_window(self):
        config = HyperNix0xV2Config(num_hidden_layers=4, sliding_window=16)
        self.assertEqual(
            config.layer_types, ["full_attention", "sliding_attention", "full_attention", "sliding_attention"]
        )
        self.assertEqual(
            HyperNix0xV2Config(num_hidden_layers=2, sliding_window=None).layer_types, ["full_attention"] * 2
        )
