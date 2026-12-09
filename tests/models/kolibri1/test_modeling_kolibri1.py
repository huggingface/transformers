# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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
"""Testing suite for the PyTorch Kolibri1 model."""

import tempfile
import unittest

from transformers import AutoModelForCausalLM, is_torch_available
from transformers.testing_utils import require_torch

from ..bienenelfe1 import test_modeling_bienenelfe1


if is_torch_available():
    import torch

    from transformers import Bienenelfe1ForCausalLM, Kolibri1Config, Kolibri1ForCausalLM, Kolibri1Model


class Kolibri1ModelTester(test_modeling_bienenelfe1.Bienenelfe1ModelTester):
    # Set explicitly, or `CausalLMModelTester` keeps the classes it inferred for the Bienenelfe tester
    if is_torch_available():
        base_model_class = Kolibri1Model
        config_class = Kolibri1Config
        causal_lm_class = Kolibri1ForCausalLM


@require_torch
class Kolibri1ModelTest(unittest.TestCase):
    # Kolibri 1 only renames the model type of Bienenelfe 1, whose tests cover the shared code
    def test_load_and_save_keep_kolibri_names(self):
        # Like the published checkpoints: weights in the Hub format of Bienenelfe 1, Kolibri names in `config.json`
        config = Kolibri1ModelTester(self).get_config()
        config.architectures = ["Kolibri1ForCausalLM"]
        bienenelfe = Bienenelfe1ForCausalLM(test_modeling_bienenelfe1.Bienenelfe1ModelTester(self).get_config())
        # Away from the init values (e.g. norm weights of one), so that a weight that fails to load is noticed
        with torch.no_grad():
            for tensor in bienenelfe.state_dict().values():
                tensor.normal_()

        with tempfile.TemporaryDirectory() as published_dir, tempfile.TemporaryDirectory() as resaved_dir:
            bienenelfe.save_pretrained(published_dir)
            config.save_pretrained(published_dir)
            kolibri = AutoModelForCausalLM.from_pretrained(published_dir)
            kolibri.save_pretrained(resaved_dir)
            resaved_config = Kolibri1Config.from_pretrained(resaved_dir)

        self.assertIsInstance(kolibri, Kolibri1ForCausalLM)
        expected = bienenelfe.state_dict()
        actual = kolibri.state_dict()
        self.assertEqual(actual.keys(), expected.keys())
        for name, tensor in expected.items():
            torch.testing.assert_close(actual[name], tensor, rtol=0, atol=0, msg=name)
        self.assertEqual(resaved_config.model_type, "kolibri1")
        self.assertEqual(resaved_config.architectures, ["Kolibri1ForCausalLM"])
