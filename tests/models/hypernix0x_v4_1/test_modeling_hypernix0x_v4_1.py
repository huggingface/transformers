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
"""Testing suite for the PyTorch HyperNix0xV4.1 model."""

from transformers import is_torch_available
from transformers.testing_utils import require_torch, torch_device


if is_torch_available():
    import torch

    from transformers import HyperNix0xV41Config, HyperNix0xV41ForCausalLM, HyperNix0xV41Model


from ...causal_lm_tester import CausalLMModelTester

# The module, not its classes: a class imported here would be collected and run here too.
from ..hypernix0x_v4 import test_modeling_hypernix0x_v4 as v4_tests


class HyperNix0xV41ModelTester(v4_tests.HyperNix0xV4ModelTester, CausalLMModelTester):
    if is_torch_available():
        config_class = HyperNix0xV41Config
        base_model_class = HyperNix0xV41Model
        causal_lm_class = HyperNix0xV41ForCausalLM

    def __init__(self, parent, chunk_size=2, num_slots=4, **kwargs):
        # Two layers, both in the core: Gated DeltaNet-2, then Tidepool with its Keel state. One pass by default, so
        # the common tests see one hidden state per layer; up to two with `loops=2`. V4's tests cover sliding-window
        # attention.
        super().__init__(parent, **kwargs)
        self.tidepool_layers = [1]
        self.num_prelude_layers = 0
        self.num_coda_layers = 0
        self.num_loops = 1
        self.max_loops = 2
        self.chunk_size = chunk_size
        self.num_slots = num_slots


@require_torch
class HyperNix0xV41ModelTest(v4_tests.HyperNix0xV4ModelTest):
    model_tester_class = HyperNix0xV41ModelTester

    def test_layer_layout_and_engram_placement(self):
        config = HyperNix0xV41Config(
            vocab_size=50, hidden_size=32, num_hidden_layers=8, linear_num_heads=2, num_attention_heads=4,
            num_key_value_heads=2, ngram_heads=2, ngram_table_size=31,
        )  # fmt: skip
        model = HyperNix0xV41Model(config)
        kinds = [layer.layer_type for layer in model.layers]
        self.assertEqual(
            kinds[:4], ["linear_attention", "sliding_attention", "linear_attention", "tidepool_attention"]
        )
        self.assertEqual([i for i, layer in enumerate(model.layers) if layer.keel is not None], [3, 7])
        self.assertEqual((config.num_prelude_layers, config.num_core_layers, config.num_coda_layers), (2, 4, 2))
        self.assertEqual(config.effective_depth(), 12)

    def test_loops_change_the_output_and_are_bounded(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        model = HyperNix0xV41ForCausalLM(config).to(torch_device).eval()
        with torch.no_grad():
            model.model.loop_embed.weight.normal_(0, 0.5)
            one, two = model(inputs["input_ids"], loops=1).logits, model(inputs["input_ids"], loops=2).logits
        self.assertFalse(torch.allclose(one, two))
        with self.assertRaisesRegex(ValueError, "loops must be between"):
            model(inputs["input_ids"], loops=config.max_loops + 1)

    def test_tidepool_layers_must_be_attention_layers(self):
        with self.assertRaises(Exception):
            HyperNix0xV41Config(num_hidden_layers=4, tidepool_layers=[0])
