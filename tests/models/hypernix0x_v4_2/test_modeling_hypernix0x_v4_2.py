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
"""Testing suite for the PyTorch HyperNix0xV4.2 model."""

from transformers import is_torch_available
from transformers.testing_utils import require_torch, torch_device


if is_torch_available():
    import torch

    from transformers import HyperNix0xV42Config, HyperNix0xV42ForCausalLM, HyperNix0xV42Model


from ...causal_lm_tester import CausalLMModelTester

# The module, not its classes: a class imported here would be collected and run here too.
from ..hypernix0x_v4_1 import test_modeling_hypernix0x_v4_1 as v41_tests


class HyperNix0xV42ModelTester(v41_tests.HyperNix0xV41ModelTester, CausalLMModelTester):
    if is_torch_available():
        config_class = HyperNix0xV42Config
        base_model_class = HyperNix0xV42Model
        causal_lm_class = HyperNix0xV42ForCausalLM

    def __init__(self, parent, canon_kernel=3, **kwargs):
        # Two core layers: Gated DeltaNet-2, then sliding-window attention with V4.2's changes (V4.1's tests cover
        # Tidepool). Every switch is on.
        super().__init__(parent, **kwargs)
        self.tidepool_layers = []
        self.canon_kernel = canon_kernel


@require_torch
class HyperNix0xV42ModelTest(v41_tests.HyperNix0xV41ModelTest):
    model_tester_class = HyperNix0xV42ModelTester
    # The first sliding-window layer stores its values for the later ones and never mixes them itself, so with one pass
    # its `v_mix` gets no gradient. HyperNix keeps the parameter (checkpoints carry it); it is used when that layer runs
    # again in a later pass of the core.
    test_all_params_have_gradient = False

    def test_layer_layout_and_engram_placement(self):
        config = HyperNix0xV42Config(
            vocab_size=50, hidden_size=32, num_hidden_layers=8, linear_num_heads=2, num_attention_heads=4,
            num_key_value_heads=2, ngram_heads=2, ngram_table_size=31,
        )  # fmt: skip
        model = HyperNix0xV42Model(config)
        self.assertEqual([i for i, layer in enumerate(model.layers) if layer.keel is not None], [3, 7])
        self.assertEqual([round(layer.scale, 4) for layer in model.layers[:3]], [1.0, 0.7071, 0.5774])
        swa = model.layers[1].mixer
        self.assertIsNotNone(swa.q_norm)
        self.assertIsNotNone(swa.gate_proj)
        self.assertIsNotNone(swa.v_mix)

    def test_every_change_can_be_switched_off(self):
        config = HyperNix0xV42Config(
            vocab_size=50, hidden_size=32, num_hidden_layers=4, linear_num_heads=2, num_attention_heads=4,
            num_key_value_heads=2, ngram_heads=2, ngram_table_size=31, value_residual=False, attn_gate=False,
            qk_norm=False, canon_kernel=0, ln_scaling=False,
        )  # fmt: skip
        model = HyperNix0xV42Model(config)
        swa = model.layers[1].mixer
        self.assertTrue(swa.q_norm is None and swa.gate_proj is None and swa.v_mix is None)
        self.assertTrue(all(layer.canon_a is None and layer.scale == 1.0 for layer in model.layers))

    def test_a_new_model_starts_with_canon_at_zero_and_the_gates_open_halfway(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        model = HyperNix0xV42Model(config)
        for layer in model.layers:
            self.assertEqual(int(torch.count_nonzero(layer.canon_a.conv.weight)), 0)
        swa = model.layers[1].mixer
        self.assertEqual(int(torch.count_nonzero(swa.gate_proj.bias)), 0)
        self.assertEqual(float(swa.v_mix), 0.0)

    def test_the_value_residual_reaches_the_later_attention_layers(self):
        config = HyperNix0xV42Config(
            vocab_size=50, hidden_size=32, num_hidden_layers=4, linear_num_heads=2, num_attention_heads=4,
            num_key_value_heads=2, ngram_heads=2, ngram_table_size=31, tidepool_layers=[], num_prelude_layers=0,
            num_coda_layers=0,
        )  # fmt: skip
        model = HyperNix0xV42ForCausalLM(config).to(torch_device).eval()
        ids = torch.randint(1, 50, (1, 9), device=torch_device)
        with torch.no_grad():
            before = model(ids).logits
            model.model.layers[3].mixer.v_mix.fill_(30.0)  # the share of its own values -> 1: no mixing
            after = model(ids).logits
        self.assertFalse(torch.allclose(before, after))
