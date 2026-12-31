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
"""Testing suite for the PyTorch HyperNix0xV3 model."""

import unittest

from parameterized import parameterized

from transformers import is_torch_available
from transformers.testing_utils import cleanup, require_torch, slow, torch_device


if is_torch_available():
    import torch

    from transformers import AutoTokenizer, HyperNix0xV3Config, HyperNix0xV3ForCausalLM, HyperNix0xV3Model


from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester


class HyperNix0xV3ModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = HyperNix0xV3Model
        causal_lm_class = HyperNix0xV3ForCausalLM

    def __init__(self, parent, window_size=4, chunk_size=2, num_slots=4, slot_dim=16, **kwargs):
        # Padded batches are refused (chunk summaries would pool padding), so inputs are never padded.
        super().__init__(parent, use_input_mask=False, **kwargs)
        self.window_size = window_size
        self.chunk_size = chunk_size
        self.num_slots = num_slots
        self.slot_dim = slot_dim

    def prepare_config_and_inputs_for_common(self):
        config, inputs = super().prepare_config_and_inputs_for_common()
        if inputs.get("attention_mask") is None:
            inputs.pop("attention_mask", None)
        return config, inputs


@require_torch
class HyperNix0xV3ModelTest(CausalLMModelTest, unittest.TestCase):
    model_tester_class = HyperNix0xV3ModelTester
    # Tidepool mixes exact-window and chunk-summary scores in one softmax; there is no attention matrix to return.
    has_attentions = False

    def is_pipeline_test_to_skip(self, *args):
        return True

    def test_reverse_loading_mapping(self, check_keys_were_modified=True):
        # HyperNix checkpoints have no base model prefix, so the names of the base model alone are not all mapped back
        super().test_reverse_loading_mapping(check_keys_were_modified, skip_base_model=True)

    @parameterized.expand([("random",), ("same",)])
    @unittest.skip("HyperNix0xV3 keeps no KV cache, and assisted decoding needs one")
    def test_assisted_decoding_matches_greedy_search(self, assistant_type):
        pass

    @unittest.skip("HyperNix0xV3 keeps no KV cache, and assisted decoding needs one")
    def test_assisted_decoding_sample(self):
        pass

    @unittest.skip("HyperNix0xV3 refuses padded batches: its chunk summaries would pool padding")
    def test_left_padding_compatibility(self):
        pass

    @unittest.skip("HyperNix0xV3 refuses padded batches, and this test needs left padding")
    def test_generate_with_and_without_position_ids(self):
        pass

    def prepare_config_and_inputs_for_generate(self, *args, **kwargs):
        config, inputs = super().prepare_config_and_inputs_for_generate(*args, **kwargs)
        if inputs.get("attention_mask") is not None:  # never padded: see test_padded_batches_are_refused
            inputs["attention_mask"] = torch.ones_like(inputs["attention_mask"])
        elif "attention_mask" in inputs:
            del inputs["attention_mask"]
        if config.pad_token_id is not None and inputs.get("input_ids") is not None:
            # `generate` would read a pad token in the prompt as padding.
            ids = inputs["input_ids"]
            inputs["input_ids"] = ids.masked_fill(
                ids == config.pad_token_id, (config.pad_token_id + 1) % config.vocab_size
            )
        return config, inputs

    def test_padded_batches_are_refused(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        model = HyperNix0xV3Model(config).to(torch_device).eval()
        mask = torch.ones_like(inputs["input_ids"])
        mask[0, 0] = 0
        with self.assertRaisesRegex(ValueError, "padded"):
            model(inputs["input_ids"], attention_mask=mask)

    def test_summaries_reach_beyond_the_window(self):
        """A token before the window changes later outputs only through its chunk's summary."""
        config = HyperNix0xV3Config(
            vocab_size=50,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            window_size=4,
            chunk_size=2,
            num_slots=2,
            slot_dim=16,
        )
        model = HyperNix0xV3ForCausalLM(config).to(torch_device).eval()
        with torch.no_grad():
            model.model.layers[0].keel_gate.zero_()  # isolate Tidepool
            ids = torch.randint(0, 50, (1, 12), device=torch_device)
            other = ids.clone()
            other[0, 0] = (ids[0, 0] + 1) % 50
            a, b = model(ids).logits, model(other).logits
        # Positions 1..4 still see token 0 in their window; position 5 does not, and position 6 (whose window
        # starts at 3) is the first to see chunk 0 (tokens 0-1) as a summary.
        self.assertFalse(torch.allclose(a[0, 6], b[0, 6]))


@require_torch
class HyperNix0xV3IntegrationTest(unittest.TestCase):
    checkpoint = "ray0rf1re/hyperNix.4-nano-hf"

    def tearDown(self):
        cleanup(torch_device, gc_collect=True)

    @slow
    def test_logits(self):
        tokenizer = AutoTokenizer.from_pretrained(self.checkpoint)
        model = HyperNix0xV3ForCausalLM.from_pretrained(self.checkpoint, dtype=torch.float32).to(torch_device).eval()
        input_ids = tokenizer("The tide pool is full of small creatures that", return_tensors="pt").input_ids.to(
            torch_device
        )
        self.assertEqual(input_ids[0].tolist(), [491, 259, 490, 8168, 318, 2247, 288, 1173, 1528, 881, 339])
        with torch.no_grad():
            logits = model(input_ids).logits.float().cpu()
        # The same values as HyperNix's own implementation
        expected_slice = torch.tensor([-1.1133, -3.3731, -6.0433, 0.0428, 2.6635, -2.8612, -6.2169, -5.9892])
        torch.testing.assert_close(logits[0, -1, :8], expected_slice, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(logits.mean(), torch.tensor(-1.7528), rtol=1e-4, atol=1e-4)

    @slow
    def test_greedy_generation(self):
        tokenizer = AutoTokenizer.from_pretrained(self.checkpoint)
        model = HyperNix0xV3ForCausalLM.from_pretrained(self.checkpoint, dtype=torch.float32).to(torch_device).eval()
        input_ids = tokenizer("The tide pool is full of small creatures that", return_tensors="pt").input_ids.to(
            torch_device
        )
        generated = model.generate(input_ids, max_new_tokens=20, do_sample=False)
        self.assertEqual(
            tokenizer.decode(generated[0], skip_special_tokens=True),
            "The tide pool is full of small creatures that are not just about the way we can use it, but also the way"
            " we can use it.",
        )
