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
"""Testing suite for the PyTorch HyperNix0xV33 model."""

import unittest

from parameterized import parameterized

from transformers import is_torch_available
from transformers.testing_utils import cleanup, require_torch, slow, torch_device


if is_torch_available():
    import torch

    from transformers import (
        AutoTokenizer,
        HyperNix0xV3ForCausalLM,
        HyperNix0xV33Cache,
        HyperNix0xV33Config,
        HyperNix0xV33ForCausalLM,
        HyperNix0xV33Model,
    )


from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester


class HyperNix0xV33ModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = HyperNix0xV33Model
        causal_lm_class = HyperNix0xV33ForCausalLM

    def __init__(self, parent, window_size=4, chunk_size=2, num_slots=4, slot_dim=16, **kwargs):
        # Padded batches are refused (chunk summaries would pool padding), so inputs are never padded.
        # Depth 2: one core layer, looped twice (shared weights). The tool layer has its own tests below.
        super().__init__(parent, use_input_mask=False, num_hidden_layers=2, **kwargs)
        self.num_prelude_layers = 0
        self.num_core_layers = 1
        self.num_loops = 2
        self.num_coda_layers = 0
        self.tool_layer = False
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
class HyperNix0xV33ModelTest(CausalLMModelTest, unittest.TestCase):
    model_tester_class = HyperNix0xV33ModelTester
    # Tidepool mixes exact-window and chunk-summary scores in one softmax; there is no attention matrix to return.
    has_attentions = False

    def is_pipeline_test_to_skip(self, *args):
        return True

    def test_cached_decode_matches_cacheless(self):
        # The compact cache keeps old keys and values at `kv_bits` (3 by default), which is approximate by design.
        # Lossless (`kv_bits=0`), it must decode exactly what recomputing the sequence does, for any input.
        self.model_tester.kv_bits = 0.0
        try:
            super().test_cached_decode_matches_cacheless()
        finally:
            del self.model_tester.kv_bits

    def test_reverse_loading_mapping(self, check_keys_were_modified=True):
        # HyperNix checkpoints have no base model prefix, so the names of the base model alone are not all mapped back.
        # Every renaming must match a key: build each part (prelude, coda, tool layer) the tiny default leaves out.
        self.model_tester.num_prelude_layers = 1
        self.model_tester.num_coda_layers = 1
        self.model_tester.tool_layer = True
        super().test_reverse_loading_mapping(check_keys_were_modified, skip_base_model=True)

    @parameterized.expand([("random",), ("same",)])
    @unittest.skip(
        "HyperNix0xV33Cache compresses what it stores and cannot be cropped back, which assisted decoding needs"
    )
    def test_assisted_decoding_matches_greedy_search(self, assistant_type):
        pass

    @unittest.skip(
        "HyperNix0xV33Cache compresses what it stores and cannot be cropped back, which assisted decoding needs"
    )
    def test_assisted_decoding_sample(self):
        pass

    @unittest.skip(
        "HyperNix0xV33Cache compresses what it stores and cannot be cropped back, which prompt lookup "
        "(assisted decoding) needs"
    )
    def test_prompt_lookup_decoding_matches_greedy_search(self):
        pass

    @unittest.skip("HyperNix0xV33 refuses padded batches: its chunk summaries would pool padding")
    def test_left_padding_compatibility(self):
        pass

    @unittest.skip("HyperNix0xV33 refuses padded batches, and this test needs left padding")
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

    def _check_cache_for_generate(self, batch_size, cache, seq_length, config):
        # Not per-layer key/value tensors: a compact window and summaries per layer and per pass of the loop.
        self.assertIsInstance(cache, HyperNix0xV33Cache)
        self.assertEqual(cache.get_seq_length(), seq_length)
        self.assertEqual(len(cache.layer_caches), config.num_hidden_layers)
        for layer_cache in cache.layer_caches.values():
            self.assertEqual(layer_cache.end, seq_length)
            self.assertLessEqual(layer_cache.window_len(), config.window_size - 1)
            self.assertEqual(layer_cache.key_new.shape[0], batch_size)

    @unittest.skip("HyperNix0xV33Cache holds compact windows and summaries, not per-layer key/value tensors")
    def test_cache_format(self):
        pass

    def test_cache_decodes_like_the_full_pass_when_lossless(self):
        config = HyperNix0xV33Config(
            vocab_size=60,
            hidden_size=32,
            num_attention_heads=4,
            num_key_value_heads=2,
            window_size=5,
            chunk_size=3,
            num_slots=2,
            slot_dim=16,
            num_prelude_layers=1,
            num_core_layers=1,
            num_loops=2,
            num_coda_layers=1,
            kv_bits=0,
        )
        model = HyperNix0xV33ForCausalLM(config).to(torch_device).eval()
        ids = torch.randint(0, 60, (2, 30), device=torch_device)
        with torch.no_grad():
            full = model(ids, use_cache=False).logits
            out = model(ids[:, :11], use_cache=True)
            steps = [out.logits] + [model(ids[:, i : i + 1], cache=out.cache).logits for i in range(11, 30)]
        torch.testing.assert_close(torch.cat(steps, 1), full, rtol=1e-4, atol=1e-5)
        self.assertEqual(out.cache.get_seq_length(), 30)

    def test_quantized_cache_is_small_and_close(self):
        config = HyperNix0xV33Config(
            vocab_size=60,
            hidden_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            window_size=16,
            chunk_size=4,
            num_slots=2,
            slot_dim=16,
            num_prelude_layers=1,
            num_core_layers=1,
            num_loops=1,
            num_coda_layers=0,
            tool_layer=False,
            kv_bits=3,
            kv_recent=2,
        )
        model = HyperNix0xV33ForCausalLM(config).to(torch_device).eval()
        ids = torch.randint(0, 60, (1, 80), device=torch_device)
        with torch.no_grad():
            full = model(ids, use_cache=False).logits.log_softmax(-1)
            out = model(ids[:, :40], use_cache=True)
            steps = [out.logits] + [model(ids[:, i : i + 1], cache=out.cache).logits for i in range(40, 80)]
        cached = torch.cat(steps, 1).log_softmax(-1)
        self.assertLess(float((full.exp() * (full - cached)).sum(-1).mean()), 0.01)
        self.assertGreater(out.cache.stats()["compression"], 2)

    def test_padded_batches_are_refused(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        model = HyperNix0xV33Model(config).to(torch_device).eval()
        mask = torch.ones_like(inputs["input_ids"])
        mask[0, 0] = 0
        with self.assertRaisesRegex(ValueError, "padded"):
            model(inputs["input_ids"], attention_mask=mask)

    def test_summaries_reach_beyond_the_window(self):
        """A token before the window changes later outputs only through its chunk's summary."""
        config = HyperNix0xV33Config(
            vocab_size=50,
            hidden_size=32,
            num_attention_heads=4,
            num_key_value_heads=2,
            window_size=4,
            chunk_size=2,
            num_slots=2,
            slot_dim=16,
            num_prelude_layers=1,
            num_core_layers=1,
            num_loops=1,
            num_coda_layers=0,
            tool_layer=False,
        )
        model = HyperNix0xV33ForCausalLM(config).to(torch_device).eval()
        with torch.no_grad():
            for module in model.modules():  # isolate Tidepool
                if hasattr(module, "keel_gate"):
                    module.keel_gate.zero_()
            ids = torch.randint(0, 50, (1, 12), device=torch_device)
            other = ids.clone()
            other[0, 0] = (ids[0, 0] + 1) % 50
            a, b = model(ids).logits, model(other).logits
        # Positions 1..4 still see token 0 in their window; position 5 does not, and position 6 (whose window
        # starts at 3) is the first to see chunk 0 (tokens 0-1) as a summary.
        self.assertFalse(torch.allclose(a[0, 6], b[0, 6]))


@require_torch
class HyperNix0xV33IntegrationTest(unittest.TestCase):
    # hyperNix.4-nano's trained V3 layers, re-laid out as HyperNix0xV33: it computes the same function as the V3 checkpoint
    checkpoint = "ray0rf1re/hyperNix.4-nano-v3-3-hf"
    v3_checkpoint = "ray0rf1re/hyperNix.4-nano-hf"

    def tearDown(self):
        cleanup(torch_device, gc_collect=True)

    @slow
    def test_logits_match_v3(self):
        tokenizer = AutoTokenizer.from_pretrained(self.checkpoint)
        input_ids = tokenizer("The tide pool is full of small creatures that", return_tensors="pt").input_ids.to(
            torch_device
        )
        model = HyperNix0xV33ForCausalLM.from_pretrained(self.checkpoint, dtype=torch.float32).to(torch_device).eval()
        v3 = HyperNix0xV3ForCausalLM.from_pretrained(self.v3_checkpoint, dtype=torch.float32).to(torch_device).eval()
        with torch.no_grad():
            logits, expected = model(input_ids).logits, v3(input_ids).logits
        torch.testing.assert_close(logits, expected, rtol=0, atol=2e-4)

    LONG_PROMPT = (
        "The tide pool is full of small creatures that live between the rocks. When the water goes out, crabs hide"
        " under the seaweed, snails cling to the stone, and small fish wait in the warm shallow pools for the sea to"
        " come back in the evening."
    )

    @slow
    def test_lossless_cache_generation_matches_uncached(self):
        tokenizer = AutoTokenizer.from_pretrained(self.checkpoint)
        model = HyperNix0xV33ForCausalLM.from_pretrained(self.checkpoint, dtype=torch.float32, kv_bits=0)
        model = model.to(torch_device).eval()
        input_ids = tokenizer(self.LONG_PROMPT, return_tensors="pt").input_ids.to(torch_device)
        cached = model.generate(input_ids, max_new_tokens=30, do_sample=False)
        uncached = model.generate(input_ids, max_new_tokens=30, do_sample=False, use_cache=False)
        self.assertEqual(cached.tolist(), uncached.tolist())

    @slow
    def test_3bit_cache_top1_agrees_with_v3(self):
        """Decoding through the 3-bit cache, teacher-forced on V3's greedy text, predicts V3's next token."""
        tokenizer = AutoTokenizer.from_pretrained(self.checkpoint)
        model = HyperNix0xV33ForCausalLM.from_pretrained(self.checkpoint, dtype=torch.float32).to(torch_device).eval()
        v3 = HyperNix0xV3ForCausalLM.from_pretrained(self.v3_checkpoint, dtype=torch.float32).to(torch_device).eval()
        prompt = tokenizer(self.LONG_PROMPT, return_tensors="pt").input_ids.to(torch_device)
        sequence = v3.generate(prompt, max_new_tokens=60, do_sample=False)
        start = prompt.shape[1]
        with torch.no_grad():
            expected = v3(sequence).logits[0, start - 1 : -1].argmax(-1)
            out = model(sequence[:, :start], use_cache=True)
            predicted = [out.logits[0, -1].argmax()]
            for position in range(start, sequence.shape[1] - 1):
                out = model(sequence[:, position : position + 1], cache=out.cache, use_cache=True)
                predicted.append(out.logits[0, -1].argmax())
        # 58 of 60 agree on CPU; the cache's recent tokens are exact, older ones 3-bit
        agreement = (torch.stack(predicted) == expected).float().mean().item()
        self.assertGreaterEqual(agreement, 0.9)
