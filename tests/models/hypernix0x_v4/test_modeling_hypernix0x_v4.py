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
"""Testing suite for the PyTorch HyperNix0xV4 model."""

import unittest

from parameterized import parameterized

from transformers import is_torch_available
from transformers.testing_utils import require_torch, torch_device


if is_torch_available():
    import torch

    from transformers import HyperNix0xV4Config, HyperNix0xV4ForCausalLM, HyperNix0xV4Model
    from transformers.models.hypernix0x_v4.modeling_hypernix0x_v4 import gated_delta_rule_2


from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester


class HyperNix0xV4ModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = HyperNix0xV4Model
        causal_lm_class = HyperNix0xV4ForCausalLM

    def __init__(
        self,
        parent,
        linear_num_heads=2,
        linear_chunk_size=4,
        sliding_window=4,
        ngram_heads=2,
        ngram_table_size=31,
        **kwargs,
    ):
        # Padded batches are refused (the Gated DeltaNet-2 state would read the padding), so inputs are never padded.
        super().__init__(parent, use_input_mask=False, **kwargs)
        self.linear_num_heads = linear_num_heads
        self.linear_chunk_size = linear_chunk_size
        self.sliding_window = sliding_window
        self.ngram_heads = ngram_heads
        self.ngram_table_size = ngram_table_size

    def prepare_config_and_inputs_for_common(self):
        config, inputs = super().prepare_config_and_inputs_for_common()
        if inputs.get("attention_mask") is None:
            inputs.pop("attention_mask", None)
        return config, inputs


@require_torch
class HyperNix0xV4ModelTest(CausalLMModelTest, unittest.TestCase):
    model_tester_class = HyperNix0xV4ModelTester
    # Gated DeltaNet-2 has no attention matrix, and the sliding-window layers return none.
    has_attentions = False

    def is_pipeline_test_to_skip(self, *args):
        return True

    def test_reverse_loading_mapping(self, check_keys_were_modified=True):
        # HyperNix checkpoints have no base model prefix, so the names of the base model alone are not all mapped back
        super().test_reverse_loading_mapping(check_keys_were_modified, skip_base_model=True)

    @parameterized.expand([("random",), ("same",)])
    @unittest.skip("HyperNix0xV4 keeps no cache, and assisted decoding needs one")
    def test_assisted_decoding_matches_greedy_search(self, assistant_type):
        pass

    @unittest.skip("HyperNix0xV4 keeps no cache, and assisted decoding needs one")
    def test_assisted_decoding_sample(self):
        pass

    @unittest.skip("HyperNix0xV4 keeps no cache, and prompt lookup (assisted decoding) needs one")
    def test_prompt_lookup_decoding_matches_greedy_search(self):
        pass

    @unittest.skip("HyperNix0xV4 refuses padded batches: the Gated DeltaNet-2 state would read the padding")
    def test_left_padding_compatibility(self):
        pass

    @unittest.skip("HyperNix0xV4 refuses padded batches, and this test needs left padding")
    def test_generate_with_and_without_position_ids(self):
        pass

    @parameterized.expand([("linear",), ("dynamic",), ("yarn",)])
    @unittest.skip("HyperNix0xV4 rotates with plain rotary embeddings, as HyperNix trains it: no rope scaling")
    def test_model_rope_scaling_from_config(self, scaling_type):
        pass

    @unittest.skip("HyperNix0xV4 refuses padded batches: the Gated DeltaNet-2 state would read the padding")
    def test_recurrent_layers_mask_padding_on_continued_forward(self):
        pass

    @unittest.skip("HyperNix0xV4's Engram memory looks up token ids, so inputs_embeds alone is refused")
    def test_inputs_embeds(self):
        pass

    @unittest.skip("HyperNix0xV4's Engram memory looks up token ids, so inputs_embeds alone is refused")
    def test_inputs_embeds_matches_input_ids(self):
        pass

    @unittest.skip("HyperNix0xV4's Engram memory looks up token ids, so inputs_embeds alone is refused")
    def test_generate_from_inputs_embeds(self, *args):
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

    def test_layer_layout_and_engram_placement(self):
        config = HyperNix0xV4Config(
            vocab_size=50, hidden_size=32, num_hidden_layers=6, linear_num_heads=2, num_attention_heads=4,
            num_key_value_heads=2, ngram_heads=2, ngram_table_size=31,
        )  # fmt: skip
        self.assertEqual(config.layer_types[:3], ["linear_attention", "sliding_attention", "linear_attention"])
        model = HyperNix0xV4Model(config)
        self.assertEqual([i for i, layer in enumerate(model.layers) if layer.engram is not None], [1, 3])
        sizes = torch.cat([layer.engram.sizes for layer in model.layers if layer.engram is not None])
        self.assertEqual(len(set(sizes.tolist())), len(sizes))  # every hash table has its own prime size
        self.assertTrue(all(int(n) > 30 for n in sizes))

    def test_padded_batches_are_refused(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        model = HyperNix0xV4Model(config).to(torch_device).eval()
        mask = torch.ones_like(inputs["input_ids"])
        mask[0, 0] = 0
        with self.assertRaisesRegex(ValueError, "padded"):
            model(inputs["input_ids"], attention_mask=mask)

    def test_chunked_form_matches_the_recurrence(self):
        """The chunkwise-parallel Gated DeltaNet-2 equals its token-by-token recurrence, whatever the chunk size."""
        torch.manual_seed(0)
        batch, heads, seq_len, dim = 2, 2, 11, 4
        query = torch.nn.functional.normalize(torch.randn(batch, heads, seq_len, dim), dim=-1)
        key = torch.nn.functional.normalize(torch.randn(batch, heads, seq_len, dim), dim=-1)
        value = torch.randn(batch, heads, seq_len, dim)
        decay = -torch.rand(batch, heads, seq_len, dim)
        erase, write = torch.rand(batch, heads, seq_len, dim), torch.rand(batch, heads, seq_len, dim)
        state = torch.zeros(batch, heads, dim, dim)
        expected = []
        for t in range(seq_len):
            state = torch.exp(decay[:, :, t])[..., None] * state
            read = torch.einsum("bhkv,bhk->bhv", state, erase[:, :, t] * key[:, :, t])
            state = state + key[:, :, t][..., None] * (write[:, :, t] * value[:, :, t] - read)[..., None, :]
            expected.append(torch.einsum("bhkv,bhk->bhv", state, query[:, :, t]))
        expected = torch.stack(expected, dim=2)
        for chunk in (1, 3, 4, 16):
            got = gated_delta_rule_2(query, key, value, decay, erase, write, chunk)
            torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-5)

    def test_engram_reads_the_ngram_and_its_compression(self):
        """Changing a token changes the n-grams that end on it and the next one, and the compression map is used."""
        config = HyperNix0xV4Config(
            vocab_size=50, hidden_size=32, num_hidden_layers=2, linear_num_heads=2, num_attention_heads=4,
            num_key_value_heads=2, ngram_heads=2, ngram_table_size=31, ngram_layers=[0],
            layer_types=["linear_attention", "linear_attention"],
        )  # fmt: skip
        model = HyperNix0xV4Model(config).to(torch_device).eval()
        engram = model.layers[0].engram
        tokens = torch.tensor([[3, 4, 5, 6, 7]], device=torch_device)
        changed = tokens.clone()
        changed[0, 2] = 9
        a, b = engram.row_ids(tokens, 0), engram.row_ids(changed, 0)
        self.assertTrue(torch.equal(a[0, :2], b[0, :2]))
        self.assertFalse(torch.equal(a[0, 2], b[0, 2]))
        self.assertFalse(torch.equal(a[0, 3], b[0, 3]))  # the 2-gram (9, 6) and the 3-grams through it
        self.assertTrue(torch.equal(a[0, 4, :2], b[0, 4, :2]))  # the 2-gram (6, 7) is untouched
        with torch.no_grad():
            model.embed_tokens.weight[9] = model.embed_tokens.weight[5]
            model.compress[9] = 5  # the memory reads 9 as 5
            torch.testing.assert_close(model(changed).last_hidden_state, model(tokens).last_hidden_state)
