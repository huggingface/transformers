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
"""Testing suite for the PyTorch Bienenelfe1_1 model."""

import unittest

from transformers import AutoTokenizer, is_torch_available
from transformers.testing_utils import require_torch, require_torch_accelerator_memory, slow, torch_device

from ..._helpers import ids_tensor
from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester
from ...test_memory_cleanup_mixin import MemoryCleanupMixin
from ...unittest_compat import UnittestCompatMixin


if is_torch_available():
    import torch

    from transformers import Bienenelfe1_1ForCausalLM, Bienenelfe1_1Model, DynamicCache, StaticCache
    from transformers.models.bienenelfe1_1.modeling_bienenelfe1_1 import Bienenelfe1_1Indexer


class Bienenelfe1_1ModelTester(CausalLMModelTester):
    base_model_class = Bienenelfe1_1Model

    small_config_overrides = {
        # Covers all four sparse roles: an indexer and a reindexer, each producing its K/V or reading another layer's
        "num_hidden_layers": 5,
        "layer_types": [
            "sliding_attention",
            "indexed_attention",
            "indexed_attention",
            "indexed_attention",
            "indexed_attention",
        ],
        "index_layers": [1, 3],
        "kv_source_layers": [0, 1, 1, 1, 4],
        # Small budgets, so that keys are selected within the tester's sequence length
        "index_topk": 2,
        "index_pool_size": 4,
        "index_compression": 2,
        "index_num_heads": 1,
        "index_num_local_tokens": 2,
        "index_num_sink_tokens": 1,
        # A dense MLP layer in front, like the checkpoints of Bienenelfe 1.1
        "mlp_only_layers": [0],
        "mlp_only_intermediate_size": 40,
        # Two query heads per key head, so that the indexers can score keys with more than one head
        "num_key_value_heads": 1,
    }


@require_torch
class Bienenelfe1_1ModelTest(CausalLMModelTest, UnittestCompatMixin):
    model_tester_class = Bienenelfe1_1ModelTester
    # The indexer groups queries by their first visible key (`Bienenelfe1_1Indexer.query_groups`): data-dependent control flow
    test_torch_exportable = False
    is_compression_based = True

    @unittest.skip(reason="Sparse layers always overlay their key selection as an attention mask, which flash rejects")
    def test_sdpa_can_dispatch_on_flash(self):
        pass

    @unittest.skip(reason="Too complicated to support for now, revisit later")
    def test_eager_padding_matches_padding_free_with_position_ids_and_fa_kwargs(self):
        pass

    @unittest.skip(reason="Too complicated to support for now, revisit later")
    def test_sdpa_padding_matches_padding_free_with_position_ids_and_fa_kwargs(self):
        pass

    def test_chunked_indexer_matches_unchunked(self):
        torch.manual_seed(0)
        model = Bienenelfe1_1Model(self.model_tester.get_config()).to(torch_device).eval()
        # One query per chunk
        chunked_config = Bienenelfe1_1ModelTester(self, index_chunk_size=1).get_config()
        chunked_model = Bienenelfe1_1Model(chunked_config).to(torch_device).eval()
        chunked_model.load_state_dict(model.state_dict())
        indices = []
        for module in [*model.modules(), *chunked_model.modules()]:
            if isinstance(module, Bienenelfe1_1Indexer):
                module.register_forward_hook(
                    lambda module, args, output: indices.extend(tensor for tensor in output if tensor is not None)
                )

        config = model.config
        input_ids = ids_tensor([2, 24], config.vocab_size)
        attention_mask = torch.ones_like(input_ids)
        attention_mask[1, :5] = 0

        def run_indexer(model):
            indices.clear()
            with torch.no_grad():
                model(input_ids, attention_mask=attention_mask, use_cache=False)

                # Prefill, chunked prefill and decode
                cache = DynamicCache(config=config)
                model(input_ids[:, :13], attention_mask=attention_mask[:, :13], cache=cache)
                model(input_ids[:, 13:23], attention_mask=attention_mask[:, :23], cache=cache)
                model(input_ids[:, 23:], attention_mask=attention_mask, cache=cache)

                cache = StaticCache(config=config, max_cache_len=32)
                model(input_ids[:, :23], cache=cache)
                model(input_ids[:, 23:], cache=cache)
            return list(indices)

        expected = run_indexer(model)
        actual = run_indexer(chunked_model)

        self.assertEqual(len(actual), len(expected))
        for actual_indices, expected_indices in zip(actual, expected):
            torch.testing.assert_close(actual_indices, expected_indices, rtol=0, atol=0)


@slow
@require_torch_accelerator_memory(memory=90)
class Bienenelfe1_1IntegrationTest(MemoryCleanupMixin, unittest.TestCase):
    TEST_MODEL_ID = "Aleph-Alpha/Bienenelfe-1.1"

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        # Dropped again by the mixin's `tearDownClass`.
        cls.model = None

    @classmethod
    def get_model(cls):
        if cls.model is None:
            cls.model = Bienenelfe1_1ForCausalLM.from_pretrained(cls.TEST_MODEL_ID, device_map="auto")
        return cls.model

    def generate_reply(self, content, max_new_tokens):
        tokenizer = AutoTokenizer.from_pretrained(self.TEST_MODEL_ID)
        model = self.get_model()
        inputs = tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            add_generation_prompt=True,
            enable_thinking=False,
            return_tensors="pt",
            return_dict=True,
        ).to(model.device)
        with torch.no_grad():
            generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return tokenizer.decode(generated_ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)

    def test_model_logits(self):
        input_ids = [452, 22090, 493, 1678, 2459]
        model = self.get_model()
        input_ids = torch.tensor([input_ids]).to(model.device)
        with torch.no_grad():
            out = model(input_ids).logits.float().cpu()

        # fmt: off
        EXPECTED_MEAN = torch.tensor([[-2.4225, -4.4516, -4.4104, -5.9657, -5.6187]])
        EXPECTED_SLICE = torch.tensor(
            [-6.1875, -8.1875, -9.8125, -9.4375, -8.2500, -7.5625, -9.0625, -8.1250, -6.3125, -1.2109]
        )
        # fmt: on
        torch.testing.assert_close(out.mean(-1), EXPECTED_MEAN, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(out[0, 0, :10], EXPECTED_SLICE, atol=1e-2, rtol=1e-2)

    def test_model_generation(self):
        EXPECTED_TEXT = (
            "Ein Mixture-of-Experts-Modell ist ein neuronales Netzwerk, bei dem für jede Eingabe nur ein kleiner Teil "
            "der Parameter (die „Experten“) aktiviert wird, während ein Router entscheidet, welche Experten für die"
        )
        text = self.generate_reply("Erkläre in einem Satz, was ein Mixture-of-Experts-Modell ist.", 40)
        self.assertEqual(EXPECTED_TEXT, text)

    def test_model_recall_beyond_index_pool(self):
        # About 18k tokens, more than an indexer's pool of 16384 keys: the code is far beyond the sliding window and
        # the local tokens, so the sparse layers must keep its keys both in the pool and among the selected keys
        filler = "Der Himmel ist blau. Das Gras ist grün. Die Sonne scheint. " * 1300
        prompt = f"Merke dir: Der Geheimcode lautet 4721.\n\n{filler}\nWie lautet der Geheimcode? Antworte nur mit der Zahl."
        text = self.generate_reply(prompt, 10)
        self.assertEqual("4721", text)
