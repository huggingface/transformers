# Copyright 2026 Boris Peyriguere.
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
import tempfile
import unittest

from transformers import AutoConfig, AutoModelForCausalLM, is_torch_available
from transformers.testing_utils import require_torch


if is_torch_available():
    import torch


@require_torch
class TRHashMoeModelTest(unittest.TestCase):
    def make_model(self, attn_implementation="eager"):
        config = AutoConfig.for_model(
            "tr_hash_moe",
            vocab_size=32,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=32,
            shared_intermediate_size=48,
            max_position_embeddings=32,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
        model = AutoModelForCausalLM.from_config(config, attn_implementation=attn_implementation).eval()
        for index, layer in enumerate(model.layers):
            first = (torch.arange(config.vocab_size) + index) % config.num_experts
            layer.mlp.engine.route_table.copy_(torch.stack((first, (first + 1) % config.num_experts)))
        return model

    def test_native_loading_preserves_experts_and_routes(self):
        model = self.make_model()
        ids = torch.tensor([[1, 7, 11, 5]])
        with tempfile.TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            restored, info = AutoModelForCausalLM.from_pretrained(
                directory, trust_remote_code=False, use_kernels=False, output_loading_info=True
            )
            self.assertFalse(any(info.values()), info)
        for key, tensor in model.state_dict().items():
            torch.testing.assert_close(restored.state_dict()[key], tensor, rtol=0, atol=0)
        with torch.no_grad():
            torch.testing.assert_close(model(ids).logits, restored(ids, use_cache=False).logits)

    def test_padding_and_multi_token_cached_decode(self):
        ids = torch.tensor([[0, 0, 1, 4, 8, 5], [1, 7, 9, 6, 12, 4]])
        mask = ids.ne(0)
        positions = (mask.long().cumsum(-1) - 1).clamp_min(0)
        for implementation in ("eager", "sdpa"):
            with self.subTest(implementation=implementation), torch.no_grad():
                model = self.make_model(implementation)
                full = model(ids, attention_mask=mask, position_ids=positions, use_cache=False)
                prefix = model(
                    ids[:, :-2], attention_mask=mask[:, :-2], position_ids=positions[:, :-2], use_cache=True
                )
                suffix = model(
                    ids[:, -2:],
                    attention_mask=mask,
                    position_ids=positions[:, -2:],
                    cache=prefix.cache,
                    use_cache=True,
                )
                torch.testing.assert_close(full.logits[:, -2:], suffix.logits, atol=1e-5, rtol=1e-5)
                generation = {"attention_mask": mask, "max_new_tokens": 3, "do_sample": False}
                torch.testing.assert_close(
                    model.generate(ids, use_cache=True, **generation),
                    model.generate(ids, use_cache=False, **generation),
                )
