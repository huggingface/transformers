# Copyright 2021, The HuggingFace Inc. team. All rights reserved.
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

import tempfile
import unittest
from pathlib import Path

from transformers import BartLSConfig, is_torch_available
from transformers.testing_utils import require_torch, slow, torch_device

from ..._helpers import ids_tensor
from ...generation.test_utils import GenerationTesterMixin
from ...model_tester_config import ModelTesterConfigMixin
from ...test_configuration_common import ConfigTester
from ...test_modeling_common import ModelTesterMixin
from ...test_pipeline_mixin import PipelineTesterMixin
from ...unittest_compat import UnittestCompatMixin


if is_torch_available():
    import torch

    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, BartLSForConditionalGeneration, BartLSModel


class BartLSModelTester(ModelTesterConfigMixin):
    defaults = {}
    small_config_overrides = {
        "batch_size": 3,
        "seq_length": 7,
        "vocab_size": 99,
        "hidden_size": 16,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "intermediate_size": 32,
        "max_position_embeddings": 64,
        "is_training": True,
    }

    def __init__(self, parent, **kwargs):
        self.parent = parent
        for name, value in self.get_small_config_defaults(**kwargs).items():
            setattr(self, name, value)

    def prepare_config_and_inputs_for_common(self):
        config = self.get_config()
        input_ids = ids_tensor([self.batch_size, self.seq_length], self.vocab_size).clamp(min=3)
        input_ids[:, -1] = config.eos_token_id
        return config, {
            "input_ids": input_ids,
            "attention_mask": input_ids.ne(config.pad_token_id),
            "decoder_input_ids": input_ids.clone(),
            "decoder_attention_mask": input_ids.ne(config.pad_token_id),
        }

    def get_config(self):
        return BartLSConfig(
            vocab_size=self.vocab_size,
            d_model=self.hidden_size,
            encoder_layers=self.num_hidden_layers,
            decoder_layers=self.num_hidden_layers,
            encoder_attention_heads=self.num_attention_heads,
            decoder_attention_heads=self.num_attention_heads,
            encoder_ffn_dim=self.intermediate_size,
            decoder_ffn_dim=self.intermediate_size,
            max_position_embeddings=self.max_position_embeddings,
            max_decoder_position_embeddings=32,
            pooling_layers=1,
            block_size=8,
        )


@require_torch
class BartLSModelTest(ModelTesterMixin, GenerationTesterMixin, PipelineTesterMixin, UnittestCompatMixin):
    model_tester_class = BartLSModelTester
    all_model_classes = (BartLSModel, BartLSForConditionalGeneration) if is_torch_available() else ()
    pipeline_model_mapping = {"feature-extraction": BartLSModel} if is_torch_available() else {}
    is_encoder_decoder = True

    def setUp(self):
        self.model_tester = BartLSModelTester(self)
        self.config_tester = ConfigTester(self, config_class=BartLSConfig)

    def test_config(self):
        self.config_tester.run_common_tests()

    def test_local_blocks_and_pooled_context(self):
        config = self.model_tester.get_config()
        config._attn_implementation = "eager"
        encoder = BartLSModel(config).get_encoder().to(torch_device).eval()
        ids = torch.arange(3, 24, device=torch_device).unsqueeze(0)
        changed = ids.clone()
        changed[:, -4:] = 30
        with torch.no_grad():
            original = encoder(ids, output_hidden_states=True, output_attentions=True)
            modified = encoder(changed, output_hidden_states=True)
        # The first layer sees three independent blocks; only the last layer can mix them.
        self.assertEqual(original.attentions[0].shape, (3, config.encoder_attention_heads, 8, 8))
        torch.testing.assert_close(original.hidden_states[1][:, :8], modified.hidden_states[1][:, :8])
        self.assertFalse(torch.equal(original.last_hidden_state[:, :8], modified.last_hidden_state[:, :8]))

    def test_partial_block_and_masked_pool_windows(self):
        config = self.model_tester.get_config()
        model = BartLSForConditionalGeneration(config).to(torch_device).eval()
        ids = torch.arange(3, 24, device=torch_device).unsqueeze(0)
        padded = torch.nn.functional.pad(ids, (0, 27), value=1)
        mask = padded.ne(1)
        decoder = torch.tensor([[2, 4, 5]], device=torch_device)
        with torch.no_grad():
            reference = model(ids, decoder_input_ids=decoder)
            output = model(padded.masked_fill(~mask, 42), attention_mask=mask, decoder_input_ids=decoder)
        self.assertTrue(torch.isfinite(output.encoder_last_hidden_state).all())
        torch.testing.assert_close(reference.encoder_last_hidden_state, output.encoder_last_hidden_state[:, :21])
        torch.testing.assert_close(reference.logits, output.logits)

    def test_cached_generation_roundtrip(self):
        config = self.model_tester.get_config()
        model = BartLSForConditionalGeneration(config).eval()
        ids = torch.arange(3, 42).unsqueeze(0)
        expected = model.generate(ids, use_cache=False, max_new_tokens=5)
        with tempfile.TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            restored = AutoModelForSeq2SeqLM.from_pretrained(directory)
            actual = restored.generate(ids, use_cache=True, max_new_tokens=5)
        torch.testing.assert_close(actual, expected)

    def test_pooling_gradients(self):
        config = self.model_tester.get_config()
        model = BartLSForConditionalGeneration(config).to(torch_device).train()
        ids = torch.arange(3, 28, device=torch_device).unsqueeze(0)
        loss = model(ids, labels=ids[:, :5]).loss
        loss.backward()
        grad = model.model.encoder.layers[-1].pool_attn.k_proj.weight.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().sum().item(), 0)


@require_torch
@slow
class BartLSIntegrationTest(unittest.TestCase):
    def test_original_checkpoint(self):
        from transformers.models.bart_ls.convert_bart_ls_original_checkpoint_to_pytorch import convert_checkpoint

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for filename, digest in (
                ("model_100k.pt", "be27c1fa89db42bab92cf7eac9290007390ce43461c0aa6656a6045ba97eee32"),
                ("dict.txt", "2544eec25e66721553449621e495ca8246c59bfc4fb3d8d3ea607e6587d5d733"),
            ):
                torch.hub.download_url_to_file(
                    f"https://dl.fbaipublicfiles.com/lsbart/{filename}", str(root / filename), hash_prefix=digest
                )
            convert_checkpoint(root / "model_100k.pt", root / "dict.txt", root / "converted")
            tokenizer = AutoTokenizer.from_pretrained(root / "converted")
            model = AutoModelForSeq2SeqLM.from_pretrained(root / "converted", attn_implementation="eager").eval()
            self.assertEqual(tokenizer.encode("<sentinel_340>", add_special_tokens=False), [50605])
            # Span two encoder blocks and leave the last one partially filled.
            inputs = tokenizer("The quick brown fox jumps over the lazy dog. " * 109, return_tensors="pt")
            self.assertEqual(inputs.input_ids.shape[-1], 1093)
            with torch.no_grad():
                logits = model(**inputs, decoder_input_ids=torch.tensor([[2, 0, 133, 42]])).logits
            # Reference computed with Meta's block_noglobal and pooling attention on the fairseq weights.
            expected = torch.tensor([13.2646, -2.3310, 3.9373, -2.2790, 9.7291])
            torch.testing.assert_close(logits[0, 0, :5], expected, atol=1e-3, rtol=1e-4)
            self.assertEqual(logits.argmax(-1).tolist(), [[50265, 50265, 2119, 1842]])
