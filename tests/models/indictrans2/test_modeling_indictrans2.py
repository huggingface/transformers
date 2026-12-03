# Copyright 2026 AI4Bharat and The HuggingFace Inc. team. All rights reserved.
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
"""Testing suite for the PyTorch IndicTrans2 model."""

import copy
import json
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

from transformers import AutoTokenizer, IndicTrans2Config, is_torch_available
from transformers.testing_utils import (
    Expectations,
    get_tests_dir,
    require_sentencepiece,
    require_torch,
    slow,
    torch_device,
)

from ...generation.test_utils import GenerationTesterMixin
from ...model_tester_config import ModelTesterConfigMixin
from ...test_configuration_common import ConfigTester
from ...test_memory_cleanup_mixin import MemoryCleanupMixin
from ...test_modeling_common import ModelTesterMixin, ids_tensor
from ...test_pipeline_mixin import PipelineTesterMixin


if is_torch_available():
    import torch

    from transformers import IndicTrans2ForConditionalGeneration, IndicTrans2Model


class IndicTrans2ModelTester(ModelTesterConfigMixin):
    defaults = {}

    small_config_overrides = {
        "batch_size": 13,
        "seq_length": 7,
        "is_training": True,
        "use_labels": False,
        "vocab_size": 99,
        "encoder_vocab_size": 103,
        "hidden_size": 16,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "intermediate_size": 4,
        "hidden_act": "gelu",
        "hidden_dropout_prob": 0.1,
        "attention_probs_dropout_prob": 0.1,
        "encoder_layerdrop": 0.0,
        "decoder_layerdrop": 0.0,
        "max_position_embeddings": 50,
        "eos_token_id": 2,
        "pad_token_id": 1,
        "bos_token_id": 0,
    }

    def __init__(self, parent, **kwargs):
        self.parent = parent
        for key, value in self.get_small_config_defaults(**kwargs).items():
            setattr(self, key, value)

    def prepare_config_and_inputs(self):
        # Source ids stay inside the decoder vocabulary too, so the common tests can feed them to either side.
        input_ids = ids_tensor([self.batch_size, self.seq_length], self.vocab_size)
        input_ids[:, -1] = self.eos_token_id
        decoder_input_ids = ids_tensor([self.batch_size, self.seq_length], self.vocab_size)

        # Pad tokens in the middle would shift the sinusoidal position ids between cached and uncached runs
        # (same constraint as M2M100), so keep every id above the pad id.
        input_ids = input_ids.clamp(self.pad_token_id + 1)
        decoder_input_ids = decoder_input_ids.clamp(self.pad_token_id + 1)

        inputs_dict = {
            "input_ids": input_ids,
            "decoder_input_ids": decoder_input_ids,
            "attention_mask": input_ids.ne(self.pad_token_id),
            "decoder_attention_mask": decoder_input_ids.ne(self.pad_token_id),
        }
        return self.get_config(), inputs_dict

    def get_config(self):
        return IndicTrans2Config(
            vocab_size=self.vocab_size,
            encoder_vocab_size=self.encoder_vocab_size,
            hidden_size=self.hidden_size,
            encoder_layers=self.num_hidden_layers,
            decoder_layers=self.num_hidden_layers,
            encoder_attention_heads=self.num_attention_heads,
            decoder_attention_heads=self.num_attention_heads,
            encoder_ffn_dim=self.intermediate_size,
            decoder_ffn_dim=self.intermediate_size,
            activation_function=self.hidden_act,
            dropout=self.hidden_dropout_prob,
            attention_dropout=self.attention_probs_dropout_prob,
            encoder_layerdrop=self.encoder_layerdrop,
            decoder_layerdrop=self.decoder_layerdrop,
            max_position_embeddings=self.max_position_embeddings,
            eos_token_id=self.eos_token_id,
            bos_token_id=self.bos_token_id,
            pad_token_id=self.pad_token_id,
        )

    def prepare_config_and_inputs_for_common(self):
        return self.prepare_config_and_inputs()


@require_torch
class IndicTrans2ModelTest(ModelTesterMixin, GenerationTesterMixin, PipelineTesterMixin, unittest.TestCase):
    model_tester_class = IndicTrans2ModelTester
    all_model_classes = (IndicTrans2Model, IndicTrans2ForConditionalGeneration) if is_torch_available() else ()
    pipeline_model_mapping = {"feature-extraction": IndicTrans2Model} if is_torch_available() else {}
    is_encoder_decoder = True
    # Separate source and target vocabularies; `resize_token_embeddings` raises instead (same pattern as I-BERT).
    test_resize_embeddings = False

    def setUp(self):
        self.model_tester = IndicTrans2ModelTester(self)
        self.config_tester = ConfigTester(self, config_class=IndicTrans2Config)

    def test_config(self):
        self.config_tester.run_common_tests()

    def test_inputs_embeds_matches_input_ids(self):
        # The common test embeds decoder ids with the encoder table; here each side has its own vocabulary.
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()

        for model_class in self.all_model_classes:
            model = model_class(config).to(torch_device).eval()
            inputs = copy.deepcopy(self._prepare_for_class(inputs_dict, model_class))
            encoder_input_ids = inputs.pop("input_ids")
            decoder_input_ids = inputs.pop("decoder_input_ids")
            inputs_embeds = model.get_input_embeddings()(encoder_input_ids)
            decoder_inputs_embeds = model.get_decoder().get_input_embeddings()(decoder_input_ids)

            with torch.no_grad():
                out_ids = model(input_ids=encoder_input_ids, decoder_input_ids=decoder_input_ids, **inputs)[0]
                out_embeds = model(inputs_embeds=inputs_embeds, decoder_inputs_embeds=decoder_inputs_embeds, **inputs)[
                    0
                ]
            torch.testing.assert_close(out_embeds, out_ids)

    def test_encoder_ids_past_target_vocabulary(self):
        # The common tests draw source ids below `vocab_size`; real source ids go up to `encoder_vocab_size`.
        config, inputs_dict = self.model_tester.prepare_config_and_inputs()
        inputs_dict["input_ids"][:, 0] = config.encoder_vocab_size - 1
        model = IndicTrans2ForConditionalGeneration(config).to(torch_device).eval()
        with torch.no_grad():
            logits = model(**inputs_dict).logits
        self.assertEqual(logits.shape[-1], config.vocab_size)

    @require_sentencepiece
    def test_conversion_validates_before_overwriting(self):
        from transformers.models.indictrans2.convert_indictrans2_to_hf import main

        with tempfile.TemporaryDirectory() as src_dir, tempfile.TemporaryDirectory() as dst_dir:
            for name in ("model.SRC", "model.TGT"):
                shutil.copyfile(get_tests_dir("fixtures/test_sentencepiece_bpe.model"), os.path.join(src_dir, name))
            vocab = {token: i for i, token in enumerate(["<s>", "<pad>", "</s>", "<unk>", "eng_Latn", "hin_Deva"])}
            files = {
                "dict.SRC.json": vocab,
                "dict.TGT.json": vocab,
                "tokenizer_config.json": {"model_max_length": 256, "clean_up_tokenization_spaces": True},
                "config.json": {"unknown_key": 1},
            }
            for name, content in files.items():
                with open(os.path.join(src_dir, name), "w", encoding="utf-8") as f:
                    json.dump(content, f)
            previous = os.path.join(dst_dir, "config.json")
            open(previous, "w", encoding="utf-8").close()

            argv = ["convert", "--src_dir", src_dir, "--dst_dir", dst_dir, "--overwrite"]
            argv += ["--src_lang", "eng_Latn", "--tgt_lang", "hin_Deva"]
            with patch("sys.argv", argv), self.assertRaises(ValueError):
                main()
            self.assertTrue(os.path.isfile(previous))


# TODO: drop this variable and pin `revision="refs/pr/N"` once Hub PRs add converted checkpoints to the ai4bharat
# repos; until then point it at the `convert_indictrans2_to_hf.py` outputs (`<dir>/ai4bharat/<name>`).
CHECKPOINT_DIR = os.environ.get("INDICTRANS2_CHECKPOINT_DIR", "")


# Inputs are IndicProcessor outputs (`preprocess_batch(..., is_target=True)` skips the tag prefix the tokenizer adds).
# Expected values come from the original remote-code implementation (fp32, CPU, eager attention), which padded sources
# on the left; this tokenizer pads on the right and gives the same outputs.
EN_SENTENCES = ["Hello .", "When I was young , I used to go to the park every day ."]


@require_torch
@require_sentencepiece
@slow
class IndicTrans2ModelIntegrationTest(MemoryCleanupMixin, unittest.TestCase):
    def _load(self, checkpoint, **tokenizer_kwargs):
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, **tokenizer_kwargs)
        self.model = IndicTrans2ForConditionalGeneration.from_pretrained(checkpoint).to(torch_device).eval()

    def _logits_slice(self, sentences, decoder_input_ids):
        inputs = self.tokenizer(sentences, padding=True, return_tensors="pt").to(torch_device)
        decoder_input_ids = torch.tensor(decoder_input_ids, device=torch_device)
        with torch.no_grad():
            logits = self.model(**inputs, decoder_input_ids=decoder_input_ids).logits
        return inputs, logits.shape, logits[:, 1, :10].cpu()

    def _translate(self, inputs, num_beams, max_new_tokens):
        generated_ids = self.model.generate(
            **inputs, num_beams=num_beams, do_sample=False, max_new_tokens=max_new_tokens
        )
        return self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)

    def test_en_indic_200m(self):
        """Distilled checkpoint: tied head and embedding layer norm."""
        self._load(os.path.join(CHECKPOINT_DIR, "ai4bharat/indictrans2-en-indic-dist-200M"))
        inputs, shape, logits = self._logits_slice(EN_SENTENCES, [[2, 24630, 6, 2], [2, 745, 137, 7814]])
        self.assertEqual(shape, torch.Size((2, 4, 122672)))
        expected_slice = Expectations(
            {
                (None, None): [
                    [-2.1908, -2.1938, 5.6155, -0.7110, 9.2933, 5.9437, 11.4087, 2.6517, 6.4980, 2.2411],
                    [-1.0598, -1.0601, 1.2188, -1.3555, 0.5683, 3.3679, -0.3333, 0.7325, 0.5755, 1.8744],
                ],
            }
        ).get_expectation()
        torch.testing.assert_close(logits, torch.tensor(expected_slice), rtol=1e-3, atol=1e-3)
        self.assertListEqual(
            self._translate(inputs, num_beams=1, max_new_tokens=64),
            ["नमस्कार ।", "जब मैं छोटा था, मैं हर दिन पार्क जाता था ।"],
        )

    def test_en_indic_1b(self):
        """1B checkpoint: untied head, no embedding layer norm, and beam search as the authors decode."""
        self._load(os.path.join(CHECKPOINT_DIR, "ai4bharat/indictrans2-en-indic-1B"), tgt_lang="tam_Taml")
        # IndicProcessor replaced the amount with a placeholder and writes every Indic script in Devanagari;
        # `postprocess_batch` restores both.
        sentences = [
            "Hello .",
            "The committee , which met on 14 March 2024 , approved a budget of $ < ID1 > for 37 new schools .",
        ]
        inputs, shape, logits = self._logits_slice(sentences, [[2, 13864, 3853, 4], [2, 800, 8905, 26143]])
        self.assertEqual(shape, torch.Size((2, 4, 122672)))
        expected_slice = Expectations(
            {
                (None, None): [
                    [0.2105, 0.2105, 2.7020, -2.0683, 2.7238, 0.9900, -0.3403, 0.2529, -0.4245, 0.8047],
                    [-0.2929, -0.2932, -0.7678, -0.9141, 4.6736, 5.7600, -1.3752, 0.1711, -0.0075, 0.6961],
                ],
            }
        ).get_expectation()
        torch.testing.assert_close(logits, torch.tensor(expected_slice), rtol=1e-3, atol=1e-3)
        # The decoder inputs above are the greedy translation; beam search translates the second sentence differently.
        self.assertListEqual(
            self._translate(inputs, num_beams=5, max_new_tokens=128),
            [
                "वणक्कम्.",
                "मार्च् 14,2024 अऩ्ऱु कूटिय इन्तक् कुऴु, 37 पुतिय पळ्ळिकळुक्काऩ $ < ID1 > वरवु चॆलवुत् तिट्टत्तिऱ्कु ऒप्पुतल् अळित्ततु.",
            ],
        )

    def test_indic_en_200m(self):
        """Indic to English: the source vocabulary is larger than the target one."""
        self._load(os.path.join(CHECKPOINT_DIR, "ai4bharat/indictrans2-indic-en-dist-200M"))
        sentences = ["नमस्ते ।", "जब मैं छोटा था , तब मैं हर दिन पार्क जाया करता था ।"]
        inputs, shape, logits = self._logits_slice(sentences, [[2, 7926, 4, 2], [2, 397, 18, 24]])
        self.assertEqual(shape, torch.Size((2, 4, 32296)))
        expected_slice = Expectations(
            {
                (None, None): [
                    [-2.3383, -2.3386, 7.9625, -1.8536, 10.1637, 0.8886, 4.7007, -0.6133, 2.3284, -1.3202],
                    [-1.1613, -1.1613, -1.6928, -1.8134, -1.3838, 1.0659, 1.4792, -0.4623, -1.4351, -0.7501],
                ],
            }
        ).get_expectation()
        torch.testing.assert_close(logits, torch.tensor(expected_slice), rtol=1e-3, atol=1e-3)
        self.assertListEqual(
            self._translate(inputs, num_beams=1, max_new_tokens=64),
            ["Hello.", "When I was young, I used to go to the park every day."],
        )

    def test_batch_matches_single_inputs(self):
        """Right padding in a batch must not change any sentence's logits or translation."""
        self._load(os.path.join(CHECKPOINT_DIR, "ai4bharat/indictrans2-en-indic-dist-200M"))
        batch = self.tokenizer(EN_SENTENCES, padding=True, return_tensors="pt").to(torch_device)
        self.assertEqual(batch.input_ids[0, -1].item(), self.tokenizer.pad_token_id)
        generated_ids = self.model.generate(**batch, num_beams=1, do_sample=False, max_new_tokens=64)
        with torch.no_grad():
            batch_logits = self.model(**batch, decoder_input_ids=generated_ids).logits

        for i, sentence in enumerate(EN_SENTENCES):
            single = self.tokenizer(sentence, return_tensors="pt").to(torch_device)
            single_ids = self.model.generate(**single, num_beams=1, do_sample=False, max_new_tokens=64)
            length = single_ids.shape[1]
            self.assertListEqual(single_ids[0].tolist(), generated_ids[i, :length].tolist())
            self.assertTrue(generated_ids[i, length:].eq(self.tokenizer.pad_token_id).all())
            with torch.no_grad():
                single_logits = self.model(**single, decoder_input_ids=single_ids).logits
            torch.testing.assert_close(single_logits[0], batch_logits[i, :length], rtol=1e-3, atol=1e-3)
