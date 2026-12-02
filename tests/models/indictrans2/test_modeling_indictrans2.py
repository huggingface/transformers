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
"""Testing suite for the PyTorch IndicTrans2 model."""

import copy
import os
import tempfile
import unittest
from pathlib import Path

from transformers import AutoTokenizer, IndicTrans2Config, is_torch_available
from transformers.testing_utils import Expectations, require_sentencepiece, require_torch, slow, torch_device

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

    def test_convert_original_config(self):
        """The conversion script writes a native config and refuses values the architecture cannot represent."""
        from transformers.models.indictrans2.convert_indictrans2_to_hf import convert_config

        original = {
            "model_type": "IndicTrans",
            "auto_map": {"AutoConfig": "configuration_indictrans.IndicTransConfig"},
            "tokenizer_class": "IndicTransTokenizer",
            "attn_implementation": "eager",
            "encoder_embed_dim": 64,
            "decoder_embed_dim": 64,
            "encoder_layers": 2,
            "num_hidden_layers": 2,
            "vocab_size": 77,
            "decoder_vocab_size": 77,
            "encoder_vocab_size": 88,
            "max_source_positions": 30,
            "max_target_positions": 30,
            "share_decoder_input_output_embed": False,
            "encoder_normalize_before": True,
            "decoder_normalize_before": True,
            "scale_embedding": True,
        }
        config = convert_config(original)
        self.assertEqual(config.model_type, "indictrans2")
        self.assertEqual(config.hidden_size, 64)
        self.assertEqual(config.vocab_size, 77)
        self.assertEqual(config.encoder_vocab_size, 88)
        self.assertEqual(config.max_position_embeddings, 30)
        self.assertFalse(config.tie_word_embeddings)
        saved = config.to_dict()
        for key in ("auto_map", "tokenizer_class", "attn_implementation", "encoder_embed_dim", "decoder_vocab_size"):
            self.assertNotIn(key, saved)

        for key, value in [
            ("decoder_embed_dim", 128),
            ("max_target_positions", 40),
            ("decoder_vocab_size", 99),
            ("encoder_normalize_before", False),
            ("unknown_field", 1),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                convert_config({**original, key: value})
        with self.assertRaises(ValueError):
            convert_config({key: value for key, value in original.items() if key != "max_source_positions"})

    def test_convert_refuses_to_delete_inputs(self):
        """The conversion script never deletes its source or a non-empty destination it was not told to replace."""
        from transformers.models.indictrans2.convert_indictrans2_to_hf import prepare_destination

        with tempfile.TemporaryDirectory() as tmpdir:
            src_root = Path(tmpdir) / "original"
            src_root.mkdir()
            (src_root / "config.json").write_text("{}")
            for dst_root in (src_root, Path(tmpdir), src_root / "converted"):
                with self.subTest(dst_root=dst_root), self.assertRaises(ValueError):
                    prepare_destination(src_root, dst_root, overwrite=True)
            self.assertTrue((src_root / "config.json").exists())

            dst_root = Path(tmpdir) / "converted"
            dst_root.mkdir()
            (dst_root / "old.json").write_text("{}")
            with self.assertRaises(FileExistsError):
                prepare_destination(src_root, dst_root, overwrite=False)
            self.assertTrue((dst_root / "old.json").exists())
            prepare_destination(src_root, dst_root, overwrite=True)
            self.assertFalse(dst_root.exists())

    def test_convert_default_languages(self):
        """Each converted tokenizer defaults to the direction of its checkpoint."""
        from transformers.models.indictrans2.convert_indictrans2_to_hf import default_languages

        self.assertEqual(default_languages("ai4bharat/indictrans2-en-indic-1B"), ("eng_Latn", "hin_Deva"))
        self.assertEqual(default_languages("indictrans2-indic-en-dist-200M"), ("hin_Deva", "eng_Latn"))
        with self.assertRaises(ValueError):
            default_languages("indictrans2-indic-indic-dist-320M")

    def test_untied_lm_head_without_layernorm_embedding(self):
        """Random-weight check of the 1B layout: untied head, no embedding layer norm, clean save and reload."""
        config, inputs_dict = self.model_tester.prepare_config_and_inputs()
        config.tie_word_embeddings = False
        config.layernorm_embedding = False
        model = IndicTrans2ForConditionalGeneration(config).to(torch_device).eval()
        self.assertIsInstance(model.model.encoder.layernorm_embedding, torch.nn.Identity)
        self.assertIsInstance(model.model.decoder.layernorm_embedding, torch.nn.Identity)
        self.assertNotEqual(model.lm_head.weight.data_ptr(), model.model.decoder.embed_tokens.weight.data_ptr())

        with tempfile.TemporaryDirectory() as tmpdirname:
            model.save_pretrained(tmpdirname)
            _, info = IndicTrans2ForConditionalGeneration.from_pretrained(tmpdirname, output_loading_info=True)
        self.assertEqual(info["missing_keys"], set())
        self.assertEqual(info["unexpected_keys"], set())

    def test_separate_source_and_target_vocabularies(self):
        """The encoder embeds the source vocabulary, the decoder and head the target one."""
        config, _ = self.model_tester.prepare_config_and_inputs()
        model = IndicTrans2ForConditionalGeneration(config)
        self.assertEqual(model.get_input_embeddings().num_embeddings, config.encoder_vocab_size)
        self.assertEqual(model.model.decoder.embed_tokens.num_embeddings, config.vocab_size)
        self.assertEqual(model.lm_head.out_features, config.vocab_size)
        self.assertEqual(model.lm_head.weight.data_ptr(), model.model.decoder.embed_tokens.weight.data_ptr())

    def test_resize_token_embeddings_raises(self):
        """Resizing raises and leaves the config untouched."""
        config, _ = self.model_tester.prepare_config_and_inputs()
        for model_class in self.all_model_classes:
            model = model_class(config)
            with self.assertRaises(NotImplementedError):
                model.resize_token_embeddings(config.vocab_size + 10)
            self.assertEqual(model.config.vocab_size, self.model_tester.vocab_size)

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


TOLERANCE = 1e-4


# TODO: drop this variable and pin `revision="refs/pr/N"` once Hub PRs add converted checkpoints to the ai4bharat
# repos; until then point it at the `convert_indictrans2_to_hf.py` outputs (`<dir>/ai4bharat/<name>`).
CHECKPOINT_DIR = os.environ.get("INDICTRANS2_CHECKPOINT_DIR", "")
EN_INDIC_200M = os.path.join(CHECKPOINT_DIR, "ai4bharat/indictrans2-en-indic-dist-200M")
INDIC_EN_200M = os.path.join(CHECKPOINT_DIR, "ai4bharat/indictrans2-indic-en-dist-200M")
EN_INDIC_1B = os.path.join(CHECKPOINT_DIR, "ai4bharat/indictrans2-en-indic-1B")

# Inputs are tokenized by the original IndicTrans2 tokenizer after IndicProcessor and left-padded with id 1. Expected
# values come from the original remote-code implementation (fp32, CPU, eager attention).
# "Hello." and "When I was young, I used to go to the park every day.", English to Hindi.
EN_HIN_INPUT_IDS = [
    [1] * 13 + [4, 15, 7951, 5, 2],
    [4, 15, 414, 24, 33, 796, 7, 24, 210, 9, 197, 9, 6, 2805, 247, 131, 5, 2],
]
EN_HIN_DECODER_INPUT_IDS = [[2, 24630, 6, 2], [2, 745, 137, 7814]]
# Decodes to "नमस्कार।" and "जब मैं छोटा था, मैं हर दिन पार्क जाता था।"
EN_HIN_EXPECTED_IDS = [
    [2, 24630, 6, 2] + [1] * 10,
    [2, 745, 137, 7814, 107, 5, 137, 439, 228, 4441, 657, 107, 6, 2],
]


@require_torch
@slow
class IndicTrans2ModelIntegrationTestOld(unittest.TestCase):
    def _logits_and_greedy_ids(self, checkpoint, input_ids, decoder_input_ids):
        model = IndicTrans2ForConditionalGeneration.from_pretrained(checkpoint).to(torch_device).eval()
        input_ids = torch.tensor(input_ids, device=torch_device)
        decoder_input_ids = torch.tensor(decoder_input_ids, device=torch_device)
        with torch.no_grad():
            logits = model(
                input_ids=input_ids, attention_mask=input_ids.ne(1), decoder_input_ids=decoder_input_ids
            ).logits
        generated_ids = model.generate(
            input_ids=input_ids, attention_mask=input_ids.ne(1), num_beams=1, do_sample=False, max_new_tokens=64
        )
        return logits, generated_ids.tolist()

    def test_en_indic_200m(self):
        """Distilled checkpoint: tied head and embedding layer norm."""
        logits, generated_ids = self._logits_and_greedy_ids(EN_INDIC_200M, EN_HIN_INPUT_IDS, EN_HIN_DECODER_INPUT_IDS)
        self.assertEqual(logits.shape, torch.Size((2, 4, 122672)))
        expected_slice = torch.tensor(
            [
                [[-1.6891, -1.6938, 2.5874], [-2.1908, -2.1938, 5.6155], [-1.4228, -1.4234, 12.4677]],
                [[-1.1715, -1.1695, 2.6786], [-1.0598, -1.0601, 1.2188], [-0.9735, -0.9736, 0.5325]],
            ],
            device=torch_device,
        )
        torch.testing.assert_close(logits[:, :3, :3], expected_slice, rtol=TOLERANCE, atol=TOLERANCE)
        self.assertListEqual(generated_ids, EN_HIN_EXPECTED_IDS)

    def test_en_indic_1b(self):
        """1B checkpoint: untied head and no embedding layer norm."""
        logits, generated_ids = self._logits_and_greedy_ids(EN_INDIC_1B, EN_HIN_INPUT_IDS, EN_HIN_DECODER_INPUT_IDS)
        self.assertEqual(logits.shape, torch.Size((2, 4, 122672)))
        expected_slice = torch.tensor(
            [
                [[-1.5211, -1.5211, 1.1664], [-1.8431, -1.8428, 6.2975], [-0.0890, -0.0889, 13.7889]],
                [[-0.5158, -0.5157, 1.1891], [-0.2589, -0.2587, 2.2713], [-0.5233, -0.5233, -0.6019]],
            ],
            device=torch_device,
        )
        torch.testing.assert_close(logits[:, :3, :3], expected_slice, rtol=TOLERANCE, atol=TOLERANCE)
        self.assertListEqual(generated_ids, EN_HIN_EXPECTED_IDS)

    def test_indic_en_200m(self):
        """Indic to English: the source vocabulary is larger than the target one."""
        # "नमस्ते।" and "जब मैं छोटा था, तब मैं हर दिन पार्क जाया करता था।", Hindi to English.
        input_ids = [
            [1] * 12 + [8, 4, 41881, 7, 2],
            [8, 4, 762, 152, 7838, 121, 6, 1932, 152, 456, 245, 4463, 11556, 423, 121, 7, 2],
        ]
        logits, generated_ids = self._logits_and_greedy_ids(
            INDIC_EN_200M, input_ids, [[2, 7926, 4, 2], [2, 397, 18, 24]]
        )
        self.assertEqual(logits.shape, torch.Size((2, 4, 32296)))
        expected_slice = torch.tensor(
            [
                [[-1.4625, -1.4648, 2.5020], [-2.3383, -2.3386, 7.9625], [-1.4994, -1.4998, 11.1007]],
                [[-0.6406, -0.6402, 0.7879], [-1.1613, -1.1613, -1.6928], [-0.9751, -0.9746, -1.1046]],
            ],
            device=torch_device,
        )
        torch.testing.assert_close(logits[:, :3, :3], expected_slice, rtol=TOLERANCE, atol=TOLERANCE)
        # Decodes to "Hello." and "When I was young, I used to go to the park every day."
        expected_ids = [
            [2, 7926, 4, 2] + [1] * 13,
            [2, 397, 18, 24, 779, 6, 18, 194, 8, 181, 8, 5, 2784, 230, 117, 4, 2],
        ]
        self.assertListEqual(generated_ids, expected_ids)

    def test_beam_search_en_indic_1b(self):
        """Beam search; the second sentence gets a different translation than greedy decoding gives."""
        model = IndicTrans2ForConditionalGeneration.from_pretrained(EN_INDIC_1B).to(torch_device).eval()
        # "Hello." and "The committee, which met on 14 March 2024, approved a budget of $2,500,000 for 37 new schools.",
        # English to Tamil.
        input_ids = torch.tensor(
            [
                [1] * 22 + [4, 27, 7951, 5, 2],
                [4, 27, 18, 1408, 7, 94, 1047, 34, 717, 1243, 12668, 7, 1953, 14, 1907, 8, 461, 8844, 3706, 916, 5703, 22, 2859, 118, 1164, 5, 2],
            ],
            device=torch_device,
        )  # fmt: skip
        generated_ids = model.generate(
            input_ids=input_ids, attention_mask=input_ids.ne(1), num_beams=5, do_sample=False, max_new_tokens=128
        )
        # Decodes to "வணக்கம்." and "மார்ச் 14,2024 அன்று கூடிய இந்தக் குழு, 37 புதிய பள்ளிகளுக்கான $2,500,000 வரவு
        # செலவுத் திட்டத்திற்கு ஒப்புதல் அளித்தது."
        expected_ids = [
            [2, 13864, 3853, 4, 2] + [1] * 26,
            [2, 8905, 800, 16682, 10059, 8821, 5533, 9619, 12594, 5, 5486, 839, 8553, 3019, 5637, 1025, 14002, 23314, 1324, 4850, 938, 179, 15239, 183, 7402, 2104, 25198, 3373, 5947, 4, 2],
        ]  # fmt: skip
        self.assertListEqual(generated_ids.tolist(), expected_ids)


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
        batch_logits = self.model(**batch, decoder_input_ids=generated_ids).logits

        for i, sentence in enumerate(EN_SENTENCES):
            single = self.tokenizer(sentence, return_tensors="pt").to(torch_device)
            single_ids = self.model.generate(**single, num_beams=1, do_sample=False, max_new_tokens=64)
            length = single_ids.shape[1]
            self.assertListEqual(single_ids[0].tolist(), generated_ids[i, :length].tolist())
            self.assertTrue(generated_ids[i, length:].eq(self.tokenizer.pad_token_id).all())
            single_logits = self.model(**single, decoder_input_ids=single_ids).logits
            torch.testing.assert_close(single_logits[0], batch_logits[i, :length], rtol=1e-3, atol=1e-3)
