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
import tempfile
import unittest

from transformers import IndicTrans2Config, is_torch_available
from transformers.testing_utils import require_torch, slow, torch_device

from ...generation.test_utils import GenerationTesterMixin
from ...model_tester_config import ModelTesterConfigMixin
from ...test_configuration_common import ConfigTester
from ...test_modeling_common import ModelTesterMixin, ids_tensor
from ...test_pipeline_mixin import PipelineTesterMixin


if is_torch_available():
    import torch

    from transformers import IndicTrans2ForConditionalGeneration, IndicTrans2Model
    from transformers.models.indictrans2.modeling_indictrans2 import IndicTrans2Decoder, IndicTrans2Encoder


def prepare_indictrans2_inputs_dict(
    config,
    input_ids,
    decoder_input_ids,
    attention_mask=None,
    decoder_attention_mask=None,
):
    if attention_mask is None:
        attention_mask = input_ids.ne(config.pad_token_id)
    if decoder_attention_mask is None:
        decoder_attention_mask = decoder_input_ids.ne(config.pad_token_id)
    return {
        "input_ids": input_ids,
        "decoder_input_ids": decoder_input_ids,
        "attention_mask": attention_mask,
        "decoder_attention_mask": decoder_attention_mask,
    }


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

        config = self.get_config()
        inputs_dict = prepare_indictrans2_inputs_dict(config, input_ids, decoder_input_ids)
        return config, inputs_dict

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

    def create_and_check_decoder_model_past_large_inputs(self, config, inputs_dict):
        model = IndicTrans2Model(config=config).get_decoder().to(torch_device).eval()
        input_ids = inputs_dict["input_ids"]
        attention_mask = inputs_dict["attention_mask"]

        outputs = model(input_ids, attention_mask=attention_mask, use_cache=True)
        output, cache = outputs.to_tuple()

        next_tokens = ids_tensor((self.batch_size, 3), config.vocab_size)
        next_attn_mask = ids_tensor((self.batch_size, 3), 2)

        next_input_ids = torch.cat([input_ids, next_tokens], dim=-1)
        next_attention_mask = torch.cat([attention_mask, next_attn_mask], dim=-1)

        output_from_no_past = model(next_input_ids, attention_mask=next_attention_mask)["last_hidden_state"]
        output_from_past = model(next_tokens, attention_mask=next_attention_mask, cache=cache)["last_hidden_state"]

        random_slice_idx = ids_tensor((1,), output_from_past.shape[-1]).item()
        output_from_no_past_slice = output_from_no_past[:, -3:, random_slice_idx].detach()
        output_from_past_slice = output_from_past[:, :, random_slice_idx].detach()

        self.parent.assertTrue(output_from_past_slice.shape[1] == next_tokens.shape[1])
        torch.testing.assert_close(output_from_past_slice, output_from_no_past_slice, rtol=1e-2, atol=1e-2)

    def check_encoder_decoder_model_standalone(self, config, inputs_dict):
        model = IndicTrans2Model(config=config).to(torch_device).eval()
        outputs = model(**inputs_dict)

        encoder_last_hidden_state = outputs.encoder_last_hidden_state
        last_hidden_state = outputs.last_hidden_state

        with tempfile.TemporaryDirectory() as tmpdirname:
            encoder = model.get_encoder()
            encoder.save_pretrained(tmpdirname)
            encoder = IndicTrans2Encoder.from_pretrained(tmpdirname).to(torch_device)

        encoder_last_hidden_state_2 = encoder(inputs_dict["input_ids"], attention_mask=inputs_dict["attention_mask"])[
            0
        ]
        self.parent.assertTrue((encoder_last_hidden_state_2 - encoder_last_hidden_state).abs().max().item() < 1e-3)

        with tempfile.TemporaryDirectory() as tmpdirname:
            decoder = model.get_decoder()
            decoder.save_pretrained(tmpdirname)
            decoder = IndicTrans2Decoder.from_pretrained(tmpdirname).to(torch_device)

        last_hidden_state_2 = decoder(
            input_ids=inputs_dict["decoder_input_ids"],
            attention_mask=inputs_dict["decoder_attention_mask"],
            encoder_hidden_states=encoder_last_hidden_state,
            encoder_attention_mask=inputs_dict["attention_mask"],
        )[0]
        self.parent.assertTrue((last_hidden_state_2 - last_hidden_state).abs().max().item() < 1e-3)


@require_torch
class IndicTrans2ModelTest(ModelTesterMixin, GenerationTesterMixin, PipelineTesterMixin, unittest.TestCase):
    model_tester_class = IndicTrans2ModelTester
    all_model_classes = (IndicTrans2Model, IndicTrans2ForConditionalGeneration) if is_torch_available() else ()
    pipeline_model_mapping = (
        {
            "feature-extraction": IndicTrans2Model,
            "translation": IndicTrans2ForConditionalGeneration,
        }
        if is_torch_available()
        else {}
    )
    is_encoder_decoder = True
    # Separate source and target vocabularies; `resize_token_embeddings` raises instead (same pattern as I-BERT).
    test_resize_embeddings = False

    def setUp(self):
        self.model_tester = IndicTrans2ModelTester(self)
        self.config_tester = ConfigTester(self, config_class=IndicTrans2Config)

    def test_config(self):
        self.config_tester.run_common_tests()

    def test_config_loads_original_field_names(self):
        config = IndicTrans2Config(
            encoder_embed_dim=64,
            decoder_embed_dim=64,
            decoder_vocab_size=77,
            max_source_positions=30,
            max_target_positions=30,
            share_decoder_input_output_embed=False,
        )
        self.assertEqual(config.hidden_size, 64)
        self.assertEqual(config.vocab_size, 77)
        self.assertEqual(config.max_position_embeddings, 30)
        self.assertFalse(config.tie_word_embeddings)

    def test_untied_lm_head_without_layernorm_embedding(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs()
        config.tie_word_embeddings = False
        config.layernorm_embedding = False
        model = IndicTrans2ForConditionalGeneration(config).to(torch_device).eval()
        self.assertIsNone(model.model.encoder.layernorm_embedding)
        self.assertIsNone(model.model.decoder.layernorm_embedding)
        self.assertNotEqual(model.lm_head.weight.data_ptr(), model.model.decoder.embed_tokens.weight.data_ptr())

        with tempfile.TemporaryDirectory() as tmpdirname:
            model.save_pretrained(tmpdirname)
            _, info = IndicTrans2ForConditionalGeneration.from_pretrained(tmpdirname, output_loading_info=True)
        self.assertEqual(info["missing_keys"], set())
        self.assertEqual(info["unexpected_keys"], set())

    def test_separate_source_and_target_vocabularies(self):
        config, _ = self.model_tester.prepare_config_and_inputs()
        model = IndicTrans2ForConditionalGeneration(config)
        self.assertEqual(model.get_input_embeddings().num_embeddings, config.encoder_vocab_size)
        self.assertEqual(model.model.decoder.embed_tokens.num_embeddings, config.vocab_size)
        self.assertEqual(model.lm_head.out_features, config.vocab_size)
        self.assertEqual(model.lm_head.weight.data_ptr(), model.model.decoder.embed_tokens.weight.data_ptr())

    def test_resize_token_embeddings_raises(self):
        config, _ = self.model_tester.prepare_config_and_inputs()
        for model_class in self.all_model_classes:
            model = model_class(config)
            with self.assertRaises(NotImplementedError):
                model.resize_token_embeddings(config.vocab_size + 10)
            self.assertEqual(model.config.vocab_size, self.model_tester.vocab_size)

    def test_decoder_model_past_with_large_inputs(self):
        config_and_inputs = self.model_tester.prepare_config_and_inputs()
        self.model_tester.create_and_check_decoder_model_past_large_inputs(*config_and_inputs)

    def test_encoder_decoder_model_standalone(self):
        config_and_inputs = self.model_tester.prepare_config_and_inputs_for_common()
        self.model_tester.check_encoder_decoder_model_standalone(*config_and_inputs)

    def test_inputs_embeds(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()

        for model_class in self.all_model_classes:
            model = model_class(config)
            model.to(torch_device)
            model.eval()

            inputs = copy.deepcopy(self._prepare_for_class(inputs_dict, model_class))
            encoder_input_ids = inputs.pop("input_ids")
            decoder_input_ids = inputs.pop("decoder_input_ids")

            inputs["inputs_embeds"] = model.get_input_embeddings()(encoder_input_ids)
            inputs["decoder_inputs_embeds"] = model.get_decoder().get_input_embeddings()(decoder_input_ids)

            with torch.no_grad():
                model(**inputs)[0]

    def test_inputs_embeds_matches_input_ids(self):
        # The common test embeds decoder ids with the encoder table, which is a different vocabulary here.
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


TOLERANCE = 1e-4


@require_torch
@slow
class IndicTrans2ModelIntegrationTest(unittest.TestCase):
    # TODO: point to a Hub PR revision that carries a converted `config.json` once one exists
    checkpoint = "ai4bharat/indictrans2-en-indic-dist-200M"
    revision = "2cfd0a20057756d756bf3e53528f492afc52f91a"

    # "eng_Latn hin_Deva Hello ." and "eng_Latn hin_Deva When I was young , I used to go to the park every day .",
    # tokenized by the original IndicTrans2 tokenizer and left-padded to the same length.
    input_ids = [
        [1] * 13 + [4, 15, 7951, 5, 2],
        [4, 15, 414, 24, 33, 796, 7, 24, 210, 9, 197, 9, 6, 2805, 247, 131, 5, 2],
    ]

    def test_inference_logits(self):
        model = IndicTrans2ForConditionalGeneration.from_pretrained(self.checkpoint, revision=self.revision)
        model.to(torch_device).eval()
        input_ids = torch.tensor(self.input_ids, device=torch_device)
        decoder_input_ids = torch.tensor(
            [[2, 24630, 6, 2], [2, 745, 137, 7814]],
            device=torch_device,
        )
        with torch.no_grad():
            logits = model(
                input_ids=input_ids, attention_mask=input_ids.ne(1), decoder_input_ids=decoder_input_ids
            ).logits
        self.assertEqual(logits.shape, torch.Size((2, 4, 122672)))

        # Reference values from the original remote-code implementation (fp32, CPU, eager attention).
        expected_slice = torch.tensor(
            [
                [[-1.6891, -1.6938, 2.5874], [-2.1908, -2.1938, 5.6155], [-1.4228, -1.4234, 12.4677]],
                [[-1.1715, -1.1695, 2.6786], [-1.0598, -1.0601, 1.2188], [-0.9735, -0.9736, 0.5325]],
            ],
            device=torch_device,
        )
        torch.testing.assert_close(logits[:, :3, :3], expected_slice, rtol=TOLERANCE, atol=TOLERANCE)

    def test_greedy_generation(self):
        model = IndicTrans2ForConditionalGeneration.from_pretrained(self.checkpoint, revision=self.revision)
        model.to(torch_device).eval()
        input_ids = torch.tensor(self.input_ids, device=torch_device)
        generated_ids = model.generate(
            input_ids=input_ids, attention_mask=input_ids.ne(1), num_beams=1, do_sample=False, max_new_tokens=64
        )

        # Reference ids from the original implementation; they decode to "नमस्कार।" and
        # "जब मैं छोटा था, मैं हर दिन पार्क जाता था।".
        expected_ids = [
            [2, 24630, 6, 2] + [1] * 10,
            [2, 745, 137, 7814, 107, 5, 137, 439, 228, 4441, 657, 107, 6, 2],
        ]
        self.assertListEqual(generated_ids.tolist(), expected_ids)
