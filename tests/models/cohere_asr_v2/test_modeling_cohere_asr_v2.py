# Copyright 2026 Cohere and the HuggingFace Inc. team. All rights reserved.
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
"""Testing suite for the PyTorch Cohere ASR v2 model."""

import copy
import json
import unittest
from pathlib import Path

import pytest
from parameterized import parameterized

from transformers import (
    AutoProcessor,
    CohereAsrV2Config,
    CohereAsrV2EncoderConfig,
    is_torch_available,
)
from transformers.testing_utils import (
    require_flash_attn,
    require_torch,
    require_torch_accelerator,
    slow,
    torch_device,
)

from ..._helpers import floats_tensor, random_attention_mask
from ...test_configuration_common import ConfigTester
from ...test_memory_cleanup_mixin import MemoryCleanupMixin
from ...test_modeling_common import GenerationTesterMixin, ModelTesterMixin
from ...test_pipeline_mixin import PipelineTesterMixin


if is_torch_available():
    import torch

    from transformers import (
        CohereAsrV2AlignmentLogits,
        CohereAsrV2Encoder,
        CohereAsrV2ForConditionalGeneration,
        CohereAsrV2Model,
        EncoderDecoderCache,
    )
    from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import CohereAsrV2EncoderConvolutionModule


class CohereAsrV2EncoderModelTester:
    def __init__(
        self,
        parent,
        batch_size=13,
        seq_length=1024,
        is_training=True,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=192,
        conv_kernel_size=9,
        subsampling_factor=8,
        subsampling_conv_channels=32,
        num_mel_bins=80,
        max_position_embeddings=512,
    ):
        self.parent = parent
        self.batch_size = batch_size
        self.seq_length = seq_length
        self.is_training = is_training
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = intermediate_size
        self.conv_kernel_size = conv_kernel_size
        self.subsampling_factor = subsampling_factor
        self.subsampling_conv_channels = subsampling_conv_channels
        self.num_mel_bins = num_mel_bins
        self.max_position_embeddings = max_position_embeddings

        self.output_seq_length = seq_length // subsampling_factor
        self.encoder_seq_length = self.output_seq_length
        self.key_length = self.output_seq_length

    def prepare_config_and_inputs(self):
        input_features = floats_tensor([self.batch_size, self.seq_length, self.num_mel_bins])
        attention_mask = random_attention_mask([self.batch_size, self.seq_length])
        return self.get_config(), input_features, attention_mask

    def get_config(self):
        return CohereAsrV2EncoderConfig(
            hidden_size=self.hidden_size,
            num_hidden_layers=self.num_hidden_layers,
            num_attention_heads=self.num_attention_heads,
            intermediate_size=self.intermediate_size,
            conv_kernel_size=self.conv_kernel_size,
            subsampling_factor=self.subsampling_factor,
            subsampling_conv_channels=self.subsampling_conv_channels,
            num_mel_bins=self.num_mel_bins,
            max_position_embeddings=self.max_position_embeddings,
        )

    def create_and_check_model(self, config, input_features, attention_mask):
        model = CohereAsrV2Encoder(config=config).to(torch_device).eval()
        with torch.no_grad():
            result = model(input_features, attention_mask=attention_mask, output_hidden_states=True)
        self.parent.assertEqual(
            result.last_hidden_state.shape, (self.batch_size, self.output_seq_length, config.hidden_size)
        )
        # hidden_states are the block outputs *before* the final norm (where the word timestamp head reads the encoder),
        # so the last one is not tied to last_hidden_state.
        self.parent.assertEqual(len(result.hidden_states), config.num_hidden_layers + 1)
        torch.testing.assert_close(model.out_norm(result.hidden_states[-1]), result.last_hidden_state)

    def prepare_config_and_inputs_for_common(self):
        config, input_features, attention_mask = self.prepare_config_and_inputs()
        return config, {"input_features": input_features, "attention_mask": attention_mask}


@require_torch
class CohereAsrV2EncoderModelTest(ModelTesterMixin, unittest.TestCase):
    all_model_classes = (CohereAsrV2Encoder,) if is_torch_available() else ()
    test_resize_embeddings = False

    def setUp(self):
        self.model_tester = CohereAsrV2EncoderModelTester(self)
        self.config_tester = ConfigTester(self, config_class=CohereAsrV2EncoderConfig, has_text_modality=False)

    def test_config(self):
        self.config_tester.run_common_tests()

    def test_model(self):
        self.model_tester.create_and_check_model(*self.model_tester.prepare_config_and_inputs())

    @unittest.skip(reason="CohereAsrV2Encoder does not use inputs_embeds")
    def test_model_get_set_embeddings(self):
        pass

    def test_conv_module_masked_batch_norm(self):
        config = self.model_tester.get_config()
        ref_module = CohereAsrV2EncoderConvolutionModule(config).to(torch_device).train()
        padded_module = copy.deepcopy(ref_module).train()

        valid_len, padded_len = 7, 15
        torch.manual_seed(0)
        x_unpadded = torch.randn(1, valid_len, config.hidden_size, device=torch_device, requires_grad=True)
        x_padded = torch.full((1, padded_len, config.hidden_size), 123.45, device=torch_device)
        x_padded[:, :valid_len, :] = x_unpadded.detach()
        x_padded.requires_grad_(True)

        attention_mask = torch.zeros((1, 1, 1, padded_len), dtype=torch.bool, device=torch_device)
        attention_mask[:, :, :, :valid_len] = True

        out_unpadded = ref_module(x_unpadded, attention_mask=None)
        out_padded = padded_module(x_padded, attention_mask=attention_mask)
        torch.testing.assert_close(out_padded[:, :valid_len, :], out_unpadded, atol=1e-4, rtol=1e-4)

        out_unpadded.sum().backward()
        out_padded[:, :valid_len, :].sum().backward()
        torch.testing.assert_close(x_padded.grad[:, :valid_len, :], x_unpadded.grad, atol=1e-4, rtol=1e-4)
        for p_pad, p_ref in zip(padded_module.parameters(), ref_module.parameters()):
            torch.testing.assert_close(p_pad.grad, p_ref.grad, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(padded_module.norm.running_mean, ref_module.norm.running_mean, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(padded_module.norm.running_var, ref_module.norm.running_var, atol=1e-4, rtol=1e-4)
        self.assertEqual(padded_module.norm.num_batches_tracked, ref_module.norm.num_batches_tracked)

        # Eval mode: padded positions after norm stay zeroed
        padded_module.eval()
        captured = {}
        hook = padded_module.activation.register_forward_pre_hook(
            lambda _mod, inputs: captured.setdefault("post_norm", inputs[0].detach())
        )
        try:
            with torch.no_grad():
                _ = padded_module(x_padded, attention_mask=attention_mask)
        finally:
            hook.remove()
        self.assertTrue(torch.all(captured["post_norm"][:, :, valid_len:] == 0.0))

        # Edge cases: all-masked (valid_count == 0) and single-valid-frame (valid_count == 1)
        for valid_count in (0, 1):
            edge_module = CohereAsrV2EncoderConvolutionModule(config).to(torch_device).train()
            x_edge = torch.randn(2, 5, config.hidden_size, device=torch_device, requires_grad=True)
            mask_edge = torch.zeros((2, 1, 1, 5), dtype=torch.bool, device=torch_device)
            if valid_count == 1:
                mask_edge[0, :, :, :1] = True
            out_edge = edge_module(x_edge, attention_mask=mask_edge)
            self.assertTrue(torch.isfinite(out_edge).all())
            out_edge.sum().backward()
            self.assertTrue(torch.isfinite(x_edge.grad).all())
            self.assertTrue(torch.isfinite(edge_module.norm.running_mean).all())
            self.assertTrue(torch.isfinite(edge_module.norm.running_var).all())


class CohereAsrV2ModelTester:
    def __init__(
        self,
        parent,
        batch_size=3,
        seq_length=256,
        is_training=False,
        encoder_config={
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "conv_kernel_size": 9,
            "subsampling_factor": 4,
            "subsampling_conv_channels": 8,
            "num_mel_bins": 8,
            "max_position_embeddings": 512,
        },
        vocab_size=147,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=512,
        decoder_start_token_id=85,
        bos_token_id=98,
        eos_token_id=98,
        pad_token_id=0,
        word_timestamp_layer=0,
        word_timestamp_vocab_size=11,
        word_boundary_layer=1,
        word_boundary_hidden_size=8,
        word_boundary_dilations=(1, 2),
    ):
        self.parent = parent
        self.batch_size = batch_size
        self.seq_length = seq_length
        self.is_training = is_training
        self.encoder_config = encoder_config
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.max_position_embeddings = max_position_embeddings
        self.decoder_start_token_id = decoder_start_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id
        self.word_timestamp_layer = word_timestamp_layer
        self.word_timestamp_vocab_size = word_timestamp_vocab_size
        self.word_boundary_layer = word_boundary_layer
        self.word_boundary_hidden_size = word_boundary_hidden_size
        self.word_boundary_dilations = word_boundary_dilations

        self.num_mel_bins = encoder_config["num_mel_bins"]
        self.encoder_seq_length = seq_length // encoder_config["subsampling_factor"]
        self.decoder_seq_length = 1
        self.decoder_key_length = 1
        self.key_length = self.encoder_seq_length

    def get_config(self):
        return CohereAsrV2Config(
            encoder_config=self.encoder_config,
            decoder_config={
                "vocab_size": self.vocab_size,
                "hidden_size": self.hidden_size,
                "intermediate_size": self.intermediate_size,
                "num_hidden_layers": self.num_hidden_layers,
                "num_attention_heads": self.num_attention_heads,
                "num_key_value_heads": self.num_key_value_heads,
                "head_dim": self.head_dim,
                "max_position_embeddings": self.max_position_embeddings,
                "pad_token_id": self.pad_token_id,
                "bos_token_id": self.bos_token_id,
                "eos_token_id": self.eos_token_id,
            },
            vocab_size=self.vocab_size,
            decoder_start_token_id=self.decoder_start_token_id,
            bos_token_id=self.bos_token_id,
            eos_token_id=self.eos_token_id,
            pad_token_id=self.pad_token_id,
            alignment_head_config={
                "word_timestamp_layer": self.word_timestamp_layer,
                "vocab_size": self.word_timestamp_vocab_size,
                "word_boundary_layer": self.word_boundary_layer,
                "hidden_size": self.word_boundary_hidden_size,
                "word_boundary_dilations": self.word_boundary_dilations,
            },
        )

    def prepare_config_and_inputs(self):
        input_features = floats_tensor([self.batch_size, self.seq_length, self.num_mel_bins], scale=1.0)
        attention_mask = random_attention_mask([self.batch_size, self.seq_length])
        decoder_input_ids = torch.tensor(self.batch_size * [[self.decoder_start_token_id]], device=torch_device)
        decoder_attention_mask = decoder_input_ids.ne(self.pad_token_id)
        return self.get_config(), input_features, attention_mask, decoder_input_ids, decoder_attention_mask

    def prepare_config_and_inputs_for_common(self):
        config, input_features, _, decoder_input_ids, decoder_attention_mask = self.prepare_config_and_inputs()
        inputs_dict = {
            "input_features": input_features,
            "decoder_input_ids": decoder_input_ids,
            "decoder_attention_mask": decoder_attention_mask,
        }
        return config, inputs_dict


@require_torch
class CohereAsrV2ModelTest(ModelTesterMixin, GenerationTesterMixin, PipelineTesterMixin, unittest.TestCase):
    all_model_classes = (CohereAsrV2Model, CohereAsrV2ForConditionalGeneration) if is_torch_available() else ()
    all_generative_model_classes = (CohereAsrV2ForConditionalGeneration,) if is_torch_available() else ()
    pipeline_model_mapping = (
        {
            "automatic-speech-recognition": CohereAsrV2ForConditionalGeneration,
            "feature-extraction": CohereAsrV2Model,
        }
        if is_torch_available()
        else {}
    )
    is_encoder_decoder = True
    # the word timestamp and word boundary heads take no part in the loss
    test_all_params_have_gradient = False

    def setUp(self):
        self.model_tester = CohereAsrV2ModelTester(self)
        self.config_tester = ConfigTester(self, config_class=CohereAsrV2Config, has_text_modality=False)

    def test_config(self):
        self.config_tester.run_common_tests()

    def prepare_config_and_inputs_for_generate(self, batch_size=2):
        # `generate` needs a decoder prompt: the start token, which generation would otherwise begin with
        config, inputs_dict = super().prepare_config_and_inputs_for_generate(batch_size=batch_size)
        inputs_dict["decoder_input_ids"] = torch.full(
            (batch_size, 1), config.decoder_start_token_id, dtype=torch.long, device=torch_device
        )
        return config, inputs_dict

    def _check_cache_for_generate(self, batch_size, cache, seq_length, config):
        # only self-attention uses grouped-query attention; cross-attention caches `num_attention_heads` heads
        self.assertIsInstance(cache, EncoderDecoderCache)
        super()._check_cache_for_generate(batch_size, cache.self_attention_cache, seq_length, config)
        cross_config = copy.deepcopy(config.get_text_config(decoder=True))
        cross_config.num_key_value_heads = cross_config.num_attention_heads
        super()._check_cache_for_generate(batch_size, cache.cross_attention_cache, None, cross_config)

    # The shared generation checks read dimensions from the config for each side of the model.
    def _check_attentions_for_generate(
        self, batch_size, attentions, prompt_length, output_length, config, decoder_cache
    ):
        super()._check_attentions_for_generate(
            batch_size, attentions, prompt_length, output_length, config.decoder_config, decoder_cache
        )

    def _check_encoder_attention_for_generate(self, attentions, batch_size, config, prompt_length):
        super()._check_encoder_attention_for_generate(attentions, batch_size, config.encoder_config, prompt_length)

    def _check_hidden_states_for_generate(
        self, batch_size, hidden_states, prompt_length, output_length, config, use_cache=False
    ):
        super()._check_hidden_states_for_generate(
            batch_size, hidden_states, prompt_length, output_length, config.decoder_config, use_cache
        )

    def _check_encoder_hidden_states_for_generate(self, hidden_states, batch_size, config, prompt_length):
        super()._check_encoder_hidden_states_for_generate(
            hidden_states, batch_size, config.encoder_config, prompt_length
        )

    # Overridden: the model takes `input_features` and `decoder_input_ids`, and its vocabulary size is in the decoder config
    def test_resize_tokens_embeddings(self):
        (
            original_config,
            inputs_dict,
        ) = self.model_tester.prepare_config_and_inputs_for_common()
        if not self.test_resize_embeddings:
            self.skipTest(reason="test_resize_embeddings is False")

        for model_class in self.all_model_classes:
            config = copy.deepcopy(original_config)
            model = model_class(config)
            model.to(torch_device)

            if self.model_tester.is_training is False:
                model.eval()

            model_vocab_size = config.get_text_config().vocab_size
            # Retrieve the embeddings and clone theme
            model_embed = model.resize_token_embeddings(model_vocab_size)
            cloned_embeddings = model_embed.weight.clone()

            # Check that resizing the token embeddings with a larger vocab size increases the model's vocab size
            model_embed = model.resize_token_embeddings(model_vocab_size + 10)
            self.assertEqual(model.config.get_text_config().vocab_size, model_vocab_size + 10)
            # Check that it actually resizes the embeddings matrix
            self.assertEqual(model_embed.weight.shape[0], cloned_embeddings.shape[0] + 10)
            # Check that the model can still do a forward pass successfully (every parameter should be resized)
            model(**self._prepare_for_class(inputs_dict, model_class))

            # Check that resizing the token embeddings with a smaller vocab size decreases the model's vocab size
            model_embed = model.resize_token_embeddings(model_vocab_size - 15)
            self.assertEqual(model.config.get_text_config().vocab_size, model_vocab_size - 15)
            # Check that it actually resizes the embeddings matrix
            self.assertEqual(model_embed.weight.shape[0], cloned_embeddings.shape[0] - 15)

            # make sure that decoder_input_ids are resized
            if "decoder_input_ids" in inputs_dict:
                inputs_dict["decoder_input_ids"].clamp_(max=model_vocab_size - 15 - 1)
            model(**self._prepare_for_class(inputs_dict, model_class))

            # Check that adding and removing tokens has not modified the first part of the embedding matrix.
            models_equal = True
            for p1, p2 in zip(cloned_embeddings, model_embed.weight):
                if p1.data.ne(p2.data).sum() > 0:
                    models_equal = False

            self.assertTrue(models_equal)

    # Overridden for the same reasons as `test_resize_tokens_embeddings`
    def test_resize_embeddings_untied(self):
        (
            original_config,
            inputs_dict,
        ) = self.model_tester.prepare_config_and_inputs_for_common()
        if not self.test_resize_embeddings:
            self.skipTest(reason="test_resize_embeddings is False")

        original_config.tie_word_embeddings = False

        # if model cannot untied embeddings -> leave test
        if original_config.tie_word_embeddings:
            self.skipTest(reason="Model cannot untie embeddings")

        for model_class in self.all_model_classes:
            config = copy.deepcopy(original_config)
            model = model_class(config).to(torch_device)
            model.eval()

            # if no output embeddings -> leave test
            if model.get_output_embeddings() is None:
                continue

            # Check that resizing the token embeddings with a larger vocab size increases the model's vocab size
            model_vocab_size = config.get_text_config().vocab_size
            model.resize_token_embeddings(model_vocab_size + 10)
            self.assertEqual(model.config.get_text_config().vocab_size, model_vocab_size + 10)
            output_embeds = model.get_output_embeddings()
            self.assertEqual(output_embeds.weight.shape[0], model_vocab_size + 10)
            # Check bias if present
            if output_embeds.bias is not None:
                self.assertEqual(output_embeds.bias.shape[0], model_vocab_size + 10)
            # Check that the model can still do a forward pass successfully (every parameter should be resized)
            model(**self._prepare_for_class(inputs_dict, model_class))

            # Check that resizing the token embeddings with a smaller vocab size decreases the model's vocab size
            model.resize_token_embeddings(model_vocab_size - 15)
            self.assertEqual(model.config.get_text_config().vocab_size, model_vocab_size - 15)
            # Check that it actually resizes the embeddings matrix
            output_embeds = model.get_output_embeddings()
            self.assertEqual(output_embeds.weight.shape[0], model_vocab_size - 15)
            # Check bias if present
            if output_embeds.bias is not None:
                self.assertEqual(output_embeds.bias.shape[0], model_vocab_size - 15)
            # Check that the model can still do a forward pass successfully (every parameter should be resized)
            if "decoder_input_ids" in inputs_dict:
                inputs_dict["decoder_input_ids"].clamp_(max=model_vocab_size - 15 - 1)
            # Check that the model can still do a forward pass successfully (every parameter should be resized)
            model(**self._prepare_for_class(inputs_dict, model_class))

    @unittest.skip(reason="The encoder-decoder requires the audio features directly and can not work on ids only.")
    def test_generate_without_input_ids(self):
        pass

    @parameterized.expand([("linear",), ("dynamic",), ("yarn",)])
    @unittest.skip(reason="The test passes token ids as the first input, which is the spectrogram here.")
    def test_model_rope_scaling_from_config(self, scaling_type):
        pass

    def test_training_loss_no_double_shift(self):
        # forward shifts labels into decoder_input_ids, so loss must be plain CE against the labels (no second shift)
        from torch.nn import CrossEntropyLoss

        from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import CohereAsrV2EncoderModelOutput

        config = self.model_tester.get_config()
        torch.manual_seed(0)
        model = CohereAsrV2ForConditionalGeneration(config).to(torch_device).eval()
        vocab_size = config.vocab_size

        bsz, enc_len, dec_len = 2, 10, 6
        encoder_outputs = CohereAsrV2EncoderModelOutput(
            last_hidden_state=torch.randn(bsz, enc_len, config.encoder_config.hidden_size, device=torch_device),
            attention_mask=torch.ones(bsz, enc_len, device=torch_device),
        )
        labels = torch.randint(3, vocab_size, (bsz, dec_len), device=torch_device)
        padded = labels.clone()
        padded[0, -1] = -100
        padded[1, -2:] = -100

        def aligned_ce(logits, lbl):
            return CrossEntropyLoss()(logits.reshape(-1, vocab_size), lbl.reshape(-1))

        def double_shift_ce(logits, lbl):
            return CrossEntropyLoss()(logits[..., :-1, :].reshape(-1, vocab_size), lbl[..., 1:].reshape(-1))

        for lbl in (labels, padded):
            with torch.no_grad():
                out = model(encoder_outputs=encoder_outputs, labels=lbl, use_cache=False)
            self.assertTrue(torch.allclose(out.loss, aligned_ce(out.logits, lbl)))
            self.assertFalse(torch.allclose(out.loss, double_shift_ce(out.logits, lbl)))

    def test_encoder_outputs_as_tuple(self):
        # as in Bart, `encoder_outputs` can be a tuple; the mask of the encoder frames then comes from `attention_mask`
        config, input_features, attention_mask, decoder_input_ids, _ = self.model_tester.prepare_config_and_inputs()
        model = CohereAsrV2Model(config).to(torch_device).eval()
        with torch.no_grad():
            expected = model(input_features, attention_mask=attention_mask, decoder_input_ids=decoder_input_ids)
            encoder_outputs = model.encoder(input_features, attention_mask=attention_mask)
            outputs = model(
                encoder_outputs=(encoder_outputs.last_hidden_state,),
                attention_mask=attention_mask,
                decoder_input_ids=decoder_input_ids,
            )
        torch.testing.assert_close(outputs.last_hidden_state, expected.last_hidden_state)

    @require_flash_attn
    @require_torch_accelerator
    @pytest.mark.flash_attn_test
    @slow
    def test_flash_attn_2_from_config(self):
        # without an "attention_mask" input, the common test masks with `ones_like(input_features)` (one value per mel
        # bin); the encoder needs one per frame
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        inputs_dict["attention_mask"] = torch.ones(
            inputs_dict["input_features"].shape[:2], dtype=torch.long, device=torch_device
        )
        self.model_tester.prepare_config_and_inputs_for_common = lambda: (config, inputs_dict)
        self.flash_attn_from_config(attn_implementation="flash_attention_2")

    @unittest.skip(
        reason="The test upcasts the parameters but not the buffers: BatchNorm1d's weight and running_mean differ in dtype."
    )
    def test_flash_attn_2_fp32_ln(self):
        pass

    def test_reverse_loading_mapping(self):
        # the renaming rules of the word timestamp and word boundary heads need the heads, which only the generation
        # model has
        super().test_reverse_loading_mapping(skip_base_model=True)

    def _word_timestamp_model_and_inputs(self):
        config, input_features, attention_mask, decoder_input_ids, _ = self.model_tester.prepare_config_and_inputs()
        model = CohereAsrV2ForConditionalGeneration(config).to(torch_device).eval()
        return model, input_features, attention_mask, decoder_input_ids

    def test_word_timestamp_logits(self):
        model, input_features, attention_mask, _ = self._word_timestamp_model_and_inputs()
        with torch.no_grad():
            encoder_outputs = model.model.encoder(
                input_features, attention_mask=attention_mask, output_hidden_states=True
            )
            logits = model.get_alignment_logits(encoder_outputs, input_features, attention_mask).word_timestamp_logits
            # block 0's output, before the encoder's final norm
            expected = model.alignment_head.word_timestamp_head["0"](encoder_outputs.hidden_states[1])
        self.assertEqual(logits.shape, (self.model_tester.batch_size, self.model_tester.encoder_seq_length, 11))
        torch.testing.assert_close(logits, expected)
        # the CTC head alone, as a CTC-only runtime computes it
        ctc_only = model.get_word_timestamp_logits(encoder_outputs)
        torch.testing.assert_close(ctc_only.word_timestamp_logits, logits)
        self.assertIsNone(ctc_only.word_boundary_logits)

    def test_generate_returns_alignment_logits(self):
        model, input_features, attention_mask, decoder_input_ids = self._word_timestamp_model_and_inputs()
        kwargs = {"decoder_input_ids": decoder_input_ids, "max_new_tokens": 5, "do_sample": False}
        sequences = model.generate(input_features=input_features, attention_mask=attention_mask, **kwargs)
        outputs = model.generate(
            input_features=input_features, attention_mask=attention_mask, return_alignment_logits=True, **kwargs
        )
        torch.testing.assert_close(outputs.sequences, sequences)
        with torch.no_grad():
            encoder_outputs = model.model.encoder(
                input_features, attention_mask=attention_mask, output_hidden_states=True
            )
            expected = model.get_alignment_logits(encoder_outputs, input_features, attention_mask)
        torch.testing.assert_close(outputs.alignment_logits.word_timestamp_logits, expected.word_timestamp_logits)
        torch.testing.assert_close(outputs.alignment_logits.word_boundary_logits, expected.word_boundary_logits)
        with self.assertRaisesRegex(ValueError, "one sequence per input"):
            model.generate(input_features=input_features, return_alignment_logits=True, num_beams=2, **kwargs)

    def test_generate_returns_word_timestamp_logits_only(self):
        model, input_features, attention_mask, decoder_input_ids = self._word_timestamp_model_and_inputs()
        kwargs = {"decoder_input_ids": decoder_input_ids, "max_new_tokens": 5, "do_sample": False}
        both = model.generate(
            input_features=input_features, attention_mask=attention_mask, return_alignment_logits=True, **kwargs
        )
        ctc_only = model.generate(
            input_features=input_features, attention_mask=attention_mask, return_word_timestamp_logits=True, **kwargs
        )
        torch.testing.assert_close(ctc_only.sequences, both.sequences)
        torch.testing.assert_close(
            ctc_only.alignment_logits.word_timestamp_logits, both.alignment_logits.word_timestamp_logits
        )
        self.assertIsNone(ctc_only.alignment_logits.word_boundary_logits)
        # `return_alignment_logits` takes precedence
        outputs = model.generate(
            input_features=input_features,
            attention_mask=attention_mask,
            return_alignment_logits=True,
            return_word_timestamp_logits=True,
            **kwargs,
        )
        self.assertIsNotNone(outputs.alignment_logits.word_boundary_logits)
        with self.assertRaisesRegex(ValueError, "one sequence per input"):
            model.generate(input_features=input_features, return_word_timestamp_logits=True, num_beams=2, **kwargs)


BOUNDARY_HEAD_DELTA = 0.0201  # two 10 ms spectrogram frames


@require_torch
@slow
class CohereAsrV2IntegrationTest(MemoryCleanupMixin, unittest.TestCase):
    """
    reproducer (writes the fixtures): https://gist.github.com/shaun-cassini-cohere/2ddda77f7effaf74c990f3034362163d
    """

    checkpoint = "CohereLabs/cohere-transcribe-2.0-nano"
    audio_url = "https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/resolve/main/"
    single = [("librispeech_mr_quilter.wav", "en")]
    batched = [("librispeech_mr_quilter.wav", "en"), ("mandarin_voxcpm_zh.wav", "zh")]
    fixtures_path = Path(__file__).parent.parent.parent / "fixtures/cohere_asr_v2"

    def load(self, dtype):
        processor = AutoProcessor.from_pretrained(self.checkpoint)
        model = CohereAsrV2ForConditionalGeneration.from_pretrained(self.checkpoint, dtype=dtype)
        return processor, model.to(torch_device).eval()

    def expected(self, name):
        with open(self.fixtures_path / f"{name}.json", encoding="utf-8") as f:
            return json.load(f)

    def generate(self, processor, model, clips, **kwargs):
        inputs = processor.apply_transcription_request(
            [self.audio_url + name for name, _ in clips], language=[language for _, language in clips]
        ).to(torch_device, dtype=model.dtype)
        with torch.no_grad():
            return inputs, model.generate(**inputs, **kwargs)

    def word_timestamps(self, processor, model, clips):
        inputs, outputs = self.generate(processor, model, clips, return_alignment_logits=True)
        index = inputs["audio_chunk_index"]
        words = {}
        ctc_logits = CohereAsrV2AlignmentLogits(word_timestamp_logits=outputs.alignment_logits.word_timestamp_logits)
        for timestamp_mode, alignment_logits in (("ctc", ctc_logits), ("boundary_head", outputs.alignment_logits)):
            aligned = processor.align_word_timestamps(
                processor.decode(outputs.sequences, skip_special_tokens=True),
                alignment_logits,
                inputs["attention_mask"],
                language=[clips[sample][1] for sample, _ in index],
                audio_chunk_index=index,
            )
            words[timestamp_mode] = [
                [[chunk["text"], *chunk["timestamp"]] for chunk in audio["chunks"]] for audio in aligned
            ]
        return outputs, index, words

    def test_transcription_single(self):
        expected = self.expected("expected_transcription_single")
        processor, model = self.load(torch.bfloat16)
        _, sequences = self.generate(processor, model, self.single)
        self.assertEqual(sequences.tolist(), expected["token_ids"])
        self.assertEqual(processor.decode(sequences, skip_special_tokens=True), expected["transcriptions"])

    def test_transcription_batched(self):
        # an English and a Mandarin audio, each with its own language
        expected = self.expected("expected_transcription_batched")
        processor, model = self.load(torch.bfloat16)
        _, sequences = self.generate(processor, model, self.batched)
        self.assertEqual(sequences.tolist(), expected["token_ids"])
        self.assertEqual(processor.decode(sequences, skip_special_tokens=True), expected["transcriptions"])

    # word times can move by a frame from one GPU to another in bfloat16, so these tests run in float32; each checks
    # the CTC times and the word boundary head's
    def test_word_timestamps_single(self):
        processor, model = self.load(torch.float32)
        _, _, words = self.word_timestamps(processor, model, self.single)
        self.assertEqual(words["ctc"], self.expected("expected_word_timestamps_single"))
        self.assertEqual(words["boundary_head"], self.expected("expected_word_timestamps_single_boundary_head"))

    def test_word_timestamps_batched(self):
        processor, model = self.load(torch.float32)
        _, _, words = self.word_timestamps(processor, model, self.batched)
        self.assertEqual(words["ctc"], self.expected("expected_word_timestamps_batched"))
        self.assertEqual(words["boundary_head"], self.expected("expected_word_timestamps_batched_boundary_head"))

    def test_long_audio(self):
        # 45 s are transcribed in two chunks, whose texts are joined and whose word times are shifted
        expected = self.expected("expected_long_audio")
        processor, model = self.load(torch.float32)
        outputs, index, words = self.word_timestamps(processor, model, [("obama_first_45_secs.mp3", "en")])
        self.assertEqual(outputs.sequences.tolist(), expected["token_ids"])
        transcriptions = processor.decode(outputs.sequences, skip_special_tokens=True, audio_chunk_index=index)
        self.assertEqual(transcriptions, expected["transcriptions"])
        self.assertEqual(words["ctc"], expected["words"])
        # the boundary head's times can move by a frame or two from one machine to another
        for got, want in zip(words["boundary_head"], self.expected("expected_long_audio_boundary_head")):
            self.assertEqual([word[0] for word in got], [word[0] for word in want])
            for (_, start, end), (_, expected_start, expected_end) in zip(got, want):
                self.assertAlmostEqual(start, expected_start, delta=BOUNDARY_HEAD_DELTA)
                self.assertAlmostEqual(end, expected_end, delta=BOUNDARY_HEAD_DELTA)

    def test_long_audio_given_text(self):
        # test_long_audio's transcript as a given text: aligned across the two chunks, its words get the times of the
        # chunk-by-chunk alignment (the word boundary head's within a spectrogram frame)
        expected = self.expected("expected_long_audio")
        expected_boundary_head = self.expected("expected_long_audio_boundary_head")
        processor, model = self.load(torch.float32)
        inputs = processor.apply_transcription_request(self.audio_url + "obama_first_45_secs.mp3", language="en")
        inputs = inputs.to(torch_device, dtype=model.dtype)
        self.assertEqual(inputs["audio_chunk_index"], [(0, 0), (0, 1)])
        with torch.no_grad():
            encoder_outputs = model.model.encoder(
                inputs["input_features"], attention_mask=inputs["attention_mask"], output_hidden_states=True
            )
            alignment_logits = model.get_alignment_logits(
                encoder_outputs, inputs["input_features"], inputs["attention_mask"]
            )
        ctc_logits = CohereAsrV2AlignmentLogits(word_timestamp_logits=alignment_logits.word_timestamp_logits)
        for logits, expected_words, delta in (
            (ctc_logits, expected["words"][0], 0.0),
            (alignment_logits, expected_boundary_head[0], BOUNDARY_HEAD_DELTA),
        ):
            aligned = processor.align_word_timestamps(
                expected["transcriptions"][0],
                logits,
                inputs["attention_mask"],
                language="en",
                audio_chunk_index=inputs["audio_chunk_index"],
            )
            self.assertIsNone(aligned["alignment_error"])
            words = [[chunk["text"], *chunk["timestamp"]] for chunk in aligned["chunks"]]
            self.assertEqual([word[0] for word in words], [word[0] for word in expected_words])
            for (_, start, end), (_, expected_start, expected_end) in zip(words, expected_words):
                self.assertAlmostEqual(start, expected_start, delta=delta)
                self.assertAlmostEqual(end, expected_end, delta=delta)
