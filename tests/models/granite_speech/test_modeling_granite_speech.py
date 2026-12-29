# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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
"""Testing suite for the IBM Granite Speech model."""

import unittest

import pytest

from transformers import (
    AutoProcessor,
    GraniteSpeechConfig,
    GraniteSpeechForConditionalGeneration,
    GraniteSpeechModel,
)
from transformers.testing_utils import (
    cleanup,
    require_torch,
    slow,
    torch_device,
)
from transformers.utils import (
    is_datasets_available,
    is_peft_available,
    is_torch_available,
)

from ..._helpers import floats_tensor
from ...alm_tester import ALMModelTest, ALMModelTester
from ...unittest_compat import UnittestCompatMixin


if is_torch_available():
    import torch

if is_datasets_available():
    from datasets import load_dataset


class GraniteSpeechModelTester(ALMModelTester):
    config_class = GraniteSpeechConfig
    base_model_class = GraniteSpeechModel
    conditional_generation_class = GraniteSpeechForConditionalGeneration

    audio_config_key = "encoder_config"

    small_config_overrides = {
        "projector_intermediate_size": 256,
        "projector_encoder_hidden_size": 32,
    }

    def create_audio_features(self, batch_size: int | None = None):
        # GraniteSpeech expects [B, seq_len, features] (time-first), unlike the standard [B, features, seq_len]
        return floats_tensor([self.batch_size, self.feat_seq_length, self.num_mel_bins])

    def get_audio_embeds_mask(self, audio_mask):
        # Projector: ceil(feat_seq_length / window_size) * (window_size // downsample_rate) tokens per sample.
        import math

        config = self.get_config()
        nblocks = math.ceil(self.feat_seq_length / config.window_size)
        num_audio_tokens = nblocks * (config.window_size // config.downsample_rate)
        return torch.ones([self.batch_size, num_audio_tokens], dtype=torch.long).to(torch_device)

    def create_and_check_granite_speech_model_fp16_forward(self, config, input_ids, input_features, attention_mask):
        model = GraniteSpeechForConditionalGeneration(config=config)
        model.to(torch_device)
        model.half()
        model.eval()
        logits = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            input_features=input_features,
            return_dict=True,
        )["logits"]
        self.parent.assertFalse(torch.isnan(logits).any().item())

    def create_and_check_granite_speech_model_fp16_autocast_forward(
        self,
        config,
        input_ids,
        input_features,
        attention_mask,
    ):
        config.dtype = torch.float16
        model = GraniteSpeechForConditionalGeneration(config=config)
        model.to(torch_device)
        model.eval()
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                input_features=input_features.to(torch.bfloat16),
                return_dict=True,
            )["logits"]
        self.parent.assertFalse(torch.isnan(logits).any().item())


@require_torch
class GraniteSpeechForConditionalGenerationModelTest(ALMModelTest, UnittestCompatMixin):
    """
    Model tester for `GraniteSpeechForConditionalGeneration`.
    """

    model_tester_class = GraniteSpeechModelTester
    pipeline_model_mapping = {"any-to-any": GraniteSpeechForConditionalGeneration} if is_torch_available() else {}

    @unittest.skip(
        reason="This test does not apply to GraniteSpeech since inputs_embeds corresponding to audio tokens are replaced when input features are provided."
    )
    def test_inputs_embeds_matches_input_ids(self):
        pass

    def test_inputs_embeds(self):
        # Overwrite inputs_embeds tests because we need to delete "input_features" for the audio model
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()

        for model_class in self.all_model_classes:
            model = model_class(config)
            model.to(torch_device)
            model.eval()

            inputs = self._prepare_for_class(inputs_dict, model_class)

            input_ids = inputs["input_ids"]
            del inputs["input_ids"]
            del inputs["input_features"]

            wte = model.get_input_embeddings()
            inputs["inputs_embeds"] = wte(input_ids)

            with torch.no_grad():
                model(**inputs)

    @unittest.skip(reason="ConformerAttention block forces MATH backend")
    def test_sdpa_can_dispatch_on_flash(self):
        pass

    def test_batched_padded_audio_matches_unbatched(self):
        torch.manual_seed(0)
        config = GraniteSpeechConfig(
            encoder_config={
                "input_dim": 16,
                "hidden_dim": 32,
                "num_layers": 4,
                "num_heads": 4,
                "context_size": 24,
                "max_pos_emb": 64,
                "conv_kernel_size": 5,
                "output_dim": 8,
                "dropout": 0.0,
            },
            projector_config={
                "hidden_size": 32,
                "encoder_hidden_size": 32,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "intermediate_size": 64,
                "hidden_dropout_prob": 0.0,
                "attention_probs_dropout_prob": 0.0,
            },
            text_config={
                "hidden_size": 32,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "intermediate_size": 64,
                "vocab_size": 100,
                "pad_token_id": 0,
            },
            window_size=6,
            downsample_rate=2,
            audio_token_index=99,
            has_lora_adapter=False,
        )
        model = GraniteSpeechForConditionalGeneration(config).to(torch_device).eval()

        short_len, long_len = 12, 36
        short_proj_len = short_len // config.downsample_rate
        long_proj_len = long_len // config.downsample_rate

        short_feats = torch.randn(1, short_len, 16, device=torch_device)
        long_feats = torch.randn(1, long_len, 16, device=torch_device)
        # Non-zero padding floor mimics GraniteSpeechFeatureExtractor._extract_mel_spectrograms
        padded_short = torch.full((1, long_len, 16), -0.75, device=torch_device)
        padded_short[:, :short_len, :] = short_feats
        batch_feats = torch.cat([padded_short, long_feats], dim=0)

        short_mask = torch.ones(1, short_proj_len, dtype=torch.bool, device=torch_device)
        batch_mask = torch.zeros(2, long_proj_len, dtype=torch.bool, device=torch_device)
        batch_mask[0, :short_proj_len] = True
        batch_mask[1, :long_proj_len] = True

        # Build left-padded text+audio prompts matching batched ASR inference
        audio_id = config.audio_token_index
        short_ids = torch.tensor([[1] + [audio_id] * short_proj_len + [2, 3]], dtype=torch.long, device=torch_device)
        long_ids = torch.tensor([[1] + [audio_id] * long_proj_len + [2, 3]], dtype=torch.long, device=torch_device)
        pad_len = long_ids.shape[1] - short_ids.shape[1]
        short_ids_padded = torch.cat(
            [torch.zeros((1, pad_len), dtype=torch.long, device=torch_device), short_ids], dim=1
        )
        batch_ids = torch.cat([short_ids_padded, long_ids], dim=0)

        short_attn = torch.ones_like(short_ids)
        batch_attn = torch.ones_like(batch_ids)
        batch_attn[0, :pad_len] = 0

        with torch.no_grad():
            unbatched_out = model(
                input_ids=short_ids,
                attention_mask=short_attn,
                input_features=short_feats,
                input_features_mask=short_mask,
                return_dict=True,
            )
            batched_out = model(
                input_ids=batch_ids,
                attention_mask=batch_attn,
                input_features=batch_feats,
                input_features_mask=batch_mask,
                return_dict=True,
            )

        self.assertFalse(torch.isnan(batched_out.audio_outputs.last_hidden_state).any().item())
        self.assertFalse(torch.isnan(batched_out.audio_outputs.pooler_output).any().item())
        torch.testing.assert_close(
            batched_out.audio_outputs.last_hidden_state[0, :short_len],
            unbatched_out.audio_outputs.last_hidden_state[0],
            atol=1e-5,
            rtol=1e-5,
        )
        torch.testing.assert_close(
            batched_out.audio_outputs.pooler_output[0, :short_proj_len],
            unbatched_out.audio_outputs.pooler_output[0],
            atol=1e-5,
            rtol=1e-5,
        )
        torch.testing.assert_close(
            batched_out.logits[0, pad_len:],
            unbatched_out.logits[0],
            atol=1e-4,
            rtol=1e-4,
        )

    def test_encoder_and_projector_partial_window_mask_matches_unbatched(self):
        torch.manual_seed(1)
        config = GraniteSpeechConfig(
            encoder_config={
                "input_dim": 16,
                "hidden_dim": 32,
                "num_layers": 2,
                "num_heads": 4,
                "context_size": 20,
                "max_pos_emb": 64,
                "conv_kernel_size": 5,
                "output_dim": 8,
                "dropout": 0.0,
            },
            projector_config={
                "hidden_size": 32,
                "encoder_hidden_size": 32,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "intermediate_size": 64,
                "hidden_dropout_prob": 0.0,
                "attention_probs_dropout_prob": 0.0,
            },
            text_config={
                "hidden_size": 32,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "intermediate_size": 64,
                "vocab_size": 100,
            },
            window_size=6,
            downsample_rate=2,
            audio_token_index=99,
            has_lora_adapter=False,
        )
        model = GraniteSpeechModel(config).to(torch_device).eval()

        # Non-multiple of window_size=6 (14 = 2*6 + 2) padded to 32
        short_len, long_len = 14, 32
        short_feats = torch.randn(1, short_len, 16, device=torch_device)
        long_feats = torch.randn(1, long_len, 16, device=torch_device)
        padded_short = torch.full((1, long_len, 16), -0.5, device=torch_device)
        padded_short[:, :short_len, :] = short_feats
        batch_feats = torch.cat([padded_short, long_feats], dim=0)

        frame_mask = torch.zeros(2, long_len, dtype=torch.bool, device=torch_device)
        frame_mask[0, :short_len] = True
        frame_mask[1, :long_len] = True

        with torch.no_grad():
            enc_unbatched = model.encoder(short_feats, return_dict=True).last_hidden_state
            proj_unbatched = model.projector(enc_unbatched)

            enc_batched = model.encoder(batch_feats, attention_mask=frame_mask, return_dict=True).last_hidden_state
            proj_batched = model.projector(enc_batched, attention_mask=frame_mask)

        torch.testing.assert_close(enc_batched[0, :short_len], enc_unbatched[0], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(proj_batched[0, : proj_unbatched.shape[1]], proj_unbatched[0], atol=1e-5, rtol=1e-5)


class GraniteSpeechForConditionalGenerationIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.model_path = "ibm-granite/granite-speech-3.3-2b"
        self.processor = AutoProcessor.from_pretrained(self.model_path)
        self.prompt = self._get_prompt(self.processor.tokenizer)

    def tearDown(self):
        cleanup(torch_device, gc_collect=True)

    def _get_prompt(self, tokenizer):
        chat = [
            {
                "role": "system",
                "content": "Knowledge Cutoff Date: April 2024.\nToday's Date: December 19, 2024.\nYou are Granite, developed by IBM. You are a helpful AI assistant",
            },
            {
                "role": "user",
                "content": "<|audio|>can you transcribe the speech into a written format?",
            },
        ]
        return tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)

    def _load_datasamples(self, num_samples):
        ds = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation")
        # automatic decoding with librispeech
        speech_samples = ds.sort("id")[:num_samples]["audio"]

        return [x["array"] for x in speech_samples]

    @slow
    @pytest.mark.skipif(not is_peft_available(), reason="Outputs diverge without lora")
    def test_small_model_integration_test_single(self):
        model = GraniteSpeechForConditionalGeneration.from_pretrained(self.model_path).to(torch_device)
        input_speech = self._load_datasamples(1)

        # Verify feature sizes; note that the feature mask refers to the size of
        # features that are masked into the LLM, not the output of the processor,
        # which is why we inspect the mask instead of the `num_features` tensor.
        inputs = self.processor(self.prompt, input_speech, return_tensors="pt").to(torch_device)

        num_computed_features = self.processor.audio_processor._get_num_audio_features(
            [speech_arr.shape[-1] for speech_arr in input_speech],
        )[0]
        num_actual_features = torch.sum(inputs["input_features_mask"]).item()
        assert num_actual_features == num_computed_features

        # verify generation
        output = model.generate(**inputs, max_new_tokens=32)
        EXPECTED_DECODED_TEXT = "systemKnowledge Cutoff Date: April 2024.\nToday's Date: December 19, 2024.\nYou are Granite, developed by IBM. You are a helpful AI assistant\nusercan you transcribe the speech into a written format?\nassistantmister quilter is the apostle of the middle classes and we are glad to welcome his gospel"  # fmt: skip

        self.assertEqual(
            self.processor.tokenizer.decode(output[0], skip_special_tokens=True),
            EXPECTED_DECODED_TEXT,
        )

    @slow
    @pytest.mark.skipif(not is_peft_available(), reason="Outputs diverge without lora")
    def test_small_model_integration_test_batch(self):
        model = GraniteSpeechForConditionalGeneration.from_pretrained(self.model_path).to(torch_device)
        input_speech = self._load_datasamples(2)
        prompts = [self.prompt, self.prompt]

        # Verify feature sizes & padding
        inputs = self.processor(prompts, input_speech, return_tensors="pt").to(model.device)
        num_computed_features = self.processor.audio_processor._get_num_audio_features(
            [speech_arr.shape[-1] for speech_arr in input_speech],
        )
        num_actual_features = torch.sum(inputs["input_features_mask"], dim=-1)
        for e_feats, a_feats in zip(num_computed_features, num_actual_features):
            assert e_feats == a_feats.item()

        # verify generation
        output = model.generate(**inputs, max_new_tokens=32)

        EXPECTED_DECODED_TEXT = [
            "systemKnowledge Cutoff Date: April 2024.\nToday's Date: December 19, 2024.\nYou are Granite, developed by IBM. You are a helpful AI assistant\nusercan you transcribe the speech into a written format?\nassistantmister quilter is the apostle of the middle classes and we are glad to welcome his gospel",
            "systemKnowledge Cutoff Date: April 2024.\nToday's Date: December 19, 2024.\nYou are Granite, developed by IBM. You are a helpful AI assistant\nusercan you transcribe the speech into a written format?\nassistantnor is mister quilter's manner less interesting than his matter"
        ]  # fmt: skip

        self.assertEqual(
            self.processor.tokenizer.batch_decode(output, skip_special_tokens=True),
            EXPECTED_DECODED_TEXT,
        )
