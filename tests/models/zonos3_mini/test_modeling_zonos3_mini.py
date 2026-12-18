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

import copy
import json
import unittest
import warnings
from pathlib import Path
from unittest import mock

import pytest
from huggingface_hub import hf_hub_download
from parameterized import parameterized

from transformers import Zonos3MiniConfig, Zonos3MiniSpeakerEncoderConfig, is_torch_available
from transformers.testing_utils import (
    require_torch,
    require_torchaudio,
    require_zyphra_textnorm,
    slow,
    torch_device,
)
from transformers.utils import is_datasets_available, is_torchaudio_available

from ..._helpers import floats_tensor, ids_tensor
from ...generation.test_utils import GenerationTesterMixin
from ...test_configuration_common import ConfigTester
from ...test_memory_cleanup_mixin import MemoryCleanupMixin
from ...test_modeling_common import TEST_EAGER_MATCHES_BATCHED_AND_GROUPED_INFERENCE_PARAMETERIZATION, ModelTesterMixin
from .test_processing_zonos3_mini import prompt


if is_torch_available():
    import torch
    from safetensors.torch import load_file

    from transformers import (
        AutoProcessor,
        DynamicCache,
        ZacModel,
        Zonos3MiniForConditionalGeneration,
        Zonos3MiniModel,
        Zonos3MiniSpeakerEncoderModel,
    )
    from transformers.models.zonos3_mini.generation_zonos3_mini import Zonos3MiniRepetitionPenaltyLogitsProcessor


if is_torchaudio_available():
    import torchaudio

if is_datasets_available():
    from datasets import Audio, load_dataset


FIXTURES_PATH = Path(__file__).parent.parent.parent / "fixtures/zonos3_mini/expected_results.json"


class Zonos3MiniModelTester:
    def __init__(self, parent, batch_size=2, seq_length=7, is_training=True):
        self.parent = parent
        self.batch_size = batch_size
        self.seq_length = seq_length
        self.is_training = is_training
        self.num_codebooks = 3
        self.num_audio_frames = 3
        self.codebook_size = 16
        self.vocab_size = 32
        self.num_hidden_layers = 2
        self.hidden_size = 64
        self.num_attention_heads = 4

    def get_config(self):
        return Zonos3MiniConfig(
            # the text tokens and the audio token, then the 10 condition tokens
            vocab_size=self.vocab_size + 10,
            hidden_size=self.hidden_size,
            intermediate_size=96,
            num_hidden_layers=self.num_hidden_layers,
            num_attention_heads=self.num_attention_heads,
            num_key_value_heads=2,
            head_dim=16,
            layer_types=["linear_attention", "full_attention"],
            mlp_layer_types=["dense", "sparse"],
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            moe_intermediate_size=32,
            moe_latent_size=32,
            num_experts=4,
            num_experts_per_tok=2,
            num_codebooks=self.num_codebooks,
            codebook_size=self.codebook_size,
            audio_stream_eos_id=16,
            audio_stream_bos_id=17,
            audio_token_id=31,
            condition_bucket_counts=[2, 2, 3],
            max_position_embeddings=64,
            pad_token_id=0,
            eos_token_id=3,
            speaker_encoder_config={
                "in_channels": 4,
                "num_mel_bins": 16,
                "hidden_size": 16,
                "num_attention_heads": 2,
                "num_experts": 2,
                "bottleneck_size": 8,
                "embedding_size": 192,
                "num_conv_pos_embeddings": 5,
                "stage_block_specs": [[[1, 4, 1, 1, 2]], [[1, 8, 2, 2, 2]]],
            },
        )

    def prepare_config_and_inputs(self):
        config = self.get_config()
        # text tokens (not pad / audio token), then `num_audio_frames` audio tokens
        input_ids = ids_tensor([self.batch_size, self.seq_length], self.vocab_size - 2) + 1
        input_ids[:, -self.num_audio_frames :] = config.audio_token_id
        # frames left-padded to seq_length: `generate` then returns as many frames as tokens (common tests expect it)
        audio_input_ids = ids_tensor([self.batch_size, self.seq_length, self.num_codebooks], self.codebook_size)
        audio_input_ids_mask = torch.zeros(self.batch_size, self.seq_length, dtype=torch.bool, device=torch_device)
        audio_input_ids_mask[:, -self.num_audio_frames :] = True
        attention_mask = torch.ones(self.batch_size, self.seq_length, dtype=torch.long, device=torch_device)
        return config, input_ids, audio_input_ids, audio_input_ids_mask, attention_mask

    def prepare_config_and_inputs_for_common(self):
        config, input_ids, audio_input_ids, audio_input_ids_mask, attention_mask = self.prepare_config_and_inputs()
        # token 0: speaker token, tokens 1-3: condition tokens
        speaker_token_mask = torch.zeros(input_ids.shape, dtype=torch.bool, device=torch_device)
        speaker_token_mask[:, 0] = True
        input_ids[:, 1:4] = torch.tensor([32, 35, 38], device=torch_device)
        inputs_dict = {
            "input_ids": input_ids,
            "audio_input_ids": audio_input_ids,
            "audio_input_ids_mask": audio_input_ids_mask,
            "attention_mask": attention_mask,
            # a voice clip, so the speaker encoder runs in the common tests
            "speaker_input_features": floats_tensor([self.batch_size, 40, config.speaker_encoder_config.num_mel_bins]),
            "speaker_token_mask": speaker_token_mask,
        }
        return config, inputs_dict


@require_torch
class Zonos3MiniForConditionalGenerationTest(ModelTesterMixin, GenerationTesterMixin, unittest.TestCase):
    all_model_classes = (Zonos3MiniModel, Zonos3MiniForConditionalGeneration) if is_torch_available() else ()
    test_resize_embeddings = False

    def setUp(self):
        self.model_tester = Zonos3MiniModelTester(self)
        self.config_tester = ConfigTester(self, config_class=Zonos3MiniConfig, has_text_modality=False)
        if self._testMethodName.startswith("test_assisted_decoding_") or self._testMethodName in (
            "test_beam_sample_generate",
            "test_beam_sample_generate_dict_output",
            "test_beam_search_generate",
            "test_beam_search_generate_dict_output",
            "test_beam_search_generate_dict_outputs_use_cache",
            "test_model_parallel_beam_search",
            "test_prompt_lookup_decoding_matches_greedy_search",
        ):
            self.skipTest(reason="greedy search and sampling only")

    def test_config(self):
        self.config_tester.run_common_tests()

    def _prepare_config_and_inputs_with_speaker_embeddings(self):
        config, inputs_dict = Zonos3MiniModelTester.prepare_config_and_inputs_for_common(self.model_tester)
        inputs_dict.pop("speaker_input_features")
        inputs_dict["speaker_embeddings"] = floats_tensor(
            [self.model_tester.batch_size, config.speaker_encoder_config.embedding_size]
        )
        return config, inputs_dict

    def test_eager_matches_fa2_generate(self):
        """
        Overridden: the speaker encoder is float32 (`_keep_in_fp32_modules_strict`) and flash attention takes half
        precision only: speaker embeddings are passed instead of voice clips.
        """
        with mock.patch.object(
            self.model_tester,
            "prepare_config_and_inputs_for_common",
            self._prepare_config_and_inputs_with_speaker_embeddings,
        ):
            super().test_eager_matches_fa2_generate()

    def test_sdpa_can_dispatch_on_flash(self):
        """
        Overridden: the speaker encoder is float32 (`_keep_in_fp32_modules_strict`) and the SDPA flash backend takes
        half precision only: speaker embeddings are passed instead of voice clips.
        """
        with mock.patch.object(
            self.model_tester,
            "prepare_config_and_inputs_for_common",
            self._prepare_config_and_inputs_with_speaker_embeddings,
        ):
            super().test_sdpa_can_dispatch_on_flash()

    def test_loss(self):
        """
        loss == cross-entropy of logits[:, :-1] vs labels[:, 1:], `-100` ignored.
        Common tests only check the loss backpropagates.
        """
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = Zonos3MiniForConditionalGeneration(config).to(torch_device).eval()
        tester = self.model_tester
        labels = ids_tensor([tester.batch_size, tester.seq_length, tester.num_codebooks], tester.codebook_size)
        labels[:, : tester.seq_length // 2] = -100
        labels[0, -1, 1:] = -100

        with torch.no_grad():
            outputs = model(**inputs_dict, labels=labels)

        expected = torch.nn.functional.cross_entropy(
            outputs.logits[:, :-1].reshape(-1, config.audio_vocab_size).float(),
            labels[:, 1:].reshape(-1),
            ignore_index=-100,
        )
        torch.testing.assert_close(outputs.loss, expected)

    def test_rejects_mismatched_inputs(self):
        """
        ValueError: frames != audio tokens, speaker embeddings != speaker tokens, both speaker sources.
        Common tests pass consistent inputs only.
        """
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = Zonos3MiniForConditionalGeneration(config).to(torch_device).eval()
        audio_input_ids_mask = inputs_dict["audio_input_ids_mask"].clone()
        audio_input_ids_mask[:, -1] = False
        speaker_token_mask = inputs_dict["speaker_token_mask"].clone()
        speaker_token_mask[1:] = False
        speaker_embeddings = floats_tensor(
            [self.model_tester.batch_size, config.speaker_encoder_config.embedding_size]
        )

        for bad_inputs in (
            {"audio_input_ids_mask": audio_input_ids_mask},
            {"speaker_token_mask": speaker_token_mask},
            {"speaker_embeddings": speaker_embeddings},
        ):
            with self.subTest(next(iter(bad_inputs))), self.assertRaises(ValueError):
                model(**{**inputs_dict, **bad_inputs})

    def test_speaker_clip_matches_its_embeddings(self):
        """
        forward(speaker_input_features=clip) == forward(speaker_embeddings=get_speaker_embeddings(clip)).
        Common tests only check the clip path runs.
        """
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        spectrogram = inputs_dict.pop("speaker_input_features")

        for model_class in self.all_model_classes:
            model = model_class(config).to(torch_device).eval()
            with torch.no_grad():
                speaker_embeddings = model.get_speaker_embeddings(spectrogram).speaker_embeddings
                from_clip = model(**inputs_dict, speaker_input_features=spectrogram)[0]
                from_embeddings = model(**inputs_dict, speaker_embeddings=speaker_embeddings)[0]

            torch.testing.assert_close(from_clip, from_embeddings)

    def test_generate_ends_after_end_of_audio(self):
        """
        Item stops `num_codebooks + 1` frames after its first end-of-audio, one audio token per frame.
        Common tests run with no eos.
        """
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = Zonos3MiniForConditionalGeneration(config).to(torch_device).eval()
        eos_logits = torch.full((config.num_codebooks, config.audio_vocab_size), -10.0, device=torch_device)
        eos_logits[:, config.audio_stream_eos_id] = 10.0
        model.lm_head.register_forward_hook(
            lambda module, args, output: eos_logits.flatten().expand(*output.shape[:-1], -1)
        )
        seq_length = self.model_tester.seq_length

        output = model.generate(**inputs_dict, max_new_tokens=20, do_sample=False, return_dict_in_generate=True)

        generated = output.audio_sequences[:, inputs_dict["audio_input_ids"].shape[1] :]
        self.assertEqual(generated.shape[1], config.num_codebooks + 1)
        self.assertTrue((generated == config.audio_stream_eos_id).all())
        self.assertEqual(output.sequences.shape[1], seq_length + config.num_codebooks + 1)
        self.assertTrue((output.sequences[:, seq_length:] == config.audio_token_id).all())

    def test_generate_cold_start_keeps_delay_triangle_padded(self):
        """
        Prompt not ending with audio: codebook `j` of the first `j` generated frames is padding.
        Common prompts end with audio frames.
        """
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        inputs_dict["audio_input_ids"][:, -1] = config.audio_stream_bos_id
        model = Zonos3MiniForConditionalGeneration(config).to(torch_device).eval()

        output = model.generate(**inputs_dict, max_new_tokens=4, do_sample=False)

        generated = output[:, inputs_dict["audio_input_ids"].shape[1] :]
        for step in range(config.num_codebooks - 1):
            self.assertTrue((generated[:, step, step + 1 :] == config.audio_stream_bos_id).all())
            self.assertTrue((generated[:, step, : step + 1] != config.audio_stream_bos_id).all())

    def test_repetition_penalty_knobs_override_in_generate(self):
        """
        `repetition_window` / `repetition_codebooks`: generation config fields, overridable in `generate`.
        Model-specific generation config fields.
        """
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        model = Zonos3MiniForConditionalGeneration(config).eval()
        model.generation_config.update(
            repetition_penalty=2.0, repetition_window=5, repetition_codebooks=2, allow_custom_entries=True
        )

        for kwargs, window, codebooks in [({}, 5, 2), ({"repetition_window": 7, "repetition_codebooks": 1}, 7, 1)]:
            generation_config, model_kwargs = model._prepare_generation_config(None, **kwargs)
            processors = model._get_logits_processor(generation_config, input_ids_seq_length=10)
            (penalty,) = [p for p in processors if isinstance(p, Zonos3MiniRepetitionPenaltyLogitsProcessor)]

            self.assertNotIn("repetition_window", model_kwargs)
            self.assertEqual((penalty.window, penalty.num_codebooks_penalized), (window, codebooks))

    def test_speaker_guidance(self):
        """
        `generate` appends the silence prefill, and with `guidance_scale > 1` prompts without voice / conditions.
        Common tests never set `silence_frame` or `guidance_scale`.
        """
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        batch_size, seq_length, num_codebooks = (
            self.model_tester.batch_size,
            self.model_tester.seq_length,
            self.model_tester.num_codebooks,
        )
        config.silence_frame = list(range(num_codebooks))
        model = Zonos3MiniForConditionalGeneration(config).to(torch_device).eval()

        input_ids, model_kwargs = model._append_silence_prefill(inputs_dict["input_ids"], inputs_dict, 3)
        self.assertTrue((input_ids[:, -3:] == config.audio_token_id).all())
        self.assertEqual(model_kwargs["audio_input_ids"][0, -3:, 0].tolist(), [0, 0, 0])
        self.assertEqual(model_kwargs["audio_input_ids"][0, -3:, 1].tolist(), [config.audio_stream_bos_id, 1, 1])

        # unconditional prompts: no speaker token (first token), unknown conditions
        input_ids, model_kwargs = model._append_unconditional_prompts(input_ids, model_kwargs)
        self.assertEqual(model_kwargs["attention_mask"][batch_size:, 0].tolist(), [0] * batch_size)
        self.assertFalse(model_kwargs["speaker_token_mask"][batch_size:].any())
        self.assertEqual(input_ids[batch_size:, :4].tolist(), [[config.pad_token_id, 34, 37, 41]] * batch_size)
        torch.testing.assert_close(
            model_kwargs["attention_mask"][batch_size:, 1:], model_kwargs["attention_mask"][:batch_size, 1:]
        )

        # prompt frames + silence prefill + generated frames
        model.generation_config.update(silence_prefill_frames=3, allow_custom_entries=True)
        output = model.generate(**inputs_dict, guidance_scale=1.5, max_new_tokens=3, do_sample=False)
        self.assertEqual(output.shape, (batch_size, seq_length + 3 + 3, num_codebooks))
        without_prefill = model.generate(**inputs_dict, silence_prefill_frames=0, max_new_tokens=3, do_sample=False)
        self.assertEqual(without_prefill.shape, (batch_size, seq_length + 3, num_codebooks))

    def test_generate_without_cache_runs_speaker_encoder_once(self):
        """
        Speaker clip embedded once before decoding, not at every no-cache step.
        Common tests do not count the speaker encoder calls.
        """
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        spectrogram = inputs_dict.pop("speaker_input_features")
        model = Zonos3MiniForConditionalGeneration(config).to(torch_device).eval()
        num_calls = []
        model.model.speaker_encoder.register_forward_hook(lambda *args: num_calls.append(1))

        model.generate(
            **inputs_dict, speaker_input_features=spectrogram, max_new_tokens=4, do_sample=False, use_cache=False
        )

        self.assertEqual(len(num_calls), 1)

    def _prepare_for_class(self, inputs_dict, model_class, return_labels=False):
        inputs_dict = copy.deepcopy(inputs_dict)
        if return_labels:
            inputs_dict["labels"] = torch.zeros(
                (self.model_tester.batch_size, self.model_tester.seq_length, self.model_tester.num_codebooks),
                dtype=torch.long,
                device=torch_device,
            )
        return inputs_dict

    def _get_modality_bad_words_kwargs(self, config):
        return {}  # `bad_words_ids`: text processor, logits are audio codebooks

    def _get_logits_processor_kwargs(self, do_sample=False, config=None):
        # only the per-codebook warpers apply to audio codebook logits
        return {"top_k": 10, "top_p": 0.7, "temperature": 0.7} if do_sample else {}

    def _check_scores(self, batch_size, scores, generated_length, config):
        self.assertEqual(len(scores), generated_length)
        for score in scores:
            self.assertEqual(score.shape, (batch_size, config.num_codebooks, config.audio_vocab_size))

    def _check_logits(self, batch_size, logits, config):
        for logit in logits:
            self.assertEqual(logit.shape, (batch_size, config.num_codebooks, config.audio_vocab_size))

    def _get_conv_state_shape(self, batch_size: int, config):
        key_dim = config.linear_num_key_heads * config.linear_key_head_dim
        value_dim = config.linear_num_value_heads * config.linear_value_head_dim
        return (batch_size, 2 * key_dim + value_dim, config.linear_conv_kernel_dim)

    def _get_recurrent_state_shape(self, batch_size: int, config):
        return (batch_size, config.linear_num_value_heads, config.linear_key_head_dim, config.linear_value_head_dim)

    @unittest.skip(reason="feeds logits argmax back as `input_ids`: here a codes frame")
    def test_flash_attention_2_continue_generate_with_position_ids(self):
        pass

    @unittest.skip(reason="same-name q/k permutation: mapped keys look unconverted")
    def test_can_load_from_already_mapped_keys(self):
        pass

    @unittest.skip(reason="same-name q/k permutation: mapped keys look unconverted")
    def test_from_pretrained_no_checkpoint(self):
        pass

    def test_left_padding_compatibility(self):
        # `speaker_token_mask` is per token: left-padded with the prompt
        _, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        speaker_token_mask = torch.nn.functional.pad(inputs_dict["speaker_token_mask"], (32, 0), value=False)
        super().test_left_padding_compatibility(padded_custom_inputs={"speaker_token_mask": speaker_token_mask})

    def test_attention_outputs(self):
        """Overridden: only `full_attention` layers return attentions (others are gated DeltaNet)."""
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        seq_len = self.model_tester.seq_length
        num_attention_layers = config.layer_types.count("full_attention")
        model = Zonos3MiniForConditionalGeneration._from_config(config, attn_implementation="eager")
        model.to(torch_device).eval()

        with torch.no_grad():
            outputs = model(**inputs_dict, output_attentions=True, output_hidden_states=True)

        self.assertEqual(len(outputs.attentions), num_attention_layers)
        self.assertEqual(list(outputs.attentions[0].shape[-3:]), [config.num_attention_heads, seq_len, seq_len])
        self.assertEqual(len(outputs.hidden_states), config.num_hidden_layers + 1)

    def test_forward_with_logits_to_keep(self):
        """Overridden: logits are (batch, seq, num_codebooks, codebook_size), common test expects 3D."""
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = Zonos3MiniForConditionalGeneration(config).to(torch_device).eval()

        with torch.no_grad():
            all_logits = model(**inputs_dict, logits_to_keep=0).logits
            last_logits = model(**inputs_dict, logits_to_keep=1).logits

        self.assertEqual(last_logits.shape, (*all_logits.shape[:1], 1, *all_logits.shape[2:]))
        torch.testing.assert_close(all_logits[:, -1:], last_logits, rtol=1e-5, atol=1e-5)

    @pytest.mark.generate
    def test_bc_cache_name_generate(self):
        """Overridden: common test sets `min_new_tokens`, a text processor rejected on audio logits."""
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = Zonos3MiniForConditionalGeneration(config).to(torch_device).eval()
        kwargs = {"do_sample": False, "max_new_tokens": 5, "return_dict_in_generate": True}
        empty_cache = DynamicCache(config=config)

        with warnings.catch_warnings(record=True) as warning_list:
            warnings.simplefilter("always")
            old_name = model.generate(**inputs_dict, past_key_values=copy.deepcopy(empty_cache), **kwargs)
        new_name = model.generate(**inputs_dict, cache=copy.deepcopy(empty_cache), **kwargs)

        self.assertTrue(any("`past_key_values` is deprecated" in str(w.message) for w in warning_list))
        self._check_caches_are_equal(old_name.cache, new_name.cache)
        torch.testing.assert_close(old_name.sequences, new_name.sequences)

    @pytest.mark.generate
    def test_generate_continue_from_cache(self):
        """Overridden: continuing needs `audio_sequences` (prompt + generated frames) passed back."""
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = Zonos3MiniForConditionalGeneration(config).to(torch_device).eval()
        kwargs = {"do_sample": False, "return_dict_in_generate": True}
        pad = torch.nn.functional.pad

        full = model.generate(**inputs_dict, max_new_tokens=4, **kwargs)
        first = model.generate(**inputs_dict, max_new_tokens=3, **kwargs)
        continued = model.generate(
            input_ids=first.sequences,
            audio_input_ids=first.audio_sequences,
            audio_input_ids_mask=pad(inputs_dict["audio_input_ids_mask"], (0, 3), value=True),
            attention_mask=pad(inputs_dict["attention_mask"], (0, 3), value=1),
            cache=first.cache,
            max_new_tokens=1,
            **kwargs,
        )

        torch.testing.assert_close(continued.sequences, full.sequences)
        torch.testing.assert_close(continued.audio_sequences, full.audio_sequences)

    def test_inputs_embeds_matches_input_ids(self):
        """Overridden: the audio tokens need `audio_input_ids`, common test passes ids only."""
        config, input_ids, audio_input_ids, audio_input_ids_mask, attention_mask = (
            self.model_tester.prepare_config_and_inputs()
        )
        model = Zonos3MiniForConditionalGeneration(config).to(torch_device).eval()

        with torch.no_grad():
            from_ids = model(
                input_ids=input_ids,
                audio_input_ids=audio_input_ids,
                audio_input_ids_mask=audio_input_ids_mask,
                attention_mask=attention_mask,
            ).logits
            from_embeds = model(
                inputs_embeds=model.get_input_embeddings()(input_ids),
                audio_input_ids=audio_input_ids,
                audio_input_ids_mask=audio_input_ids_mask,
                attention_mask=attention_mask,
            ).logits

        torch.testing.assert_close(from_embeds, from_ids)


class Zonos3MiniSpeakerEncoderModelTester:
    def __init__(self, parent, batch_size=2, num_frames=40):
        self.parent = parent
        self.batch_size = batch_size
        self.num_frames = num_frames
        self.is_training = False

    def get_config(self):
        return Zonos3MiniModelTester(self.parent).get_config().speaker_encoder_config

    def prepare_config_and_inputs_for_common(self):
        config = self.get_config()
        input_features = floats_tensor([self.batch_size, self.num_frames, config.num_mel_bins])
        input_features_mask = torch.ones(self.batch_size, self.num_frames, dtype=torch.long, device=torch_device)
        input_features_mask[-1, self.num_frames // 2 :] = 0
        return config, {"input_features": input_features, "input_features_mask": input_features_mask}


@require_torch
class Zonos3MiniSpeakerEncoderModelTest(ModelTesterMixin, unittest.TestCase):
    all_model_classes = (Zonos3MiniSpeakerEncoderModel,) if is_torch_available() else ()
    test_resize_embeddings = False
    has_attentions = False  # returns the pooled embedding only

    def setUp(self):
        self.model_tester = Zonos3MiniSpeakerEncoderModelTester(self)
        self.config_tester = ConfigTester(
            self,
            config_class=Zonos3MiniSpeakerEncoderConfig,
            has_text_modality=False,
            common_properties=["hidden_size", "num_attention_heads"],
        )

    def test_config(self):
        self.config_tester.run_common_tests()

    def test_padded_clip_matches_clip_alone(self):
        """
        Padded clip embedding == same clip run alone.
        Common tests never pad the input features.
        """
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        encoder = Zonos3MiniSpeakerEncoderModel(config).to(torch_device).eval()
        n = self.model_tester.num_frames // 2

        batched = encoder(**inputs_dict).speaker_embeddings
        alone = encoder(inputs_dict["input_features"][-1:, :n]).speaker_embeddings

        torch.testing.assert_close(batched[-1:], alone)

    @unittest.skip(reason="each clip runs alone: BatchNorm1d can't train on batch 1")
    def test_retain_grad_hidden_states_attentions(self):
        pass

    @unittest.skip(reason="returns the pooled embedding only, no hidden states")
    def test_hidden_states_output(self):
        pass

    @unittest.skip(reason="no input embeddings (filterbank features in)")
    def test_model_get_set_embeddings(self):
        pass

    @unittest.skip(reason="soft-mixture experts: no router logits")
    def test_moe_models_record_router_logits(self):
        pass

    @parameterized.expand(TEST_EAGER_MATCHES_BATCHED_AND_GROUPED_INFERENCE_PARAMETERIZATION)
    @unittest.skip(reason="soft-mixture experts: no grouped experts implementation")
    def test_eager_matches_batched_and_grouped_inference(self, name, dtype):
        pass


@slow
@require_torch
@require_torchaudio
class Zonos3MiniIntegrationTest(MemoryCleanupMixin, unittest.TestCase):
    """
    goldens (`tests/fixtures/zonos3_mini/expected_results.json`): remote code of Zyphra/ZONOS3-Mini-hf@e39d30d, float32,
    CUDA (CPU: sampled case, speaker embedding)
        reproducers: https://huggingface.co/datasets/eustlb/transformers-reproducers/tree/c94adf483ef89bbea30d6921f429b42dbc5d55e8/zonos3_mini

    Goldens hold the original's rows (`num_codebooks` audio columns + 1 text column): `_rows` / `_generated_rows` build them.
    `dtype=torch.float32`: original runs float32, checkpoint is bfloat16 (bf16 drift up to 0.31 on logits).
    `use_kernels=False`: Hub gated-norm kernel moves float32 logits by 0.02.
    Goldens made on the CI A10G (HF Jobs, transformers CI image).
    """

    # Vs goldens: 1.8e-5 logits (max 13.3), 2.0e-6 speaker embedding, 1.7e-7 waveform (CPU) on the CI A10G;
    # 2.0e-5, 2.0e-6, 1.7e-7 on an A100
    RTOL = 0
    LOGITS_ATOL = 5e-5
    SPEAKER_EMBEDDING_ATOL = 5e-6
    WAVEFORM_ATOL = 5e-7

    # TODO: at release, "Zyphra/ZONOS3-Mini" without a revision, and no `audio_tokenizer=` (codec lines)
    checkpoint = "Zyphra/ZONOS3-Mini"
    revision = "refs/pr/7"
    codec_checkpoint = "Zyphra/ZAC-1"
    codec_revision = "refs/pr/1"
    # the checkpoint's `config.silence_frame`
    silence_frame = [1918, 746, 3544, 234, 1267, 2914, 3944, 2849, 326, 1337]

    @classmethod
    def setUpClass(cls):
        with open(FIXTURES_PATH, encoding="utf-8") as f:
            cls.expected = json.load(f)
        cls._dataset = None
        cls.processor = AutoProcessor.from_pretrained(
            cls.checkpoint,
            revision=cls.revision,
            audio_tokenizer=ZacModel.from_pretrained(cls.codec_checkpoint, revision=cls.codec_revision),
        )
        cls.voice = load_file(hf_hub_download(cls.checkpoint, "voices/Savannah.safetensors", revision=cls.revision))

    @classmethod
    def _load_datasamples(cls, row=0, seconds=5.0):
        """
        `hf-internal-testing/librispeech_asr_dummy` validation sample `row` at its native 16 kHz, resampled to 44.1 kHz
        with `torchaudio.functional.resample` and cut to `seconds`, as in the reproducers.
        """
        if cls._dataset is None:
            cls._dataset = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation")
            cls._dataset = cls._dataset.cast_column("audio", Audio(sampling_rate=16000))
        audio = torch.from_numpy(cls._dataset[row]["audio"]["array"])
        audio = torchaudio.functional.resample(audio[None], 16000, 44100)[0]
        return audio[: int(seconds * 44100)]

    def _rows(self, inputs, index=0):
        """The original's rows of item `index` of the processor's `inputs`, without its left padding."""
        processor = self.processor
        num_tokens = int(inputs["attention_mask"][index].sum())
        input_ids = inputs["input_ids"][index, -num_tokens:].cpu()
        is_audio = input_ids == processor.audio_token_id
        # the original pads the text column of the audio, speaker and condition rows with the audio token's id
        is_text = input_ids < processor.audio_token_id
        if "speaker_token_mask" in inputs:
            is_text &= ~inputs["speaker_token_mask"][index, -num_tokens:].cpu()
        rows = torch.full((num_tokens, processor.num_codebooks + 1), processor.audio_stream_bos_id)
        rows[:, -1] = torch.where(is_text, input_ids, processor.audio_token_id)
        rows[is_audio, :-1] = inputs["audio_input_ids"][index][inputs["audio_input_ids_mask"][index]].cpu()
        # `generate` ends the prompt with the silence prefill
        silence = processor.build_delay_pattern(torch.tensor(self.silence_frame).repeat(3, 1), 3)
        silence_rows = torch.nn.functional.pad(silence, (0, 1), value=processor.audio_token_id)
        return torch.cat([rows, silence_rows]).tolist()

    def _with_silence_prefill(self, model, inputs):
        """The prompt `generate` runs: the processor's, then the silence prefill."""
        model_kwargs = {key: value for key, value in inputs.items() if key != "input_ids"}
        input_ids, model_kwargs = model._append_silence_prefill(inputs["input_ids"], model_kwargs, 3)
        return {"input_ids": input_ids, **model_kwargs}

    def _generated_rows(self, outputs, inputs, index=0):
        """The original's rows of the frames generated for item `index`."""
        # after the prompt's frames and the 3 frames of the silence prefill
        frames = outputs.audio_sequences[index, inputs["audio_input_ids"].shape[1] + 3 :].cpu()
        return torch.nn.functional.pad(frames, (0, 1), value=self.processor.audio_token_id).tolist()

    def _check_logits(self, logits, expected):
        torch.testing.assert_close(
            logits[:, :16], torch.tensor(expected["logits"]), atol=self.LOGITS_ATOL, rtol=self.RTOL
        )
        self.assertEqual(logits.argmax(-1).tolist(), expected["argmax"])

    @slow
    def test_logits(self):
        """
        Last-position logits of the reference-codes prompt (its tokens: `test_prompt_rows_match_reference`).

        reproducer: https://huggingface.co/datasets/eustlb/transformers-reproducers/blob/c94adf483ef89bbea30d6921f429b42dbc5d55e8/zonos3_mini/reproducer_logits.py
        """
        expected = self.expected["logits"]
        model = Zonos3MiniForConditionalGeneration.from_pretrained(
            self.checkpoint,
            revision=self.revision,
            device_map=torch_device,
            dtype=torch.float32,
            use_kernels=False,
        )

        inputs = self.processor(
            text=prompt(self.expected["prompt"]["text"], voice=True),
            speaker_reference_codes=[self.voice["codes"]],
            text_normalization=False,
            return_tensors="pt",
        ).to(torch_device)
        with torch.no_grad():
            logits = model(**self._with_silence_prefill(model, inputs)).logits[0, -1].cpu()

        self._check_logits(logits, expected)

    @slow
    def test_single_integration(self):
        """
        Sampled speech with the release's defaults until it stops by itself, then decoded. On CPU: the original draws
        from a CPU generator seeded with 0, which only the global RNG on CPU reproduces.

        reproducer: https://huggingface.co/datasets/eustlb/transformers-reproducers/blob/c94adf483ef89bbea30d6921f429b42dbc5d55e8/zonos3_mini/reproducer_generate.py
        """
        expected = self.expected["generate"]
        model = Zonos3MiniForConditionalGeneration.from_pretrained(
            self.checkpoint, revision=self.revision, dtype=torch.float32
        )

        inputs = self.processor(
            text=prompt(self.expected["prompt"]["text"], voice=True),
            speaker_reference_codes=[self.voice["codes"]],
            text_normalization=False,
            return_tensors="pt",
        )
        torch.manual_seed(0)
        outputs = model.generate(
            **inputs, do_sample=True, max_new_tokens=expected["max_new_frames"], return_dict_in_generate=True
        )
        audio = self.processor.decode(outputs.audio_sequences, outputs.sequences)[0].cpu()

        # stops by itself within the budget: every generated frame is compared
        self.assertLess(expected["eos_frame"], expected["max_new_frames"])
        self.assertEqual(self._generated_rows(outputs, inputs), expected["generated_rows"])
        self.assertEqual(audio.shape[-1], expected["num_samples"])
        torch.testing.assert_close(
            audio[expected["sample_indices"]],
            torch.tensor(expected["waveform"]),
            atol=self.WAVEFORM_ATOL,
            rtol=self.RTOL,
        )

    @slow
    def test_batch_integration(self):
        """
        Two prompts of different lengths as one left-padded batch: each item's prompt, last-position logits and greedy
        frames (until the item stops by itself) match the original run on that prompt alone (top-k 1).

        reproducer: https://huggingface.co/datasets/eustlb/transformers-reproducers/blob/c94adf483ef89bbea30d6921f429b42dbc5d55e8/zonos3_mini/reproducer_batch.py
        """
        expected = self.expected["batch"]
        model = Zonos3MiniForConditionalGeneration.from_pretrained(
            self.checkpoint,
            revision=self.revision,
            device_map=torch_device,
            dtype=torch.float32,
            use_kernels=False,
        )

        inputs = self.processor(
            text=[prompt(item, voice=True) for item in expected["texts"]],
            speaker_reference_codes=[self.voice["codes"]] * len(expected["texts"]),
            text_normalization=False,
            return_tensors="pt",
        ).to(torch_device)
        with torch.no_grad():
            logits = model(**self._with_silence_prefill(model, inputs)).logits[:, -1].cpu()
        outputs = model.generate(
            **inputs, do_sample=False, max_new_tokens=expected["max_new_frames"], return_dict_in_generate=True
        )

        for i, item in enumerate(expected["items"]):
            self.assertEqual(self._rows(inputs, i), item["input_ids"])
            self._check_logits(logits[i], item)

            num_generated = len(item["generated_rows"])
            generated = torch.tensor(self._generated_rows(outputs, inputs, i))
            self.assertEqual(generated[:num_generated].tolist(), item["generated_rows"])
            # an item that stopped first continues with padding frames
            self.assertTrue((generated[num_generated:, :-1] == model.config.audio_stream_bos_id).all())

    @slow
    def test_speaker_embedding(self):
        """
        Speaker embedding of a 5 s clip (`embed_speaker` of the original, on CPU). The speaker encoder is float32 in
        the bfloat16 checkpoint: no `dtype=`.

        reproducer: https://huggingface.co/datasets/eustlb/transformers-reproducers/blob/c94adf483ef89bbea30d6921f429b42dbc5d55e8/zonos3_mini/reproducer_speaker_embedding.py
        """
        expected = self.expected["speaker_embedding"]
        model = Zonos3MiniForConditionalGeneration.from_pretrained(
            self.checkpoint, revision=self.revision, device_map=torch_device
        )

        features = self.processor.feature_extractor(
            self._load_datasamples().numpy(), sampling_rate=44100, return_tensors="pt"
        ).to(torch_device)
        with torch.no_grad():
            embedding = (
                model.get_speaker_embeddings(features["input_features"], features["input_features_mask"])
                .speaker_embeddings[0]
                .cpu()
            )

        torch.testing.assert_close(
            embedding,
            torch.tensor(expected["speaker_embedding"]),
            atol=self.SPEAKER_EMBEDDING_ATOL,
            rtol=self.RTOL,
        )

    @slow
    def test_speaker_guidance(self):
        """
        Speaker guidance (`guidance_scale=1.5`): the prompt, the prompt without its voice and conditions, and the
        greedy frames (until the item stops by itself) match the original's speaker CFG (top-k 1).

        reproducer: https://huggingface.co/datasets/eustlb/transformers-reproducers/blob/c94adf483ef89bbea30d6921f429b42dbc5d55e8/zonos3_mini/reproducer_guidance.py
        """
        expected = self.expected["guidance"]
        model = Zonos3MiniForConditionalGeneration.from_pretrained(
            self.checkpoint,
            revision=self.revision,
            device_map=torch_device,
            dtype=torch.float32,
            use_kernels=False,
        )

        inputs = self.processor(
            text=prompt(expected["text"], voice=True),
            speaker_reference_codes=[self.voice["codes"]],
            text_normalization=False,
            return_tensors="pt",
        ).to(torch_device)
        outputs = model.generate(
            **inputs,
            do_sample=False,
            guidance_scale=expected["guidance_scale"],
            max_new_tokens=expected["max_new_frames"],
            return_dict_in_generate=True,
        )

        # `generate` runs the prompt, then the prompt without its voice and conditions
        model_kwargs = {key: value for key, value in inputs.items() if key != "input_ids"}
        input_ids, model_kwargs = model._append_unconditional_prompts(inputs["input_ids"], model_kwargs)
        guidance_inputs = {"input_ids": input_ids, **model_kwargs}
        self.assertEqual(self._rows(guidance_inputs, 0), expected["input_ids"])
        self.assertEqual(self._rows(guidance_inputs, 1), expected["uncond_input_ids"])
        self.assertEqual(outputs.audio_sequences.shape[0], 1)
        self.assertEqual(self._generated_rows(outputs, inputs), expected["generated_rows"])

    @slow
    def test_speaker_embedding_mode(self):
        """
        Embedding mode (`speaker_embeddings`): the prompt with its speaker token and the last-position logits match the
        original conditioned on the voice's speaker embedding.

        reproducer: https://huggingface.co/datasets/eustlb/transformers-reproducers/blob/c94adf483ef89bbea30d6921f429b42dbc5d55e8/zonos3_mini/reproducer_embedding.py
        """
        expected = self.expected["embedding"]
        model = Zonos3MiniForConditionalGeneration.from_pretrained(
            self.checkpoint,
            revision=self.revision,
            device_map=torch_device,
            dtype=torch.float32,
            use_kernels=False,
        )

        inputs = self.processor(
            text=prompt(expected["text"], voice=True),
            speaker_embeddings=self.voice["embedding"][None],
            text_normalization=False,
            return_tensors="pt",
        ).to(torch_device)
        with torch.no_grad():
            logits = model(**self._with_silence_prefill(model, inputs)).logits[0, -1].cpu()

        self.assertEqual(self._rows(inputs), expected["input_ids"])
        self.assertEqual(inputs["speaker_token_mask"][0].nonzero().flatten().tolist(), [expected["speaker_row"]])
        self._check_logits(logits, expected)

    @slow
    def test_conditions(self):
        """
        A speaking rate and a loudness as values (bucketed with the checkpoint's edges): the prompt, its
        condition tokens and the last-position logits match the original.

        reproducer: https://huggingface.co/datasets/eustlb/transformers-reproducers/blob/c94adf483ef89bbea30d6921f429b42dbc5d55e8/zonos3_mini/reproducer_conditions.py
        """
        expected = self.expected["conditions"]
        model = Zonos3MiniForConditionalGeneration.from_pretrained(
            self.checkpoint,
            revision=self.revision,
            device_map=torch_device,
            dtype=torch.float32,
            use_kernels=False,
        )

        # the original takes the loudness as a bucket: the edge that opens the bucket is a value of it
        condition_values = dict(expected["condition_values"])
        for name, bucket in expected["condition_buckets"].items():
            condition_values[name] = self.processor.condition_edges[name][bucket - 1]
        inputs = self.processor(
            text=prompt(expected["text"], voice=True),
            speaker_reference_codes=[self.voice["codes"]],
            condition_values=condition_values,
            text_normalization=False,
            return_tensors="pt",
        ).to(torch_device)
        with torch.no_grad():
            logits = model(**self._with_silence_prefill(model, inputs)).logits[0, -1].cpu()

        self.assertEqual(self._rows(inputs), expected["input_ids"])
        # the original's bucket of the i-th condition row: the condition tokens follow the audio token, for each
        # condition its buckets then unknown
        for i, (row, bucket) in enumerate(sorted((int(r), b) for r, b in expected["condition_rows"].items())):
            offset = sum(count + 1 for count in self.processor.condition_bucket_counts[:i])
            self.assertEqual(inputs["input_ids"][0, row].item(), self.processor.audio_token_id + 1 + offset + bucket)
        self._check_logits(logits, expected)

    @slow
    def test_voice_clip(self):
        """
        A voice clip in reference mode: the processor's audio tokenizer encodes it into the same reference prefix as the
        original ZAC-1 encoder, and the prompt matches the original's.

        reproducer: https://huggingface.co/datasets/eustlb/transformers-reproducers/blob/c94adf483ef89bbea30d6921f429b42dbc5d55e8/zonos3_mini/reproducer_voice_clip.py
        """
        expected = self.expected["voice_clip"]

        inputs = self.processor(
            text=prompt(expected["text"], voice=True),
            audio=self._load_datasamples().numpy(),
            sampling_rate=44100,
            text_normalization=False,
            return_tensors="pt",
        )

        self.assertEqual(self._rows(inputs), expected["input_ids"])

    @slow
    @require_zyphra_textnorm
    def test_text_normalization(self):
        """
        The text normalization (`language="en"`) reads a date, a price and a number as the original does, and the
        prompt matches.

        reproducer: https://huggingface.co/datasets/eustlb/transformers-reproducers/blob/c94adf483ef89bbea30d6921f429b42dbc5d55e8/zonos3_mini/reproducer_text_normalization.py
        """
        expected = self.expected["text_normalization"]

        inputs = self.processor(
            text=prompt(expected["text"], voice=True),
            speaker_reference_codes=[self.voice["codes"]],
            language="en",
            return_tensors="pt",
        )

        self.assertEqual(self._rows(inputs), expected["input_ids"])
