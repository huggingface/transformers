# Copyright 2026 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.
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
"""Testing suite for the PyTorch Qwen3TTS model."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from parameterized import parameterized

from transformers import (
    AutoModel,
    AutoProcessor,
    GenerationConfig,
    Qwen3TTSCodePredictorForConditionalGeneration,
    Qwen3TTSConfig,
    Qwen3TTSForConditionalGeneration,
    Qwen3TTSModel,
    is_torch_available,
)
from transformers.testing_utils import (
    cleanup,
    require_accelerate,
    require_torch,
    require_torch_bf16,
    require_torch_large_gpu,
    slow,
    torch_device,
)
from transformers.trainer_utils import set_seed

from ...generation.test_utils import GenerationTesterMixin
from ...model_tester_config import ModelTesterConfigMixin
from ...test_configuration_common import ConfigTester
from ...test_modeling_common import ModelTesterMixin, ids_tensor


if is_torch_available():
    import torch
    from safetensors.torch import load_file

    from transformers import StaticCache, Trainer, TrainingArguments


FIXTURES = Path(__file__).parent.parent.parent / "fixtures/qwen3_tts"

# The tiny models' text stream tokens and codec tokens, as `Qwen3TTSProcessor` lays them out. As in every checkpoint, the
# text vocabulary is larger than the codec vocabulary, so that text embedded with the codec embedding fails instead of
# passing unnoticed, and the speaker placeholder is a text id past the codec vocabulary: the random texts are drawn below
# it, and the common tests' prompts of codec-vocabulary ids never hold it.
TEXT_VOCAB_SIZE, CODEC_VOCAB_SIZE = 99, 64
TEXT_PAD, TEXT_BOS, TEXT_EOS, AUDIO_TOKEN = 0, 1, 2, TEXT_VOCAB_SIZE - 1
CODEC_EOS, NOTHINK, THINK_BOS, THINK_EOS, CODEC_PAD, CODEC_BOS = 3, 5, 6, 7, 8, 9
HEADER = [11, 12, 13]
FIRST_TEXT_TOKEN = 14


def build_inputs(texts, num_code_groups=2, clone_voice=False, targets=None, streaming=True, padding_side="left"):
    """
    Two-stream prompts as `Qwen3TTSProcessor` lays them out for the tiny models: the text stream (`input_ids`) and the
    codec stream under it (`codec_ids` where `codec_mask` is set), the text still to speak (`trailing_text_ids`) and, with
    `targets` (one list of frames per text), the training `labels`.
    """
    rows = []
    for index, text in enumerate(texts):
        stream, codec = list(HEADER), [None] * len(HEADER)
        stream += [TEXT_PAD] * 3
        codec += [NOTHINK, THINK_BOS, THINK_EOS]
        if clone_voice:
            stream.append(AUDIO_TOKEN)
            codec.append(None)
        stream.append(TEXT_BOS)
        codec.append(CODEC_PAD)
        target = targets[index] if targets is not None else None
        trailing = []
        if target is not None or not streaming:
            stream += text + [TEXT_EOS, TEXT_PAD]
            codec += [CODEC_PAD] * (len(text) + 1) + [CODEC_BOS]
        else:
            stream += text[:1]
            codec.append(CODEC_BOS)
            trailing = text[1:] + [TEXT_EOS]
        labels = None
        if target is not None:
            labels = [None] * len(stream) + target + [[CODEC_EOS] + [-100] * (num_code_groups - 1)]
            stream += [TEXT_PAD] * (len(target) + 1)
            codec += target + [CODEC_EOS]
        rows.append((stream, codec, trailing, labels))

    batch_size, length = len(rows), max(len(row[0]) for row in rows)
    inputs = {
        "input_ids": torch.full((batch_size, length), TEXT_PAD, dtype=torch.long),
        "attention_mask": torch.zeros(batch_size, length, dtype=torch.long),
        "codec_ids": torch.zeros(batch_size, length, num_code_groups, dtype=torch.long),
        "codec_mask": torch.zeros(batch_size, length, num_code_groups, dtype=torch.long),
        "trailing_text_ids": torch.full((batch_size, max(len(row[2]) for row in rows)), TEXT_PAD, dtype=torch.long),
    }
    if targets is not None:
        inputs["labels"] = torch.full((batch_size, length, num_code_groups), -100, dtype=torch.long)
    for row, (stream, codec, trailing, labels) in enumerate(rows):
        start = length - len(stream) if padding_side == "left" else 0
        inputs["input_ids"][row, start : start + len(stream)] = torch.tensor(stream)
        inputs["attention_mask"][row, start : start + len(stream)] = 1
        for position, tokens in enumerate(codec, start=start):
            if tokens is not None:
                tokens = [tokens] if isinstance(tokens, int) else tokens
                inputs["codec_ids"][row, position, : len(tokens)] = torch.tensor(tokens)
                inputs["codec_mask"][row, position, : len(tokens)] = 1
        inputs["trailing_text_ids"][row, : len(trailing)] = torch.tensor(trailing, dtype=torch.long)
        for position, tokens in enumerate(labels or [], start=start):
            if tokens is not None:
                inputs["labels"][row, position] = torch.tensor(tokens)
    return {key: value.to(torch_device) for key, value in inputs.items()}


def random_texts(lengths, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return [
        torch.randint(FIRST_TEXT_TOKEN, AUDIO_TOKEN, (length,), generator=generator).tolist() for length in lengths
    ]


def random_frames(num_frames, num_code_groups=2, seed=1):
    generator = torch.Generator().manual_seed(seed)
    return [torch.randint(0, 16, (frames, num_code_groups), generator=generator).tolist() for frames in num_frames]


class Qwen3TTSModelTester(ModelTesterConfigMixin):
    """Builds a tiny Qwen3TTS config, with a speaker encoder and a code predictor narrower than the language model."""

    defaults = {}
    # literal sizes, read without importing the file: the text vocabulary is `TEXT_VOCAB_SIZE`, the codec vocabularies
    # (`text_config` and `code_predictor_config`) `CODEC_VOCAB_SIZE`
    small_config_overrides = {
        "batch_size": 2,
        "seq_length": 10,
        "is_training": True,
        "num_code_groups": 2,
        "text_vocab_size": 99,
        "text_hidden_size": 32,
        "text_config": {
            "model_type": "qwen3",
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "max_position_embeddings": 512,
            "rope_parameters": {"rope_type": "default", "rope_theta": 500000.0},
        },
        "code_predictor_config": {
            "vocab_size": 64,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 8,
        },
        "speaker_encoder_config": {
            "mel_dim": 8,
            "enc_dim": 32,
            "enc_channels": [8, 8, 8, 8, 24],
            "enc_kernel_sizes": [3, 3, 3, 3, 1],
            "enc_dilations": [1, 1, 1, 1, 1],
            "enc_attention_channels": 8,
            "enc_res2net_scale": 2,
            "enc_se_channels": 8,
        },
    }

    @classmethod
    def get_small_config_defaults(cls, **kwargs):
        values = super().get_small_config_defaults(**kwargs)
        # the logits are over the codec vocabulary (the language model's), the prompts' `input_ids` over the text one
        text_config = values["text_config"]
        values["vocab_size"] = text_config["vocab_size"]
        values["hidden_size"] = text_config["hidden_size"]
        values["num_hidden_layers"] = text_config["num_hidden_layers"]
        values["num_attention_heads"] = text_config["num_attention_heads"]
        return values

    def __init__(self, parent, **kwargs):
        self.parent = parent
        for key, value in self.get_small_config_defaults(**kwargs).items():
            setattr(self, key, value)

    def get_config(self, with_speaker_encoder=True):
        return Qwen3TTSConfig(
            text_config=self.text_config,
            code_predictor_config=self.code_predictor_config,
            speaker_encoder_config=self.speaker_encoder_config if with_speaker_encoder else None,
            num_code_groups=self.num_code_groups,
            text_vocab_size=self.text_vocab_size,
            text_hidden_size=self.text_hidden_size,
            audio_pad_token_id=TEXT_PAD,
            audio_token_id=AUDIO_TOKEN,
        )

    def prepare_config_and_inputs(self):
        input_ids = ids_tensor([self.batch_size, self.seq_length], self.text_vocab_size)
        # random text, without the speaker placeholder, which needs a speaker embedding
        input_ids[input_ids == AUDIO_TOKEN] = FIRST_TEXT_TOKEN
        attention_mask = torch.ones([self.batch_size, self.seq_length], dtype=torch.long, device=torch_device)
        return self.get_config(), input_ids, attention_mask

    def prepare_config_and_inputs_for_common(self):
        config, input_ids, attention_mask = self.prepare_config_and_inputs()
        return config, {"input_ids": input_ids, "attention_mask": attention_mask}


@require_torch
class Qwen3TTSForConditionalGenerationModelTest(ModelTesterMixin, GenerationTesterMixin, unittest.TestCase):
    all_model_classes = (Qwen3TTSForConditionalGeneration, Qwen3TTSModel) if is_torch_available() else ()
    _is_composite = True
    test_resize_embeddings = False
    # the speaker encoder is never trained: it runs without gradients, as in the original
    test_all_params_have_gradient = False
    # the speaker encoder pools each reference recording into one speaker embedding (`pooler_output`), with no
    # frame-level `last_hidden_state`
    skip_test_audio_features_output_shape = True

    def setUp(self):
        self.model_tester = Qwen3TTSModelTester(self)
        self.config_tester = ConfigTester(self, config_class=Qwen3TTSConfig, has_text_modality=False)
        self.skip_unsupported_generate()

    def skip_unsupported_generate(self):
        reasons = {
            # each step also generates the remaining codebooks of the frame, which only these two modes account for
            "Qwen3-TTS generates with greedy search or sampling only.": (
                "test_assisted_decoding_matches_greedy_search_0_random",
                "test_assisted_decoding_matches_greedy_search_1_same",
                "test_assisted_decoding_sample",
                "test_beam_sample_generate",
                "test_beam_sample_generate_dict_output",
                "test_beam_search_generate",
                "test_beam_search_generate_dict_output",
                "test_beam_search_generate_dict_outputs_use_cache",
                "test_generate_from_inputs_embeds_1_beam_search",
                "test_model_parallel_beam_search",
                "test_prompt_lookup_decoding_matches_greedy_search",
            ),
            "Each next input is the sum of the frame's codebook embeddings and the next text token, not the embedding "
            "of the generated token: generation cannot continue from the generated tokens.": (
                "test_generate_continue_from_cache",
                "test_generate_continue_from_inputs_embeds",
                "test_flash_attention_2_continue_generate_with_position_ids",
            ),
            "The text stream of a prompt is embedded with the text embedding and projection, not with the input "
            "embedding this test embeds the prompt with.": (
                "test_generate_from_inputs_embeds_0_greedy",
                "test_generate_from_random_inputs_embeds",
            ),
            "Without `return_dict_in_generate`, generate returns the frames of each sample, one tensor each.": (
                "test_greedy_generate",
                "test_sample_generate",
                "test_generate_with_and_without_position_ids",
            ),
            "Generation starts from embeddings, for which `GenerationMixin` always uses a cache: these tests expect the "
            "hidden states of uncached steps.": (
                "test_greedy_generate_dict_outputs",
                "test_sample_generate_dict_output",
            ),
            "The speaker encoder (ECAPA-TDNN, convolutional) returns the pooled speaker embedding only, with no "
            "per-layer hidden states or attentions.": (
                "test_get_audio_features_hidden_states",
                "test_get_audio_features_attentions",
            ),
        }
        for reason, tests in reasons.items():
            if self._testMethodName in tests:
                self.skipTest(reason=reason)

    def _prepare_for_class(self, inputs_dict, model_class, return_labels=False):
        inputs_dict = super()._prepare_for_class(inputs_dict, model_class, return_labels=return_labels)
        if return_labels and model_class is Qwen3TTSForConditionalGeneration:
            # teacher-forced audio frames in the codec stream, which the labels hold, as the processor lays out training;
            # derived from the prompt, so that preparing the same inputs twice gives the same frames
            input_ids = inputs_dict["input_ids"]
            frames = torch.stack([input_ids % 16, (input_ids + 1) % 16], dim=-1)
            inputs_dict["codec_ids"] = frames
            inputs_dict["codec_mask"] = torch.ones_like(frames)
            inputs_dict["labels"] = frames
        return inputs_dict

    def _audio_features_prepare_config_and_inputs(self):
        # the reference recordings' mel features, the second one padded
        config = self.model_tester.get_config()
        feature_attention_mask = torch.ones(2, 20, dtype=torch.long, device=torch_device)
        feature_attention_mask[1, 12:] = 0
        input_features = torch.randn(2, 20, config.speaker_encoder_config.mel_dim, device=torch_device)
        return config, {"input_features": input_features, "feature_attention_mask": feature_attention_mask}

    def test_inputs_embeds_matches_input_ids(self):
        # the prompt's embeddings are those of its text stream (`get_inputs_embeds`): `get_input_embeddings` embeds the
        # first codebook of the codec stream
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        for model_class in self.all_model_classes:
            model = model_class(config).to(torch_device).eval()
            inputs = self._prepare_for_class(inputs_dict, model_class)
            input_ids = inputs.pop("input_ids")
            with torch.no_grad():
                inputs_embeds = model.base_model.get_inputs_embeds(input_ids, inputs["attention_mask"])
                out_ids = model(input_ids=input_ids, **inputs)[0]
                out_embeds = model(inputs_embeds=inputs_embeds, **inputs)[0]
            torch.testing.assert_close(out_embeds, out_ids)

    @unittest.skip(
        "The prompt is embedded with `get_inputs_embeds`, not `get_input_embeddings` (the first codebook's embedding): "
        "see `test_inputs_embeds_matches_input_ids`."
    )
    def test_inputs_embeds(self):
        pass

    def test_generate_from_inputs_embeds_with_static_cache(self):
        # as the common test, with the prompt embedded by `get_inputs_embeds`
        config, inputs_dict = self.prepare_config_and_inputs_for_generate()
        model = Qwen3TTSForConditionalGeneration(config).to(torch_device).eval()
        input_ids = inputs_dict.pop("input_ids")
        model.generation_config.eos_token_id = -1
        inputs_embeds = model.model.get_inputs_embeds(input_ids, inputs_dict["attention_mask"])
        outputs = model.generate(
            inputs_embeds=inputs_embeds,
            max_new_tokens=10,
            cache_implementation="static",
            return_dict_in_generate=True,
            **inputs_dict,
        )
        self.assertIsInstance(outputs.cache, StaticCache)
        # `max_length - 1`: the last generated token isn't in the cache yet
        max_length = 10 + inputs_embeds.shape[1] - 1
        self._check_cache_for_generate(input_ids.shape[0], outputs.cache, max_length, config.get_text_config())

    def test_generate_methods_with_logits_to_keep(self):
        # as the common test, comparing the generated frames: without `return_dict_in_generate`, `generate` returns a list
        config, inputs_dict = self.prepare_config_and_inputs_for_generate()
        model = Qwen3TTSForConditionalGeneration(config).to(torch_device).eval()
        generation_kwargs = {"max_new_tokens": 10, "do_sample": False, "return_dict_in_generate": True}
        with_all_logits = model.generate(**generation_kwargs, **inputs_dict, logits_to_keep=0)
        # by default, `generate` sets `logits_to_keep=1`
        without_all_logits = model.generate(**generation_kwargs, **inputs_dict)
        self.assertEqual(with_all_logits.audio_codes.tolist(), without_all_logits.audio_codes.tolist())

    def test_config(self):
        self.config_tester.run_common_tests()

    def test_config_derives_the_code_predictor_settings(self):
        config = Qwen3TTSConfig(num_code_groups=4, code_predictor_config={"num_code_groups": 2}).to_dict()
        self.assertEqual(config["code_predictor_config"]["num_code_groups"], 4)
        self.assertEqual(config["code_predictor_config"]["input_hidden_size"], config["text_config"]["hidden_size"])


@require_torch
class Qwen3TTSCodePredictorTrainingTest(unittest.TestCase):
    def get_model(self, predictor_hidden_size=32):
        config = Qwen3TTSModelTester(self).get_config()
        predictor_config = config.code_predictor_config
        predictor_config.num_code_groups = 4
        predictor_config.hidden_size = predictor_hidden_size
        predictor_config.head_dim = predictor_hidden_size // predictor_config.num_attention_heads
        return Qwen3TTSCodePredictorForConditionalGeneration(predictor_config).to(torch_device)

    def prepare_inputs(self, model):
        codes = ids_tensor([2, 3], model.vocab_size)
        conditioning = torch.randn(2, 2, 32, device=torch_device, requires_grad=True)
        embeddings = torch.cat(
            [conditioning] + [model.get_input_embeddings()[index](codes[:, index : index + 1]) for index in range(2)],
            dim=1,
        )
        return codes, conditioning, embeddings

    def test_parallel_matches_cached_teacher_forcing(self):
        for hidden_size in (16, 32):
            with self.subTest(predictor_hidden_size=hidden_size):
                model = self.get_model(hidden_size).eval()
                codes, _, embeddings = self.prepare_inputs(model)
                with torch.no_grad():
                    parallel = model(inputs_embeds=embeddings, labels=codes, use_cache=False)
                    output = model(inputs_embeds=embeddings[:, :2], use_cache=True)
                    sequential_logits = [output.logits[:, -1]]
                    for index in range(2):
                        output = model(
                            input_ids=codes[:, index : index + 1],
                            cache=output.cache,
                            generation_steps=output.generation_steps,
                            use_cache=True,
                        )
                        sequential_logits.append(output.logits[:, -1])
                torch.testing.assert_close(parallel.logits, torch.stack(sequential_logits, dim=1))
                expected_loss = torch.nn.functional.cross_entropy(
                    parallel.logits.float().reshape(-1, model.vocab_size), codes.reshape(-1)
                )
                torch.testing.assert_close(parallel.loss, expected_loss)

    def test_loss_masking_and_backward(self):
        model = self.get_model().train()
        codes, conditioning, embeddings = self.prepare_inputs(model)
        codes = codes.clone()
        codes[0, 1] = -100
        output = model(inputs_embeds=embeddings, labels=codes, use_cache=False)
        output.loss.backward()
        self.assertTrue(torch.isfinite(output.loss))
        self.assertGreater(conditioning.grad.abs().sum().item(), 0)
        for gradient in model.lm_head.weight.grad.chunk(3):
            self.assertGreater(gradient.abs().sum().item(), 0)
        self.assertGreater(model.get_input_embeddings()[0].weight.grad.abs().sum().item(), 0)

        model.zero_grad()
        _, _, embeddings = self.prepare_inputs(model)
        ignored = model(inputs_embeds=embeddings, labels=torch.full_like(codes, -100), use_cache=False)
        ignored.loss.backward()
        self.assertEqual(ignored.loss.item(), 0)
        self.assertTrue(torch.isfinite(model.lm_head.weight.grad).all())
        self.assertEqual(model.lm_head.weight.grad.abs().sum().item(), 0)


@require_torch
class Qwen3TTSTrainingTest(unittest.TestCase):
    def get_model(self):
        torch.manual_seed(0)
        return Qwen3TTSForConditionalGeneration(Qwen3TTSModelTester(self).get_config()).to(torch_device)

    def training_inputs(self, padding_side="left", num_frames=(3, 1)):
        inputs = build_inputs(
            random_texts([5, 3]),
            clone_voice=True,
            targets=random_frames(num_frames),
            padding_side=padding_side,
        )
        inputs["speaker_embeddings"] = torch.randn(2, 32, generator=torch.Generator().manual_seed(2)).to(torch_device)
        return inputs

    def test_losses_match_their_definition(self):
        model = self.get_model().eval()
        inputs = self.training_inputs()
        with torch.no_grad():
            output = model(**inputs)
        labels = inputs["labels"]
        # the language model predicts each frame's first codebook, and the end-of-audio token, from the previous position
        talker_loss = torch.nn.functional.cross_entropy(
            output.logits[:, :-1].reshape(-1, model.vocab_size), labels[:, 1:, 0].reshape(-1)
        )
        torch.testing.assert_close(output.talker_loss, talker_loss)
        # the code predictor predicts the remaining codebooks from that position's state and the frame's codes
        frames = (labels[:, 1:, 1:] != -100).any(-1)
        codes = inputs["codec_ids"][:, 1:][frames]
        predictor_inputs = torch.stack(
            [
                output.last_hidden_state[:, :-1][frames],
                model.get_input_embeddings()(codes[:, 0]),
            ],
            dim=1,
        )
        with torch.no_grad():
            predictor = model.code_predictor(inputs_embeds=predictor_inputs, labels=labels[:, 1:, 1:][frames])
        torch.testing.assert_close(output.code_predictor_loss, predictor.loss)
        torch.testing.assert_close(output.loss, talker_loss + model.config.code_predictor_loss_weight * predictor.loss)

    def test_padding_side_does_not_change_the_losses(self):
        model = self.get_model().eval()
        with torch.no_grad():
            left = model(**self.training_inputs("left"))
            right = model(**self.training_inputs("right"))
        torch.testing.assert_close(left.talker_loss, right.talker_loss)
        torch.testing.assert_close(left.code_predictor_loss, right.code_predictor_loss)

    def test_later_frames_do_not_change_earlier_logits(self):
        model = self.get_model().eval()
        inputs = self.training_inputs()
        changed = {key: value.clone() for key, value in inputs.items()}
        changed["codec_ids"][0, -2] = (changed["codec_ids"][0, -2] + 1) % 16
        with torch.no_grad():
            logits = model(**inputs).logits
            changed_logits = model(**changed).logits
        torch.testing.assert_close(logits[0, :-2], changed_logits[0, :-2])
        self.assertFalse(torch.allclose(logits[0, -2:], changed_logits[0, -2:]))

    def test_speaker_features_match_their_embeddings_and_stay_frozen(self):
        model = self.get_model().train()
        inputs = self.training_inputs()
        del inputs["speaker_embeddings"]
        features = torch.randn(2, 20, 8, device=torch_device)
        feature_mask = torch.ones(2, 20, dtype=torch.long, device=torch_device)
        feature_mask[1, 12:] = 0
        output = model(**inputs, input_features=features, feature_attention_mask=feature_mask)
        speaker_embeddings = model.model.get_audio_features(features, feature_mask).pooler_output
        # each reference is encoded on its own frames: padding is never pooled
        torch.testing.assert_close(
            speaker_embeddings[1:], model.model.get_audio_features(features[1:, :12]).pooler_output
        )
        reference = model(**inputs, speaker_embeddings=speaker_embeddings)
        torch.testing.assert_close(output.loss, reference.loss)
        output.loss.backward()
        self.assertTrue(all(parameter.grad is None for parameter in model.model.speaker_encoder.parameters()))
        self.assertGreater(model.model.text_projection.linear_1.weight.grad.abs().sum().item(), 0)
        with self.assertRaises(ValueError):
            model(**inputs, input_features=features, speaker_embeddings=speaker_embeddings)

    def test_ignored_targets_give_a_connected_zero_loss(self):
        model = self.get_model().train()
        inputs = self.training_inputs()
        inputs["labels"] = torch.full_like(inputs["labels"], -100)
        output = model(**inputs)
        self.assertEqual(output.loss.item(), 0)
        output.loss.backward()
        self.assertTrue(torch.isfinite(model.lm_head.weight.grad).all())

    def test_backward_and_save_reload(self):
        model = self.get_model().train()
        inputs = self.training_inputs()
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)
        loss = model(**inputs).loss
        loss.backward()
        for parameter in (
            model.lm_head.weight,
            model.code_predictor.lm_head.weight,
            model.model.text_embedding.weight,
        ):
            self.assertGreater(parameter.grad.abs().sum().item(), 0)
        optimizer.step()
        model.eval()
        with tempfile.TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            reloaded = Qwen3TTSForConditionalGeneration.from_pretrained(directory).to(torch_device).eval()
        with torch.no_grad():
            torch.testing.assert_close(reloaded(**inputs).loss, model(**inputs).loss)

    @parameterized.expand([(True,), (False,)])
    def test_gradient_checkpointing(self, use_reentrant):
        model = self.get_model().train()
        inputs = self.training_inputs()
        reference = model(**inputs).loss
        reference.backward()
        expected = model.lm_head.weight.grad.clone()
        model.zero_grad()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})
        loss = model(**inputs).loss
        loss.backward()
        torch.testing.assert_close(loss, reference)
        torch.testing.assert_close(model.lm_head.weight.grad, expected)

    @require_torch_bf16
    def test_bfloat16_weights_with_float32_speaker_embeddings(self):
        model = self.get_model().to(torch.bfloat16).train()
        output = model(**self.training_inputs())
        self.assertEqual(output.logits.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(output.loss))
        output.loss.backward()

    @require_accelerate
    def test_trainer_gradient_accumulation_matches_one_batch(self):
        # examples of the same length: the mean over one batch of two is the mean of the two micro-batches' means
        inputs = build_inputs(random_texts([4, 4]), clone_voice=True, targets=random_frames((2, 2)))
        inputs["speaker_embeddings"] = torch.randn(2, 32, generator=torch.Generator().manual_seed(2)).to(torch_device)
        examples = [{key: value[index].cpu() for key, value in inputs.items()} for index in range(2)]

        def collate(batch):
            return {key: torch.stack([example[key] for example in batch]) for key in batch[0]}

        def update(batch_size, accumulation_steps):
            model = self.get_model()
            before = [parameter.detach().clone() for parameter in model.parameters()]
            with tempfile.TemporaryDirectory() as directory:
                arguments = TrainingArguments(
                    output_dir=directory,
                    per_device_train_batch_size=batch_size,
                    gradient_accumulation_steps=accumulation_steps,
                    max_steps=1,
                    learning_rate=1e-2,
                    lr_scheduler_type="constant",
                    optim="sgd",
                    report_to="none",
                    save_strategy="no",
                    remove_unused_columns=False,
                    use_cpu=torch_device == "cpu",
                )
                trainer = Trainer(model=model, args=arguments, train_dataset=examples, data_collator=collate)
                loss = trainer.train().training_loss
            return loss, [parameter.detach() - start for parameter, start in zip(model.parameters(), before)]

        # the reported loss and the parameter updates
        (one_batch_loss, one_batch), (accumulated_loss, accumulated) = update(2, 1), update(1, 2)
        self.assertAlmostEqual(accumulated_loss, one_batch_loss, places=5)
        self.assertTrue(any(step.abs().sum() > 0 for step in one_batch))
        for step, accumulated_step in zip(one_batch, accumulated):
            torch.testing.assert_close(accumulated_step, step)


@require_torch
class Qwen3TTSGenerationTest(unittest.TestCase):
    def get_model(self):
        torch.manual_seed(0)
        model = Qwen3TTSForConditionalGeneration(Qwen3TTSModelTester(self).get_config()).to(torch_device).eval()
        # the default initialization makes the text embeddings far smaller than the audio frames': scaled up to their
        # size, both the text still to speak and the generated frames steer generation, and the tests see how it reads
        # each of them
        for parameter in model.model.text_projection.parameters():
            parameter.data.normal_(std=0.05)
        model.model.text_embedding.weight.data.normal_(std=1.0)
        model.generation_config = GenerationConfig(
            do_sample=False, max_new_tokens=6, return_dict_in_generate=True, subtalker_dosample=False
        )
        return model

    def generate_inputs(self, lengths=(5, 3), clone_voice=True, streaming=True):
        inputs = build_inputs(random_texts(lengths), clone_voice=clone_voice, streaming=streaming)
        if clone_voice:
            inputs["speaker_embeddings"] = torch.randn(len(lengths), 32, generator=torch.Generator().manual_seed(2))
            inputs["speaker_embeddings"] = inputs["speaker_embeddings"].to(torch_device)
        return inputs

    def test_generate_matches_the_decoding_it_describes(self):
        model = self.get_model()
        inputs = self.generate_inputs(lengths=(5,))
        with torch.no_grad():
            output = model.generate(**inputs)

            # the prompt, then one frame per step: its first codebook from the language model, the others from the code
            # predictor, and their embeddings plus the next token of the text to speak as the next input
            embeds = model.model.get_inputs_embeds(
                inputs["input_ids"],
                inputs["attention_mask"],
                inputs["codec_ids"],
                inputs["codec_mask"],
                inputs["speaker_embeddings"],
            )
            trailing = torch.cat([inputs["trailing_text_ids"], torch.tensor([[TEXT_PAD]], device=torch_device)], 1)
            step = model(inputs_embeds=embeds, attention_mask=inputs["attention_mask"], use_cache=True)
            cache, frames = step.cache, []
            for index in range(5):
                first = step.logits[:, -1].argmax(-1, keepdim=True)
                remaining = model.code_predictor.generate(
                    inputs_embeds=torch.cat([step.last_hidden_state[:, -1:], model.get_input_embeddings()(first)], 1),
                    max_new_tokens=1,
                    do_sample=False,
                )
                frame = torch.cat([first, remaining[:, -1:]], dim=-1)
                frames.append(frame)
                text = trailing[:, min(index, trailing.shape[1] - 1)]
                next_embeds = model.model.embed_audio_frames(frame[:, None]) + model.model.embed_text(text[:, None])
                mask = torch.ones(1, embeds.shape[1] + index + 1, dtype=torch.long, device=torch_device)
                step = model(inputs_embeds=next_embeds, attention_mask=mask, cache=cache, use_cache=True)
                cache = step.cache
        # `max_new_tokens=6` gives five frames: the last token's codebooks are not generated
        torch.testing.assert_close(output.audio_codes[0], torch.cat(frames))
        self.assertEqual(output.audio_codes_mask.tolist(), [[1] * 5])
        # `sequences` holds the text stream of the prompt, then the first codebook of each generated frame
        torch.testing.assert_close(output.sequences[:, : inputs["input_ids"].shape[1]], inputs["input_ids"])
        torch.testing.assert_close(output.sequences[0, inputs["input_ids"].shape[1] : -1], output.audio_codes[0, :, 0])

    @parameterized.expand([("streaming", True), ("non_streaming", False)])
    def test_batched_generation_matches_single_prompts(self, _, streaming):
        model = self.get_model()
        lengths = (5, 2)
        batch = self.generate_inputs(lengths, streaming=streaming)
        # with a repetition penalty, which only sees generated codes: a padded prompt generates what it does alone (long
        # enough for the tiny model to repeat a code)
        penalty = {"repetition_penalty": 1.3, "max_new_tokens": 12}
        with torch.no_grad():
            batched = model.generate(**batch, **penalty)
            for row in range(len(lengths)):
                single_inputs = build_inputs([random_texts(lengths)[row]], clone_voice=True, streaming=streaming)
                single_inputs["speaker_embeddings"] = batch["speaker_embeddings"][row : row + 1]
                single = model.generate(**single_inputs, **penalty)
                num_frames = int(single.audio_codes_mask.sum())
                torch.testing.assert_close(batched.audio_codes[row, :num_frames], single.audio_codes[0, :num_frames])

    def test_num_return_sequences_repeats_each_prompt(self):
        model = self.get_model()
        inputs = self.generate_inputs(lengths=(5, 2))
        with torch.no_grad():
            greedy = model.generate(**inputs)
            # sampling from the top token only is greedy: each copy of a prompt is that prompt's greedy output
            repeated = model.generate(**inputs, do_sample=True, top_k=1, num_return_sequences=2)
        torch.testing.assert_close(repeated.audio_codes, greedy.audio_codes.repeat_interleave(2, dim=0))
        torch.testing.assert_close(repeated.audio_codes_mask, greedy.audio_codes_mask.repeat_interleave(2, dim=0))
        torch.testing.assert_close(repeated.sequences, greedy.sequences.repeat_interleave(2, dim=0))

    def test_speaker_features_match_their_embeddings(self):
        model = self.get_model()
        inputs = self.generate_inputs()
        del inputs["speaker_embeddings"]
        features = torch.randn(2, 20, 8, device=torch_device)
        with torch.no_grad():
            from_features = model.generate(**inputs, input_features=features)
            embeddings = model.model.get_audio_features(features).pooler_output
            from_embeddings = model.generate(**inputs, speaker_embeddings=embeddings)
        torch.testing.assert_close(from_features.audio_codes, from_embeddings.audio_codes)

    def test_audio_ends_before_the_end_of_audio_token(self):
        model = self.get_model()
        inputs = self.generate_inputs(lengths=(5, 3))
        with torch.no_grad():
            free = model.generate(**inputs)
            # an end token passed to `generate`: the one the first prompt generates third
            end_token = int(free.audio_codes[0, 2, 0])
            stopped = model.generate(**inputs, eos_token_id=end_token, pad_token_id=end_token)
            as_list = model.generate(
                **inputs, eos_token_id=end_token, pad_token_id=end_token, return_dict_in_generate=False
            )
        self.assertIsInstance(as_list, list)
        first_ends = []
        for row in range(2):
            # a sample's audio is its frames before its first end token
            ends = (free.audio_codes[row, :, 0] == end_token).nonzero()
            first_end = int(ends[0]) if len(ends) else free.audio_codes.shape[1]
            first_ends.append(first_end)
            self.assertEqual(int(stopped.audio_codes_mask[row].sum()), first_end)
            torch.testing.assert_close(stopped.audio_codes[row, :first_end], free.audio_codes[row, :first_end])
            torch.testing.assert_close(as_list[row], stopped.audio_codes[row, :first_end])
        # the other prompt went on generating: the first prompt's end token has a frame, which its mask leaves out
        self.assertGreater(stopped.audio_codes.shape[1], first_ends[0])

    def test_generation_without_any_frame(self):
        model = self.get_model()
        inputs = self.generate_inputs()
        with torch.no_grad():
            # the only generated token has no frame: a frame's other codebooks come with the next step
            output = model.generate(**inputs, max_new_tokens=1)
            as_list = model.generate(**inputs, max_new_tokens=1, return_dict_in_generate=False)
            # the end-of-audio token as the first generated token
            first_token = int(model.generate(**inputs).sequences[0, inputs["input_ids"].shape[1]])
            single = {key: value[:1] for key, value in inputs.items()}
            stopped = model.generate(**single, eos_token_id=first_token, pad_token_id=first_token)
        self.assertEqual(tuple(output.audio_codes.shape), (2, 0, 2))
        self.assertEqual(tuple(output.audio_codes_mask.shape), (2, 0))
        self.assertEqual([tuple(frames.shape) for frames in as_list], [(0, 2), (0, 2)])
        self.assertEqual(int(stopped.audio_codes_mask.sum()), 0)

    def test_sampling_from_the_top_token_only_is_greedy(self):
        model = self.get_model()
        inputs = self.generate_inputs(lengths=(5,))
        with torch.no_grad():
            greedy = model.generate(**inputs).audio_codes
            # saved sampling settings keeping only the top token, for both stages: the frames are greedy for any seed
            model.generation_config = GenerationConfig(
                max_new_tokens=6,
                do_sample=True,
                top_k=1,
                temperature=0.7,
                subtalker_dosample=True,
                subtalker_top_k=1,
                subtalker_temperature=0.6,
                return_dict_in_generate=True,
            )
            for seed in (11, 29):
                set_seed(seed)
                torch.testing.assert_close(model.generate(**inputs).audio_codes, greedy)
            # a code predictor setting passed to `generate` takes precedence over the saved one
            model.generation_config.subtalker_top_k = 50
            torch.testing.assert_close(model.generate(**inputs, subtalker_top_k=1).audio_codes, greedy)

    def test_standard_generation_kwargs_reach_the_language_model(self):
        model = self.get_model()
        inputs = self.generate_inputs(lengths=(5,))
        with torch.no_grad():
            first = int(model.generate(**inputs).audio_codes[0, 0, 0])
            banned = model.generate(**inputs, bad_words_ids=[[first]], output_scores=True)
        self.assertNotEqual(int(banned.audio_codes[0, 0, 0]), first)
        self.assertTrue(torch.isneginf(banned.scores[0][0, first]))
        # a misspelled argument is reported, not ignored
        with self.assertRaisesRegex(ValueError, "not used by the model"):
            model.generate(**inputs, subtalker_temperatur=0.4)

    def test_code_predictor_sampling_settings(self):
        model = self.get_model()
        model.generation_config.subtalker_dosample = True
        model.generation_config.subtalker_top_k = 7
        inputs = self.generate_inputs(lengths=(5,))
        calls = []
        original = model.code_predictor.generate

        def record(*args, **kwargs):
            calls.append({key: kwargs[key] for key in ("do_sample", "top_k", "top_p", "temperature") if key in kwargs})
            return original(*args, **kwargs)

        with patch.object(model.code_predictor, "generate", side_effect=record), torch.no_grad():
            model.generate(**inputs)
            model.generate(**inputs, subtalker_top_p=0.5, subtalker_temperature=0.7)
            model.generate(**inputs, subtalker_dosample=False)
        # the generation config, then the call's kwargs
        self.assertEqual(calls[0], {"do_sample": True, "top_k": 7, "top_p": 1.0, "temperature": 0.9})
        self.assertEqual(calls[5], {"do_sample": True, "top_k": 7, "top_p": 0.5, "temperature": 0.7})
        # greedy decoding gets no sampling settings, which it would warn about
        self.assertEqual(calls[-1], {"do_sample": False})
        # `subtalker_dosample` follows `do_sample` when unset
        model.generation_config.subtalker_dosample = None
        calls.clear()
        with patch.object(model.code_predictor, "generate", side_effect=record), torch.no_grad():
            model.generate(**inputs, do_sample=True)
        self.assertTrue(calls[0]["do_sample"])

    def test_unsupported_generation_modes_raise(self):
        model = self.get_model()
        inputs = self.generate_inputs()
        with self.assertRaises(ValueError):
            model.generate(**inputs, num_beams=2)
        with self.assertRaises(ValueError):
            model.generate(**inputs, prompt_lookup_num_tokens=2)
        with self.assertRaisesRegex(ValueError, "Assisted generation"):
            model.generate(**inputs, assistant_model=self.get_model())


@require_torch
class Qwen3TTSForwardTest(unittest.TestCase):
    def get_model(self):
        config = Qwen3TTSModelTester(self).get_config()
        return Qwen3TTSForConditionalGeneration(config).to(torch_device).eval()

    def test_base_model_takes_the_processor_outputs(self):
        model = self.get_model()
        # every output of the processor: both streams, with reference frames in every codebook, and the references'
        # mel features
        inputs = build_inputs(random_texts((5, 3)), clone_voice=True, targets=random_frames((2, 3)))
        inputs.pop("labels")
        inputs["input_features"] = torch.randn(2, 20, 8, device=torch_device)
        inputs["feature_attention_mask"] = torch.ones(2, 20, dtype=torch.long, device=torch_device)
        inputs["feature_attention_mask"][1, 12:] = 0
        base = AutoModel.from_config(model.config).to(torch_device).eval()
        self.assertIsInstance(base, Qwen3TTSModel)
        base.load_state_dict(model.model.state_dict())
        with torch.no_grad():
            base_output = base(**inputs)
            output = model(**inputs)
        torch.testing.assert_close(base_output.last_hidden_state, output.last_hidden_state)
        torch.testing.assert_close(model.lm_head(base_output.last_hidden_state), output.logits)
        torch.testing.assert_close(
            base_output.audio_outputs.pooler_output,
            base.get_audio_features(inputs["input_features"], inputs["feature_attention_mask"]).pooler_output,
        )

    def test_residual_codebook_embeddings_are_saved_once_and_shared(self):
        model = self.get_model()
        with tempfile.TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            saved = load_file(Path(directory) / "model.safetensors")
            reloaded = Qwen3TTSForConditionalGeneration.from_pretrained(directory)
            base = AutoModel.from_pretrained(directory)
        # stored once, as the base model's: `AutoModel` loads them from a full checkpoint
        self.assertIn("model.codec_embedding.0.weight", saved)
        self.assertNotIn("code_predictor.codec_embedding.0.weight", saved)
        torch.testing.assert_close(base.codec_embedding[0].weight, model.model.codec_embedding[0].weight.cpu())
        # the code predictor reads the same parameter
        self.assertIs(reloaded.code_predictor.codec_embedding[0].weight, reloaded.model.codec_embedding[0].weight)

    def test_device_map_auto_loads_the_shared_embeddings(self):
        model = self.get_model()
        with tempfile.TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            reloaded = Qwen3TTSForConditionalGeneration.from_pretrained(directory, device_map="auto")
        self.assertIs(reloaded.code_predictor.codec_embedding[0].weight, reloaded.model.codec_embedding[0].weight)

    def test_logits_to_keep(self):
        model = self.get_model()
        inputs = build_inputs(random_texts((5, 3)))
        inputs.pop("trailing_text_ids")
        with torch.no_grad():
            logits = model(**inputs).logits
            last_logits = model(**inputs, logits_to_keep=1).logits
        self.assertEqual(last_logits.shape[1], 1)
        torch.testing.assert_close(last_logits, logits[:, -1:])

    def test_code_predictor_backbone_takes_embeddings_only(self):
        model = self.get_model()
        # each residual codebook has its own embedding: the backbone has none to embed ids with
        with self.assertRaisesRegex(ValueError, "inputs_embeds"):
            model.code_predictor.model(input_ids=torch.tensor([[1, 2]], device=torch_device))

    def test_explicit_position_ids_are_honored(self):
        model = self.get_model()
        input_ids = torch.tensor([[14, 15, 16, 17]], device=torch_device)
        mask = torch.ones_like(input_ids)
        positions = torch.tensor([[0, 2, 5, 9]], device=torch_device)
        with torch.no_grad():
            reference = model.model(
                inputs_embeds=model.model.embed_text(input_ids), attention_mask=mask, position_ids=positions
            )
            output = model(input_ids=input_ids, attention_mask=mask, position_ids=positions, use_cache=False)
        torch.testing.assert_close(output.logits, model.lm_head(reference.last_hidden_state))

    def test_cached_positions_match_full_sequence_after_another_forward(self):
        model = self.get_model()
        input_ids = torch.tensor([[0, 0, 14, 15, 16], [17, 18, 19, 20, 21]], device=torch_device)
        mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]], device=torch_device)
        next_ids = torch.tensor([[22], [23]], device=torch_device)
        full_mask = torch.cat([mask, torch.ones_like(next_ids)], dim=1)
        with torch.no_grad():
            prefill = model(input_ids=input_ids, attention_mask=mask, use_cache=True)
            model(input_ids=next_ids, attention_mask=torch.ones_like(next_ids), use_cache=False)
            cached = model(input_ids=next_ids, attention_mask=full_mask, cache=prefill.cache, use_cache=True)
            full = model(input_ids=torch.cat([input_ids, next_ids], dim=1), attention_mask=full_mask, use_cache=False)
        torch.testing.assert_close(cached.logits[:, -1], full.logits[:, -1], atol=1e-6, rtol=1e-5)

    def test_speaker_feature_validation(self):
        model = self.get_model()
        inputs = build_inputs(random_texts((5, 3)), clone_voice=True)
        inputs.pop("trailing_text_ids")
        features = torch.randn(2, 12, 8, device=torch_device)
        with self.assertRaisesRegex(ValueError, "not both"):
            model(**inputs, input_features=features, speaker_embeddings=torch.randn(2, 32, device=torch_device))
        for mask, message in (
            (torch.ones(2, 11), "first two dimensions"),
            (torch.zeros(2, 12), "at least one valid mel frame"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                model(**inputs, input_features=features, feature_attention_mask=mask.to(torch_device))
        config = Qwen3TTSModelTester(self).get_config(with_speaker_encoder=False)
        without_encoder = Qwen3TTSForConditionalGeneration(config).to(torch_device)
        with self.assertRaisesRegex(ValueError, "speaker encoder"):
            without_encoder(**inputs, input_features=features)

    def test_missing_inputs_raise_clear_errors(self):
        model = self.get_model()
        inputs = build_inputs(random_texts((5,)), clone_voice=True)
        inputs.pop("trailing_text_ids")
        # a speaker placeholder without the speaker embedding to add there
        with self.assertRaisesRegex(ValueError, "speaker_embeddings"):
            model(**inputs)
        # labels of every codebook are aligned with the codec stream, whose frames the code predictor reads
        training = build_inputs(random_texts((3,)), targets=random_frames((2,)))
        embeds = model.model.get_inputs_embeds(
            training["input_ids"], training["attention_mask"], training["codec_ids"], training["codec_mask"]
        )
        with self.assertRaisesRegex(ValueError, "codec_ids"):
            model(inputs_embeds=embeds, attention_mask=training["attention_mask"], labels=training["labels"])

    def test_first_codebook_labels_alone_train_the_language_model(self):
        model = self.get_model()
        input_ids = torch.tensor([[14, 15, 16, 17], [18, 19, 20, 21]], device=torch_device)
        labels = torch.tensor([[-100, 4, -100, 6], [-100, 8, 9, 10]], device=torch_device)
        output = model(input_ids=input_ids, labels=labels, use_cache=False)
        reference = torch.nn.functional.cross_entropy(
            output.logits[:, :-1].float().reshape(-1, model.vocab_size), labels[:, 1:].reshape(-1)
        )
        torch.testing.assert_close(output.loss, reference)
        self.assertIsNone(output.code_predictor_loss)


def reference_recording():
    """Two seconds of a deterministic voiced-like signal at 24 kHz: a gliding harmonic tone with a slow envelope."""
    t = np.arange(48000, dtype=np.float64) / 24000
    pitch = 120 + 40 * np.sin(2 * np.pi * 0.7 * t)
    phase = 2 * np.pi * np.cumsum(pitch) / 24000
    wave = sum(np.sin(k * phase) / k for k in range(1, 8))
    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 2.0 * t) ** 2
    return (0.25 * wave * envelope).astype(np.float32)


@slow
@require_torch
class Qwen3TTSForConditionalGenerationIntegrationTest(unittest.TestCase):
    """
    Integration tests against the converted checkpoints. The fixtures hold the codes the original Qwen3-TTS
    implementation generates for the same prompts and settings (greedy, 50 steps, float32), so the tests check that the
    port reproduces the original exactly, not that it reproduces itself.

    reproducer: https://gist.github.com/ShahVandit/cab13f3b7232c52b4ff93cce592950c4#file-reproducer_qwen3_tts-py
    """

    greedy = {"do_sample": False, "max_new_tokens": 50, "repetition_penalty": 1.05, "subtalker_dosample": False}

    def setUp(self):
        cleanup(torch_device, gc_collect=True)

    def tearDown(self):
        cleanup(torch_device, gc_collect=True)

    def load(self, checkpoint, **processor_kwargs):
        processor = AutoProcessor.from_pretrained(checkpoint, **processor_kwargs)
        model = Qwen3TTSForConditionalGeneration.from_pretrained(
            checkpoint, device_map=torch_device, dtype=torch.float32
        )
        return model, processor

    def generate(self, model, processor, conversations, **processor_kwargs):
        inputs = processor.apply_chat_template(
            conversations,
            tokenize=True,
            return_dict=True,
            add_generation_prompt=True,
            processor_kwargs=processor_kwargs,
        ).to(torch_device)
        set_seed(42)
        with torch.no_grad():
            output = model.generate(**inputs, **self.greedy)
        return [codes[mask.bool()].cpu().tolist() for codes, mask in zip(output.audio_codes, output.audio_codes_mask)]

    def test_single(self):
        expected = json.loads((FIXTURES / "expected_results_single.json").read_text(encoding="utf-8"))
        model, processor = self.load("shahvandit/qwen3-tts-base-hf")
        codes = self.generate(model, processor, [[{"role": "user", "content": expected["input_text"]}]])
        self.assertEqual(codes, [expected["generated_codes"]])

    def test_batch(self):
        expected = json.loads((FIXTURES / "expected_results_batch.json").read_text(encoding="utf-8"))
        model, processor = self.load("shahvandit/qwen3-tts-base-hf")
        conversations = [[{"role": "user", "content": text}] for text in expected["input_texts"]]
        self.assertEqual(self.generate(model, processor, conversations), expected["generated_codes"])

    @parameterized.expand([("streaming",), ("non_streaming",)])
    def test_voice_cloning_in_context(self, mode):
        expected = json.loads((FIXTURES / "expected_results_icl.json").read_text(encoding="utf-8"))
        model, processor = self.load("shahvandit/qwen3-tts-base-hf", non_streaming_mode=mode == "non_streaming")
        recording = reference_recording()
        conversation = [
            {"role": "user", "content": expected["ref_text"]},
            {"role": "assistant", "content": [{"type": "audio", "audio": recording}]},
            {"role": "user", "content": expected["text"]},
        ]
        # the processor's codec encodes the reference as the original's speech tokenizer does
        with torch.no_grad():
            reference_codes = processor.audio_tokenizer.encode(torch.tensor(recording)[None, None]).audio_codes[0]
        self.assertEqual(reference_codes.tolist(), expected["reference_codes"])
        codes = self.generate(model, processor, [conversation])
        self.assertEqual(codes, [expected["generated_codes"][mode]])

    @parameterized.expand([("single",), ("batch",)])
    def test_custom_voice(self, case):
        expected = json.loads((FIXTURES / "expected_results_customvoice.json").read_text(encoding="utf-8"))[case]
        model, processor = self.load("shahvandit/qwen3-tts-customvoice-hf")
        conversations = [[{"role": "user", "content": text}] for text in expected["texts"]]
        # the checkpoint's processor puts the whole text in the prompt, as the original's `generate_custom_voice`
        codes = self.generate(model, processor, conversations, speaker=expected["speakers"])
        self.assertEqual(codes, expected["generated_codes"])

    @parameterized.expand([("single",), ("batch",)])
    def test_voice_design(self, case):
        expected = json.loads((FIXTURES / "expected_results_voicedesign.json").read_text(encoding="utf-8"))[case]
        model, processor = self.load("shahvandit/qwen3-tts-voicedesign-hf")
        conversations = [
            [{"role": "system", "content": instruct}, {"role": "user", "content": text}]
            for text, instruct in zip(expected["texts"], expected["instructs"])
        ]
        # the checkpoint's processor puts the whole text in the prompt, as the original's `generate_voice_design`
        codes = self.generate(model, processor, conversations)
        self.assertEqual(codes, expected["generated_codes"])

    # The checkpoint's residual MLP activations overflow float16, so training uses float32 or bfloat16.
    @parameterized.expand(["float32", "bfloat16"])
    @require_torch_large_gpu
    def test_training_backward(self, dtype_name):
        dtype = getattr(torch, dtype_name)
        if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            self.skipTest("CUDA device does not support bfloat16")
        model, processor = self.load("shahvandit/qwen3-tts-base-hf")
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        conversation = [
            {"role": "user", "content": "Hello, how are you doing today?"},
            {"role": "assistant", "content": [{"type": "audio", "audio": reference_recording()}]},
        ]
        inputs = processor.apply_chat_template(conversation, tokenize=True, return_dict=True).to(torch_device)
        with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
            output = model(**inputs)
        for loss in (output.loss, output.talker_loss, output.code_predictor_loss):
            self.assertTrue(torch.isfinite(loss))
        output.loss.backward()
        for parameter in (
            model.model.text_projection.linear_1.weight,
            model.model.language_model.layers[0].self_attn.q_proj.weight,
            model.lm_head.weight,
            model.code_predictor.model.layers[0].self_attn.q_proj.weight,
            model.code_predictor.lm_head.weight,
        ):
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0)
        self.assertTrue(all(parameter.grad is None for parameter in model.model.speaker_encoder.parameters()))
