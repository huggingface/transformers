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

import json
import unittest
from pathlib import Path
from unittest import mock

from transformers import GenerationConfig, YuE2Config
from transformers.testing_utils import require_torch, require_torch_accelerator, slow, torch_device
from transformers.utils import is_torch_available

from ..._helpers import ids_tensor
from ...test_configuration_common import ConfigTester
from ...test_memory_cleanup_mixin import MemoryCleanupMixin
from ...test_modeling_common import ModelTesterMixin
from ...unittest_compat import UnittestCompatMixin


if is_torch_available():
    import torch

    from transformers import YuE2ForConditionalGeneration, YuE2Model, YuE2Processor
    from transformers.cache_utils import DynamicCache
    from transformers.models.yue2.generation_yue2 import (
        YuE2AllowedTokensLogitsProcessor,
        YuE2ClassifierFreeGuidanceLogitsProcessor,
        YuE2RepetitionPenaltyLogitsProcessor,
    )


class YuE2ModelTester:
    def __init__(
        self,
        parent,
        batch_size=2,
        seq_length=7,
        is_training=True,
        vocab_size=48,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        latent_dim=4,
        max_position_embeddings=256,
        frequency_embedding_size=16,
    ):
        self.parent = parent
        self.batch_size = batch_size
        self.seq_length = seq_length
        self.is_training = is_training
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.latent_dim = latent_dim
        self.max_position_embeddings = max_position_embeddings
        self.frequency_embedding_size = frequency_embedding_size
        # 20 text tokens, the special tokens, then 8 semantic tokens
        self.text_vocab_size = 20

    def get_config(self):
        return YuE2Config(
            text_config={
                "vocab_size": self.vocab_size,
                "hidden_size": self.hidden_size,
                "intermediate_size": self.intermediate_size,
                "num_hidden_layers": self.num_hidden_layers,
                "num_attention_heads": self.num_attention_heads,
                "num_key_value_heads": self.num_key_value_heads,
                "head_dim": self.head_dim,
                "max_position_embeddings": self.max_position_embeddings,
            },
            head_config={
                "latent_dim": self.latent_dim,
                "max_latent_frames": self.max_position_embeddings,
                "frequency_embedding_size": self.frequency_embedding_size,
            },
            music_score_start_token_id=30,
            music_score_end_token_id=31,
            semantic_start_token_id=32,
            semantic_end_token_id=33,
            semantic_token_offset=36,
            semantic_vocab_size=8,
            pad_token_id=20,
            bos_token_id=20,
            eos_token_id=33,
        )

    def get_generation_config(self, **kwargs):
        defaults = {
            "do_sample": True,
            "top_k": 5,
            "repetition_penalty": 1.2,
            "repetition_penalty_window": 50,
            "min_new_tokens": 3,
            "max_new_tokens": 6,
            "num_flow_steps": 2,
            "return_dict_in_generate": True,
            "abc_generation_config": {"repetition_penalty": 1.005, "min_new_tokens": 2, "max_new_tokens": 4},
            "pad_token_id": 20,
            "bos_token_id": 20,
            "eos_token_id": 33,
        }
        return GenerationConfig(**{**defaults, **kwargs})

    def prepare_config_and_inputs(self):
        input_ids = ids_tensor([self.batch_size, self.seq_length], self.text_vocab_size)
        attention_mask = torch.ones_like(input_ids)
        return self.get_config(), input_ids, attention_mask

    def prepare_config_and_inputs_for_common(self):
        config, input_ids, attention_mask = self.prepare_config_and_inputs()
        return config, {"input_ids": input_ids, "attention_mask": attention_mask}


@require_torch
class YuE2ModelTest(ModelTesterMixin, UnittestCompatMixin):
    all_model_classes = (YuE2Model, YuE2ForConditionalGeneration) if is_torch_available() else ()
    # `generate` produces songs from the prompts of `YuE2Processor` (an open score or the start of the music), not
    # continuations of arbitrary token prompts as the common generation tests expect: see `test_generate*` below
    all_generative_model_classes = ()
    test_resize_embeddings = False
    # the token loss trains the autoregressive weights only: the flow-matching ones (`nar_*`, the latent projections and
    # the timestep embedding) run on acoustic latents, which have no training objective here
    test_all_params_have_gradient = False

    def setUp(self):
        self.model_tester = YuE2ModelTester(self)
        self.config_tester = ConfigTester(self, config_class=YuE2Config)

    def test_config(self):
        self.config_tester.run_common_tests()

    def _prepare_for_class(self, inputs_dict, model_class, return_labels=False):
        inputs_dict = super()._prepare_for_class(inputs_dict, model_class, return_labels=return_labels)
        if return_labels and model_class is YuE2ForConditionalGeneration:
            inputs_dict["labels"] = inputs_dict["input_ids"].clone()
        return inputs_dict

    def test_reverse_loading_mapping(self):
        # the original checkpoint's renamed modules (`vae2llm`, `llm2vae`, `time_embedder`, `latent_pos_embed`) are top-level
        # modules of `YuE2ForConditionalGeneration`: the base model has none of them
        super().test_reverse_loading_mapping(skip_base_model=True)

    def _get_model(self):
        torch.manual_seed(0)
        return YuE2ForConditionalGeneration(self.model_tester.get_config()).to(torch_device).eval()

    def _prefill(self, model, input_ids, attention_mask=None):
        cache = DynamicCache(config=model.config)
        with torch.no_grad():
            model(input_ids=input_ids, attention_mask=attention_mask, cache=cache, use_cache=True)
        return cache

    def test_audio_latent_velocity(self):
        model = self._get_model()
        input_ids = ids_tensor([1, 5], self.model_tester.text_vocab_size).to(torch_device)
        cache = self._prefill(model, input_ids)
        latents = torch.randn(1, 6, self.model_tester.latent_dim, device=torch_device)
        with torch.no_grad():
            velocity = model.get_audio_latent_velocity(latents, torch.tensor([0.5], device=torch_device), cache)
        self.assertEqual(velocity.shape, latents.shape)
        # the cache is left as it was, for the next step of the ODE
        self.assertEqual(cache.get_seq_length(), 5)
        with torch.no_grad():
            again = model.get_audio_latent_velocity(latents, torch.tensor([0.5], device=torch_device), cache)
        torch.testing.assert_close(again, velocity)

    def test_audio_latent_velocity_padding(self):
        """A left-padded prefix gives the latents the same velocity: positions and masks skip the padding."""
        model = self._get_model()
        input_ids = ids_tensor([1, 5], self.model_tester.text_vocab_size).to(torch_device)
        latents = torch.randn(1, 6, self.model_tester.latent_dim, device=torch_device)
        timesteps = torch.tensor([0.5], device=torch_device)
        with torch.no_grad():
            expected = model.get_audio_latent_velocity(latents, timesteps, self._prefill(model, input_ids))

            padded_ids = torch.cat([torch.full((1, 3), 20, device=torch_device), input_ids], dim=1)
            prefix_mask = torch.cat([torch.zeros(1, 3), torch.ones(1, 5)], dim=1).long().to(torch_device)
            cache = self._prefill(model, padded_ids, prefix_mask)
            # the mask of the cached prefix and the latents (their two framing positions included)
            attention_mask = torch.cat([prefix_mask, torch.ones(1, 8, dtype=torch.long, device=torch_device)], dim=1)
            velocity = model(
                audio_latents=latents,
                timesteps=timesteps,
                attention_mask=attention_mask,
                cache=cache,
            ).velocity
        torch.testing.assert_close(velocity, expected, rtol=1e-4, atol=1e-5)

    def test_sample_audio_latents_batch(self):
        """Songs of different lengths solved together give the latents of each song alone: the padding is masked."""
        model = self._get_model()
        # large velocities: the padding frames, which must stay at zero, would otherwise drift unnoticed
        model.velocity_head.weight.data *= 100
        vocab_size = self.model_tester.text_vocab_size
        # the last song is too long for the 256 positions of the model: two chunks
        lengths = [(5, 3), (8, 6), (6, 130)]
        prompts = [ids_tensor([prompt], vocab_size).to(torch_device) for prompt, _ in lengths]
        codecs = [ids_tensor([codec], vocab_size).to(torch_device) for _, codec in lengths]

        # the noise of the songs is drawn one after the other: alone, each song continues the stream
        torch.manual_seed(0)
        batch = model._sample_audio_latents(prompts, codecs, num_flow_steps=2)
        torch.manual_seed(0)
        alone = [
            model._sample_audio_latents([prompt], [codec], num_flow_steps=2)[0]
            for prompt, codec in zip(prompts, codecs)
        ]

        for batched, single, (_, num_frames) in zip(batch, alone, lengths):
            self.assertEqual(batched.shape, (num_frames, self.model_tester.latent_dim))
            torch.testing.assert_close(batched, single, rtol=1e-4, atol=1e-5)

    def test_audio_latents_and_labels_raise(self):
        model = self._get_model()
        with self.assertRaises(ValueError):
            model(
                audio_latents=torch.randn(1, 2, self.model_tester.latent_dim, device=torch_device),
                timesteps=torch.tensor([0.5], device=torch_device),
                labels=torch.zeros(1, 2, dtype=torch.long, device=torch_device),
            )

    def test_allowed_tokens_logits_processor(self):
        scores = torch.zeros(2, 10)
        processed = YuE2AllowedTokensLogitsProcessor(2, 5, end_token_id=8)(None, scores)
        allowed = torch.tensor([False, False, True, True, True, False, False, False, True, False])
        self.assertTrue(torch.isfinite(processed[:, allowed]).all())
        self.assertTrue(torch.isinf(processed[:, ~allowed]).all())

    def test_repetition_penalty_logits_processor(self):
        # prompt of 2 tokens, then generated tokens 3, 3, 4: within a window of 2, token 3 is seen once and token 4 once
        input_ids = torch.tensor([[3, 4, 3, 3, 4]])
        scores = torch.tensor([[0.0, 0.0, 0.0, 2.0, -2.0, 1.0]])
        processed = YuE2RepetitionPenaltyLogitsProcessor(2.0, window=2, prompt_length=2)(input_ids, scores.clone())
        torch.testing.assert_close(processed, torch.tensor([[0.0, 0.0, 0.0, 1.0, -4.0, 1.0]]))
        # with the whole generation in the window, token 3 is seen twice: the penalty compounds
        processed = YuE2RepetitionPenaltyLogitsProcessor(2.0, window=10, prompt_length=2)(input_ids, scores.clone())
        torch.testing.assert_close(processed, torch.tensor([[0.0, 0.0, 0.0, 0.5, -4.0, 1.0]]))

    def test_classifier_free_guidance_logits_processor(self):
        model = self._get_model()
        negative_ids = ids_tensor([2, 3], self.model_tester.text_vocab_size).to(torch_device)
        guidance_scale = torch.tensor([1.5, 1.0])
        processor = YuE2ClassifierFreeGuidanceLogitsProcessor(
            guidance_scale, model, negative_ids, torch.ones_like(negative_ids)
        )
        scores = torch.randn(2, self.model_tester.vocab_size, device=torch_device)
        with torch.no_grad():
            processed = processor(ids_tensor([2, 4], 20).to(torch_device), scores.clone())
            unconditional = model(input_ids=negative_ids).logits[:, -1]
        # on the raw logits, and only for the rows with a scale other than 1
        torch.testing.assert_close(processed[0], unconditional[0] + 1.5 * (scores[0] - unconditional[0]))
        torch.testing.assert_close(processed[1], scores[1])

    def test_classifier_free_guidance_logits_processor_bfloat16(self):
        # `generate` upcasts the logits to float32, but the original guides in the dtype of the model: the guided scores
        # are rounded back, so that two scores a bfloat16 step apart are equal and the first token wins the argmax
        model = self._get_model().to(torch.bfloat16)
        negative_ids = ids_tensor([2, 3], self.model_tester.text_vocab_size).to(torch_device)
        processor = YuE2ClassifierFreeGuidanceLogitsProcessor(
            torch.tensor([1.5, 1.0]), model, negative_ids, torch.ones_like(negative_ids)
        )
        scores = torch.randn(2, self.model_tester.vocab_size, device=torch_device)
        with torch.no_grad():
            processed = processor(ids_tensor([2, 4], 20).to(torch_device), scores.clone())
            unconditional = model(input_ids=negative_ids).logits[:, -1].float()
        self.assertEqual(processed.dtype, torch.bfloat16)
        guided = unconditional[0] + 1.5 * (scores[0] - unconditional[0])
        torch.testing.assert_close(processed[0], guided.bfloat16(), rtol=0, atol=0)
        torch.testing.assert_close(processed[1], scores[1].bfloat16(), rtol=0, atol=0)

    def _song_inputs(self):
        # row 0 asks for a score; row 1 has none (left-padded), so it is guided by default
        input_ids = torch.tensor([[20, 5, 6, 7, 8, 30], [20, 20, 5, 30, 31, 32]], device=torch_device)
        attention_mask = torch.tensor([[1, 1, 1, 1, 1, 1], [0, 1, 1, 1, 1, 1]], device=torch_device)
        negative_input_ids = torch.tensor([[20, 9], [20, 9]], device=torch_device)
        return {"input_ids": input_ids, "attention_mask": attention_mask, "negative_input_ids": negative_input_ids}

    def test_generate(self):
        model = self._get_model()
        model.generation_config = self.model_tester.get_generation_config()
        config = model.config
        torch.manual_seed(0)
        with torch.no_grad():
            outputs = model.generate(**self._song_inputs())

        for row, mask in zip(outputs.sequences, outputs.audio_latents_mask):
            sequence = row[row != config.pad_token_id].tolist()
            score = sequence[
                sequence.index(config.music_score_start_token_id) + 1 : sequence.index(config.music_score_end_token_id)
            ]
            self.assertTrue(all(token < config.pad_token_id for token in score))
            codec = sequence[sequence.index(config.semantic_start_token_id) + 1 :]
            codec = [token for token in codec if token != config.semantic_end_token_id]
            codec_range = range(
                config.semantic_token_offset, config.semantic_token_offset + config.semantic_vocab_size
            )
            self.assertTrue(all(token in codec_range for token in codec))
            # one latent frame per semantic token
            self.assertEqual(int(mask.sum()), len(codec))
        # the first row wrote its score, within the score's length bounds
        sequence = outputs.sequences[0].tolist()
        score_length = (
            sequence.index(config.music_score_end_token_id) - sequence.index(config.music_score_start_token_id) - 1
        )
        self.assertTrue(2 <= score_length <= 4)
        self.assertEqual(outputs.audio_latents.shape[-1], config.head_config.latent_dim)

        # without the dict, the latents of each song
        model.generation_config.return_dict_in_generate = False
        with torch.no_grad():
            latents = model.generate(**self._song_inputs())
        self.assertEqual(len(latents), 2)
        self.assertEqual(latents[0].shape[-1], config.head_config.latent_dim)

    def test_generate_replaces_default_processors(self):
        """
        YuE2's repetition penalty and guidance replace the default ones: `generate` must not add the default
        processors, which it would do from the model's generation config if the stages left them unset.
        """
        model = self._get_model()
        model.generation_config = self.model_tester.get_generation_config(guidance_scale=1.5)
        with (
            mock.patch("transformers.generation.utils.RepetitionPenaltyLogitsProcessor") as default_penalty,
            mock.patch("transformers.generation.utils.UnbatchedClassifierFreeGuidanceLogitsProcessor") as default_cfg,
            torch.no_grad(),
        ):
            model.generate(**self._song_inputs())
        default_penalty.assert_not_called()
        default_cfg.assert_not_called()

    def test_generate_guidance_needs_negative_prompts(self):
        model = self._get_model()
        model.generation_config = self.model_tester.get_generation_config()
        inputs = self._song_inputs()
        inputs.pop("negative_input_ids")
        # the second song has no score: guided by default, which needs the negative prompts
        with self.assertRaises(ValueError), torch.no_grad():
            model.generate(**inputs)
        # without guidance, no negative prompts are needed
        with torch.no_grad():
            model.generate(**inputs, guidance_scale=1.0)

    def test_flow_timestep(self):
        model = self._get_model()
        timestep = model._get_flow_timestep(1.0, torch.float32)
        # the logit of 1 is clamped to 20, whose sigmoid is 1 in float32
        torch.testing.assert_close(timestep, torch.tensor([1.0], device=torch_device))
        model.config.head_config.timestep_shift = 3.0
        timestep = model._get_flow_timestep(0.5, torch.float32)
        torch.testing.assert_close(timestep, torch.tensor([3 * 0.5 / (1 + 2 * 0.5)], device=torch_device))


@slow
@require_torch_accelerator
class YuE2IntegrationTest(MemoryCleanupMixin, unittest.TestCase):
    """
    Expected values from the original implementation, the `yue2_infer` 0.1.5 wheel shipped with
    https://huggingface.co/m-a-p/YuE2-3B, in float32 with TF32 disabled, greedy (temperature 0) and short lengths. The
    fixtures in `tests/fixtures/yue2` are written by the reproducer of each test.
    """

    checkpoint = "bezzam/yue2-3b"
    style = "Pop, female vocal, piano"
    lyrics = "[verse]\nHello sunshine\n"
    seed = 1234

    def _load_expected(self):
        fixture_name = self._testMethodName.removeprefix("test_")
        path = Path(__file__).parent.parent.parent / "fixtures/yue2" / f"expected_results_{fixture_name}.json"
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _generate_songs(self, cot, lyrics, style):
        """Generates a song per lyrics and style: the music score, the semantic tokens, the latents and the audio of each."""
        processor = YuE2Processor.from_pretrained(self.checkpoint)
        processor.audio_tokenizer.to(torch_device)
        model = YuE2ForConditionalGeneration.from_pretrained(
            self.checkpoint, dtype=torch.float32, device_map=torch_device
        )
        inputs = processor(lyrics=lyrics, style=style, cot=cot).to(torch_device)
        torch.manual_seed(self.seed)
        # the original disables TF32; PyTorch's default only enables it for the convolutions (of the acoustic tokenizer)
        with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
            outputs = model.generate(
                **inputs,
                do_sample=False,
                repetition_penalty=1.2,
                repetition_penalty_window=50,
                min_new_tokens=20,
                max_new_tokens=60,
                abc_generation_config={
                    "repetition_penalty": 1.005,
                    "repetition_penalty_window": 100,
                    "min_new_tokens": 32,
                    "max_new_tokens": 48,
                },
            )
            audio = processor.decode(outputs.audio_latents, outputs.audio_latents_mask)
        scores, codecs = [], []
        for row in outputs.sequences:
            sequence = row[row != model.config.pad_token_id].tolist()
            scores.append(
                sequence[
                    sequence.index(model.config.music_score_start_token_id) + 1 : sequence.index(
                        model.config.music_score_end_token_id
                    )
                ]
            )
            codecs.append(sequence[sequence.index(model.config.semantic_start_token_id) + 1 :])
        return scores, codecs, outputs.audio_latents.cpu(), audio

    def _generate(self, cot):
        scores, codecs, latents, audio = self._generate_songs(cot, self.lyrics, self.style)
        return scores[0], codecs[0], latents[0], audio[0]

    def test_generate(self):
        """
        reproducer: https://gist.github.com/ebezzam/d03a9cc1d2bfc31c39c8e3704f73e5bc#file-reproducer_generate-py (case `generate`: one song with a music score)
        """
        expected = self._load_expected()
        score, codec, latents, audio = self._generate(cot="full")

        self.assertEqual(score, expected["score"])
        self.assertEqual(codec, expected["codec"])
        latents_head = torch.tensor(expected["latents_head"])
        torch.testing.assert_close(
            latents[: latents_head.shape[0], : latents_head.shape[1]], latents_head, rtol=0, atol=1e-4
        )
        start, audio_slice = expected["audio_slice_start"], torch.tensor(expected["audio_slice"])
        torch.testing.assert_close(
            audio[:, start : start + audio_slice.shape[1]].cpu(), audio_slice, rtol=0, atol=1e-4
        )

    def test_generate_without_music_score(self):
        """
        reproducer: https://gist.github.com/ebezzam/d03a9cc1d2bfc31c39c8e3704f73e5bc#file-reproducer_generate-py (case `generate_without_music_score`: one song without a music score)
        """
        expected = self._load_expected()
        score, codec, latents, audio = self._generate(cot="off")

        self.assertEqual(score, [])
        self.assertEqual(codec, expected["codec"])
        latents_head = torch.tensor(expected["latents_head"])
        torch.testing.assert_close(
            latents[: latents_head.shape[0], : latents_head.shape[1]], latents_head, rtol=0, atol=1e-4
        )
        start, audio_slice = expected["audio_slice_start"], torch.tensor(expected["audio_slice"])
        torch.testing.assert_close(
            audio[:, start : start + audio_slice.shape[1]].cpu(), audio_slice, rtol=0, atol=1e-4
        )

    def test_generate_batch(self):
        """
        reproducer: https://gist.github.com/ebezzam/d03a9cc1d2bfc31c39c8e3704f73e5bc#file-reproducer_generate_batch-py (case `generate_batch`: two songs with a music score)
        """
        expected = self._load_expected()
        songs = expected["input"]["songs"]
        scores, codecs, latents, audio = self._generate_songs(
            "full", [song["lyrics"] for song in songs], [song["style"] for song in songs]
        )

        start = expected["audio_slice_start"]
        for index in range(len(songs)):
            with self.subTest(song=index):
                self.assertEqual(scores[index], expected["score"][index])
                self.assertEqual(codecs[index], expected["codec"][index])
                latents_head = torch.tensor(expected["latents_head"][index])
                torch.testing.assert_close(
                    latents[index, : latents_head.shape[0], : latents_head.shape[1]], latents_head, rtol=0, atol=1e-4
                )
                audio_slice = torch.tensor(expected["audio_slice"][index])
                torch.testing.assert_close(
                    audio[index][:, start : start + audio_slice.shape[1]], audio_slice, rtol=0, atol=1e-4
                )

    def test_generate_without_music_score_batch(self):
        """
        reproducer: https://gist.github.com/ebezzam/d03a9cc1d2bfc31c39c8e3704f73e5bc#file-reproducer_generate_batch-py (case `generate_without_music_score_batch`: two songs without a music score)
        """
        expected = self._load_expected()
        songs = expected["input"]["songs"]
        scores, codecs, latents, audio = self._generate_songs(
            "off", [song["lyrics"] for song in songs], [song["style"] for song in songs]
        )

        start = expected["audio_slice_start"]
        for index in range(len(songs)):
            with self.subTest(song=index):
                self.assertEqual(scores[index], [])
                self.assertEqual(codecs[index], expected["codec"][index])
                latents_head = torch.tensor(expected["latents_head"][index])
                torch.testing.assert_close(
                    latents[index, : latents_head.shape[0], : latents_head.shape[1]], latents_head, rtol=0, atol=1e-4
                )
                audio_slice = torch.tensor(expected["audio_slice"][index])
                torch.testing.assert_close(
                    audio[index][:, start : start + audio_slice.shape[1]], audio_slice, rtol=0, atol=1e-4
                )
