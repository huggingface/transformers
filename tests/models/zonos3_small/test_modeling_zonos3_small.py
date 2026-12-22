# Copyright 2026 Zyphra and The HuggingFace Inc. team. All rights reserved.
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
from pathlib import Path

import pytest
from huggingface_hub import hf_hub_download
from parameterized import parameterized

from transformers import Zonos3SmallAudioEncoderConfig, Zonos3SmallConfig, is_torch_available
from transformers.testing_utils import (
    require_torch,
    require_torch_accelerator,
    require_torch_accelerator_memory,
    slow,
    torch_device,
)

from ..._helpers import floats_tensor, ids_tensor
from ...generation.test_utils import GenerationTesterMixin
from ...test_configuration_common import ConfigTester
from ...test_memory_cleanup_mixin import MemoryCleanupMixin
from ...test_modeling_common import TEST_EAGER_MATCHES_BATCHED_AND_GROUPED_INFERENCE_PARAMETERIZATION, ModelTesterMixin
from ...unittest_compat import UnittestCompatMixin


if is_torch_available():
    import torch

    from transformers import Zonos3SmallAudioEncoder, Zonos3SmallForConditionalGeneration, Zonos3SmallModel


class Zonos3SmallModelTester:
    def __init__(self, parent, batch_size=2, seq_length=10, is_training=True):
        self.parent = parent
        self.batch_size = batch_size
        self.seq_length = seq_length
        self.is_training = is_training
        self.num_codebooks = 3
        self.vocab_size = 64
        self.num_hidden_layers = 4
        self.hidden_size = 32
        self.num_attention_heads = 2
        self.audio_latent_size = 8
        # item 0 listens to a clip of 3 latent frames at stride 2, item 1 to one of 6 frames at stride 4: 2 tokens each.
        # The wave encoder gives a frame per 4 samples
        self.audio_latents_lengths = [3, 6]
        self.audio_latents_stride = [2, 4]

    def get_config(self):
        return Zonos3SmallConfig(
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            intermediate_size=64,
            num_hidden_layers=self.num_hidden_layers,
            num_attention_heads=self.num_attention_heads,
            num_key_value_heads=1,
            head_dim=16,
            layer_types=["linear_attention", "full_attention"] * 2,
            mlp_layer_types=["dense", "sparse", "sparse", "sparse"],
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_num_key_heads=1,
            linear_num_value_heads=2,
            moe_intermediate_size=16,
            moe_latent_size=16,
            num_experts=4,
            num_experts_per_tok=2,
            num_codebooks=self.num_codebooks,
            context_codebooks=2,
            codebook_size=8,
            audio_stream_eos_id=8,
            audio_stream_bos_id=9,
            audio_token_id=63,
            context_audio_token_id=62,
            audio_start_token_id=61,
            eos_token_id=60,
            pad_token_id=0,
            bos_token_id=2,
            # a new block of attention residuals every 2 layers
            attention_residual_block_size=4,
            audio_latents_per_token=4,
            audio_config={
                "audio_latent_size": self.audio_latent_size,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "max_position_embeddings": 64,
            },
            wave_encoder_config={
                "sampling_rate": 8,
                "frame_rate": 2,
                "patch_sizes": [4, 2],
                "hidden_sizes": [16, 32],
                "depths": [1, 1],
                "sliding_windows": [4, 2],
                "lookahead": 1,
                "latent_size": self.audio_latent_size,
                "head_dim": 16,
            },
            max_position_embeddings=64,
            # keeps the latents of the wave encoder above the float16 resolution of the audio encoder's input norm
            initializer_range=0.2,
        )

    def prepare_config_and_inputs_for_common(self):
        config = self.get_config()
        # per item: 2 text tokens, 2 context-audio tokens, 1 text token, `⟨audio⟩`, 3 audio frames, 1 text token. The
        # prompt ends with text: `generate` runs the text loop of the common tests (the audio loop is ZONOS3-Mini's,
        # tested there, and Small's hooks have their own tests below)
        input_ids = ids_tensor([self.batch_size, self.seq_length], 56) + 4
        input_ids[:, 2:4] = config.context_audio_token_id
        input_ids[:, 5] = config.audio_start_token_id
        input_ids[:, 6:9] = config.audio_token_id
        # one clip per item (the generation tests also build a batch of 1)
        lengths, strides = self.audio_latents_lengths[: self.batch_size], self.audio_latents_stride[: self.batch_size]
        hop_length = config.wave_encoder_config.sampling_rate // config.wave_encoder_config.frame_rate
        num_samples = torch.tensor(lengths, device=torch_device) * hop_length
        audio_values_mask = torch.arange(max(lengths) * hop_length, device=torch_device) < num_samples[:, None]
        inputs_dict = {
            "input_ids": input_ids,
            "attention_mask": torch.ones(self.batch_size, self.seq_length, dtype=torch.long, device=torch_device),
            "audio_input_ids": ids_tensor([self.batch_size, 3, self.num_codebooks], config.codebook_size),
            "audio_input_ids_mask": torch.ones(self.batch_size, 3, dtype=torch.bool, device=torch_device),
            "audio_values": floats_tensor([self.batch_size, max(lengths) * hop_length]),
            "audio_values_mask": audio_values_mask,
            "audio_latents_stride": torch.tensor(strides, device=torch_device),
        }
        return config, inputs_dict

    def create_and_check_embeddings(self, config, inputs_dict):
        """
        Split inputs embed as the original's packed rows: non-zero padding frame on text, last codebook ignored.
        Common tests never check the reference layout.
        """
        model = Zonos3SmallModel(config).to(torch_device).eval()
        captured = []
        model.embed_norm.register_forward_hook(lambda module, args, output: captured.append(args[0]))
        pad, audio, context = config.audio_stream_bos_id, config.audio_token_id, config.context_audio_token_id
        for dtype in (torch.float32, torch.bfloat16):
            with self.parent.subTest(dtype=dtype), torch.no_grad():
                model.to(dtype)
                embed_audio_tokens = model.embed_audio_tokens.embed_audio_tokens
                embed_audio_tokens.weight.normal_()
                model.embed_tokens.weight.normal_()
                # packed rows: text, audio (codebook 1 still padding), audio, context audio
                packed = torch.tensor([[[pad, pad, 5], [3, pad, audio], [4, 2, audio], [pad, pad, context]]])
                packed = packed.to(torch_device)
                frames = embed_audio_tokens(packed[..., :2] + model.embed_audio_tokens.audio_tokens_offsets)
                expected = frames.sum(-2) + model.embed_tokens(packed[..., -1])
                # the last codebook is predicted, never embedded
                audio_input_ids = torch.cat([packed[:, 1:3, :2], torch.full_like(packed[:, 1:3, :1], 5)], -1)
                captured.clear()
                model(input_ids=packed[..., -1], audio_input_ids=audio_input_ids)
                torch.testing.assert_close(captured[0], expected, rtol=0, atol=0)

    def create_and_check_context_audio_takes_placeholders_in_order(self, config, inputs_dict):
        """
        Clip embeddings take the context-audio tokens, clip after clip; other positions keep token + frame embeddings.
        Common tests never inspect the merge.
        """
        model = Zonos3SmallForConditionalGeneration(config).to(torch_device).eval()
        captured = []
        model.model.embed_norm.register_forward_hook(lambda module, args, output: captured.append(args[0]))
        with torch.no_grad():
            model(**inputs_dict)
            audio_embeds = model.get_audio_features(
                inputs_dict["audio_values"], inputs_dict["audio_values_mask"], inputs_dict["audio_latents_stride"]
            ).pooler_output
            # without the clips, the context-audio tokens keep their token + frame embeddings
            model(
                **{
                    key: value
                    for key, value in inputs_dict.items()
                    if not key.startswith(("audio_values", "audio_latents"))
                }
            )
        context_mask = inputs_dict["input_ids"] == config.context_audio_token_id
        self.parent.assertEqual(audio_embeds.shape[0], 4)
        torch.testing.assert_close(captured[0][context_mask], audio_embeds)
        torch.testing.assert_close(captured[0][~context_mask], captured[1][~context_mask])

    def create_and_check_wave_encoder(self, config, inputs_dict):
        """
        Waveforms -> one latent frame per `hop_length` samples (a started frame counts); the padding of a batch does not
        change the latents of a clip. Common tests only run the batch.
        """
        model = Zonos3SmallModel(config).to(torch_device).eval()
        audio_values, audio_values_mask = inputs_dict["audio_values"], inputs_dict["audio_values_mask"].clone()
        audio_values_mask[0, -1] = False
        num_samples = int(audio_values_mask[0].sum())
        with torch.no_grad():
            outputs = model.wave_encoder(audio_values, audio_values_mask)
            single_latents = model.wave_encoder(audio_values[:1, :num_samples]).last_hidden_state
        latents, latents_mask = outputs.last_hidden_state, outputs.latents_mask
        self.parent.assertEqual(latents.shape, (self.batch_size, 6, self.audio_latent_size))
        self.parent.assertEqual(latents_mask.sum(-1).tolist(), self.audio_latents_lengths)
        torch.testing.assert_close(latents[:1, :3], single_latents, rtol=1e-3, atol=1e-8)

    def create_and_check_mismatching_num_context_audio_tokens(self, config, inputs_dict):
        """
        Context-audio tokens != audio embeddings: ValueError.
        Common tests always pass matching inputs.
        """
        model = Zonos3SmallForConditionalGeneration(config).to(torch_device).eval()
        inputs_dict["input_ids"][0, 2] = 7  # 3 context-audio tokens for 4 audio embeddings
        with self.parent.assertRaises(ValueError), torch.no_grad():
            model(**inputs_dict)

    def create_and_check_attention_residual_blocks(self, config, inputs_dict):
        """
        Blocks of `attention_residual_block_size` sublayers: final norm mixes 3 sources (embeddings + 2 blocks).
        Common tests run random weights: wrong block boundaries go unseen.
        """
        model = Zonos3SmallForConditionalGeneration(config).to(torch_device).eval()
        num_sources = []
        for module in model.modules():
            if type(module).__name__ == "Zonos3SmallAttentionResidual":
                module.register_forward_hook(lambda module, args, output: num_sources.append(args[0].shape[0]))
        with torch.no_grad():
            model(**inputs_dict)
        # per layer, the mixer's input then the feed-forward's (a new block opens at layers 0 and 2), then the final norm
        self.parent.assertEqual(num_sources, [1, 2, 2, 2, 2, 3, 3, 3, 3])

    def create_and_check_left_padded_batch_cache_continuation(self, config, inputs_dict):
        """
        Left-padded batch with context audio: cached decode, one token + frame per step == uncached forward.
        Common cache tests never left-pad nor feed frames per step.
        """
        model = Zonos3SmallForConditionalGeneration(config).to(torch_device).eval()
        ids, attention_mask = inputs_dict["input_ids"].clone(), inputs_dict["attention_mask"].clone()
        # item 0 drops its last text token and frame and is left-padded by one position
        ids[0] = torch.cat([ids.new_zeros(1), inputs_dict["input_ids"][0, :-1]])
        attention_mask[0, 0] = 0
        frames = inputs_dict["audio_input_ids"]
        context = {
            key: value for key, value in inputs_dict.items() if key.startswith(("audio_values", "audio_latents"))
        }
        with torch.no_grad():
            full = model(ids, attention_mask=attention_mask, audio_input_ids=frames, **context)
            # the first 7 positions hold the first frame of item 1, none of item 0
            out = model(
                ids[:, :7],
                attention_mask=attention_mask[:, :7],
                audio_input_ids=frames[:, :1],
                audio_input_ids_mask=(ids[:, :7] == config.audio_token_id).any(-1, keepdim=True),
                use_cache=True,
                **context,
            )
            logits, audio_logits = [out.logits], [out.audio_logits]
            for position in range(7, ids.shape[1]):
                frame_idx = (ids[:, : position + 1] == config.audio_token_id).sum(-1) - 1
                step_frames = frames[torch.arange(2), frame_idx.clamp(min=0)][:, None]
                out = model(
                    ids[:, position : position + 1],
                    attention_mask=attention_mask[:, : position + 1],
                    audio_input_ids=step_frames,
                    audio_input_ids_mask=ids[:, position : position + 1] == config.audio_token_id,
                    cache=out.cache,
                    use_cache=True,
                )
                logits.append(out.logits)
                audio_logits.append(out.audio_logits)
        valid = attention_mask.bool()
        torch.testing.assert_close(torch.cat(logits, 1)[valid], full.logits[valid], atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(torch.cat(audio_logits, 1)[valid], full.audio_logits[valid], atol=2e-5, rtol=2e-5)

    def create_and_check_generate_ends_after_end_of_audio(self, config, inputs_dict):
        """
        Only codebook 0 samples end-of-audio, the others follow by the delay; generation ends with the last one.
        Common generate tests run text prompts only.
        """
        model = Zonos3SmallForConditionalGeneration(config).to(torch_device).eval()
        eos, pad = config.audio_stream_eos_id, config.audio_stream_bos_id
        calls = []

        def scripted_head(module, args, output):
            # code 5 in every codebook, then end-of-audio from the third generated frame on
            logits = torch.zeros(
                *output.shape[:-1], config.num_codebooks, config.audio_vocab_size, device=output.device
            )
            logits[..., 5] = 1.0
            if len(calls) >= 2:
                logits[..., eos] = 2.0
            calls.append(1)
            return logits.flatten(-2)

        model.audio_lm_head.register_forward_hook(scripted_head)
        # a TTS prompt: text, then `⟨audio⟩` and no frame yet
        prompt = inputs_dict["input_ids"][:1, :5].clone()
        prompt[0, 2:4] = 7
        prompt = torch.cat([prompt, prompt.new_full((1, 1), config.audio_start_token_id)], 1)
        empty_frames = prompt.new_zeros(1, 0, config.num_codebooks)
        outputs = model.generate(
            input_ids=prompt,
            audio_input_ids=empty_frames,
            do_sample=False,
            max_new_tokens=20,
            return_dict_in_generate=True,
        )
        frames = outputs.audio_sequences[0, -5:]
        self.parent.assertEqual(outputs.sequences.shape[1], prompt.shape[1] + 5)
        self.parent.assertEqual(
            frames.tolist(), [[5, pad, pad], [5, 5, pad], [eos, 5, 5], [pad, eos, 5], [pad, pad, eos]]
        )
        self.parent.assertTrue((outputs.sequences[0, prompt.shape[1] :] == config.audio_token_id).all())

    def create_and_check_prompt_last_token_picks_text_or_audio(self, config, inputs_dict):
        """
        Prompt ending with `⟨audio⟩` or an audio token generates frames, any other prompt text.
        Common generate tests run text prompts only.
        """
        model = Zonos3SmallForConditionalGeneration(config).to(torch_device).eval()
        audio_prompt = dict(
            inputs_dict, input_ids=inputs_dict["input_ids"][:, :9], attention_mask=inputs_dict["attention_mask"][:, :9]
        )

        audio = model.generate(**audio_prompt, do_sample=False, max_new_tokens=4, return_dict_in_generate=True)
        text = model.generate(**inputs_dict, do_sample=False, max_new_tokens=4)

        # one frame per generated audio token; a random model may emit end-of-audio before `max_new_tokens`
        num_new = audio.sequences.shape[1] - 9
        self.parent.assertEqual(audio.audio_sequences.shape, (self.batch_size, 3 + num_new, config.num_codebooks))
        self.parent.assertTrue((audio.sequences[:, 9:] == config.audio_token_id).all())
        self.parent.assertFalse((text[:, self.seq_length :] == config.audio_token_id).any())

        mixed = torch.cat([audio_prompt["input_ids"][:1, -2:], inputs_dict["input_ids"][1:, -2:]])
        with self.parent.assertRaises(ValueError):
            model.generate(input_ids=mixed, do_sample=False, max_new_tokens=2)
        # no speaker guidance: the processor builds no unconditional twins
        with self.parent.assertRaisesRegex(ValueError, "no speaker guidance"):
            model.generate(**audio_prompt, do_sample=False, max_new_tokens=2, guidance_scale=3.0)


@require_torch
class Zonos3SmallForConditionalGenerationTest(ModelTesterMixin, GenerationTesterMixin, UnittestCompatMixin):
    all_model_classes = (Zonos3SmallModel, Zonos3SmallForConditionalGeneration) if is_torch_available() else ()
    all_generative_model_classes = (Zonos3SmallForConditionalGeneration,) if is_torch_available() else ()
    test_resize_embeddings = False
    skip_test_audio_features_output_shape = True  # one embedding per context-audio token, of all clips together

    def setUp(self):
        self.model_tester = Zonos3SmallModelTester(self)
        self.config_tester = ConfigTester(self, config_class=Zonos3SmallConfig, has_text_modality=False)
        name = self._testMethodName
        if name.startswith(("test_assisted_decoding_", "test_beam_", "test_model_parallel_beam_search")) or (
            name == "test_prompt_lookup_decoding_matches_greedy_search"
        ):
            self.skipTest(reason="greedy search and sampling only")

    def test_config(self):
        self.config_tester.run_common_tests()

    def _run(self, name):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        getattr(self.model_tester, f"create_and_check_{name}")(config, inputs_dict)

    @staticmethod
    def _prepare_config_headdim(config, requested_dim):
        # the common helper reads `hidden_size`, which the per-stage config of the wave encoder keeps off
        wave_encoder_config = config.wave_encoder_config
        if wave_encoder_config.head_dim < requested_dim:
            raise ValueError(f"Set the wave encoder's `head_dim` to at least {requested_dim} in the model tester.")
        config = copy.deepcopy(config)
        config.wave_encoder_config = None
        config = ModelTesterMixin._prepare_config_headdim(config, requested_dim)
        config.wave_encoder_config = wave_encoder_config
        return config

    @unittest.skip(reason="scales the wave encoder too: dynamic RoPE reads `hidden_size`, which varies per stage")
    def test_model_rope_scaling_from_config_1_dynamic(self):
        pass

    @unittest.skip(reason="scales the wave encoder too: YaRN reads `hidden_size`, which varies per stage")
    def test_model_rope_scaling_from_config_2_yarn(self):
        pass

    def test_embeddings(self):
        self._run("embeddings")

    def test_context_audio_takes_placeholders_in_order(self):
        self._run("context_audio_takes_placeholders_in_order")

    def test_wave_encoder(self):
        self._run("wave_encoder")

    def test_mismatching_num_context_audio_tokens(self):
        self._run("mismatching_num_context_audio_tokens")

    def test_attention_residual_blocks(self):
        self._run("attention_residual_blocks")

    def test_left_padded_batch_cache_continuation(self):
        self._run("left_padded_batch_cache_continuation")

    def test_generate_ends_after_end_of_audio(self):
        self._run("generate_ends_after_end_of_audio")

    def test_prompt_last_token_picks_text_or_audio(self):
        self._run("prompt_last_token_picks_text_or_audio")

    def _prepare_for_class(self, inputs_dict, model_class, return_labels=False):
        inputs_dict = copy.deepcopy(inputs_dict)
        if return_labels:
            # the text head predicts every id but the audio token (the last id): the audio frames are not text labels
            input_ids = inputs_dict["input_ids"]
            inputs_dict["labels"] = input_ids.masked_fill(input_ids >= self.model_tester.vocab_size - 1, -100)
            # the audio head is trained on the codes of the audio frames
            audio_labels = torch.full((*input_ids.shape, self.model_tester.num_codebooks), -100, device=torch_device)
            audio_labels[:, 6:9] = inputs_dict["audio_input_ids"]
            inputs_dict["audio_labels"] = audio_labels
        return inputs_dict

    def _get_modality_bad_words_kwargs(self, config):
        # the audio token is not an output of the text head (`vocab_size - 1` ids); a generated context-audio
        # placeholder would need a clip without the cache (`use_cache=False` re-embeds the whole sequence)
        token_ids = [token_id for token_id in self._get_modality_token_ids(config) if token_id < config.vocab_size - 1]
        token_ids.append(config.context_audio_token_id)
        return {"bad_words_ids": [[token_id] for token_id in token_ids]} if token_ids else {}

    def _check_scores(self, batch_size, scores, generated_length, config):
        # the text head predicts every id but the audio token, the last one
        self.assertEqual(len(scores), generated_length)
        for score in scores:
            self.assertEqual(score.shape, (batch_size, config.vocab_size - 1))

    def _get_conv_state_shape(self, batch_size: int, config):
        key_dim = config.linear_num_key_heads * config.linear_key_head_dim
        value_dim = config.linear_num_value_heads * config.linear_value_head_dim
        return (batch_size, 2 * key_dim + value_dim, config.linear_conv_kernel_dim)

    def _get_recurrent_state_shape(self, batch_size: int, config):
        return (batch_size, config.linear_num_value_heads, config.linear_key_head_dim, config.linear_value_head_dim)

    @unittest.skip(reason="same-name q/k permutation + renamed lm_head: not idempotent")
    def test_can_load_from_already_mapped_keys(self):
        pass

    @unittest.skip(reason="same-name q/k permutation + renamed lm_head: not idempotent")
    def test_from_pretrained_no_checkpoint(self):
        pass

    @unittest.skip(reason="audio encoder records no hidden states")
    def test_get_audio_features_hidden_states(self):
        pass

    @unittest.skip(reason="audio encoder records no attentions")
    def test_get_audio_features_attentions(self):
        pass

    @require_torch_accelerator
    @slow
    def test_sdpa_can_dispatch_on_flash(self):
        """
        Overridden: clips of one length. The common test drops `attention_mask` only; clips of different lengths need
        a mask in the audio encoder, and SDPA's flash backend takes no mask.
        """
        self.model_tester.audio_latents_lengths = [3, 3]
        self.model_tester.audio_latents_stride = [2, 2]
        super().test_sdpa_can_dispatch_on_flash()

    def test_forward_with_logits_to_keep(self):
        """Overridden: text head has `vocab_size - 1` logits (no audio token)."""
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = Zonos3SmallForConditionalGeneration(config).to(torch_device).eval()
        with torch.no_grad():
            all_logits = model(**inputs_dict, logits_to_keep=0).logits
            last_logits = model(**inputs_dict, logits_to_keep=1).logits
        batch_size, seq_length = inputs_dict["input_ids"].shape
        self.assertEqual(all_logits.shape, (batch_size, seq_length, config.vocab_size - 1))
        self.assertEqual(last_logits.shape, (batch_size, 1, config.vocab_size - 1))
        torch.testing.assert_close(all_logits[:, -1:], last_logits, rtol=1e-5, atol=1e-5)

    @pytest.mark.generate
    def test_generate_continue_from_cache(self):
        """Overridden: context audio (`audio_values*`) is in the cache after the first call, not popped."""
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = Zonos3SmallForConditionalGeneration(config).to(torch_device).eval()
        kwargs = {
            "do_sample": False,
            "return_dict_in_generate": True,
            "output_scores": True,
            # no end of text, as the common test: the continuation would go on after it
            "eos_token_id": -1,
            **self._get_modality_bad_words_kwargs(config),
        }
        full = model.generate(**inputs_dict, max_new_tokens=4, **kwargs)
        first = model.generate(**inputs_dict, max_new_tokens=3, **kwargs)
        inputs = {
            key: value for key, value in inputs_dict.items() if not key.startswith(("audio_values", "audio_latents"))
        }
        inputs["input_ids"] = first.sequences
        inputs["attention_mask"] = torch.nn.functional.pad(inputs_dict["attention_mask"], (0, 3), value=1)
        continued = model.generate(**inputs, cache=first.cache, max_new_tokens=1, **kwargs)
        torch.testing.assert_close(continued.sequences, full.sequences)
        torch.testing.assert_close(torch.stack(first.scores + continued.scores), torch.stack(full.scores))
        self._check_caches_are_equal(full.cache, continued.cache)

    def test_attention_outputs(self):
        """Overridden: only full attention layers return attention weights (others are gated DeltaNet)."""
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        seq_len = self.model_tester.seq_length
        num_attention_layers = sum(layer == "full_attention" for layer in config.layer_types)
        model = Zonos3SmallForConditionalGeneration._from_config(config, attn_implementation="eager")
        model.to(torch_device).eval()
        with torch.no_grad():
            outputs = model(**inputs_dict, output_attentions=True, output_hidden_states=True)
        self.assertEqual(len(outputs.attentions), num_attention_layers)
        self.assertEqual(list(outputs.attentions[0].shape[-3:]), [config.num_attention_heads, seq_len, seq_len])
        self.assertEqual(len(outputs.hidden_states), config.num_hidden_layers + 1)


FIXTURES_PATH = Path(__file__).parent.parent.parent / "fixtures/zonos3_small/expected_results.json"


class Zonos3SmallAudioEncoderTester:
    def __init__(self, parent, batch_size=2, num_frames=6):
        self.parent = parent
        self.batch_size = batch_size
        self.num_frames = num_frames
        self.seq_length = num_frames
        self.hidden_size = 32
        self.num_hidden_layers = 2
        self.num_attention_heads = 2
        self.is_training = False

    def get_config(self):
        config = Zonos3SmallModelTester(self.parent).get_config().audio_config
        config.num_hidden_layers = self.num_hidden_layers
        return config

    def prepare_config_and_inputs_for_common(self):
        config = self.get_config()
        audio_latents = floats_tensor([self.batch_size, self.num_frames, config.audio_latent_size])
        audio_latents_mask = torch.ones(self.batch_size, self.num_frames, dtype=torch.bool, device=torch_device)
        return config, {"audio_latents": audio_latents, "audio_latents_mask": audio_latents_mask}


@require_torch
class Zonos3SmallAudioEncoderTest(ModelTesterMixin, UnittestCompatMixin):
    all_model_classes = (Zonos3SmallAudioEncoder,) if is_torch_available() else ()
    test_resize_embeddings = False

    def setUp(self):
        self.model_tester = Zonos3SmallAudioEncoderTester(self)
        self.config_tester = ConfigTester(
            self,
            config_class=Zonos3SmallAudioEncoderConfig,
            has_text_modality=False,
            common_properties=["hidden_size", "num_attention_heads"],
        )

    def test_config(self):
        self.config_tester.run_common_tests()

    @unittest.skip(reason="no input embeddings (latent frames in)")
    def test_model_get_set_embeddings(self):
        pass

    @unittest.skip(reason="no experts: the modeling file's are the decoder's")
    def test_moe_models_record_router_logits(self):
        pass

    @parameterized.expand(TEST_EAGER_MATCHES_BATCHED_AND_GROUPED_INFERENCE_PARAMETERIZATION)
    @unittest.skip(reason="no experts: the modeling file's are the decoder's")
    def test_eager_matches_batched_and_grouped_inference(self, name, dtype):
        pass


@slow
@require_torch_accelerator_memory(memory=150)  # 123 GB of weights in bfloat16: two 80 GB GPUs
class Zonos3SmallIntegrationTest(MemoryCleanupMixin, unittest.TestCase):
    """
    goldens (`tests/fixtures/zonos3_small/expected_results.json`): the contributor's PR
    (huggingface/new-model-addition-zyphra#2 @ 4b72cf236) on the original checkpoint, bfloat16, 2 A100 80 GB (no
    original code exists)
        eustlb/zonos3-small-reproducers/zonos3_small/@<sha>

    - 61B parameters (123 GB in bfloat16): two 80 GB GPUs, not the CI GPU; class-level `@slow`, the model loads once.
    - Text tasks (greedy): generated ids exact.
    - Speech: the prompt; the original's 20 greedy frames fed back in one forward, whose first-step logits (16 per
      codebook) and per-step codes (every codebook) are compared; the first frames of our own greedy run; a sampled
      run that ends with end-of-audio. Our bfloat16 rounding is not the original's, so the greedy runs part at near
      ties (top-2 margin <= 0.25); in float32 (CPU) the forced logits agree within 2.5e-4 and every greedy code.
    - Batched prompts left padded with id 0 (the goldens' run padded with 41088).
    """

    # measured on 2 A100 (`device_map` auto and sequential, 3 runs, bit-identical): worst 0.406
    LOGITS_ATOL = 0.45
    # our top logit minus our logit of the original's greedy code, every step and codebook: worst 0.344
    GREEDY_GAP = 0.4

    # TODO: at release, "Zyphra/ZONOS3-Small" without a revision, a public audio repo
    checkpoint = "Zyphra/ZONOS3-Small"
    revision = "refs/pr/4"
    # the goldens' audio inputs (a voice clip and two clips the goldens' run generated)
    audio_repo = "eustlb/zonos3-small-reproducers"

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from transformers import AutoProcessor

        with open(FIXTURES_PATH, encoding="utf-8") as f:
            cls.expected = json.load(f)
        cls.processor = AutoProcessor.from_pretrained(cls.checkpoint, revision=cls.revision)
        cls.model = Zonos3SmallForConditionalGeneration.from_pretrained(
            cls.checkpoint, revision=cls.revision, device_map="auto"
        )

    def _audio(self, name):
        return hf_hub_download(self.audio_repo, f"zonos3_small/{name}", repo_type="dataset")

    def _chat(self, messages, task):
        return self.processor.apply_chat_template(
            messages, task=task, add_generation_prompt=True, tokenize=True, return_dict=True
        )

    def _check_text(self, inputs, expected):
        inputs = inputs.to(self.model.device)

        with torch.no_grad():
            first = self.model(**inputs).logits[:, -1]
        output = self.model.generate(**inputs, max_new_tokens=128, do_sample=False)

        # the next ranks are near ties in bfloat16 (top 5 reorders on speaker labels)
        self.assertEqual(first.argmax(-1).tolist(), expected["first_token"])
        # the answer ends before the token budget
        self.assertIn(output[0, -1].item(), self.model.generation_config.eos_token_id)
        self.assertEqual(self.processor.decode_text(output[0, inputs["input_ids"].shape[1] :]), expected["text"])

    def _check_speech(self, inputs, expected, exact_frames, max_new_tokens=300, ends=True, logits_atol=None):
        """
        `exact_frames`: how many leading frames of our greedy run equal the original's (measured: the runs part at a
        near tie).
        """
        config = self.model.config
        inputs = inputs.to(self.model.device)
        input_ids = expected["input_ids"]
        attention_mask = expected.get("attention_mask", [[1] * len(ids) for ids in input_ids])
        self.assertEqual(inputs["input_ids"].tolist(), input_ids)
        self.assertEqual(inputs["attention_mask"].tolist(), attention_mask)

        codes = torch.tensor(expected["greedy_codes"])
        num_frames = codes.shape[1]
        forced_codes = codes.to(self.model.device)
        audio_tokens = torch.full_like(forced_codes[..., 0], config.audio_token_id)
        forced = {
            **inputs,
            "input_ids": torch.cat([inputs["input_ids"], audio_tokens], 1),
            "attention_mask": torch.cat([inputs["attention_mask"], torch.ones_like(audio_tokens)], 1),
            "audio_input_ids": forced_codes,
            "audio_input_ids_mask": torch.ones_like(audio_tokens, dtype=torch.bool),
        }
        with torch.no_grad():
            logits = self.model(**forced).audio_logits[:, -num_frames - 1 : -1, :, : config.codebook_size + 1]
        logits = logits.float().cpu()
        greedy = self.model.generate(
            **inputs, do_sample=False, max_new_tokens=num_frames, return_dict_in_generate=True
        )
        torch.manual_seed(0)
        output = self.model.generate(**inputs, max_new_tokens=max_new_tokens, return_dict_in_generate=True)

        torch.testing.assert_close(
            logits[:, 0, :, :16], torch.tensor(expected["logits"]), atol=logits_atol or self.LOGITS_ATOL, rtol=0
        )
        # the codes greedy decoding draws (padding and the later codebooks' end-of-audio are set by the delay pattern)
        logits[:, :, 1:, config.audio_stream_eos_id] = -float("inf")
        is_first_codebook = torch.arange(config.num_codebooks) == 0
        drawn = (codes != config.audio_stream_bos_id) & ((codes != config.audio_stream_eos_id) | is_first_codebook)
        chosen = logits.gather(-1, codes.clamp(max=config.audio_stream_eos_id)[..., None])[..., 0]
        self.assertLessEqual((logits.amax(-1) - chosen)[drawn].max().item(), self.GREEDY_GAP)
        generated = greedy.audio_sequences[:, -num_frames:].cpu()
        self.assertEqual(generated[:, :exact_frames].tolist(), codes[:, :exact_frames].tolist())
        # codebook `j` starts `j` frames late
        waits = torch.arange(num_frames)[:, None] < torch.arange(config.num_codebooks)
        self.assertTrue((generated[:, waits] == config.audio_stream_bos_id).all())

        num_new = output.sequences.shape[1] - inputs["input_ids"].shape[1]
        self.assertTrue((output.sequences[:, -num_new:] == config.audio_token_id).all())
        if ends:
            self.assertLess(num_new, max_new_tokens)
            last_codebook = output.audio_sequences[:, -num_new:, config.num_codebooks - 1]
            self.assertTrue((last_codebook == config.audio_stream_eos_id).any(-1).all())

    def test_tts(self):
        """
        staging: eustlb/zonos3-small-reproducers/zonos3_small/reproducer_tts.py@<sha>
        """
        text = "Hello from ZONOS3 Small. This sentence was generated with the transformers port."
        inputs = self._chat([{"role": "user", "content": text}], task="tts")

        self._check_speech(inputs, self.expected["tts"], exact_frames=1)

    def test_tts_voice_clone(self):
        """
        staging: eustlb/zonos3-small-reproducers/zonos3_small/reproducer_tts_voice_clone.py@<sha>
        """
        voice = [{"type": "text", "text": "[speaker:1]"}, {"type": "audio", "path": self._audio("voice_clip.wav")}]
        text = "The quick brown fox jumps over the lazy dog, and then it takes a long nap."
        inputs = self._chat([{"role": "system", "content": voice}, {"role": "user", "content": text}], task="tts")

        # The original computes the audio encoder's query / key / value, and its gate / up, as one fused product each;
        # ours are split, and the split products round differently in bfloat16 (encoder alone on the checkpoint's
        # weights: 3.6e-5 in float32, 0.25 in bfloat16). Measured here: worst logit 0.625, greedy gap 0.156. At the
        # first step the two best codes are two bfloat16 steps apart (10.125, 10.0) and our greedy run draws the
        # second one: no leading frame is asserted.
        self._check_speech(inputs, self.expected["tts_voice_clone"], exact_frames=0, logits_atol=0.7)

    def test_batched_tts(self):
        """
        Each row alone gives its first-step logits in the batch: padding is neutral.

        staging: eustlb/zonos3-small-reproducers/zonos3_small/reproducer_batched_tts.py@<sha>
        """
        texts = ["Short one.", "This second sentence is a fair bit longer than the first one in the batch."]
        conversations = [[{"role": "user", "content": text}] for text in texts]
        inputs = self._chat(conversations, task="tts")
        expected = self.expected["batched_tts"]

        self._check_speech(inputs, expected, exact_frames=1)

        for conversation, logits in zip(conversations, expected["logits"]):
            alone = self._chat(conversation, task="tts").to(self.model.device)
            with torch.no_grad():
                audio_logits = self.model(**alone).audio_logits[0, -1, :, :16].float().cpu()
            torch.testing.assert_close(audio_logits, torch.tensor(logits), atol=self.LOGITS_ATOL, rtol=0)

    def test_sound_generation(self):
        """
        The goldens' rain also runs to the 400-token budget (391 frames): no end checked.

        staging: eustlb/zonos3-small-reproducers/zonos3_small/reproducer_sound_generation.py@<sha>
        """
        inputs = self._chat([{"role": "system", "content": "Heavy rain falling on a tin roof."}], task="generate")

        self._check_speech(inputs, self.expected["sound_generation"], exact_frames=6, max_new_tokens=400, ends=False)

    def test_transcription(self):
        """
        staging: eustlb/zonos3-small-reproducers/zonos3_small/reproducer_transcription.py@<sha>
        """
        inputs = self.processor.apply_transcription_request(audio=[self._audio("voice_clip.wav")])

        self._check_text(inputs, self.expected["transcription"])

    def test_transcription_with_speaker_labels(self):
        """
        staging: eustlb/zonos3-small-reproducers/zonos3_small/reproducer_transcription_with_speaker_labels.py@<sha>
        """
        inputs = self.processor.apply_transcription_request(
            audio=[self._audio("generated_dialogue.wav")], prompt="Label each speaker turn as [speaker:k]."
        )

        self._check_text(inputs, self.expected["transcription_with_speaker_labels"])

    def test_batched_transcription(self):
        """
        Each row gives the text of its clip alone (`test_transcription`, `test_transcription_with_speaker_labels`).
        """
        inputs = self.processor.apply_transcription_request(
            audio=[self._audio("voice_clip.wav"), self._audio("generated_dialogue.wav")],
            prompt=[None, "Label each speaker turn as [speaker:k]."],
        ).to(self.model.device)
        expected = [self.expected["transcription"], self.expected["transcription_with_speaker_labels"]]

        output = self.model.generate(**inputs, max_new_tokens=128, do_sample=False)
        generated = output[:, inputs["input_ids"].shape[1] :]

        self.assertEqual(self.processor.decode_text(generated), [row["text"] for row in expected])
        self.assertEqual(generated[:, 0].tolist(), [row["first_token"][0] for row in expected])
        # each row ends by itself before the budget
        self.assertLess(generated.shape[1], 128)
        eos_token_id = torch.tensor(self.model.generation_config.eos_token_id, device=generated.device)
        self.assertTrue(torch.isin(generated, eos_token_id).any(-1).all())

    def test_text_chat(self):
        """
        staging: eustlb/zonos3-small-reproducers/zonos3_small/reproducer_text_chat.py@<sha>
        """
        messages = [{"role": "user", "content": "What is the capital of France? Answer in one sentence."}]
        inputs = self._chat(messages, task="chat")

        self._check_text(inputs, self.expected["text_chat"])

    def test_sound_caption(self):
        """
        staging: eustlb/zonos3-small-reproducers/zonos3_small/reproducer_sound_caption.py@<sha>
        """
        messages = [{"role": "user", "content": [{"type": "audio", "path": self._audio("generated_sound.wav")}]}]
        inputs = self._chat(messages, task="caption")

        self._check_text(inputs, self.expected["sound_caption"])
