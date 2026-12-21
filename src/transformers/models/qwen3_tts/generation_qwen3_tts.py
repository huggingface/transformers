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
"""Generation mixin for Qwen3-TTS."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

import torch
from torch import nn

from ...generation import GenerateDecoderOnlyOutput, GenerationConfig, GenerationMixin, GenerationMode
from ...generation.logits_process import LogitsProcessorList
from ...generation.stopping_criteria import StoppingCriteriaList
from ...generation.utils import ALL_CACHE_NAMES
from ...utils import logging
from ...utils.deprecation import deprecate_kwarg


if TYPE_CHECKING:
    from ...generation.streamers import BaseStreamer


logger = logging.get_logger(__name__)

# Sampling settings of the code predictor, which generates the remaining codebooks of each frame, used when neither the
# `generate` call nor the generation config sets them. `None` follows the language model's `do_sample`.
_CODE_PREDICTOR_DEFAULTS = {
    "subtalker_dosample": None,
    "subtalker_top_k": 50,
    "subtalker_top_p": 1.0,
    "subtalker_temperature": 0.9,
}


@dataclass
class Qwen3TTSGenerateOutput(GenerateDecoderOnlyOutput):
    """
    Outputs of [`Qwen3TTSForConditionalGeneration.generate`].

    Args:
        sequences (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
            The text stream of the prompt followed by the first codebook of every generated frame. The audio itself is
            in `audio_codes`.
        scores (`tuple(torch.FloatTensor)` *optional*, returned when `output_scores=True`):
            Processed first-codebook scores of every generation step, one tensor of shape `(batch_size, vocab_size)` per
            step.
        logits (`tuple(torch.FloatTensor)` *optional*, returned when `output_logits=True`):
            Unprocessed first-codebook logits of every generation step, one tensor of shape `(batch_size, vocab_size)`
            per step.
        attentions (`tuple(tuple(torch.FloatTensor))`, *optional*, returned when `output_attentions=True`):
            Tuple (one element for each generation step) of tuples (one element for each layer) of `torch.FloatTensor`
            of shape `(batch_size, num_heads, generated_length, sequence_length)`.
        hidden_states (`tuple(tuple(torch.FloatTensor))`, *optional*, returned when `output_hidden_states=True`):
            Tuple (one element for each generation step) of tuples (one element for each layer) of `torch.FloatTensor`
            of shape `(batch_size, generated_length, hidden_size)`.
        cache (`Cache`, *optional*, returned when `use_cache=True`):
            The key/value cache of the language model at the end of generation.
        audio_codes (`torch.LongTensor` of shape `(batch_size, num_frames, num_code_groups)`):
            The generated audio frames, right-padded with zeros past each sample's own frames.
            [`Qwen3TTSProcessor.decode`] turns them into waveforms.
        audio_codes_mask (`torch.LongTensor` of shape `(batch_size, num_frames)`):
            Mask of each sample's frames (`1`), as opposed to padding (`0`). A sample's frames end before its end-of-audio
            token.
    """

    audio_codes: torch.LongTensor | None = None
    audio_codes_mask: torch.LongTensor | None = None


class Qwen3TTSGenerationMixin(GenerationMixin):
    """
    Generation of Qwen3-TTS: the language model generates the first codebook of each frame, and the code predictor the
    remaining codebooks from the language model's last state. Each frame's codebook embeddings are summed, plus the next
    token of the text still to speak, into the language model's next input.
    """

    @torch.no_grad()
    @deprecate_kwarg("past_key_values", "6.0.0", new_name="cache")
    @deprecate_kwarg("cache_params", "6.0.0", new_name="cache")
    def generate(
        self,
        inputs: torch.Tensor | None = None,
        **kwargs,
    ) -> Qwen3TTSGenerateOutput | list[torch.Tensor]:
        r"""
        Generates speech. This method overrides [`~generation.utils.GenerationMixin.generate`] to embed the two streams of
        the prompt (see [`~Qwen3TTSModel.get_inputs_embeds`]) and to generate from the embeddings, so
        that the logits processors only see the generated codes. Everything else goes through the regular generation
        hooks. As for any decoder-only model generating from embeddings, generation always uses a cache.

        Parameters:
            inputs (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
                The `input_ids` prepared by [`Qwen3TTSProcessor`]. Can also be passed as `input_ids=`.
            kwargs (`dict[str, Any]`, *optional*):
                The other outputs of the processor (`attention_mask`, `codec_ids`, `codec_mask`, `trailing_text_ids`,
                `trailing_text_mask` and the reference recordings' `input_features` and `feature_attention_mask`, or
                `speaker_embeddings`), the generation parameters (`do_sample`, `temperature`, `max_new_tokens`, ...),
                and the code predictor's sampling parameters `subtalker_dosample`, `subtalker_top_k`, `subtalker_top_p`
                and `subtalker_temperature`, which default to the generation config.

        Returns:
            [`~models.qwen3_tts.generation_qwen3_tts.Qwen3TTSGenerateOutput`] when `return_dict_in_generate=True` (the
            checkpoints' generation config): the padded `audio_codes` and their `audio_codes_mask`, which
            [`Qwen3TTSProcessor.decode`] decodes as one batch. Otherwise the list of generated frames, one
            `(num_frames, num_code_groups)` tensor per sample.
        """
        if kwargs.get("assistant_model") is not None:
            raise ValueError(
                "Assisted generation is not supported by Qwen3-TTS: each step also generates the remaining codebooks "
                "of the frame, which only greedy search and sampling account for."
            )
        input_ids = kwargs.pop("input_ids", inputs)
        codec_ids = kwargs.pop("codec_ids", None)
        codec_mask = kwargs.pop("codec_mask", None)
        input_features = kwargs.pop("input_features", None)
        feature_attention_mask = kwargs.pop("feature_attention_mask", None)
        speaker_embeddings = kwargs.pop("speaker_embeddings", None)
        if kwargs.get("inputs_embeds") is None:
            if input_ids is None:
                raise ValueError("Pass the `input_ids` prepared by `Qwen3TTSProcessor`, or `inputs_embeds`.")
            if input_features is not None:
                if speaker_embeddings is not None:
                    raise ValueError("Pass either `input_features` or `speaker_embeddings`, not both.")
                audio_outputs = self.model.get_audio_features(input_features, feature_attention_mask, return_dict=True)
                speaker_embeddings = audio_outputs.pooler_output
            kwargs["inputs_embeds"] = self.model.get_inputs_embeds(
                input_ids, kwargs.get("attention_mask"), codec_ids, codec_mask, speaker_embeddings
            )
        outputs = super().generate(**kwargs)
        if input_ids is not None and isinstance(outputs, Qwen3TTSGenerateOutput):
            # each prompt was repeated `num_return_sequences` times
            input_ids = input_ids.repeat_interleave(outputs.sequences.shape[0] // input_ids.shape[0], dim=0)
            outputs.sequences = torch.cat([input_ids.to(outputs.sequences.device), outputs.sequences], dim=-1)
        return outputs

    def _get_logits_processor(
        self, *args, model_kwargs: dict[str, Any] | None = None, **kwargs
    ) -> LogitsProcessorList:
        """
        The prompt is embedded, so the logits processors only see generated codes, none of them padding: without the
        prompt's attention mask, the repetition penalty does not skip a left-padded prompt's first generated codes, and
        a padded prompt generates what it generates alone, as in the original.
        """
        model_kwargs = {key: value for key, value in (model_kwargs or {}).items() if key != "attention_mask"}
        return super()._get_logits_processor(*args, model_kwargs=model_kwargs, **kwargs)

    def _prepare_generation_config(
        self, generation_config: GenerationConfig | None, **kwargs: Any
    ) -> tuple[GenerationConfig, dict]:
        """
        Resolves the code predictor's sampling settings (kwargs, then the generation config, then the released
        checkpoints' values), keeps the processor's `trailing_text_ids` for `_sample`, and restricts generation to the
        greedy and sampling modes: every step runs the code predictor, which no other mode accounts for.
        """
        code_predictor_kwargs = {name: kwargs.pop(name) for name in _CODE_PREDICTOR_DEFAULTS if name in kwargs}
        trailing_text_ids = kwargs.pop("trailing_text_ids", None)
        trailing_text_mask = kwargs.pop("trailing_text_mask", None)

        generation_config, model_kwargs = super()._prepare_generation_config(generation_config, **kwargs)

        for name, default in _CODE_PREDICTOR_DEFAULTS.items():
            value = code_predictor_kwargs.get(name, getattr(generation_config, name, None))
            if value is None:
                value = generation_config.do_sample if default is None else default
            setattr(generation_config, name, value)
        if trailing_text_mask is not None:
            # each row's text first, then `audio_pad_token_id`: batched by other means than the processor, e.g. by a
            # pipeline, the text's padding can be on either side and hold any id
            order = (trailing_text_mask == 0).long().argsort(dim=-1, stable=True)
            trailing_text_ids = trailing_text_ids.gather(-1, order).masked_fill(
                trailing_text_mask.gather(-1, order) == 0, self.config.audio_pad_token_id
            )
        generation_config.trailing_text_ids = trailing_text_ids

        generation_mode = generation_config.get_generation_mode()
        if generation_mode not in (GenerationMode.GREEDY_SEARCH, GenerationMode.SAMPLE):
            raise ValueError(
                f"Generation mode {generation_mode} is not supported by Qwen3-TTS: each step also generates the "
                "remaining codebooks of the frame, which only greedy search and sampling account for."
            )
        return generation_config, model_kwargs

    def _sample(
        self,
        input_ids: torch.LongTensor,
        logits_processor: LogitsProcessorList,
        stopping_criteria: StoppingCriteriaList,
        generation_config: GenerationConfig,
        synced_gpus: bool = False,
        streamer: Optional["BaseStreamer"] = None,
        **model_kwargs,
    ) -> Qwen3TTSGenerateOutput | list[torch.Tensor]:
        """
        This method overrides [~generation.utils.GenerationMixin._sample]. To ease maintenance, modifications are
        marked with the comment "Qwen3TTS specific".

        Each step, the language model generates the first codebook of a frame; before the next step, the code predictor
        generates the frame's remaining codebooks from the language model state that predicted the first, and the
        embeddings of the frame's codebooks, plus the next token of the text still to speak (`trailing_text_ids`),
        make the language model's next input.
        """
        # init values
        pad_token_id = generation_config._pad_token_tensor
        output_attentions = generation_config.output_attentions
        output_hidden_states = generation_config.output_hidden_states
        output_scores = generation_config.output_scores
        output_logits = generation_config.output_logits
        return_dict_in_generate = generation_config.return_dict_in_generate
        has_eos_stopping_criteria = any(hasattr(criteria, "eos_token_id") for criteria in stopping_criteria)
        do_sample = generation_config.do_sample

        # init attention / hidden states / scores tuples
        scores = () if (return_dict_in_generate and output_scores) else None
        raw_logits = () if (return_dict_in_generate and output_logits) else None
        decoder_attentions = () if (return_dict_in_generate and output_attentions) else None
        decoder_hidden_states = () if (return_dict_in_generate and output_hidden_states) else None

        # keep track of which sequences are already finished
        batch_size = input_ids.shape[0]
        this_peer_finished = False
        unfinished_sequences = torch.ones(batch_size, dtype=torch.long, device=input_ids.device)
        if pad_token_id is not None:
            pad_token_id = pad_token_id.to(input_ids.device)

        # *************** Qwen3TTS specific ***************
        if streamer is not None:
            logger.warning("Qwen3-TTS generates audio frames, not text: the streamer is ignored.")
        # The text still to speak enters one token per generated frame, then `audio_pad_token_id`.
        trailing_text_ids = generation_config.trailing_text_ids
        if trailing_text_ids is None:
            trailing_text_ids = input_ids.new_zeros(batch_size, 0)
        else:
            # repeated with the other inputs of each prompt, which `generate` expands
            trailing_text_ids = trailing_text_ids.repeat_interleave(generation_config.num_return_sequences, dim=0)
        audio_pad_ids = input_ids.new_full((batch_size, 1), self.config.audio_pad_token_id)
        trailing_text_ids = torch.cat([trailing_text_ids.to(input_ids.device), audio_pad_ids], dim=-1)
        trailing_text_embeds = self.model.embed_text(trailing_text_ids)
        # The code predictor's sampling settings, passed only when it samples: greedy decoding would warn about them
        subtalker_sampling = {}
        if generation_config.subtalker_dosample:
            subtalker_sampling = {
                "top_k": generation_config.subtalker_top_k,
                "top_p": generation_config.subtalker_top_p,
                "temperature": generation_config.subtalker_temperature,
            }
        # The language model state that predicted the last generated token, and the frames generated so far
        last_hidden_state = None
        frames = []
        # ============================================

        prefill_consumed = False
        outputs = self._prefill(input_ids, generation_config, model_kwargs, is_first_iteration=True)
        cache = outputs.get("cache")
        model_forward = self._get_model_forward(
            self._valid_auto_compile_criteria(model_kwargs, generation_config), cache, generation_config.compile_config
        )

        while self._has_unfinished_sequences(this_peer_finished, synced_gpus, device=input_ids.device):
            if prefill_consumed:
                # *************** Qwen3TTS specific ***************
                # The remaining codebooks of the frame the last step generated the first codebook of
                first_codebook = input_ids[:, -1:]
                predictor_inputs = torch.cat([last_hidden_state, self.get_input_embeddings()(first_codebook)], dim=1)
                remaining_codebooks = self.code_predictor.generate(
                    inputs_embeds=predictor_inputs,
                    max_new_tokens=self.config.num_code_groups - 1,
                    do_sample=generation_config.subtalker_dosample,
                    return_dict_in_generate=True,
                    **subtalker_sampling,
                ).sequences
                frame = torch.cat([first_codebook, remaining_codebooks], dim=-1)
                frames.append(frame)
                text_index = min(len(frames) - 1, trailing_text_embeds.shape[1] - 1)
                step_embeds = (
                    self.model.embed_audio_frames(frame[:, None])
                    + trailing_text_embeds[:, text_index : text_index + 1]
                )
                model_inputs = self.prepare_inputs_for_generation(input_ids, next_sequence_length=1, **model_kwargs)
                model_inputs["input_ids"] = None
                model_inputs["inputs_embeds"] = step_embeds
                # ============================================
                model_inputs.update({"output_attentions": output_attentions} if output_attentions else {})
                model_inputs.update({"output_hidden_states": output_hidden_states} if output_hidden_states else {})
                outputs = model_forward(**model_inputs, return_dict=True)
            prefill_consumed = True
            model_kwargs = self._update_model_kwargs_for_generation(outputs, model_kwargs)
            if synced_gpus and this_peer_finished:
                continue

            # *************** Qwen3TTS specific ***************
            last_hidden_state = outputs.last_hidden_state[:, -1:]
            # ============================================
            next_token_logits = outputs.logits[:, -1].to(copy=True, dtype=torch.float32, device=input_ids.device)
            next_token_scores = logits_processor(input_ids, next_token_logits)

            # Store scores, attentions and hidden_states when required
            if return_dict_in_generate:
                if output_scores:
                    scores += (next_token_scores,)
                if output_logits:
                    raw_logits += (next_token_logits,)
                if output_attentions:
                    decoder_attentions += (outputs.attentions,)
                if output_hidden_states:
                    decoder_hidden_states += (outputs.hidden_states,)

            # token selection
            if do_sample:
                probs = nn.functional.softmax(next_token_scores, dim=-1)
                next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)
            else:
                next_tokens = torch.argmax(next_token_scores, dim=-1)

            # finished sentences should have their next token be a padding token
            if has_eos_stopping_criteria:
                next_tokens = next_tokens * unfinished_sequences + pad_token_id * (1 - unfinished_sequences)

            # update generated ids, model inputs, and length for next step
            input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)
            unfinished_sequences = unfinished_sequences & ~stopping_criteria(input_ids, scores)
            this_peer_finished = unfinished_sequences.max() == 0

            # This is needed to properly delete outputs.logits which may be very large for first iteration
            del outputs

        # *************** Qwen3TTS specific ***************
        # The frames of the tokens generated before the last one; a sample's audio ends before its end-of-audio token.
        if frames:
            audio_codes = torch.stack(frames, dim=1)
        else:
            audio_codes = input_ids.new_zeros(batch_size, 0, self.config.num_code_groups)
        # the frames before the first end-of-audio token, possibly none
        eos_token_ids = generation_config._eos_token_tensor
        if eos_token_ids is None:
            is_end = torch.zeros_like(audio_codes[..., 0], dtype=torch.bool)
        else:
            is_end = torch.isin(audio_codes[..., 0], eos_token_ids.to(audio_codes.device))
        num_frames = (~is_end).long().cumprod(-1).sum(-1)
        audio_codes_mask = (torch.arange(audio_codes.shape[1], device=audio_codes.device) < num_frames[:, None]).long()
        audio_codes = audio_codes * audio_codes_mask[..., None]
        # ============================================

        if return_dict_in_generate:
            cache = None
            if any(cache_key in model_kwargs for cache_key in ALL_CACHE_NAMES):
                cache_key = next(cache_key for cache_key in ALL_CACHE_NAMES if cache_key in model_kwargs)
                cache = model_kwargs[cache_key]
            # *************** Qwen3TTS specific ***************
            return Qwen3TTSGenerateOutput(
                sequences=input_ids,
                scores=scores,
                logits=raw_logits,
                attentions=decoder_attentions,
                hidden_states=decoder_hidden_states,
                cache=cache,
                audio_codes=audio_codes,
                audio_codes_mask=audio_codes_mask,
            )
        else:
            return [audio_codes[index, : num_frames[index]] for index in range(batch_size)]
            # ============================================
