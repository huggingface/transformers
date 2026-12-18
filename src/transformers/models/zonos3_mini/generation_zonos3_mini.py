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

from typing import Any

import torch
import torch.nn as nn

from ...generation import (
    GenerationConfig,
    GenerationMixin,
    LogitsProcessorList,
    StoppingCriteriaList,
)
from ...generation.logits_process import (
    ClassifierFreeGuidanceLogitsProcessor,
    InfNanRemoveLogitsProcessor,
    LogitsProcessor,
    MinPLogitsWarper,
    RepetitionPenaltyLogitsProcessor,
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
    UnbatchedClassifierFreeGuidanceLogitsProcessor,
)
from ...generation.stopping_criteria import EosTokenCriteria, StoppingCriteria
from ...utils import add_start_docstrings
from ..higgs_audio_v2.generation_higgs_audio_v2 import HiggsAudioV2GenerationMixin, HiggsAudioV2GenerationOutput


LOGITS_PROCESSOR_INPUTS_DOCSTRING = r"""
    Args:
        input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
            The tokens so far: the prompt, then one audio token per generated frame.
        scores (`torch.FloatTensor` of shape `(batch_size * num_codebooks, codebook_size + 2)`):
            The logits of each codebook of the next frame. The delay pattern processor, the first ZONOS3-Mini
            processor (it runs after the classifier-free guidance when `guidance_scale > 1`), also takes them as
            `(batch_size, num_codebooks * (codebook_size + 2))`.
        audio_input_ids (`torch.LongTensor` of shape `(batch_size, num_audio_frames, num_codebooks)`):
            The audio frames so far: the prompt's (left-padded), then the generated ones.

    Return:
        `torch.FloatTensor` of shape `(batch_size * num_codebooks, codebook_size + 2)`: The processed scores.
"""


class Zonos3MiniDelayPatternLogitsProcessor(LogitsProcessor):
    r"""
    [`LogitsProcessor`] enforcing the ZONOS3-Mini audio vocabulary and delay pattern: the padding id and the ids past the
    codebook other than end-of-audio are never sampled, and while a prompt that does not end with audio starts, the
    delay triangle (codebook `j` of the first `j` frames) stays padding.

    Args:
        prompt_length (`int`):
            The number of prompt tokens.
        num_codebooks (`int`):
            The number of audio codebooks.
        codebook_size (`int`):
            The number of codes of each codebook.
        audio_stream_eos_id (`int`):
            The end-of-audio id.
        audio_stream_bos_id (`int`):
            The padding id of the audio codebooks.
        audio_token_id (`int`):
            The id of the audio token.
    """

    def __init__(
        self,
        prompt_length: int,
        num_codebooks: int,
        codebook_size: int,
        audio_stream_eos_id: int,
        audio_stream_bos_id: int,
        audio_token_id: int,
    ):
        self.prompt_length = prompt_length
        self.audio_token_id = audio_token_id
        self.num_codebooks = num_codebooks
        self.codebook_size = codebook_size
        self.audio_stream_eos_id = audio_stream_eos_id
        self.audio_stream_bos_id = audio_stream_bos_id
        self.cold_start = None
        self.invalid = None
        self.only_pad = None

    @add_start_docstrings(LOGITS_PROCESSOR_INPUTS_DOCSTRING)
    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor, audio_input_ids: torch.LongTensor
    ) -> torch.FloatTensor:
        batch_size = input_ids.shape[0]
        scores = scores.reshape(batch_size, self.num_codebooks, -1)
        vocab_size = scores.shape[-1]
        if self.invalid is None:
            # built once: the ids never sampled, and the row that only allows padding
            token_ids = torch.arange(vocab_size, device=scores.device)
            self.invalid = (token_ids == self.audio_stream_bos_id) | (
                (token_ids >= self.codebook_size) & (token_ids != self.audio_stream_eos_id)
            )
            self.only_pad = torch.full((vocab_size,), -float("inf"), dtype=scores.dtype, device=scores.device)
            self.only_pad[self.audio_stream_bos_id] = 0.0
        scores = scores.masked_fill(self.invalid, -float("inf"))

        if self.cold_start is None:
            # the prompt does not end with audio (its last token is not an audio token, or its frame is padding):
            # generation starts the delay triangle
            cold_start = input_ids[:, self.prompt_length - 1] != self.audio_token_id
            if audio_input_ids.shape[1] > 0:
                cold_start = cold_start | (audio_input_ids[:, -1] == self.audio_stream_bos_id).all(-1)
            self.cold_start = cold_start.to(scores.device)
        step = input_ids.shape[1] - self.prompt_length
        if step < self.num_codebooks - 1:
            delayed = torch.arange(self.num_codebooks, device=scores.device) > step
            mask = self.cold_start[:, None] & delayed[None]
            scores = torch.where(mask[..., None], self.only_pad, scores)
        return scores.view(-1, vocab_size)


class Zonos3MiniRepetitionPenaltyLogitsProcessor(LogitsProcessor):
    r"""
    [`LogitsProcessor`] penalizing, on the first `num_codebooks_penalized` codebooks, the codes generated in the last
    `window` frames: a seen code's score `s` becomes `s / penalty` if positive, `s * penalty` otherwise. `window` and
    `num_codebooks_penalized` are the generation config's `repetition_window` and `repetition_codebooks`.

    Args:
        penalty (`float`):
            The repetition penalty (no-op when `<= 1`).
        window (`int`, *optional*):
            The number of generated frames looked at, all of them if not given.
        num_codebooks_penalized (`int`, *optional*):
            The number of leading codebooks penalized, all of them if not given.
        prompt_length (`int`):
            The number of prompt tokens (the prompt's frames are never penalized).
        num_codebooks (`int`):
            The number of audio codebooks.
        codebook_size (`int`):
            The number of codes of each codebook.
    """

    def __init__(
        self,
        penalty: float,
        window: int | None,
        num_codebooks_penalized: int | None,
        prompt_length: int,
        num_codebooks: int,
        codebook_size: int,
    ):
        self.penalty = penalty
        self.window = window
        if num_codebooks_penalized is None:
            num_codebooks_penalized = num_codebooks
        self.num_codebooks_penalized = min(num_codebooks_penalized, num_codebooks)
        self.prompt_length = prompt_length
        self.num_codebooks = num_codebooks
        self.codebook_size = codebook_size

    @add_start_docstrings(LOGITS_PROCESSOR_INPUTS_DOCSTRING)
    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor, audio_input_ids: torch.LongTensor
    ) -> torch.FloatTensor:
        num_generated = input_ids.shape[1] - self.prompt_length
        active = num_generated if self.window is None else min(self.window, num_generated)
        if self.penalty <= 1.0 or active <= 0 or self.num_codebooks_penalized <= 0:
            return scores
        batch_size = input_ids.shape[0]
        vocab_size = scores.shape[-1]
        scores = scores.view(batch_size, self.num_codebooks, vocab_size)
        recent = audio_input_ids[:, -active:, : self.num_codebooks_penalized].transpose(1, 2).to(scores.device)
        valid = (recent >= 0) & (recent < self.codebook_size)
        counts = torch.zeros(
            (batch_size, self.num_codebooks_penalized, vocab_size), dtype=torch.int32, device=scores.device
        )
        counts.scatter_add_(-1, recent.clamp(0, vocab_size - 1), valid.to(torch.int32))
        penalized = scores[:, : self.num_codebooks_penalized]
        adjusted = torch.where(penalized > 0, penalized / self.penalty, penalized * self.penalty)
        scores = torch.cat(
            [torch.where(counts > 0, adjusted, penalized), scores[:, self.num_codebooks_penalized :]], 1
        )
        return scores.view(-1, vocab_size)


class Zonos3MiniEndOfAudioCriteria(StoppingCriteria):
    r"""
    [`StoppingCriteria`] ending an item `num_codebooks + 1` frames after its first end-of-audio: with the delay
    pattern, the other codebooks of the last frames are still to come when a codebook ends. The prompt's frames are
    expected to hold no end-of-audio.

    Args:
        audio_stream_eos_id (`int`):
            The end-of-audio id.
        num_codebooks (`int`):
            The number of audio codebooks.
    """

    def __init__(self, audio_stream_eos_id: int, num_codebooks: int):
        self.audio_stream_eos_id = audio_stream_eos_id
        self.num_codebooks = num_codebooks

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor, audio_input_ids: torch.LongTensor, **kwargs
    ) -> torch.BoolTensor:
        r"""
        Args:
            input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
                The tokens so far (not used).
            scores (`tuple(torch.FloatTensor)`, *optional*):
                The processed scores of each generation step (not used).
            audio_input_ids (`torch.LongTensor` of shape `(batch_size, num_audio_frames, num_codebooks)`):
                The audio frames so far: the prompt's, then the generated ones.

        Return:
            `torch.BoolTensor` of shape `(batch_size,)`: Whether each item is done.
        """
        if audio_input_ids.shape[1] <= self.num_codebooks:
            return torch.zeros(audio_input_ids.shape[0], dtype=torch.bool, device=audio_input_ids.device)
        ending_frame = audio_input_ids[:, -(self.num_codebooks + 1)]
        return (ending_frame == self.audio_stream_eos_id).any(-1)


class Zonos3MiniGenerationMixin(HiggsAudioV2GenerationMixin):
    r"""
    Generation of ZONOS3-Mini audio frames, with the Higgs Audio V2 loop: every step samples one code per codebook and
    appends an audio token to `input_ids` and the frame to `audio_input_ids`; an item ends `num_codebooks + 1` frames
    after its first end-of-audio.

    `repetition_penalty` is applied by [`Zonos3MiniRepetitionPenaltyLogitsProcessor`], which reads two generation config
    fields specific to ZONOS3-Mini, `repetition_window` and `repetition_codebooks`. They are sampling settings of the
    release, like `temperature` or `repetition_penalty` itself, not a property of the weights: they live in
    `generation_config.json` with them and are overridden the same way, in `generate` or in the generation config.
    """

    # Logits processors that only read the scores, and so are safe to apply per audio codebook
    _supported_logits_processor_types = (
        TemperatureLogitsWarper,
        TopKLogitsWarper,
        TopPLogitsWarper,
        MinPLogitsWarper,
        InfNanRemoveLogitsProcessor,
    )

    # set by `_prepare_generation_config` for `_prepare_model_inputs`, which does not get the generation config
    _prompt_preparation_kwargs = ("silence_prefill_frames", "use_speaker_guidance")

    @staticmethod
    def _uses_speaker_guidance(generation_config: GenerationConfig) -> bool:
        return generation_config.guidance_scale is not None and generation_config.guidance_scale != 1

    def _prepare_generation_config(self, generation_config: GenerationConfig | None, **kwargs):
        generation_config, model_kwargs = super()._prepare_generation_config(generation_config, **kwargs)
        model_kwargs["silence_prefill_frames"] = getattr(generation_config, "silence_prefill_frames", None) or 0
        model_kwargs["use_speaker_guidance"] = self._uses_speaker_guidance(generation_config)
        return generation_config, model_kwargs

    def _validate_model_kwargs(self, model_kwargs: dict[str, Any]):
        for key in self._prompt_preparation_kwargs:
            model_kwargs.pop(key, None)
        super()._validate_model_kwargs(model_kwargs)

    def _append_silence_prefill(self, input_ids: torch.LongTensor, model_kwargs: dict, num_frames: int):
        """Appends `num_frames` delayed silence frames, and their audio tokens, to the prompt."""
        batch_size, num_codebooks = input_ids.shape[0], self.config.num_codebooks
        silence_frames = input_ids.new_tensor(self.config.silence_frame).repeat(batch_size, num_frames, 1)
        # codebook `j` is delayed by `j` frames
        is_delayed = torch.arange(num_frames, device=input_ids.device)[:, None] < torch.arange(
            num_codebooks, device=input_ids.device
        )
        silence_frames = silence_frames.masked_fill(is_delayed, self.config.audio_stream_bos_id)

        model_kwargs = dict(model_kwargs)
        audio_input_ids = model_kwargs.get("audio_input_ids")
        if audio_input_ids is None:
            audio_input_ids = input_ids.new_zeros((batch_size, 0, num_codebooks))
        audio_input_ids_mask = model_kwargs.get("audio_input_ids_mask")
        if audio_input_ids_mask is None:
            audio_input_ids_mask = torch.ones_like(audio_input_ids[..., 0]).bool()
        model_kwargs["audio_input_ids"] = torch.cat(
            [audio_input_ids, silence_frames.to(audio_input_ids.device)], dim=1
        )
        model_kwargs["audio_input_ids_mask"] = nn.functional.pad(audio_input_ids_mask, (0, num_frames), value=True)

        input_ids = nn.functional.pad(input_ids, (0, num_frames), value=self.config.audio_token_id)
        for key, pad_value in (("attention_mask", 1), ("speaker_token_mask", False)):
            if model_kwargs.get(key) is not None:
                model_kwargs[key] = nn.functional.pad(model_kwargs[key], (0, num_frames), value=pad_value)
        return input_ids, model_kwargs

    def _append_unconditional_prompts(self, input_ids: torch.LongTensor, model_kwargs: dict):
        """
        Appends to the batch each prompt without its voice (the tokens before the condition tokens, and their
        frames) and with unknown conditions, for speaker guidance.
        """
        audio_input_ids, audio_input_ids_mask = model_kwargs["audio_input_ids"], model_kwargs["audio_input_ids_mask"]
        # the condition tokens are the last ids of the vocabulary: for each condition, its buckets then unknown
        num_condition_tokens = input_ids.new_tensor(self.config.condition_bucket_counts) + 1
        is_condition = input_ids >= self.config.vocab_size - num_condition_tokens.sum()
        is_voice = is_condition.cumsum(-1) == 0
        unknown_ids = self.config.vocab_size - num_condition_tokens.sum() + num_condition_tokens.cumsum(0) - 1
        unconditional_input_ids = input_ids.masked_fill(is_voice, self.config.pad_token_id)
        unconditional_input_ids[is_condition] = unknown_ids.repeat(input_ids.shape[0])

        # the frames are left-padded: those of the voice are the first valid ones
        num_voice_frames = (is_voice & (input_ids == self.config.audio_token_id)).sum(-1, keepdim=True)
        is_voice_frame = audio_input_ids_mask.cumsum(-1) <= num_voice_frames.to(audio_input_ids_mask.device)
        model_kwargs["audio_input_ids"] = torch.cat(
            [audio_input_ids, audio_input_ids.masked_fill(is_voice_frame[..., None], self.config.audio_stream_bos_id)]
        )
        model_kwargs["audio_input_ids_mask"] = torch.cat(
            [audio_input_ids_mask, audio_input_ids_mask & ~is_voice_frame]
        )

        attention_mask = model_kwargs.get("attention_mask")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        model_kwargs["attention_mask"] = torch.cat([attention_mask, attention_mask.masked_fill(is_voice, 0)])
        if model_kwargs.get("speaker_token_mask") is not None:
            speaker_token_mask = model_kwargs["speaker_token_mask"]
            model_kwargs["speaker_token_mask"] = torch.cat([speaker_token_mask, torch.zeros_like(speaker_token_mask)])
        return torch.cat([input_ids, unconditional_input_ids]), model_kwargs

    def _prepare_model_inputs(self, *args, **kwargs):
        inputs, input_name, model_kwargs = super()._prepare_model_inputs(*args, **kwargs)
        silence_prefill_frames = model_kwargs.pop("silence_prefill_frames", 0)
        use_speaker_guidance = model_kwargs.pop("use_speaker_guidance", False)
        # the speaker clips are embedded once: every step (and, without a cache, each re-embedding of the prompt)
        # reuses their embeddings
        speaker_input_features = model_kwargs.pop("speaker_input_features", None)
        speaker_input_features_mask = model_kwargs.pop("speaker_input_features_mask", None)
        if speaker_input_features is not None:
            if model_kwargs.get("speaker_embeddings") is not None:
                raise ValueError("Pass either `speaker_embeddings` or `speaker_input_features`, not both.")
            model_kwargs["speaker_embeddings"] = self.get_speaker_embeddings(
                speaker_input_features, speaker_input_features_mask, return_dict=True
            ).speaker_embeddings

        if input_name != "input_ids":
            return inputs, input_name, model_kwargs
        if model_kwargs.get("audio_input_ids") is None:
            model_kwargs["audio_input_ids"] = inputs.new_zeros((inputs.shape[0], 0, self.config.num_codebooks))
        if model_kwargs.get("audio_input_ids_mask") is None:
            model_kwargs["audio_input_ids_mask"] = torch.ones_like(model_kwargs["audio_input_ids"][..., 0]).bool()
        # the prompt ends with the silence prefill, which the speech continues
        if self.config.silence_frame is not None and silence_prefill_frames > 0:
            inputs, model_kwargs = self._append_silence_prefill(inputs, model_kwargs, silence_prefill_frames)
        # speaker guidance also runs each prompt without its voice and conditions
        if use_speaker_guidance:
            inputs, model_kwargs = self._append_unconditional_prompts(inputs, model_kwargs)
        return inputs, input_name, model_kwargs

    def _get_logits_processor(self, generation_config: GenerationConfig, input_ids_seq_length=None, *args, **kwargs):
        repetition_penalty, guidance_scale = generation_config.repetition_penalty, generation_config.guidance_scale
        # the repetition penalty and the speaker guidance are applied by the ZONOS3-Mini processors below
        parent_processors = [
            processor
            for processor in GenerationMixin._get_logits_processor(
                self, generation_config, input_ids_seq_length, *args, **kwargs
            )
            if not isinstance(
                processor, (RepetitionPenaltyLogitsProcessor, UnbatchedClassifierFreeGuidanceLogitsProcessor)
            )
        ]

        unsupported = [p for p in parent_processors if not isinstance(p, self._supported_logits_processor_types)]
        if unsupported:
            raise ValueError(
                "ZONOS3-Mini generates audio codebook logits, not text logits. The following logits processors are not "
                f"compatible: {[type(p).__name__ for p in unsupported]}. Only the following processors are supported: "
                f"{[t.__name__ for t in self._supported_logits_processor_types]}."
            )

        config = self.config
        processors = LogitsProcessorList()
        if guidance_scale is not None and guidance_scale != 1:
            processors.append(ClassifierFreeGuidanceLogitsProcessor(guidance_scale))
        processors.append(
            Zonos3MiniDelayPatternLogitsProcessor(
                prompt_length=input_ids_seq_length,
                num_codebooks=config.num_codebooks,
                codebook_size=config.codebook_size,
                audio_stream_eos_id=config.audio_stream_eos_id,
                audio_stream_bos_id=config.audio_stream_bos_id,
                audio_token_id=config.audio_token_id,
            )
        )
        if repetition_penalty is not None:
            processors.append(
                Zonos3MiniRepetitionPenaltyLogitsProcessor(
                    penalty=repetition_penalty,
                    window=getattr(generation_config, "repetition_window", None),
                    num_codebooks_penalized=getattr(generation_config, "repetition_codebooks", None),
                    prompt_length=input_ids_seq_length,
                    num_codebooks=config.num_codebooks,
                    codebook_size=config.codebook_size,
                )
            )
        processors.extend(parent_processors)
        return processors

    def _get_stopping_criteria(self, *args, **kwargs) -> StoppingCriteriaList:
        # items end on their end-of-audio frames: the text EOS criteria does not apply to audio tokens
        criteria = StoppingCriteriaList(
            criterion
            for criterion in super()._get_stopping_criteria(*args, **kwargs)
            if not isinstance(criterion, EosTokenCriteria)
        )
        criteria.append(Zonos3MiniEndOfAudioCriteria(self.config.audio_stream_eos_id, self.config.num_codebooks))
        return criteria

    def _update_model_kwargs_for_generation(
        self,
        outputs,
        model_kwargs: dict[str, Any],
        is_encoder_decoder: bool = False,
        num_new_tokens: int = 1,
    ) -> dict[str, Any]:
        model_kwargs = super()._update_model_kwargs_for_generation(
            outputs, model_kwargs, is_encoder_decoder=is_encoder_decoder, num_new_tokens=num_new_tokens
        )
        if model_kwargs.get("use_cache", True):
            # the speaker inputs only describe prompt tokens, which are now in the cache
            for key in ("speaker_embeddings", "speaker_token_mask"):
                model_kwargs.pop(key, None)
        else:
            # without a cache every step re-embeds the prompt: the speaker token mask grows over the generated tokens
            if (speaker_token_mask := model_kwargs.get("speaker_token_mask")) is not None:
                model_kwargs["speaker_token_mask"] = nn.functional.pad(speaker_token_mask, (0, num_new_tokens))
        return model_kwargs

    def prepare_inputs_for_generation(
        self,
        input_ids: torch.LongTensor,
        audio_input_ids: torch.LongTensor | None = None,
        audio_input_ids_mask: torch.BoolTensor | None = None,
        next_sequence_length: int | None = None,
        is_first_iteration: bool | None = False,
        **kwargs,
    ):
        model_inputs = super().prepare_inputs_for_generation(
            input_ids, next_sequence_length=next_sequence_length, is_first_iteration=is_first_iteration, **kwargs
        )
        if audio_input_ids is not None and next_sequence_length is not None:
            # only the last tokens are run (the others are in the cache): their frames are the last ones
            audio_input_ids = audio_input_ids[:, -next_sequence_length:].clone(memory_format=torch.contiguous_format)
            if is_first_iteration:
                num_frames = (input_ids[:, -next_sequence_length:] == self.config.audio_token_id).sum(-1)
                frames_left = torch.arange(audio_input_ids.shape[1] - 1, -1, -1, device=audio_input_ids.device)
                audio_input_ids_mask = frames_left < num_frames[:, None]
            else:
                # generation steps: every new token is an audio token
                audio_input_ids_mask = None
        model_inputs["audio_input_ids"] = audio_input_ids
        model_inputs["audio_input_ids_mask"] = audio_input_ids_mask
        return model_inputs

    def _get_next_audio_frame_scores(
        self,
        input_ids: torch.LongTensor,
        next_token_logits: torch.FloatTensor,
        logits_processor: LogitsProcessorList,
        model_kwargs: dict,
    ) -> torch.FloatTensor:
        # with speaker guidance, the batch holds the prompts then their unconditional prompts: the guidance processor
        # combines the two halves, the processors after it see the prompts
        batch_size = input_ids.shape[0]
        if any(isinstance(processor, ClassifierFreeGuidanceLogitsProcessor) for processor in logits_processor):
            batch_size = batch_size // 2
        return logits_processor(
            input_ids[:batch_size],
            next_token_logits.flatten(1),
            audio_input_ids=model_kwargs["audio_input_ids"][:batch_size],
        )

    def _append_next_audio_frames(
        self,
        input_ids: torch.LongTensor,
        next_audio_frames: torch.LongTensor,
        unfinished_sequences: torch.LongTensor,
        model_kwargs: dict,
        has_eos_stopping_criteria: bool,
    ) -> torch.LongTensor:
        full_batch_size, batch_size = input_ids.shape[0], next_audio_frames.shape[0]
        # finished items continue with all-padding frames
        next_audio_frames = next_audio_frames.masked_fill(
            ~unfinished_sequences[:batch_size, None].bool(), self.config.audio_stream_bos_id
        )
        # the unconditional prompts get the frames of their prompts
        next_audio_frames = next_audio_frames.repeat(full_batch_size // batch_size, 1)
        audio_input_ids = model_kwargs["audio_input_ids"]
        model_kwargs["audio_input_ids"] = torch.cat(
            [audio_input_ids, next_audio_frames[:, None].to(audio_input_ids.device)], dim=1
        )
        model_kwargs["audio_input_ids_mask"] = nn.functional.pad(
            model_kwargs["audio_input_ids_mask"], (0, 1), value=True
        )
        # every generated frame comes with its audio token
        return input_ids.new_full((full_batch_size,), self.config.audio_token_id)

    def _sample(
        self,
        input_ids: torch.LongTensor,
        logits_processor: LogitsProcessorList,
        stopping_criteria: StoppingCriteriaList,
        generation_config: GenerationConfig,
        **model_kwargs,
    ) -> HiggsAudioV2GenerationOutput | torch.LongTensor:
        outputs = super()._sample(input_ids, logits_processor, stopping_criteria, generation_config, **model_kwargs)
        if not self._uses_speaker_guidance(generation_config):
            return outputs
        # with speaker guidance, the second half of the batch is the unconditional prompts
        batch_size = input_ids.shape[0] // 2
        if not generation_config.return_dict_in_generate:
            return outputs[:batch_size]
        outputs.sequences = outputs.sequences[:batch_size]
        outputs.audio_sequences = outputs.audio_sequences[:batch_size]
        return outputs
