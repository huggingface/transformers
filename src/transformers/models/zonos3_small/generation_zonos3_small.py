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

import torch

from ...generation import GenerationConfig, GenerationMixin, LogitsProcessorList, StoppingCriteriaList
from ...generation.logits_process import (
    LOGITS_PROCESSOR_INPUTS_DOCSTRING,
    InfNanRemoveLogitsProcessor,
    LogitsProcessor,
    MinPLogitsWarper,
    SuppressTokensLogitsProcessor,
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
)
from ...generation.stopping_criteria import StoppingCriteria
from ...utils import add_start_docstrings
from ..zonos3_mini.generation_zonos3_mini import Zonos3MiniDelayPatternLogitsProcessor, Zonos3MiniGenerationMixin


class Zonos3SmallDelayPatternLogitsProcessor(LogitsProcessor):
    r"""
    [`LogitsProcessor`] enforcing the ZONOS3-Small audio vocabulary and delay layout on the next frame. Codebook `j` of
    the `f`-th frame of an audio span holds the code of frame `f - j`:

    - the padding id and the ids past the codebook other than end-of-audio are never sampled;
    - only the first codebook ends the span; codebook `j` takes end-of-audio `j` frames later, and padding after it;
    - codebook `j` is padding in the first `j` frames of the span. A prompt that ends inside a span (its last tokens are
      audio tokens) continues it.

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
            The id of the audio codebooks that fills the delay pattern; also their padding id.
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
        self.num_codebooks = num_codebooks
        self.codebook_size = codebook_size
        self.audio_stream_eos_id = audio_stream_eos_id
        self.audio_stream_bos_id = audio_stream_bos_id
        self.audio_token_id = audio_token_id
        # built on the first call, on the scores' device
        self.invalid = None
        self.only_pad = None
        self.only_eos = None
        self.span_start = None

    def _init_masks(self, input_ids: torch.LongTensor, scores: torch.FloatTensor):
        """
        The ids never sampled per codebook, the rows that only allow padding or end-of-audio, and the number of span
        frames in the prompt (its trailing audio tokens).
        """
        vocab_size = scores.shape[-1]
        token_ids = torch.arange(vocab_size, device=scores.device)
        self.invalid = (token_ids == self.audio_stream_bos_id) | (
            (token_ids >= self.codebook_size) & (token_ids != self.audio_stream_eos_id)
        )
        self.invalid = self.invalid.repeat(self.num_codebooks, 1)
        self.invalid[1:, self.audio_stream_eos_id] = True
        self.only_pad = torch.full((vocab_size,), -float("inf"), dtype=scores.dtype, device=scores.device)
        self.only_pad[self.audio_stream_bos_id] = 0.0
        self.only_eos = torch.full((vocab_size,), -float("inf"), dtype=scores.dtype, device=scores.device)
        self.only_eos[self.audio_stream_eos_id] = 0.0
        is_audio = input_ids[:, : self.prompt_length] == self.audio_token_id
        self.span_start = is_audio.flip(1).long().cumprod(1).sum(1).to(scores.device)

    @add_start_docstrings(LOGITS_PROCESSOR_INPUTS_DOCSTRING)
    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor, audio_input_ids: torch.LongTensor
    ) -> torch.FloatTensor:
        batch_size = input_ids.shape[0]
        scores = scores.reshape(batch_size, self.num_codebooks, -1)
        vocab_size = scores.shape[-1]
        if self.span_start is None:
            self._init_masks(input_ids, scores)
        scores = scores.masked_fill(self.invalid, -float("inf"))

        num_generated = input_ids.shape[1] - self.prompt_length
        generated = audio_input_ids[:, audio_input_ids.shape[1] - num_generated :, 0].to(scores.device)
        # the span frame each codebook codes next, and the frame where the first codebook drew end-of-audio
        frame = self.span_start[:, None] + num_generated - torch.arange(self.num_codebooks, device=scores.device)
        frames_before_end = (generated != self.audio_stream_eos_id).long().cumprod(-1).sum(-1)
        end_frame = torch.where(
            frames_before_end < num_generated, self.span_start + frames_before_end, torch.iinfo(torch.long).max
        )
        scores = torch.where(((frame < 0) | (frame > end_frame[:, None]))[..., None], self.only_pad, scores)
        scores = torch.where((frame == end_frame[:, None])[..., None], self.only_eos, scores)
        return scores.view(-1, vocab_size)


class Zonos3SmallEndOfAudioCriteria(StoppingCriteria):
    r"""
    [`StoppingCriteria`] ending an item on the frame whose last codebook holds end-of-audio: with the delay pattern, it
    is the last codebook to end, `num_codebooks - 1` frames after the first.

    Args:
        audio_stream_eos_id (`int`):
            The end-of-audio id.
    """

    def __init__(self, audio_stream_eos_id: int):
        self.audio_stream_eos_id = audio_stream_eos_id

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
        return audio_input_ids[:, -1, -1] == self.audio_stream_eos_id


class Zonos3SmallGenerationMixin(Zonos3MiniGenerationMixin):
    r"""
    Generation of ZONOS3-Small. The prompt's last token decides what is generated:

    - `⟨audio⟩` (`config.audio_start_token_id`) or an audio token (the prompt ends inside an audio span): audio frames,
      with the ZONOS3-Mini loop (Higgs Audio V2's): every step samples one code per codebook from `audio_logits` and
      appends an audio token to `input_ids` and the frame to `audio_input_ids`; an item ends on the frame whose last
      codebook holds end-of-audio. `generate` returns `sequences` and `audio_sequences`, which
      [`Zonos3SmallProcessor.decode`] turns into waveforms.
    - any other token: text, with the library's text loop on `logits` (`streamer=` works); `generate` returns the text
      ids.

    A batch must not mix the two. `generation_config.json` holds the release's audio sampling settings (temperature
    1.2, top-k 240, top-p 0.8): pass `do_sample=False` for text tasks (transcription, captioning, chat). The
    `repetition_window` and `repetition_codebooks` fields are ZONOS3-Mini's (see [`Zonos3MiniGenerationMixin`]).
    """

    # `suppress_tokens` (the context-audio placeholder, a text id) is a no-op on audio scores
    _supported_logits_processor_types = (
        TemperatureLogitsWarper,
        TopKLogitsWarper,
        TopPLogitsWarper,
        MinPLogitsWarper,
        InfNanRemoveLogitsProcessor,
        SuppressTokensLogitsProcessor,
    )

    def _prepare_generation_config(self, generation_config: GenerationConfig | None, **kwargs):
        generation_config, model_kwargs = super()._prepare_generation_config(generation_config, **kwargs)
        # ZONOS3-Mini's speaker guidance runs each prompt without its voice and conditions, which ZONOS3-Small has not
        if model_kwargs["use_speaker_guidance"]:
            raise ValueError("ZONOS3-Small has no speaker guidance: `guidance_scale` must be 1 or None.")
        return generation_config, model_kwargs

    def _generates_audio(self, input_ids: torch.LongTensor) -> bool:
        last_token = input_ids[:, -1]
        ends_in_audio = (last_token == self.config.audio_start_token_id) | (last_token == self.config.audio_token_id)
        if ends_in_audio.any() and not ends_in_audio.all():
            raise ValueError("A batch must not mix prompts that end in audio with text prompts.")
        return bool(ends_in_audio.all())

    def _get_logits_processor(
        self,
        generation_config: GenerationConfig,
        input_ids_seq_length: int | None = None,
        encoder_input_ids: torch.LongTensor | None = None,
        *args,
        **kwargs,
    ) -> LogitsProcessorList:
        if not self._generates_audio(encoder_input_ids):
            return GenerationMixin._get_logits_processor(
                self, generation_config, input_ids_seq_length, encoder_input_ids, *args, **kwargs
            )
        processors = super()._get_logits_processor(
            generation_config, input_ids_seq_length, encoder_input_ids, *args, **kwargs
        )
        config = self.config
        return LogitsProcessorList(
            Zonos3SmallDelayPatternLogitsProcessor(
                prompt_length=input_ids_seq_length,
                num_codebooks=config.num_codebooks,
                codebook_size=config.codebook_size,
                audio_stream_eos_id=config.audio_stream_eos_id,
                audio_stream_bos_id=config.audio_stream_bos_id,
                audio_token_id=config.audio_token_id,
            )
            if isinstance(processor, Zonos3MiniDelayPatternLogitsProcessor)
            else processor
            for processor in processors
        )

    def _get_stopping_criteria(self, *args, **kwargs) -> StoppingCriteriaList:
        # the end-of-text criteria stays: it never fires on audio tokens
        criteria = GenerationMixin._get_stopping_criteria(self, *args, **kwargs)
        criteria.append(Zonos3SmallEndOfAudioCriteria(self.config.audio_stream_eos_id))
        return criteria

    def prepare_inputs_for_generation(
        self,
        *args,
        audio_latents: torch.FloatTensor | None = None,
        audio_latents_mask: torch.BoolTensor | None = None,
        audio_latents_stride: torch.LongTensor | None = None,
        is_first_iteration: bool | None = False,
        **kwargs,
    ):
        model_inputs = super().prepare_inputs_for_generation(*args, is_first_iteration=is_first_iteration, **kwargs)
        if (
            not is_first_iteration
            and kwargs.get("next_sequence_length") is not None
            and model_inputs.get("audio_input_ids") is not None
        ):
            # a cached step of the text loop runs text tokens: only audio tokens take a frame
            model_inputs["audio_input_ids_mask"] = model_inputs["input_ids"] == self.config.audio_token_id
        # the context audio is in the cache after the first step
        if is_first_iteration or not kwargs.get("use_cache", True):
            model_inputs["audio_latents"] = audio_latents
            model_inputs["audio_latents_mask"] = audio_latents_mask
            model_inputs["audio_latents_stride"] = audio_latents_stride
        return model_inputs

    def _get_next_audio_frame_logits(self, outputs) -> torch.FloatTensor:
        return outputs.audio_logits[:, -1]

    def _sample(
        self,
        input_ids: torch.LongTensor,
        logits_processor: LogitsProcessorList,
        stopping_criteria: StoppingCriteriaList,
        generation_config: GenerationConfig,
        **model_kwargs,
    ):
        if self._generates_audio(input_ids):
            return super()._sample(input_ids, logits_processor, stopping_criteria, generation_config, **model_kwargs)
        stopping_criteria = StoppingCriteriaList(
            criterion for criterion in stopping_criteria if not isinstance(criterion, Zonos3SmallEndOfAudioCriteria)
        )
        return GenerationMixin._sample(
            self, input_ids, logits_processor, stopping_criteria, generation_config, **model_kwargs
        )
