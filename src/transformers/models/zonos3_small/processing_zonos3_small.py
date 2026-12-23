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

import bisect
import re
from itertools import islice
from pathlib import Path

from ...audio_utils import (
    AudioInput,
    make_audio_chat_template_content,
    make_list_of_audio,
    make_list_of_audio_chat_template,
)
from ...feature_extraction_utils import BatchFeature
from ...processing_utils import _UNMARKED, ProcessingKwargs, ProcessorMixin, Unpack
from ...tokenization_utils_base import TextInput
from ...utils import auto_docstring, is_soundfile_available, is_torch_available, requires_backends
from ...utils.import_utils import requires


if is_soundfile_available():
    import soundfile as sf

if is_torch_available():
    import torch
    from torch.nn.utils.rnn import pad_sequence


SURFACE_PATTERN = re.compile(
    r"\[(?P<backchannel>backchannel:)?speaker[: ](?P<speaker>\d{1,2})\]|\[pause:(?P<pause>\d+(?:\.\d+)?)s?\]"
)


class Zonos3SmallProcessorKwargs(ProcessingKwargs, total=False):
    """
    audio_codes (`list[torch.Tensor]`, *optional*):
        Codes `(num_frames, num_codebooks)` of the assistant audio spans, one per audio token of the prompts: laid out
        as delayed frames in `audio_input_ids` and closed by an end-of-audio frame, unless the span ends the prompt
        (generation then continues it).
    output_labels (`bool`, *optional*):
        Whether to return `labels` (text) and `audio_labels` (delayed codes) for the positions after the last
        `⟨assistant⟩` of each prompt.
    """

    audio_codes: list | None
    output_labels: bool | None


@requires(backends=("torch",))
@auto_docstring
class Zonos3SmallProcessor(ProcessorMixin):
    text_kwargs = {"padding": True, "padding_side": "left", "add_special_tokens": False, "return_tensors": "pt"}
    valid_processor_kwargs = Zonos3SmallProcessorKwargs

    def __init__(
        self,
        tokenizer,
        feature_extractor,
        audio_tokenizer=None,
        chat_template=None,
        num_codebooks: int = 10,
        audio_stream_eos_id: int = 4096,
        audio_stream_bos_id: int = 4097,
        audio_latents_stride: int = 8,
        tts_audio_latents_stride: int = 2,
        audio_token: str = "<|zonos_text_pad|>",
        context_audio_token: str = "⟨context_audio⟩",
        num_speakers: int = 16,
        pause_edges: list[float] = (0.35, 0.5, 0.65, 0.85, 1.15, 1.5, 2.0, 2.8, 3.7, 5.0),
    ):
        r"""
        feature_extractor ([`ZacFeatureExtractor`]):
            Prepares the audio the model listens to for the audio tokenizer.
        audio_tokenizer ([`ZacModel`], *optional*):
            The ZAC-1 codec: it encodes the audio the model listens to into the latents of `audio_latents` and decodes
            the generated codes into audio.
        num_codebooks (`int`, *optional*, defaults to 10):
            The number of codebooks of each audio frame (the model config's `num_codebooks`).
        audio_stream_eos_id (`int`, *optional*, defaults to 4096):
            The end-of-audio id of the audio codebooks (the model config's `audio_stream_eos_id`).
        audio_stream_bos_id (`int`, *optional*, defaults to 4097):
            The id of the audio codebooks that fills the delay pattern before the first code of a codebook; also
            their padding id (the model config's `audio_stream_bos_id`).
        audio_latents_stride (`int`, *optional*, defaults to 8):
            Number of latent frames per context-audio token of the audio the model listens to (at most the model
            config's `audio_latents_per_token`).
        tts_audio_latents_stride (`int`, *optional*, defaults to 2):
            Number of latent frames per context-audio token of audio in a system turn (a voice reference).
        audio_token (`str`, *optional*, defaults to `"<|zonos_text_pad|>"`):
            The audio token, one per frame of `audio_input_ids` (the model config's `audio_token_id`). In a prompt of
            the chat template it is a placeholder: one assistant audio span, of the next entry of `audio_codes`.
        context_audio_token (`str`, *optional*, defaults to `"⟨context_audio⟩"`):
            The context-audio token (the model config's `context_audio_token_id`). In a prompt of the chat template it
            is a placeholder: one clip of `audio`, the audio the model listens to.
        num_speakers (`int`, *optional*, defaults to 16):
            The number of speaker labels: `[speaker:k]` and `[backchannel:speaker:k]` have a control token for `k` from
            1 to `num_speakers` and stay text otherwise.
        pause_edges (`list[float]`, *optional*, defaults to `[0.35, 0.5, 0.65, 0.85, 1.15, 1.5, 2.0, 2.8, 3.7, 5.0]`):
            The bucket edges, in seconds, of the pause controls: `[pause:<seconds>]` takes the control `⟨pause:k⟩` of
            the `k`-th edge it reaches and stays text under the first one.
        """
        self.audio_token = tokenizer.audio_token if hasattr(tokenizer, "audio_token") else audio_token
        self.context_audio_token = context_audio_token
        self.audio_token_id = tokenizer.convert_tokens_to_ids(self.audio_token)
        self.context_audio_token_id = tokenizer.convert_tokens_to_ids(self.context_audio_token)
        self.num_codebooks = num_codebooks
        self.audio_stream_eos_id = audio_stream_eos_id
        self.audio_stream_bos_id = audio_stream_bos_id
        self.audio_latents_stride = audio_latents_stride
        self.tts_audio_latents_stride = tts_audio_latents_stride
        self.num_speakers = num_speakers
        self.pause_edges = list(pause_edges)
        super().__init__(tokenizer, feature_extractor, audio_tokenizer=audio_tokenizer, chat_template=chat_template)

    @property
    def model_input_names(self):
        return [
            "input_ids",
            "attention_mask",
            "audio_input_ids",
            "audio_input_ids_mask",
            "audio_latents",
            "audio_latents_mask",
            "audio_latents_stride",
            "labels",
            "audio_labels",
        ]

    def _surface_token(self, match: re.Match) -> str:
        """
        The control token of a speaker label or pause mark; pauses under the first edge of `pause_edges` and speakers
        outside 1 to `num_speakers` stay text.
        """
        if match["pause"] is not None:
            bucket = bisect.bisect_right(self.pause_edges, float(match["pause"]) + 1e-9)
            return f"⟨pause:{bucket}⟩" if bucket else match[0]
        speaker = int(match["speaker"])
        if not 1 <= speaker <= self.num_speakers:
            return match[0]
        return f"⟨{'backchannel' if match['backchannel'] else 'speaker'}:{speaker}⟩"

    def build_delay_pattern(self, codes: "torch.Tensor", length: int | None = None) -> "torch.Tensor":
        """
        Lays out `codes` `(num_frames, num_codebooks)` as delayed frames: codebook `j` starts `j` frames late and the
        free slots hold `audio_stream_bos_id` (`B`). Three frames `a`, `b`, `c` of three codebooks give:

        ```
        a0  B   B
        b0  a1  B
        c0  b1  a2
        B   c1  b2
        B   B   c2
        ```

        `length` (defaults to `num_frames + num_codebooks - 1`, all of them) keeps the first `length` delayed frames.
        """
        num_frames, num_codebooks = codes.shape
        if length is None:
            length = num_frames + num_codebooks - 1
        if num_frames == 0:
            return torch.full((length, num_codebooks), self.audio_stream_bos_id, dtype=torch.long, device=codes.device)
        frame_idx = torch.arange(length, device=codes.device)[:, None] - torch.arange(
            num_codebooks, device=codes.device
        )
        valid = (frame_idx >= 0) & (frame_idx < num_frames)
        rows = codes.long().gather(0, frame_idx.clamp(0, num_frames - 1))
        return rows.masked_fill(~valid, self.audio_stream_bos_id)

    def revert_delay_pattern(self, audio_input_ids: "torch.Tensor") -> "torch.Tensor":
        """
        Inverse of [`~Zonos3SmallProcessor.build_delay_pattern`]: codebook `j` is read from the `j`-th delayed frame on.
        `(..., num_delayed_frames, num_codebooks)` -> `(..., num_delayed_frames - num_codebooks + 1, num_codebooks)`.
        """
        num_frames = max(audio_input_ids.shape[-2] - self.num_codebooks + 1, 0)
        codebooks = [audio_input_ids[..., idx : idx + num_frames, idx] for idx in range(self.num_codebooks)]
        return torch.stack(codebooks, dim=-1)

    def _process_audio(self, audio: AudioInput, **kwargs) -> list["torch.Tensor"]:
        """
        The codec latents `(num_frames, latent_size)` of each clip: the audio tokenizer's codes, then the quantizer's
        latents of those codes (the original's dequantizer).
        """
        audio_tokenizer = self.audio_tokenizer
        inputs = self.feature_extractor(audio, **{**kwargs, "return_tensors": "pt"})
        inputs = inputs.to(audio_tokenizer.device, dtype=audio_tokenizer.dtype)
        with torch.no_grad():
            encoded = audio_tokenizer.encode(**inputs)
            # one clip at a time: dequantizing at the padded length moves the latents by float32 rounding
            return [
                audio_tokenizer.quantizer.decode(codes[None, :, mask.bool()])[0].T.float().cpu()
                for codes, mask in zip(encoded.audio_codes, encoded.audio_codes_mask)
            ]

    def _get_context_audio_strides(self, text: list[str]) -> list[int]:
        """
        The stride of each context-audio token of the prompts: a voice reference (in the system turn) or audio the
        model listens to.
        """
        roles = "|".join(re.escape(token) for token in ("⟨system⟩", "⟨user⟩", "⟨assistant⟩"))
        pattern = re.compile(f"{_UNMARKED}({roles}|{re.escape(self.context_audio_token)})")
        strides = []
        for prompt in text:
            in_system = False
            for match in pattern.finditer(prompt):
                if match[0] == self.context_audio_token:
                    strides.append(self.tts_audio_latents_stride if in_system else self.audio_latents_stride)
                else:
                    in_system = match[0] == "⟨system⟩"
        return strides

    def validate_inputs(
        self,
        text: list[str] | None = None,
        audio: AudioInput | None = None,
        **kwargs: Unpack[Zonos3SmallProcessorKwargs],
    ):
        for token, inputs, name in (
            (self.context_audio_token, audio, "audio clips"),
            (self.audio_token, kwargs.get("audio_codes"), "`audio_codes`"),
        ):
            num_inputs = len(inputs) if inputs is not None else 0
            num_tokens = sum(len(re.findall(_UNMARKED + re.escape(token), prompt)) for prompt in text)
            if num_inputs != num_tokens:
                raise ValueError(
                    f"The total number of {token} tokens in the prompts should be the same as the number of {name} "
                    f"passed. Found {num_tokens} {token} tokens and {num_inputs} {name}."
                )

    @auto_docstring
    def __call__(
        self,
        text: TextInput | list[TextInput] | None = None,
        audio: AudioInput | None = None,
        **kwargs: Unpack[Zonos3SmallProcessorKwargs],
    ) -> BatchFeature:
        r"""
        text (`str` or `list[str]`):
            The prompts, one per item, as [`~ProcessorMixin.apply_chat_template`] renders them. Each `⟨context_audio⟩`
            takes the next clip of `audio`, each audio token (`<|zonos_text_pad|>`) the next entry of `audio_codes`, in
            order across the batch. `[speaker:k]`, `[backchannel:speaker:k]` and `[pause:<seconds>]` become their
            control tokens, except in raw documents (texts starting with the BOS token).
        audio (`np.ndarray`, `torch.Tensor`, or a list of them, *optional*):
            The audio the model listens to (voice references, audio to transcribe or describe), at the feature
            extractor's sampling rate: encoded into `audio_latents` with the audio tokenizer.

        Returns:
            [`BatchFeature`] with `input_ids`, `attention_mask`, `audio_input_ids` and `audio_input_ids_mask` (left
            padded); `audio_latents`, `audio_latents_mask` (right padded) and `audio_latents_stride` when there is
            audio to listen to; `labels` and `audio_labels` with `output_labels=True`.
        """
        _, text, _, audio = self.prepare_inputs_layout(text=text, audio=audio, **kwargs)
        self.validate_inputs(text=text, audio=audio, **kwargs)

        output_kwargs = self._merge_kwargs(tokenizer_init_kwargs=self.tokenizer.init_kwargs, **kwargs)
        text_kwargs = output_kwargs["text_kwargs"]
        audio_kwargs = output_kwargs["audio_kwargs"]
        if text_kwargs["return_tensors"] != "pt":
            raise ValueError(f"{self.__class__.__name__} only supports `return_tensors='pt'`.")

        # speaker labels and pause marks become their control tokens, except in raw documents
        bos_token = self.tokenizer.bos_token
        text = [
            prompt if prompt.startswith(bos_token) else SURFACE_PATTERN.sub(self._surface_token, prompt)
            for prompt in text
        ]

        # encode the clips into codec latents
        audio_latents = self._process_audio(audio, **audio_kwargs) if audio is not None else []

        # expand the context-audio tokens: one per `stride` latent frames of the clip
        strides = self._get_context_audio_strides(text)
        context_replacements = iter(
            self.context_audio_token * -(-len(latents) // stride) for latents, stride in zip(audio_latents, strides)
        )
        context_pattern = _UNMARKED + re.escape(self.context_audio_token)
        text = [re.sub(context_pattern, lambda _: next(context_replacements), prompt) for prompt in text]

        # expand the audio tokens: one per delayed frame of the span, closed by an end-of-audio frame unless the span
        # ends the prompt (generation continues it)
        audio_codes = iter(output_kwargs.get("audio_codes") or [])
        num_spans = [len(re.findall(_UNMARKED + re.escape(self.audio_token), prompt)) for prompt in text]
        audio_frames = []
        for prompt, num in zip(text, num_spans):
            for idx in range(num):
                codes = torch.as_tensor(next(audio_codes), dtype=torch.long).cpu()
                if idx == num - 1 and prompt.endswith(self.audio_token):
                    audio_frames.append(self.build_delay_pattern(codes, len(codes)))
                else:
                    end_of_audio = codes.new_full((1, self.num_codebooks), self.audio_stream_eos_id)
                    audio_frames.append(self.build_delay_pattern(torch.cat([codes, end_of_audio])))
        audio_replacements = [self.audio_token * len(frames) for frames in audio_frames]
        text, _ = self.get_text_with_replacements(text, audio_replacements=audio_replacements)

        # tokenize text
        data = self.tokenizer(text, **text_kwargs)
        self._check_special_mm_tokens(text, data, modalities=["audio"])

        # pad and stack
        audio_frames = iter(audio_frames)
        no_frames = torch.zeros((0, self.num_codebooks), dtype=torch.long)
        audio_input_ids = [torch.cat([no_frames, *islice(audio_frames, num)]) for num in num_spans]
        audio_input_ids_mask = [torch.ones(len(frames), dtype=torch.bool) for frames in audio_input_ids]
        data["audio_input_ids"] = pad_sequence(
            audio_input_ids, batch_first=True, padding_value=self.audio_stream_bos_id, padding_side="left"
        )
        data["audio_input_ids_mask"] = pad_sequence(audio_input_ids_mask, batch_first=True, padding_side="left")
        if audio_latents:
            data["audio_latents"] = pad_sequence(audio_latents, batch_first=True)
            data["audio_latents_mask"] = pad_sequence(
                [torch.ones(len(latents), dtype=torch.bool) for latents in audio_latents], batch_first=True
            )
            data["audio_latents_stride"] = torch.tensor(strides)

        if output_kwargs.get("output_labels"):
            # the positions after the last `⟨assistant⟩` are supervised: text tokens in `labels`, the delayed frames of
            # the audio tokens in `audio_labels`
            input_ids = data["input_ids"]
            is_assistant = input_ids == self.tokenizer.convert_tokens_to_ids("⟨assistant⟩")
            num_assistant = is_assistant.sum(-1, keepdim=True)
            supervised = (is_assistant.cumsum(-1) == num_assistant) & ~is_assistant & (num_assistant > 0)
            is_audio = input_ids == self.audio_token_id
            is_text = ~is_audio & (input_ids != self.context_audio_token_id) & data["attention_mask"].bool()
            data["labels"] = input_ids.masked_fill(~(supervised & is_text), -100)
            audio_labels = torch.full((*input_ids.shape, self.num_codebooks), -100, dtype=torch.long)
            audio_labels[is_audio] = data["audio_input_ids"][data["audio_input_ids_mask"]]
            audio_labels = audio_labels.masked_fill(audio_labels == self.audio_stream_bos_id, -100)
            data["audio_labels"] = audio_labels.masked_fill(~(supervised & is_audio)[..., None], -100)

        return BatchFeature(data, tensor_type="pt")

    def apply_transcription_request(
        self,
        audio: AudioInput,
        prompt: str | list[str | None] | None = None,
        pauses: bool = False,
        **kwargs,
    ) -> BatchFeature:
        r"""
        Prepares ASR prompts `⟨system⟩⟨asr⟩ [⟨pauses⟩] [instruction] ⟨user⟩⟨audio⟩ audio ⟨assistant⟩`, one per clip.

        Args:
            audio (`str`, `np.ndarray`, `torch.Tensor`, or a list of them):
                The audio to transcribe; strings are local paths or URLs.
            prompt (`str` or `list[str | None]`, *optional*):
                The system instruction, e.g. `"Label each speaker turn as [speaker:k]."` or
                `"Translate the speech into French."`; a list holds one per clip.
            pauses (`bool`, *optional*, defaults to `False`):
                Ask for `[pause:<seconds>]` marks in the transcript.
            **kwargs:
                Passed to [`~ProcessorMixin.apply_chat_template`].

        A transcript prefix is an assistant prefill: use `apply_chat_template(..., continue_final_message=True)`.
        """
        clips = [
            clip.detach().cpu().numpy() if isinstance(clip, torch.Tensor) else clip
            for clip in make_list_of_audio_chat_template(audio)
        ]
        prompts = [prompt] * len(clips) if prompt is None or isinstance(prompt, str) else list(prompt)
        if len(prompts) != len(clips):
            raise ValueError(f"Got {len(prompts)} prompts for {len(clips)} clips: pass one prompt per clip.")
        conversations = [
            ([{"role": "system", "content": [{"type": "text", "text": text}]}] if text else [])
            + [{"role": "user", "content": [make_audio_chat_template_content(clip)]}]
            for text, clip in zip(prompts, clips)
        ]
        return self.apply_chat_template(
            conversations,
            task="asr",
            pauses=pauses,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            **kwargs,
        )

    def _multimodal_inputs_from_conversations(self, conversations, audio_loading_params, load_audio_from_video=False):
        """Also collects the `audio_codes` of assistant audio blocks, in conversation order across the batch."""
        images, videos, audio, inputs = super()._multimodal_inputs_from_conversations(
            conversations, audio_loading_params, load_audio_from_video
        )
        codes = [
            block["audio_codes"]
            for conversation in conversations
            for message in conversation
            if isinstance(message.get("content"), list)
            for block in message["content"]
            if block["type"] == "audio" and "audio_codes" in block
        ]
        if codes:
            inputs = {**inputs, "audio_codes": codes}
        return images, videos, audio, inputs

    def decode(
        self, audio_input_ids: "torch.Tensor", input_ids: "torch.Tensor"
    ) -> "torch.Tensor | list[torch.Tensor]":
        r"""
        Decodes the audio `generate` returns into waveforms: the delayed frames of the audio tokens that end each
        sequence (the generated audio span) up to the end-of-audio, through the audio tokenizer, in one batch.

        Args:
            audio_input_ids (`torch.Tensor` of shape `(batch_size, num_audio_frames, num_codebooks)` or `(num_audio_frames, num_codebooks)`):
                The audio frames `generate` returns (`audio_sequences`, the prompt's then the generated ones), or one
                item's.
            input_ids (`torch.Tensor` of shape `(batch_size, sequence_length)` or `(sequence_length,)`):
                The tokens `generate` returns (`sequences`, the prompt's then the generated ones).

        Returns:
            `list[torch.Tensor]`: One float32 waveform per item in `[-1, 1]`, at the audio tokenizer's sampling rate
            and on its device (empty when nothing precedes the end-of-audio), or the waveform alone for one item's
            frames.
        """
        audio_tokenizer = self.audio_tokenizer
        is_single = audio_input_ids.ndim == 2
        if is_single:
            audio_input_ids, input_ids = audio_input_ids[None], input_ids[None]
        audio_input_ids = audio_input_ids.long().to(audio_tokenizer.device)
        input_ids = input_ids.to(audio_tokenizer.device)
        batch_size, num_audio_frames, _ = audio_input_ids.shape

        # the generated span is the run of audio tokens that ends each sequence, whose frames end `audio_input_ids`:
        # shift each item's span to the start
        num_span_frames = (input_ids == self.audio_token_id).flip(-1).cumprod(-1).sum(-1)
        frame_idx = torch.arange(num_audio_frames, device=audio_input_ids.device)
        is_span = frame_idx < num_span_frames[:, None]
        span_idx = (num_audio_frames - num_span_frames[:, None] + frame_idx).clamp(max=num_audio_frames - 1)
        audio_input_ids = audio_input_ids.gather(1, span_idx[..., None].expand_as(audio_input_ids))
        audio_input_ids = audio_input_ids.masked_fill(~is_span[..., None], self.audio_stream_bos_id)
        audio_codes = self.revert_delay_pattern(audio_input_ids)

        # an end-of-audio in codebook `j` of delayed frame `i` ends the audio at frame `i - j`
        delayed_idx = (frame_idx[:, None] - torch.arange(self.num_codebooks, device=frame_idx.device)).clamp(min=0)
        is_eos = audio_input_ids == self.audio_stream_eos_id
        end = torch.where(is_eos, delayed_idx, audio_codes.shape[1]).flatten(1).amin(-1)
        num_frames = torch.minimum(end, (num_span_frames - self.num_codebooks + 1).clamp(min=0))

        # decode
        audio_codes = audio_codes[:, : num_frames.max()]
        audio_codes_mask = torch.arange(audio_codes.shape[1], device=audio_codes.device) < num_frames[:, None]
        if not audio_codes_mask.any():
            waveforms = [torch.zeros(0, device=audio_tokenizer.device) for _ in range(batch_size)]
            return waveforms[0] if is_single else waveforms
        audio_codes = audio_codes.masked_fill(~audio_codes_mask[..., None], 0).transpose(1, 2)
        with torch.no_grad():
            decoded = audio_tokenizer.decode(audio_codes, audio_codes_mask=audio_codes_mask)

        # cut each waveform to its frames; the codec can overshoot full scale: the waveform is clipped to [-1, 1]
        waveforms = [
            audio.reshape(-1)[mask.reshape(-1).bool()].float().clamp(-1.0, 1.0)
            for audio, mask in zip(decoded.audio_values, decoded.audio_values_mask)
        ]
        return waveforms[0] if is_single else waveforms

    def decode_text(self, token_ids) -> str | list[str]:
        r"""
        Decodes text ids into the text ZONOS3-Small reads back: speaker, backchannel and pause controls become
        `[speaker:k]`, `[backchannel:speaker:k]` and `[pause:<seconds>]`; every other control, the special tokens and
        the audio token are dropped. One-dimensional ids give a string, two-dimensional ids a list of strings.
        """
        token_ids = torch.as_tensor(token_ids)
        if token_ids.ndim == 2:
            return [self.decode_text(row) for row in token_ids]
        speakers = range(1, self.num_speakers + 1)
        surfaces = {f"⟨speaker:{k}⟩": f"[speaker:{k}]" for k in speakers}
        surfaces |= {f"⟨backchannel:{k}⟩": f"[backchannel:speaker:{k}]" for k in speakers}
        surfaces |= {f"⟨pause:{k}⟩": f"[pause:{edge:g}]" for k, edge in enumerate(self.pause_edges, 1)}
        # the controls are the ids from `⟨system⟩` on; the tokenizer drops the special tokens of a run of text ids
        first_control_id = self.tokenizer.convert_tokens_to_ids("⟨system⟩")
        pieces, run = [], []
        for token in token_ids.tolist():
            if token < first_control_id:
                run.append(token)
                continue
            if run:
                pieces.append(self.tokenizer.decode(run, skip_special_tokens=True))
                run = []
            pieces.append(surfaces.get(self.tokenizer.convert_ids_to_tokens(token), ""))
        if run:
            pieces.append(self.tokenizer.decode(run, skip_special_tokens=True))
        return "".join(pieces)

    def save_audio(
        self,
        audio: AudioInput,
        saving_path: str | Path | list[str | Path],
        sampling_rate: int | None = None,
    ):
        r"""
        Writes the decoded waveform(s) to WAV file(s).

        Args:
            audio (`torch.Tensor`, `np.ndarray` or a list of them):
                The waveform(s), as returned by [`~Zonos3SmallProcessor.decode`].
            saving_path (`str`, `Path` or a list of them):
                One path per waveform.
            sampling_rate (`int`, *optional*):
                Sampling rate of the waveforms, the audio tokenizer's by default.
        """
        sampling_rate = self.audio_tokenizer.config.sampling_rate if sampling_rate is None else sampling_rate
        requires_backends(self, ["soundfile"])
        audio = make_list_of_audio(audio)
        saving_path = [saving_path] if isinstance(saving_path, (str, Path)) else saving_path
        if len(audio) != len(saving_path):
            raise ValueError("The number of audio and saving paths must be the same.")
        for audio_value, path in zip(audio, saving_path):
            if isinstance(audio_value, torch.Tensor):
                audio_value = audio_value.cpu().float().numpy()
            sf.write(path, audio_value, sampling_rate)


__all__ = ["Zonos3SmallProcessor"]
