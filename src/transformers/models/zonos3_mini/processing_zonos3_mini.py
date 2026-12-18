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
from itertools import islice
from pathlib import Path

from ...audio_utils import AudioInput, make_list_of_audio
from ...feature_extraction_utils import BatchFeature
from ...processing_utils import ProcessingKwargs, ProcessorMixin, Unpack
from ...tokenization_utils_base import TextInput
from ...utils import (
    auto_docstring,
    is_soundfile_available,
    is_torch_available,
    is_zyphra_textnorm_available,
    requires_backends,
)
from ...utils.import_utils import requires


if is_torch_available():
    import torch
    from torch.nn.utils.rnn import pad_sequence

if is_soundfile_available():
    import soundfile as sf

if is_zyphra_textnorm_available():
    import zyphra_textnorm


# the bucket edges of each condition of ZONOS3-Mini
# fmt: off
CONDITION_EDGES = {
    "loudness": (-29.778, -26.947, -25.047, -23.3, -21.743, -20.386, -19.186, -17.851, -15.967),
    "fmax": (8437.5, 10242.2, 11507.8, 13359.4, 15164.1, 15585.9, 15750.0, 17765.6, 19945.3),
    "speaking_rate": (
        6.546, 8.182, 9.273, 10.31, 11.054, 11.667, 12.193, 12.656, 13.083, 13.476,
        13.846, 14.196, 14.53, 14.887, 15.193, 15.517, 15.865, 16.208, 16.579, 16.972,
        17.411, 17.898, 18.434, 19.069, 19.818, 20.816, 22.286, 24.722, 29.25,
    ),
}
# fmt: on


class Zonos3MiniProcessorKwargs(ProcessingKwargs, total=False):
    """
    language (`str`, *optional*):
        Language code of the text (e.g. `"en"`), to normalize it. Required unless `text_normalization=False`.
    text_normalization (`bool`, *optional*, defaults to `True`):
        Whether to write numbers, dates, currencies and units out as words, as the model was trained, with
        `zyphra_textnorm` (`pip install zyphra-textnorm`). Pass `False` for text already in spoken form.
    condition_values (`dict[str, float]` or `list[float]`, *optional*):
        Target loudness (LUFS), fmax (Hz) and speaking rate (UTF-8 bytes per second), bucketed with the checkpoint's
        edges. Conditions that are missing or `None` are unknown.
    speaker_embeddings (`torch.Tensor` of shape `(batch_size, 192)`, *optional*):
        Speaker embeddings, one per item: each takes the place of a speaker token of the prompt.
    speaker_reference_codes (`list[torch.Tensor]`, *optional*):
        Precomputed reference codes, one `(num_frames, num_codebooks)` tensor per item, e.g. the `codes` of a
        `voices/<Name>.safetensors` file of the checkpoint, loaded with `safetensors`.
    """

    language: str | None
    text_normalization: bool
    condition_values: dict | list | None
    speaker_embeddings: object | None
    speaker_reference_codes: list | None


@requires(backends=("torch",))
@auto_docstring
class Zonos3MiniProcessor(ProcessorMixin):
    text_kwargs = {"padding": True, "padding_side": "left", "add_special_tokens": False, "return_tensors": "pt"}
    language = None
    text_normalization = True
    silence_prefill_frames = 3
    valid_processor_kwargs = Zonos3MiniProcessorKwargs

    def __init__(
        self,
        feature_extractor,
        tokenizer,
        codec_feature_extractor,
        audio_tokenizer=None,
        chat_template=None,
        num_codebooks: int = 10,
        audio_stream_eos_id: int = 4096,
        audio_stream_bos_id: int = 4097,
        condition_bucket_counts: list[int] = (10, 10, 30),
        condition_names: list[str] = ("loudness", "fmax", "speaking_rate"),
        condition_edges: dict[str, list[float]] = CONDITION_EDGES,
        silence_frame: list[int] = (1918, 746, 3544, 234, 1267, 2914, 3944, 2849, 326, 1337),
        max_silence_prefill_frames: int = 30,
        reference_max_frames: int = 900,
        overlap_frames: int = 4,
        decode_context_frames: int = 30,
        headroom_db: float = 3.0,
        output_limit_dbfs: float = -1.0,
        audio_token: str = "<|audio|>",
    ):
        r"""
        codec_feature_extractor ([`ZacFeatureExtractor`]):
            Prepares voice clips for the audio tokenizer, which encodes them into reference codes.
        audio_tokenizer ([`ZacModel`], *optional*):
            The ZAC-1 codec: it encodes voice clips into reference codes and decodes the generated codes into audio.
        num_codebooks (`int`, *optional*, defaults to 10):
            The number of codebooks of each audio frame (the model config's `num_codebooks`).
        audio_stream_eos_id (`int`, *optional*, defaults to 4096):
            The end-of-audio id of the audio codebooks (the model config's `audio_stream_eos_id`).
        audio_stream_bos_id (`int`, *optional*, defaults to 4097):
            The id of the audio codebooks that fills the delay pattern before the first code of a codebook; also
            their padding id (the model config's `audio_stream_bos_id`).
        condition_bucket_counts (`list[int]`, *optional*, defaults to `[10, 10, 30]`):
            The number of buckets of each condition (the model config's `condition_bucket_counts`).
        condition_names (`list[str]`, *optional*, defaults to `["loudness", "fmax", "speaking_rate"]`):
            The names of the conditions, in the order of the condition tokens.
        condition_edges (`dict[str, list[float]]`, *optional*, defaults to the edges of ZONOS3-Mini):
            The bucket edges of each condition, to bucket `condition_values`.
        silence_frame (`list[int]`, *optional*, defaults to `[1918, 746, 3544, 234, 1267, 2914, 3944, 2849, 326, 1337]`):
            The codec codes of a silence frame, for the silence prefill.
        max_silence_prefill_frames (`int`, *optional*, defaults to 30):
            The maximum number of silence frames.
        reference_max_frames (`int`, *optional*, defaults to 900):
            Reference codes are cut to this many frames.
        overlap_frames (`int`, *optional*, defaults to 4):
            Number of silence prefill frames decoded before the speech.
        decode_context_frames (`int`, *optional*, defaults to 30):
            The default number of reference frames decoded before the speech when decoding with context.
        headroom_db (`float`, *optional*, defaults to 3.0):
            Attenuation applied to the decoded audio, in dB.
        output_limit_dbfs (`float`, *optional*, defaults to -1.0):
            Knee of the soft limiter applied to the decoded audio, in dBFS.
        audio_token (`str`, *optional*, defaults to `"<|audio|>"`):
            The audio token, one per frame of `audio_input_ids`. In a prompt of the chat template it is a placeholder:
            the voice before the text, the silence the speech continues after it.
        """
        self.audio_token = tokenizer.audio_token if hasattr(tokenizer, "audio_token") else audio_token
        self.condition_names = list(condition_names)
        self.condition_edges = {name: list(edges) for name, edges in condition_edges.items()}
        self.condition_bucket_counts = list(condition_bucket_counts)
        self.silence_frame = list(silence_frame)
        self.max_silence_prefill_frames = max_silence_prefill_frames
        self.num_codebooks = num_codebooks
        self.audio_stream_eos_id = audio_stream_eos_id
        self.audio_stream_bos_id = audio_stream_bos_id
        self.audio_token_id = tokenizer.convert_tokens_to_ids(self.audio_token)
        self.reference_max_frames = reference_max_frames
        self.overlap_frames = overlap_frames
        self.decode_context_frames = decode_context_frames
        self.headroom_db = headroom_db
        self.output_limit_dbfs = output_limit_dbfs
        super().__init__(
            feature_extractor,
            tokenizer,
            codec_feature_extractor,
            audio_tokenizer=audio_tokenizer,
            chat_template=chat_template,
        )

    @property
    def model_input_names(self):
        return [
            "input_ids",
            "attention_mask",
            "audio_input_ids",
            "audio_input_ids_mask",
            "speaker_token_mask",
            "speaker_embeddings",
        ]

    def _get_condition_tokens(self, condition_values: dict | list | None = None) -> dict[str, str]:
        """The token of each condition that is given a value, by the token of its unknown value."""
        if condition_values is None:
            condition_values = {}
        elif not isinstance(condition_values, dict):
            if len(condition_values) != len(self.condition_names):
                raise ValueError(
                    f"condition_values: expected one value per condition, in the order {self.condition_names}."
                )
            condition_values = dict(zip(self.condition_names, condition_values))
        unknown_names = [name for name in condition_values if name not in self.condition_names]
        if unknown_names:
            raise ValueError(f"condition_values: unknown names {unknown_names}; expected {self.condition_names}.")

        condition_tokens = {}
        for name, value in condition_values.items():
            if value is not None:
                bucket = bisect.bisect_right(self.condition_edges[name], float(value))
                condition_tokens[f"<|{name}_unknown|>"] = f"<|{name}_{bucket}|>"
        return condition_tokens

    def _normalize_text(self, text: list[str], language: str | None) -> list[str]:
        """The spoken form of each prompt: numbers, dates, currencies and units written out as words."""
        if language is None:
            raise ValueError(
                "Pass the `language` of the text (e.g. `language='en'`) to normalize it, or `text_normalization=False` "
                "if the text is already in spoken form."
            )
        requires_backends(self, ["zyphra_textnorm"])
        if not zyphra_textnorm.supported(language):
            raise ValueError(
                f"Text normalization does not support the language {language!r}. Supported: "
                f"{', '.join(zyphra_textnorm.LANGUAGES)}. Pass `text_normalization=False` if the text is already in "
                "spoken form."
            )
        return [zyphra_textnorm.normalize(prompt, language) for prompt in text]

    @property
    def _audio_processor(self):
        # the audio of a conversation is the voice clip, which the audio tokenizer encodes into reference codes
        return self.codec_feature_extractor

    def _process_audio(self, audio: AudioInput, **kwargs) -> list["torch.Tensor"]:
        """The reference codes `(num_frames, num_codebooks)` of each voice clip, from the audio tokenizer."""
        audio_tokenizer = self.audio_tokenizer
        inputs = self.codec_feature_extractor(audio, **{**kwargs, "return_tensors": "pt"})
        inputs = inputs.to(audio_tokenizer.device, dtype=audio_tokenizer.dtype)
        with torch.no_grad():
            encoded = audio_tokenizer.encode(**inputs)
        return [codes[:, mask.bool()].T for codes, mask in zip(encoded.audio_codes, encoded.audio_codes_mask)]

    def _get_silence_frames(self, num_frames: int) -> "torch.Tensor":
        """The delayed frames `(num_frames, num_codebooks)` of the silence the prompt ends with."""
        silence = torch.tensor(self.silence_frame, dtype=torch.long).repeat(num_frames, 1)
        return self.build_delay_pattern(silence, num_frames)

    def build_delay_pattern(self, codes: "torch.Tensor", length: int | None = None) -> "torch.Tensor":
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
        num_frames = max(audio_input_ids.shape[-2] - self.num_codebooks + 1, 0)
        codebooks = [audio_input_ids[..., idx : idx + num_frames, idx] for idx in range(self.num_codebooks)]
        return torch.stack(codebooks, dim=-1)

    def validate_inputs(
        self,
        text: list[str] | None = None,
        audio: AudioInput | None = None,
        **kwargs: Unpack[Zonos3MiniProcessorKwargs],
    ):
        voices = [audio, kwargs.get("speaker_reference_codes"), kwargs.get("speaker_embeddings")]
        num_voices = sum(len(voice) for voice in voices if voice is not None)
        num_audio_tokens = sum(prompt.count(self.audio_token) for prompt in text)
        if num_voices != num_audio_tokens:
            raise ValueError(
                f"The total number of {self.audio_token} tokens in the prompts should be the same as the number of voices "
                f"passed. Found {num_audio_tokens} {self.audio_token} tokens and {num_voices} voices."
            )

    @auto_docstring
    def __call__(
        self,
        text: TextInput | list[TextInput] | None = None,
        audio: AudioInput | None = None,
        **kwargs: Unpack[Zonos3MiniProcessorKwargs],
    ) -> BatchFeature:
        r"""
        text (`str` or `list[str]`):
            One prompt per item, as [`~Zonos3MiniProcessor.apply_chat_template`] renders it:
            `[<|audio|>]<|loudness_unknown|><|fmax_unknown|><|speaking_rate_unknown|><|zonos_bos|>{text}<|zonos_eos|>`.
            `<|audio|>` is the voice (optional); the condition tokens are set from `condition_values`.
        audio (`np.ndarray`, `torch.Tensor`, or a list of them, *optional*):
            One voice clip per `<|audio|>`, at the audio tokenizer's sampling rate: the audio tokenizer encodes it into
            reference codes.

        Returns:
            [`BatchFeature`] with `input_ids`, `attention_mask`, `audio_input_ids` and `audio_input_ids_mask`, plus
            `speaker_token_mask` and `speaker_embeddings` when `speaker_embeddings` is passed.
        """
        _, text, _, audio = self.prepare_inputs_layout(text=text, audio=audio, **kwargs)
        self.validate_inputs(text=text, audio=audio, **kwargs)

        output_kwargs = self._merge_kwargs(tokenizer_init_kwargs=self.tokenizer.init_kwargs, **kwargs)
        text_kwargs = output_kwargs["text_kwargs"]
        audio_kwargs = output_kwargs["audio_kwargs"]
        if text_kwargs["return_tensors"] != "pt":
            raise ValueError(f"{self.__class__.__name__} only supports `return_tensors='pt'`.")

        # normalize the text, as the model was trained
        if output_kwargs["text_normalization"]:
            text = self._normalize_text(text, output_kwargs["language"])

        # tokenize the voice clips
        speaker_embeddings = output_kwargs.get("speaker_embeddings")
        reference_codes = output_kwargs.get("speaker_reference_codes") or []
        if audio is not None:
            reference_codes = self._process_audio(audio, **audio_kwargs)

        # a voice is the delayed frames of its reference codes, or a speaker embedding
        voice_frames = [
            self.build_delay_pattern(torch.as_tensor(codes)[: self.reference_max_frames].cpu())
            for codes in reference_codes
        ]

        # expand audio tokens in text: one audio token per frame of the voice, or one speaker token
        if speaker_embeddings is not None:
            audio_replacements = [self.tokenizer.pad_token] * len(speaker_embeddings)
        else:
            audio_replacements = [self.audio_token * len(frames) for frames in voice_frames]
        num_voices = [prompt.count(self.audio_token) for prompt in text]
        text, _ = self.get_text_with_replacements(text, audio_replacements=audio_replacements)

        # set the condition tokens
        for unknown_token, condition_token in self._get_condition_tokens(
            output_kwargs.get("condition_values")
        ).items():
            text = [prompt.replace(unknown_token, condition_token) for prompt in text]

        # tokenize text
        data = self.tokenizer(text, **text_kwargs)
        self._check_special_mm_tokens(text, data, modalities=["audio"])

        # pad and stack
        voice_frames = iter(voice_frames)
        no_frames = torch.zeros((0, self.num_codebooks), dtype=torch.long)
        audio_input_ids = [torch.cat([no_frames, *islice(voice_frames, num)]) for num in num_voices]
        audio_input_ids_mask = [torch.ones(len(frames), dtype=torch.bool) for frames in audio_input_ids]
        data["audio_input_ids"] = pad_sequence(
            audio_input_ids, batch_first=True, padding_value=self.audio_stream_bos_id, padding_side="left"
        )
        data["audio_input_ids_mask"] = pad_sequence(audio_input_ids_mask, batch_first=True, padding_side="left")

        if speaker_embeddings is not None:
            # the speaker tokens are the padding tokens of the prompts
            data["speaker_token_mask"] = (data["input_ids"] == self.tokenizer.pad_token_id) & data[
                "attention_mask"
            ].bool()
            data["speaker_embeddings"] = torch.as_tensor(speaker_embeddings, dtype=torch.float32)

        return BatchFeature(data, tensor_type="pt")

    def _limit(self, audio: "torch.Tensor") -> "torch.Tensor":
        """The headroom gain, then the soft limiter (knee at `output_limit_dbfs`)."""
        audio = audio.float() * 10.0 ** (-self.headroom_db / 20.0)
        knee = 10.0 ** (self.output_limit_dbfs / 20.0)
        limited = torch.sign(audio) * (knee + (1.0 - knee) * torch.tanh((audio.abs() - knee) / (1.0 - knee)))
        return torch.where(audio.abs() > knee, limited, audio)

    def decode(
        self,
        audio_input_ids: "torch.Tensor",
        input_ids: "torch.Tensor | None" = None,
        silence_prefill_frames: int | None = None,
        speaker_reference_codes: "list[torch.Tensor] | None" = None,
        decode_context_frames: int | None = None,
    ) -> "torch.Tensor | list[torch.Tensor]":
        r"""
        Decodes the audio frames `generate` returns into waveforms: the generated frames up to the end-of-audio,
        preceded by the last `overlap_frames` silence frames of the prompt, go through the audio tokenizer, then the
        headroom gain and the soft limiter.

        Args:
            audio_input_ids (`torch.Tensor` of shape `(batch_size, num_audio_frames, num_codebooks)` or `(num_audio_frames, num_codebooks)`):
                The audio frames `generate` returns (`audio_sequences`), or one item's.
            input_ids (`torch.Tensor` of shape `(batch_size, sequence_length)` or `(sequence_length,)`, *optional*):
                The tokens `generate` returns (`sequences`): the frames of the silence prefill and the generated ones
                are those of their last audio tokens. When not given, `audio_input_ids` holds these frames only.
            silence_prefill_frames (`int`, *optional*):
                The number of silence frames of the prompts, the processor's default if not given.
            speaker_reference_codes (`list[torch.Tensor]`, *optional*):
                The reference codes of each item: when given, the last `decode_context_frames` of them are decoded
                before the speech (and dropped), for a smoother start.
            decode_context_frames (`int`, *optional*):
                Number of reference frames decoded before the speech, the processor's `decode_context_frames` if not
                given.

        Returns:
            `list[torch.Tensor]`: One float32 waveform per item, at the audio tokenizer's sampling rate and on its
            device (empty when nothing precedes the end-of-audio), or the waveform alone for one item's frames.
        """
        audio_tokenizer = self.audio_tokenizer
        is_single = audio_input_ids.ndim == 2
        if is_single:
            audio_input_ids = audio_input_ids[None]
            input_ids = input_ids[None] if input_ids is not None else None
        silence_prefill_frames = (
            self.silence_prefill_frames if silence_prefill_frames is None else silence_prefill_frames
        )
        decode_context_frames = self.decode_context_frames if decode_context_frames is None else decode_context_frames
        audio_input_ids = audio_input_ids.long().to(audio_tokenizer.device)
        batch_size = audio_input_ids.shape[0]

        # the delayed frames since the silence prefill (those of the last audio tokens), and their codes
        if input_ids is not None:
            num_last_audio_tokens = (input_ids == self.audio_token_id).flip(-1).cumprod(-1).sum(-1).min()
            audio_input_ids = audio_input_ids[:, audio_input_ids.shape[1] - num_last_audio_tokens :]
        audio_codes = self.revert_delay_pattern(audio_input_ids)

        # an end-of-audio in codebook `j` of delayed frame `i` ends the audio at frame `i - j`
        frame_idx = torch.arange(audio_input_ids.shape[1], device=audio_input_ids.device)[:, None]
        frame_idx = (frame_idx - torch.arange(self.num_codebooks, device=audio_input_ids.device)).clamp(min=0)
        is_eos = audio_input_ids == self.audio_stream_eos_id
        end = torch.where(is_eos, frame_idx, audio_codes.shape[1]).flatten(1).amin(-1).clamp(max=audio_codes.shape[1])

        # the speech is decoded with the last `overlap_frames` silence frames before it
        start = silence_prefill_frames - min(self.overlap_frames, silence_prefill_frames)
        audio_codes = audio_codes[:, start:]
        num_frames = torch.where(end > silence_prefill_frames, end - start, 0)

        # and after the last frames of the reference codes, as many for every item
        num_context_frames = 0
        if speaker_reference_codes is not None and start == 0:
            reference_codes = [
                torch.as_tensor(codes, dtype=torch.long)[: self.reference_max_frames]
                for codes in speaker_reference_codes
            ]
            num_context_frames = min(decode_context_frames, *(len(codes) for codes in reference_codes))
            context = torch.stack([codes[len(codes) - num_context_frames :] for codes in reference_codes])
            audio_codes = torch.cat([context.to(audio_codes.device), audio_codes], dim=1)
            num_frames = torch.where(num_frames > 0, num_frames + num_context_frames, 0)

        # decode
        audio_codes = audio_codes[:, : num_frames.max()]
        audio_codes_mask = torch.arange(audio_codes.shape[1], device=audio_codes.device) < num_frames[:, None]
        audio_codes = audio_codes.masked_fill(~audio_codes_mask[..., None], 0).transpose(1, 2)
        audio_values = torch.zeros((batch_size, 0), device=audio_tokenizer.device)
        if audio_codes_mask.any():
            with torch.no_grad():
                audio_values = audio_tokenizer.decode(audio_codes, audio_codes_mask=audio_codes_mask).audio_values

        # cut each waveform to its frames, without the context
        hop_length = audio_tokenizer.config.hop_length
        waveforms = [
            self._limit(audio[num_context_frames * hop_length : num * hop_length])
            for audio, num in zip(audio_values, num_frames)
        ]
        return waveforms[0] if is_single else waveforms

    def save_audio(
        self,
        audio: AudioInput,
        saving_path: str | Path | list[str | Path],
        **kwargs: Unpack[Zonos3MiniProcessorKwargs],
    ):
        r"""
        Writes the decoded waveform(s) to WAV file(s).

        Args:
            audio (`torch.Tensor`, `np.ndarray` or a list of them):
                The waveform(s), as returned by [`~Zonos3MiniProcessor.decode`].
            saving_path (`str`, `Path` or a list of them):
                One path per waveform.
            sampling_rate (`int`, *optional*):
                Sampling rate of the waveforms, the audio tokenizer's by default.
        """
        sampling_rate = self._merge_kwargs(**kwargs)["audio_kwargs"].get("sampling_rate")
        if sampling_rate is None:
            sampling_rate = self.audio_tokenizer.config.sampling_rate
        requires_backends(self, ["soundfile"])
        audio = make_list_of_audio(audio)
        if isinstance(saving_path, (str, Path)):
            saving_path = [saving_path]
        if len(audio) != len(saving_path):
            raise ValueError("The number of audio and saving paths must be the same.")
        for audio_value, path in zip(audio, saving_path):
            if isinstance(audio_value, torch.Tensor):
                audio_value = audio_value.cpu().float().numpy()
            sf.write(path, audio_value, sampling_rate)


__all__ = ["Zonos3MiniProcessor"]
