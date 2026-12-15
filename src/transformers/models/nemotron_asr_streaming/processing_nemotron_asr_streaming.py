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


from tokenizers.decoders import DecodeStream

from ...audio_utils import AudioInput, make_list_of_audio
from ...processing_utils import ProcessingKwargs, ProcessorMixin, Unpack
from ...tokenization_utils_base import PreTokenizedInput, TextInput
from ...utils import auto_docstring, logging
from ...utils.deprecation import deprecate_attr


logger = logging.get_logger(__name__)


# Default supported right attention contexts (lookaheads, in subsampled encoder frames) of the NeMo
# cache-aware streaming FastConformer checkpoint. The first entry is the default.
DEFAULT_NUM_LOOKAHEAD_TOKENS = [13, 6, 1, 0]


@auto_docstring
class NemotronAsrStreamingProcessor(ProcessorMixin):
    text_kwargs = {
        "padding": True,
        "padding_side": "right",
        "add_special_tokens": False,
        "return_tensors": "pt",
    }
    audio_kwargs = {
        "sampling_rate": 16000,
        "padding": "longest",
        "return_attention_mask": True,
        "subsampling_factor": 8,
        "return_tensors": "pt",
    }

    def __init__(
        self,
        feature_extractor,
        tokenizer,
        blank_token="<blank>",
        supported_num_lookahead_tokens=None,
        default_num_lookahead_tokens=None,
    ):
        r"""
        blank_token (`str`, *optional*, defaults to `"<blank>"`):
            Blank token for RNN-T decoding.
        supported_num_lookahead_tokens (`list[int]`, *optional*):
            Right attention contexts (lookaheads, in subsampled encoder frames) the model was trained with.
            The processor is the single source of truth for this set: [`~NemotronAsrStreamingProcessor.set_num_lookahead_tokens`]
            validates against it. Defaults to the NeMo cache-aware set `[13, 6, 1, 0]`.
        default_num_lookahead_tokens (`int`, *optional*):
            The right context used to size streaming chunks and emitted by [`~NemotronAsrStreamingProcessor.__call__`];
            change it with [`~NemotronAsrStreamingProcessor.set_num_lookahead_tokens`]. Defaults to the first entry of
            `supported_num_lookahead_tokens`.
        """
        self.supported_num_lookahead_tokens = (
            supported_num_lookahead_tokens
            if supported_num_lookahead_tokens is not None
            else DEFAULT_NUM_LOOKAHEAD_TOKENS
        )
        self.default_num_lookahead_tokens = (
            default_num_lookahead_tokens
            if default_num_lookahead_tokens is not None
            else self.supported_num_lookahead_tokens[0]
        )
        self.blank_token = blank_token
        self.blank_token_id = tokenizer.convert_tokens_to_ids(blank_token)
        super().__init__(feature_extractor, tokenizer)

    @auto_docstring(
        custom_intro="""
        Extracts audio features with `center=True` for the first or offline chunk and `center=False` for subsequent
        streaming chunks. Tokenizes any text into `labels`, prepends the blank token to that text and re-tokenizes it
        into `decoder_input_ids`, and adds `num_lookahead_tokens` to the output.
        """
    )
    def __call__(
        self,
        audio: AudioInput,
        text: TextInput | PreTokenizedInput | list[TextInput] | list[PreTokenizedInput] | None = None,
        sampling_rate: int | None = None,
        is_streaming: bool = False,
        is_first_audio_chunk: bool | None = True,
        **kwargs: Unpack[ProcessingKwargs],
    ):
        r"""
        sampling_rate (`int`, *optional*):
            The sampling rate of the input audio in Hz. This should match the sampling rate expected by the feature
            extractor (defaults to 16000 Hz). If provided, it will be validated against the processor's expected
            sampling rate, and an error will be raised if they don't match. If not provided, a warning will be
            issued and the default sampling rate will be assumed.
        is_streaming (`bool`, *optional*, defaults to `False`):
            Whether to process audio in streaming mode. When `True`, audio can be passed in chunks, using
            `is_first_audio_chunk` to distinguish the first chunk from subsequent ones.
        is_first_audio_chunk (`bool`, *optional*, defaults to `True`):
            Whether the current audio is the first chunk of a streaming session. The feature extractor uses
            `center=True` for the first chunk (and for offline use) and `center=False` for subsequent chunks,
            so that the per-chunk STFT reproduces, frame-for-frame, a single full-utterance pass. Must be
            `True` when `is_streaming=False`.

        Returns:
            [`BatchFeature`]: the feature-extractor (and optional tokenizer) outputs, augmented with:

            - **num_lookahead_tokens** -- The right attention context (lookahead, in subsampled encoder frames),
              i.e. `default_num_lookahead_tokens` (set via [`~NemotronAsrStreamingProcessor.set_num_lookahead_tokens`]).
              Pass it to the model/encoder forward (or `generate`); it plays the role of Voxtral Realtime's
              `num_delay_tokens`.
        """
        if not is_streaming and not is_first_audio_chunk:
            raise ValueError("In non-streaming mode (`is_streaming=False`), `is_first_audio_chunk` must be `True`.")

        audio = make_list_of_audio(audio)

        output_kwargs = self._merge_kwargs(
            tokenizer_init_kwargs=self.tokenizer.init_kwargs,
            **kwargs,
        )

        if sampling_rate is None:
            logger.warning_once(
                f"You've provided audio without specifying the sampling rate. It will be assumed to be {output_kwargs['audio_kwargs']['sampling_rate']}, which can result in silent errors."
            )
        elif sampling_rate != output_kwargs["audio_kwargs"]["sampling_rate"]:
            raise ValueError(
                f"The sampling rate of the audio ({sampling_rate}) does not match the sampling rate of the processor ({output_kwargs['audio_kwargs']['sampling_rate']}). Please provide resampled the audio to the expected sampling rate."
            )

        if audio is not None:
            # `center=True` for the first/offline chunk, `center=False` for subsequent streaming chunks.
            inputs = self.feature_extractor(audio, center=bool(is_first_audio_chunk), **output_kwargs["audio_kwargs"])
        if text is not None:
            encodings = self.tokenizer(text, **output_kwargs["text_kwargs"])

        inputs["num_lookahead_tokens"] = self.default_num_lookahead_tokens

        if text is None:
            return inputs

        inputs["labels"] = encodings["input_ids"]
        # Prepend blank token to labels to form decoder_input_ids.
        # The RNN-T decoder expects [blank, label_0, ..., label_{U-1}] as input,
        if isinstance(text, str):
            text = [text]
        decoder_text = [self.blank_token + t for t in text]
        decoder_encodings = self.tokenizer(decoder_text, **output_kwargs["text_kwargs"])
        inputs["decoder_input_ids"] = decoder_encodings["input_ids"]
        return inputs

    @property
    def model_input_names(self):
        feature_extractor_input_names = self.feature_extractor.model_input_names
        return feature_extractor_input_names + ["labels", "decoder_input_ids"]

    def batch_decode(self, *args, **kwargs):
        # RNN-T keeps repeated tokens (each is a separate emission), so consecutive identical tokens are not merged.
        kwargs.setdefault("group_tokens", False)
        return self.tokenizer.batch_decode(*args, **kwargs)

    def decode(self, *args, durations=None, **kwargs):
        """
        Forward arguments to [`~PreTrainedTokenizer.decode`] and post-process the token-level timestamps (if
        `durations` are provided) as in the NeMo library.

        Args:
            durations (`Tensor`, *optional*):
                An optional tensor of audio frame durations used to compute precise start and end times for each
                decoded token. If provided, the method calculates timestamps by taking the cumulative sum of durations
                and filtering out padding or blank tokens before refining them using the feature extractor's hop length
                and subsampling factor.

        Returns:
            `tuple[list[str], list[list[dict]]]`: A tuple containing the list of decoded text strings and, if
            `durations` was provided, a corresponding list of lists where each inner list contains dictionaries mapping
            decoded tokens to their refined start and end timestamps.
        """
        # RNN-T keeps repeated tokens (each is a separate emission), so consecutive identical tokens are not merged.
        kwargs.setdefault("group_tokens", False)
        decoded = self.tokenizer.decode(*args, **kwargs)

        if durations is not None:
            token_ids = args[0]
            # Derive per-step frame indices from cumulative sum of durations.
            timestamps = durations.cumsum(dim=-1) - durations

            output_kwargs = self._merge_kwargs(
                tokenizer_init_kwargs=self.tokenizer.init_kwargs,
            )
            frame_rate = (
                self.feature_extractor.hop_length
                / self.feature_extractor.sampling_rate
                * output_kwargs["audio_kwargs"]["subsampling_factor"]
            )
            # Filter padding/blank tokens and decode per sequence to keep track of token-level timestamps
            # See `compute_rnnt_timestamps` in NeMo:
            # https://github.com/NVIDIA-NeMo/NeMo/blob/1692a8fb97e1aadc883cfadd2a57c4e8a1b793aa/nemo/collections/asr/parts/submodules/rnnt_decoding.py#L993
            skip_ids = {self.tokenizer.pad_token_id, self.blank_token_id}
            proc_timestamps = []
            for batch_ids, batch_timestamps in zip(token_ids, timestamps):
                stream = DecodeStream(skip_special_tokens=True)
                timestamp_dict = []
                for i, token_id in enumerate(batch_ids):
                    if int(token_id) in skip_ids:
                        continue
                    chunk = stream.step(self.tokenizer._tokenizer, int(token_id))
                    if chunk is not None:
                        # RNN-T tokens each span a single frame (their per-step value is a 0/1 encoder advance,
                        # not a span).
                        start = int(batch_timestamps[i])
                        timestamp_dict.append(
                            {
                                "token": chunk,
                                "start": start,
                                "end": start + 1,
                            }
                        )
                proc_timestamps.append(self._refine_timestamps(timestamp_dict, frame_rate))

            return decoded, proc_timestamps
        return decoded

    def _refine_timestamps(self, char_offsets, frame_rate):
        # RNN-T mirrors NeMo's raw char-level timestamps, which keep every token (punctuation included) at its
        # own emitted frame. Only convert frame indices to seconds.
        for offset in char_offsets:
            offset["start"] = offset["start"] * frame_rate
            offset["end"] = offset["end"] * frame_rate
        return char_offsets

    def set_num_lookahead_tokens(self, num_lookahead_tokens: int):
        """
        Select the right attention context (lookahead, in subsampled encoder frames) used for streaming.

        Sets `default_num_lookahead_tokens`, so every derived streaming property
        (`num_mel_frames_first_audio_chunk`, `num_mel_frames_per_audio_chunk`, `num_samples_first_audio_chunk`,
        `num_samples_per_audio_chunk`) re-derives from the new value. `num_lookahead_tokens` must be one of
        `supported_num_lookahead_tokens`.

        Pass the same `num_lookahead_tokens` to `model.generate` so the attention right context used in the
        forward matches the chunk sizes produced here; otherwise streaming `generate` raises.
        """
        if num_lookahead_tokens not in self.supported_num_lookahead_tokens:
            raise ValueError(
                f"`num_lookahead_tokens={num_lookahead_tokens}` is not supported by this model. Supported "
                f"values: {list(self.supported_num_lookahead_tokens)}."
            )
        self.default_num_lookahead_tokens = num_lookahead_tokens

    @property
    def _subsampling_factor(self) -> int:
        output_kwargs = self._merge_kwargs(tokenizer_init_kwargs=self.tokenizer.init_kwargs)
        return output_kwargs["audio_kwargs"]["subsampling_factor"]

    @property
    def _encoder_frame_ms(self) -> float:
        """Duration in milliseconds of one subsampled encoder frame (`subsampling_factor * hop_length / sampling_rate`)."""
        return (
            self._subsampling_factor * self.feature_extractor.hop_length / self.feature_extractor.sampling_rate * 1000
        )

    @property
    def streaming_latency_ms(self) -> int:
        """
        Streaming latency (ms) of the currently-selected right attention context
        (`default_num_lookahead_tokens`, settable via [`~NemotronAsrStreamingProcessor.set_num_lookahead_tokens`]).

        The model emits a chunk only once its last frame has its full lookahead, so the delay of a right
        context `r` is `(r + 1)` encoder frames, i.e. `(r + 1) * encoder_frame_ms`.
        """
        return round((self.default_num_lookahead_tokens + 1) * self._encoder_frame_ms)

    @property
    def supported_streaming_latencies_ms(self) -> dict[int, int]:
        """
        Mapping from each supported right attention context (`supported_num_lookahead_tokens`) to its streaming
        latency in milliseconds (`(num_lookahead_tokens + 1) * encoder_frame_ms`).
        """
        frame_ms = self._encoder_frame_ms
        return {right: round((right + 1) * frame_ms) for right in self.supported_num_lookahead_tokens}

    @property
    def num_mel_frames_first_audio_chunk(self) -> int:
        """
        Number of mel frames the first cache-aware streaming chunk must carry, for the model's
        `default_num_lookahead_tokens`: `1 + subsampling_factor * num_lookahead_tokens`.
        """
        return 1 + self._subsampling_factor * self.default_num_lookahead_tokens

    @property
    def num_mel_frames_per_audio_chunk(self) -> int:
        """
        Number of mel frames each subsequent cache-aware streaming chunk must carry, for the model's
        `default_num_lookahead_tokens`: `subsampling_factor * (num_lookahead_tokens + 1)`.
        """
        return self._subsampling_factor * (self.default_num_lookahead_tokens + 1)

    @property
    def num_samples_first_audio_chunk(self) -> int:
        """
        Number of raw audio samples to feed the processor (with `is_first_audio_chunk=True`, i.e. `center=True`)
        so it returns exactly `num_mel_frames_first_audio_chunk` frames.
        """
        return (
            self.num_mel_frames_first_audio_chunk - 1
        ) * self.feature_extractor.hop_length + self.feature_extractor.win_length // 2

    @property
    def num_samples_per_audio_chunk(self) -> int:
        """
        Number of raw audio samples to feed the processor (with `is_first_audio_chunk=False`, i.e. `center=False`)
        so it returns exactly `num_mel_frames_per_audio_chunk` frames.
        """
        return (
            self.num_mel_frames_per_audio_chunk * self.feature_extractor.hop_length + self.feature_extractor.win_length
        )


__getattr__ = deprecate_attr(__name__, rename={"NemotronAsrStreamingProcessorKwargs": (ProcessingKwargs, "5.29.0")})

__all__ = ["NemotronAsrStreamingProcessor"]
