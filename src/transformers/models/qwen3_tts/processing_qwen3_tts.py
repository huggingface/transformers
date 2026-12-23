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
"""Processor for Qwen3-TTS."""

from dataclasses import dataclass, field
from pathlib import Path

from ...audio_utils import AudioInput, make_list_of_audio
from ...feature_extraction_utils import BatchFeature
from ...processing_utils import ProcessingKwargs, ProcessorMixin, Unpack
from ...tokenization_utils_base import TextInput
from ...utils import auto_docstring, is_soundfile_available, is_torch_available
from ...utils.import_utils import requires


if is_torch_available():
    import torch

if is_soundfile_available():
    import soundfile as sf


@dataclass
class _Turn:
    """A turn of a rendered prompt: `<|im_start|>`, its role and `\\n` (the header), its text, and the audio after it."""

    header: list[int]
    text: list[int] = field(default_factory=list)
    has_voice: bool = False
    audio_after: bool = False


@requires(backends=("torch",))
@auto_docstring
class Qwen3TTSProcessor(ProcessorMixin):
    audio_tokenizer_class = "Qwen3TTSTokenizerModel"

    text_kwargs = {"padding": True, "padding_side": "left", "return_tensors": "pt"}

    # where the chat template places each audio item; after processing, where a speaker embedding is added
    audio_token = "<|audio_pad|>"
    # tokens of the text stream: its padding, the start of the audio, and the end of the text to speak
    text_pad_token = "<tts_pad>"
    text_bos_token = "<tts_text_bos>"
    text_eos_token = "<tts_text_eod>"

    def __init__(
        self,
        feature_extractor,
        tokenizer,
        audio_tokenizer=None,
        chat_template=None,
        language_ids: dict[str, int] | None = None,
        speaker_ids: dict[str, int] | None = None,
        speaker_dialects: dict[str, str] | None = None,
        num_code_groups: int = 16,
        codec_pad_token_id: int = 2148,
        codec_bos_token_id: int = 2149,
        codec_eos_token_id: int = 2150,
        codec_think_token_id: int = 2154,
        codec_nothink_token_id: int = 2155,
        codec_think_bos_token_id: int = 2156,
        codec_think_eos_token_id: int = 2157,
        non_streaming_mode: bool = False,
    ):
        r"""
        audio_tokenizer ([`Qwen3TTSTokenizerModel`], *optional*):
            The codec: it encodes reference and training recordings into codes, and decodes generated codes into audio.
        language_ids (`dict[str, int]`, *optional*):
            Codec token of each language (and dialect) the model was trained on. Without a language, the model detects
            it from the text.
        speaker_ids (`dict[str, int]`, *optional*):
            Codec token of each built-in speaker of the checkpoint.
        speaker_dialects (`dict[str, str]`, *optional*):
            Dialect (a key of `language_ids`) that built-in speakers speak when the language is Chinese or not set.
        num_code_groups (`int`, *optional*, defaults to 16):
            Number of codebooks per audio frame.
        codec_pad_token_id (`int`, *optional*, defaults to 2148):
            Codec token of the codec stream under the text of the prompt.
        codec_bos_token_id (`int`, *optional*, defaults to 2149):
            Codec token preceding the first audio frame.
        codec_eos_token_id (`int`, *optional*, defaults to 2150):
            Codec token following the last audio frame, the end-of-audio target of training.
        codec_think_token_id (`int`, *optional*, defaults to 2154):
            Codec token starting the prompt when its language is set.
        codec_nothink_token_id (`int`, *optional*, defaults to 2155):
            Codec token starting the prompt when the model detects the language.
        codec_think_bos_token_id (`int`, *optional*, defaults to 2156):
            Codec token opening the language section of the prompt.
        codec_think_eos_token_id (`int`, *optional*, defaults to 2157):
            Codec token closing the language section of the prompt.
        non_streaming_mode (`bool`, *optional*, defaults to `False`):
            Whether prompts hold the whole text to speak, or only its first token, the model reading the rest one token
            per generated frame. The CustomVoice and VoiceDesign checkpoints set it to `True` and the Base (voice
            cloning) checkpoints to `False`, as the original's modes do. Training prompts always hold the whole text.
        """
        self.language_ids = language_ids or {}
        self.speaker_ids = speaker_ids or {}
        self.speaker_dialects = speaker_dialects or {}
        self.num_code_groups = num_code_groups
        self.codec_pad_token_id = codec_pad_token_id
        self.codec_bos_token_id = codec_bos_token_id
        self.codec_eos_token_id = codec_eos_token_id
        self.codec_think_token_id = codec_think_token_id
        self.codec_nothink_token_id = codec_nothink_token_id
        self.codec_think_bos_token_id = codec_think_bos_token_id
        self.codec_think_eos_token_id = codec_think_eos_token_id
        self.non_streaming_mode = non_streaming_mode

        self.audio_token_id = tokenizer.convert_tokens_to_ids(self.audio_token)
        self.text_pad_token_id = tokenizer.convert_tokens_to_ids(self.text_pad_token)
        self.text_bos_token_id = tokenizer.convert_tokens_to_ids(self.text_bos_token)
        self.text_eos_token_id = tokenizer.convert_tokens_to_ids(self.text_eos_token)
        self.turn_start_token_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
        self.turn_end_token_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.instruction_header = tokenizer.encode("<|im_start|>user\n", add_special_tokens=False)
        self.speech_header = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
        self.newline = tokenizer.encode("\n", add_special_tokens=False)
        super().__init__(feature_extractor, tokenizer, audio_tokenizer=audio_tokenizer, chat_template=chat_template)

    @property
    def model_input_names(self):
        return [
            "input_ids",
            "attention_mask",
            "codec_ids",
            "codec_mask",
            "trailing_text_ids",
            "trailing_text_mask",
            "input_features",
            "feature_attention_mask",
            "speaker_embeddings",
            "labels",
        ]

    @auto_docstring
    def __call__(
        self,
        text: TextInput | list[TextInput] | None = None,
        audio: AudioInput | None = None,
        audio_codes: "list[torch.Tensor] | None" = None,
        speaker_embeddings: "torch.Tensor | None" = None,
        speaker: str | list[str | None] | None = None,
        language: str | list[str | None] | None = None,
        **kwargs: Unpack[ProcessingKwargs],
    ) -> BatchFeature:
        r"""
        text (`str` or `list[str]`):
            The prompt(s) rendered by [`~Qwen3TTSProcessor.apply_chat_template`].
        audio (`str`, `np.ndarray`, `torch.Tensor`, or a list of them, *optional*):
            The recordings of the conversations, mono at 24 kHz or as paths or URLs to load them from, in conversation
            order: each voice to clone, reference recording and, in training, target.
        audio_codes (`list[torch.Tensor]`, *optional*):
            Precomputed codes of the reference recordings and training targets, one `(num_frames, num_code_groups)`
            tensor each in conversation order, instead of `audio`.
        speaker_embeddings (`torch.Tensor` of shape `(num_speakers, hidden_size)`, *optional*):
            Precomputed speaker embeddings, one per conversation with a cloned voice, instead of `audio`.
        speaker (`str` or `list[str]`, *optional*):
            Built-in speaker of each conversation (a key of `speaker_ids`), for checkpoints that have them.
        language (`str` or `list[str]`, *optional*):
            Language of each conversation (a key of `language_ids`). By default, or with `"auto"`, the model detects it.

        Returns:
            [`BatchFeature`] with the text stream `input_ids` and its `attention_mask`, the codec stream `codec_ids` and
            its `codec_mask`, the text still to speak `trailing_text_ids` and its `trailing_text_mask`, and the
            reference recordings' mel features `input_features` and `feature_attention_mask` (or `speaker_embeddings`);
            in training, the `labels`.
        """
        output_kwargs = self._merge_kwargs(tokenizer_init_kwargs=self.tokenizer.init_kwargs, **kwargs)
        text_kwargs = output_kwargs["text_kwargs"]
        if text_kwargs.get("return_tensors") != "pt":
            raise ValueError(f"{self.__class__.__name__} only supports `return_tensors='pt'`.")
        if text is None:
            raise ValueError(
                "Pass the prompts rendered by `processor.apply_chat_template`: the text to speak is always needed."
            )
        if audio is not None and (audio_codes is not None or speaker_embeddings is not None):
            raise ValueError(
                "Pass the recordings either as waveforms (`audio`) or precomputed (`audio_codes`, `speaker_embeddings`)."
            )

        text = [text] if isinstance(text, str) else text
        speakers = self._per_prompt(speaker, len(text), "speaker")
        languages = self._per_prompt(language, len(text), "language")

        inputs = super().__call__(text=text, audio=audio, **kwargs)

        # the model's inputs are laid out from each rendered prompt's tokens
        conversations = [
            self._parse_prompt(ids[mask.bool()].tolist())
            for ids, mask in zip(inputs["input_ids"], inputs["attention_mask"])
        ]
        # of the recordings, in conversation order, keep the codes of the references and training targets, and the
        # mel features of the cloned voices
        speaker_features = {}
        if audio is not None:
            encode_audio, speaker_audio = self._audio_roles(conversations, speakers)
            if "audio_codes" in inputs:
                audio_codes = [
                    codes[mask.bool()]
                    for codes, mask, encode in zip(inputs["audio_codes"], inputs["audio_codes_mask"], encode_audio)
                    if encode
                ]
            elif any(encode_audio):
                raise ValueError(
                    f"{self.__class__.__name__} has no audio tokenizer to encode recordings: pass them as `audio_codes`."
                )
            if any(speaker_audio):
                speaker_features = self._speaker_features(inputs, speaker_audio, **output_kwargs["audio_kwargs"])
        if audio_codes is not None:
            audio_codes = iter(audio_codes)

        samples = []
        num_cloned_voices = 0
        for (turns, generation_prompt), speaker_name, language_name in zip(conversations, speakers, languages):
            instruction, reference, speech, has_target = turns
            if speaker_name is not None and (reference is not None or speech.has_voice):
                raise ValueError(
                    "A conversation clones a voice from a recording or uses a built-in speaker, not both."
                )
            # codes of the reference and of the target, in this order
            reference_codes = self._next_codes(audio_codes) if reference is not None else None
            target_codes = self._next_codes(audio_codes) if has_target else None
            clones_voice = speaker_name is None and (reference is not None or speech.has_voice or has_target)
            num_cloned_voices += clones_voice
            samples.append(
                self._build_streams(
                    instruction=instruction,
                    speech=speech,
                    reference=reference,
                    reference_codes=reference_codes,
                    target_codes=target_codes,
                    speaker=speaker_name,
                    language=language_name,
                    clones_voice=clones_voice,
                    non_streaming_mode=self.non_streaming_mode or has_target,
                    generation_prompt=generation_prompt,
                )
            )
        if num_cloned_voices and audio is None and speaker_embeddings is None:
            raise ValueError(
                "Conversations that clone a voice need its recording (`audio`) or its precomputed `speaker_embeddings`."
            )
        if speaker_embeddings is not None and len(speaker_embeddings) != num_cloned_voices:
            raise ValueError(
                f"Got {len(speaker_embeddings)} speaker embeddings for {num_cloned_voices} conversations with a cloned voice."
            )
        has_targets = [sample["labels"] is not None for sample in samples]
        if any(has_targets) and not all(has_targets):
            raise ValueError("Either every conversation of a batch holds a training target, or none does.")

        data = {**self._pad_streams(samples, text_kwargs), **speaker_features}
        if speaker_embeddings is not None:
            data["speaker_embeddings"] = torch.as_tensor(speaker_embeddings)
        return BatchFeature(data=data, tensor_type="pt")

    def validate_inputs(
        self, text: list[str] | None = None, audio: AudioInput | None = None, **kwargs: Unpack[ProcessingKwargs]
    ):
        # Do not call super: without `audio`, the recordings come precomputed (`audio_codes`, `speaker_embeddings`), and
        # those are checked against the parsed prompts
        num_placeholders = sum(prompt.count(self.audio_token) for prompt in text)
        if audio is not None and len(audio) != num_placeholders:
            raise ValueError(f"Got {len(audio)} recordings for {num_placeholders} audio placeholders.")

    @staticmethod
    def _audio_roles(conversations, speakers: list[str | None]) -> tuple[list[bool], list[bool]]:
        """
        Roles of the recordings, in conversation order (reference, voice, target): whether the audio tokenizer encodes
        it (a reference or a training target), and whether it gives the speaker embedding (the first recording of a
        conversation without a built-in speaker).
        """
        encode_audio, speaker_audio = [], []
        for ((_, reference, speech, has_target), _), speaker in zip(conversations, speakers):
            encoded = [True] * (reference is not None) + [False] * speech.has_voice + [True] * has_target
            encode_audio += encoded
            speaker_audio += [index == 0 and speaker is None for index in range(len(encoded))]
        return encode_audio, speaker_audio

    def _process_audio(self, audio: AudioInput, **kwargs):
        """
        Every recording's mel features for the speaker encoder and, with an audio tokenizer, its codes, right-padded with
        their masks: `__call__` keeps the codes of the references and training targets, and the features of the cloned
        voices. No placeholder is expanded: the codes are laid out in the codec stream, not in the text.
        """
        features = self.feature_extractor(audio, **{**kwargs, "return_tensors": "pt"})
        processed_audio = {
            "input_features": features["input_features"],
            "feature_attention_mask": features["attention_mask"].long(),
        }
        if getattr(self, "audio_tokenizer", None) is not None:
            codes = [self._encode(recording) for recording in audio]
            processed_audio["audio_codes"] = torch.nn.utils.rnn.pad_sequence(codes, batch_first=True)
            processed_audio["audio_codes_mask"] = torch.nn.utils.rnn.pad_sequence(
                [torch.ones(len(row), dtype=torch.long) for row in codes], batch_first=True
            )
        return processed_audio, []

    def _speaker_features(self, inputs: BatchFeature, speaker_audio: list[bool], **kwargs) -> dict:
        """The mel features of the cloned voices alone, padded as the feature extractor pads them."""
        rows = [
            features[mask.bool()]
            for features, mask, is_speaker in zip(
                inputs["input_features"], inputs["feature_attention_mask"], speaker_audio
            )
            if is_speaker
        ]
        padding_kwargs = {key: kwargs[key] for key in ("padding", "max_length", "pad_to_multiple_of") if key in kwargs}
        padded = self.feature_extractor.pad(
            BatchFeature({"input_features": rows}), return_attention_mask=True, return_tensors="pt", **padding_kwargs
        )
        return {"input_features": padded["input_features"], "feature_attention_mask": padded["attention_mask"].long()}

    @staticmethod
    def _per_prompt(value, num_prompts, name):
        """One value per prompt; for the language, `"auto"` is the same as none: the model detects it."""
        values = [value] * num_prompts if value is None or isinstance(value, str) else list(value)
        if len(values) != num_prompts:
            raise ValueError(f"Got {len(values)} values of `{name}` for {num_prompts} prompts.")
        if name == "language":
            values = [None if value is not None and value.lower() == "auto" else value for value in values]
        return values

    def _parse_prompt(self, ids: list[int]):
        """
        Splits a prompt rendered by the chat template into its turns: an optional instruction, an optional reference
        (transcript and recording), the text to speak (with an optional voice recording), and either the generation
        prompt or the training target.
        """
        malformed = ValueError(
            "The prompt is not one the chat template renders: render the conversations with "
            "`processor.apply_chat_template`."
        )
        if not ids or ids[0] != self.turn_start_token_id:
            raise malformed
        turns = []
        for token in ids:
            if token == self.turn_start_token_id:
                turns.append([token])
            else:
                turns[-1].append(token)

        instruction = None
        if self._starts_with_header(turns[0], self.instruction_header):
            instruction = turns.pop(0)
            if self.audio_token_id in instruction or instruction[-2] != self.turn_end_token_id:
                raise malformed
        generation_prompt = bool(turns) and turns[-1] == self.speech_header
        if generation_prompt:
            turns.pop()

        speech_turns = []
        for turn in turns:
            header, body = turn[: len(self.speech_header)], turn[len(self.speech_header) :]
            if not self._starts_with_header(turn, self.speech_header) or self.turn_end_token_id not in body:
                raise malformed
            end = body.index(self.turn_end_token_id)
            content, tail = body[:end], body[end + 2 :]
            # at most one recording in the turn (the voice) and one after it (the reference or the target)
            if (
                body[end + 1 : end + 2] != self.newline
                or tail not in ([], [self.audio_token_id])
                or content.count(self.audio_token_id) > 1
            ):
                raise malformed
            text = [token for token in content if token != self.audio_token_id]
            speech_turns.append(
                _Turn(header=header, text=text, has_voice=len(text) < len(content), audio_after=bool(tail))
            )

        if len(speech_turns) not in (1, 2):
            raise malformed
        reference = speech_turns[0] if len(speech_turns) == 2 else None
        speech = speech_turns[-1]
        if reference is not None and (not reference.audio_after or reference.has_voice or speech.has_voice):
            raise malformed
        if not speech.text:
            raise ValueError("Each conversation needs a text to speak.")
        has_target = speech.audio_after
        if has_target == generation_prompt:
            raise ValueError(
                "A prompt ends either with the generation prompt (`add_generation_prompt=True`) or with a training "
                "target (an `assistant` turn holding a recording), not both or neither."
            )
        return (instruction, reference, speech, has_target), generation_prompt

    def _starts_with_header(self, turn: list[int], header: list[int]) -> bool:
        """
        Whether a turn starts with a role header: `<|im_start|>`, the role and a newline. As in the original, which slices
        headers by position, the newline's position is the header's, also when the content's own leading newline merges
        into that token.
        """
        role = header[: len(header) - len(self.newline)]
        if len(turn) < len(header) or turn[: len(role)] != role:
            return False
        newline = self.tokenizer.decode(turn[len(role) : len(header)])
        return newline.startswith(self.tokenizer.decode(self.newline))

    def _next_codes(self, audio_codes):
        if audio_codes is None:
            raise ValueError("The prompts hold audio placeholders: pass the recordings as `audio` or `audio_codes`.")
        try:
            codes = torch.as_tensor(next(audio_codes))
        except StopIteration:
            raise ValueError("Got fewer `audio_codes` than reference recordings and training targets.") from None
        if codes.ndim != 2 or codes.shape[1] != self.num_code_groups or codes.shape[0] == 0:
            raise ValueError(f"Each item of `audio_codes` has shape `(num_frames, {self.num_code_groups})`.")
        return codes.long().tolist()

    def _encode(self, waveform) -> "torch.Tensor":
        """
        Encodes one recording on its own, as the original encodes each reference. In a padded batch, a recording whose
        length is not a whole number of frames gets a different last (partial) frame, as the padding enters it.
        """
        audio_tokenizer = self.audio_tokenizer
        waveform = torch.as_tensor(waveform, device=audio_tokenizer.device, dtype=audio_tokenizer.dtype)
        with torch.no_grad():
            codes = audio_tokenizer.encode(waveform[None, None], return_dict=True).audio_codes[0]
        return codes.long().cpu()

    def _build_streams(
        self,
        instruction,
        speech,
        reference,
        reference_codes,
        target_codes,
        speaker,
        language,
        clones_voice,
        non_streaming_mode,
        generation_prompt,
    ) -> dict:
        """
        Lays out one prompt as two aligned streams, as the original builds its inputs: the text stream, and the codec
        stream under it, which holds nothing, a control token (first codebook only) or an audio frame (every codebook).
        """
        text, codec = [], []

        def add(text_tokens, codec_tokens=None):
            text.extend(text_tokens)
            codec.extend(codec_tokens if codec_tokens is not None else [None] * len(text_tokens))

        if instruction is not None:
            add(instruction)
        add(speech.header)

        # the control tokens: whether the model detects the language, or which language it speaks
        language_id = self._language_id(language, speaker)
        if language_id is None:
            control = [self.codec_nothink_token_id, self.codec_think_bos_token_id, self.codec_think_eos_token_id]
        else:
            control = [
                self.codec_think_token_id,
                self.codec_think_bos_token_id,
                language_id,
                self.codec_think_eos_token_id,
            ]
        add([self.text_pad_token_id] * len(control), control)
        if speaker is not None:
            add([self.text_pad_token_id], [self._speaker_id(speaker)])
        elif clones_voice:
            # the speaker embedding of the recording is added here, over the text stream's padding
            add([self.audio_token_id])
        add([self.text_bos_token_id], [self.codec_pad_token_id])

        text_to_speak = speech.text
        trailing = []
        if reference is not None:
            text_to_speak = reference.text + text_to_speak + [self.text_eos_token_id]
            frames = [self.codec_bos_token_id] + reference_codes
            if non_streaming_mode:
                add(text_to_speak, [self.codec_pad_token_id] * len(text_to_speak))
                add([self.text_pad_token_id] * len(frames), frames)
            else:
                # the text and the reference frames side by side, the text longer than the frames left to read
                padding = [self.text_pad_token_id] * max(len(frames) - len(text_to_speak), 0)
                add((text_to_speak + padding)[: len(frames)], frames)
                trailing = text_to_speak[len(frames) :]
        elif non_streaming_mode:
            add(text_to_speak + [self.text_eos_token_id], [self.codec_pad_token_id] * (len(text_to_speak) + 1))
            add([self.text_pad_token_id], [self.codec_bos_token_id])
        else:
            add(text_to_speak[:1], [self.codec_bos_token_id])
            trailing = text_to_speak[1:] + [self.text_eos_token_id]

        labels = None
        if target_codes is not None:
            if reference is not None or not non_streaming_mode:
                raise ValueError("Training targets follow a prompt that holds the whole text, without a reference.")
            labels = (
                [None] * len(text) + target_codes + [[self.codec_eos_token_id] + [-100] * (self.num_code_groups - 1)]
            )
            add([self.text_pad_token_id] * len(target_codes), target_codes)
            add([self.text_pad_token_id], [self.codec_eos_token_id])
        return {"text": text, "codec": codec, "trailing": trailing, "labels": labels}

    def _language_id(self, language, speaker):
        if language is None and speaker is None:
            return None
        if language is not None and language.lower() not in self.language_ids:
            raise ValueError(f"Unknown language {language!r}: choose among {sorted(self.language_ids)} or 'auto'.")
        # built-in speakers with a dialect speak it unless another language than Chinese is set
        dialect = self.speaker_dialects.get(speaker.lower()) if speaker is not None else None
        if dialect is not None and (language is None or language.lower() == "chinese"):
            return self.language_ids[dialect]
        return None if language is None else self.language_ids[language.lower()]

    def _speaker_id(self, speaker):
        if speaker.lower() not in self.speaker_ids:
            raise ValueError(
                f"Unknown speaker {speaker!r}: this checkpoint's built-in speakers are {sorted(self.speaker_ids)}."
            )
        return self.speaker_ids[speaker.lower()]

    def _pad_streams(self, samples, text_kwargs) -> dict:
        """Pads the streams of a batch: the text stream with the tokenizer, the others to match it."""
        padded = self.tokenizer.pad(
            {"input_ids": [sample["text"] for sample in samples]},
            padding=text_kwargs.get("padding", True),
            max_length=text_kwargs.get("max_length"),
            pad_to_multiple_of=text_kwargs.get("pad_to_multiple_of"),
            padding_side=text_kwargs.get("padding_side", "left"),
            return_attention_mask=True,
            return_tensors="pt",
        )
        input_ids, attention_mask = padded["input_ids"], padded["attention_mask"]
        batch_size, length = input_ids.shape
        left = text_kwargs.get("padding_side", "left") == "left"
        codec_ids = torch.zeros(batch_size, length, self.num_code_groups, dtype=torch.long)
        codec_mask = torch.zeros_like(codec_ids)
        labels = torch.full_like(codec_ids, -100) if samples[0]["labels"] is not None else None
        for row, sample in enumerate(samples):
            start = length - len(sample["text"]) if left else 0
            for position, tokens in enumerate(sample["codec"], start=start):
                if tokens is None:
                    continue
                tokens = [tokens] if isinstance(tokens, int) else tokens
                codec_ids[row, position, : len(tokens)] = torch.tensor(tokens)
                codec_mask[row, position, : len(tokens)] = 1
            for position, tokens in enumerate(sample["labels"] or [], start=start):
                if tokens is not None:
                    labels[row, position] = torch.tensor(tokens)

        num_trailing = max(len(sample["trailing"]) for sample in samples)
        trailing_text_ids = torch.full((batch_size, num_trailing), self.text_pad_token_id, dtype=torch.long)
        trailing_text_mask = torch.zeros(batch_size, num_trailing, dtype=torch.long)
        for row, sample in enumerate(samples):
            trailing_text_ids[row, : len(sample["trailing"])] = torch.tensor(sample["trailing"], dtype=torch.long)
            trailing_text_mask[row, : len(sample["trailing"])] = 1

        data = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "codec_ids": codec_ids,
            "codec_mask": codec_mask,
            "trailing_text_ids": trailing_text_ids,
            "trailing_text_mask": trailing_text_mask,
        }
        if labels is not None:
            data["labels"] = labels
        return data

    def decode(
        self, audio_codes: "torch.Tensor", audio_codes_mask: "torch.Tensor | None" = None
    ) -> "torch.Tensor | list[torch.Tensor]":
        r"""
        Decodes generated audio codes into waveforms with the audio tokenizer.

        Args:
            audio_codes (`torch.Tensor` of shape `(batch_size, num_frames, num_code_groups)` or `(num_frames, num_code_groups)`):
                The codes `generate` returns (`Qwen3TTSGenerateOutput.audio_codes`), decoded as one batch, or one
                sample's codes.
            audio_codes_mask (`torch.Tensor` of shape `(batch_size, num_frames)`, *optional*):
                Mask of each sample's frames (`Qwen3TTSGenerateOutput.audio_codes_mask`). Without it, every row is
                decoded at full length.

        Returns:
            `list[torch.Tensor]` of 1D waveforms on CPU, one per row, or one waveform for one sample's codes.
        """
        audio_tokenizer = getattr(self, "audio_tokenizer", None)
        if audio_tokenizer is None:
            raise ValueError(f"{self.__class__.__name__} has no audio tokenizer, so codes cannot be decoded.")
        is_single = audio_codes.ndim == 2
        if is_single:
            audio_codes = audio_codes[None]
        if audio_codes_mask is None:
            audio_codes_mask = torch.ones(audio_codes.shape[:2], dtype=torch.long)

        if audio_codes.shape[1] == 0:
            # nothing was generated, and the codec's convolutions need at least one frame
            waveforms = [torch.zeros(0) for _ in range(audio_codes.shape[0])]
            return waveforms[0] if is_single else waveforms

        waveforms = []
        with torch.no_grad():
            audio_values = audio_tokenizer.decode(
                audio_codes.to(audio_tokenizer.device), return_dict=True
            ).audio_values
        for waveform, num_frames in zip(audio_values, audio_codes_mask.sum(-1).tolist()):
            waveforms.append(waveform[: num_frames * audio_tokenizer.config.frame_size].float().cpu())
        return waveforms[0] if is_single else waveforms

    @requires(backends=("soundfile",))
    def save_audio(
        self,
        audio: AudioInput,
        saving_path: str | Path | list[str | Path],
        sampling_rate: int | None = None,
    ):
        r"""
        Writes the generated waveform(s) to WAV file(s).

        audio (`torch.Tensor`, `np.ndarray` or a list of them):
            The waveform(s), as returned by [`~Qwen3TTSProcessor.decode`].
        saving_path (`str`, `Path` or a list of them):
            One path per waveform.
        sampling_rate (`int`, *optional*):
            Sampling rate of the waveforms, the feature extractor's (the audio tokenizer's) by default.
        """
        sampling_rate = self.feature_extractor.sampling_rate if sampling_rate is None else sampling_rate
        audio = make_list_of_audio(audio)
        if isinstance(saving_path, (str, Path)):
            saving_path = [saving_path]
        elif not (isinstance(saving_path, (list, tuple)) and all(isinstance(p, (str, Path)) for p in saving_path)):
            raise ValueError("Invalid input path. Please provide a string, or a list of strings")
        if len(audio) != len(saving_path):
            raise ValueError("The number of audio and saving paths must be the same")
        for audio_value, path in zip(audio, saving_path):
            if isinstance(audio_value, torch.Tensor):
                audio_value = audio_value.cpu().float().numpy()
            sf.write(path, audio_value, sampling_rate)


__all__ = ["Qwen3TTSProcessor"]
