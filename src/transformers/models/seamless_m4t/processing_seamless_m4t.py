# Copyright 2023 The HuggingFace Inc. team.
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
"""
Audio/Text processor class for SeamlessM4T
"""

from ...audio_utils import AudioInput
from ...processing_utils import ProcessingKwargs, ProcessorMixin, TextKwargs, Unpack
from ...tokenization_utils_base import PreTokenizedInput, TextInput
from ...utils import auto_docstring, logging
from ...utils.deprecation import deprecate_attr


logger = logging.get_logger(__name__)


class DeprecatedSeamlessM4TTextKwargs(TextKwargs, total=False):
    """
    src_lang (`str`, *optional*):
        The source language code for the input text (e.g., "eng" for English, "fra" for French). This is used
        to set the language token at the beginning of the input sequence, which helps the model understand the
        input language for translation or transcription tasks.
    tgt_lang (`str`, *optional*):
        The target language code for the output (e.g., "eng" for English, "fra" for French). This is used to
        specify the desired output language for translation tasks. The model will generate text in this language.
    """

    src_lang: str | None
    tgt_lang: str | None


class DeprecatedSeamlessM4TProcessorKwargs(ProcessingKwargs, total=False):
    text_kwargs: DeprecatedSeamlessM4TTextKwargs


@auto_docstring
class SeamlessM4TProcessor(ProcessorMixin):
    def __init__(self, feature_extractor, tokenizer):
        super().__init__(feature_extractor, tokenizer)

    @auto_docstring(
        custom_intro="""
        Tokenizes `text` with the tokenizer or converts `audio` into `input_features` with the audio processor — the
        two inputs are mutually exclusive — and returns a `BatchEncoding`; `src_lang` and `tgt_lang` are forwarded to
        the tokenizer.
        """
    )
    def __call__(
        self,
        text: TextInput | PreTokenizedInput | list[TextInput] | list[PreTokenizedInput] | None = None,
        audio: AudioInput | None = None,
        **kwargs: Unpack[ProcessingKwargs],
    ):
        r"""
        Returns:
            [`BatchEncoding`]: A [`BatchEncoding`] with the following fields:

            - **input_ids** -- List of token ids to be fed to a model. Returned when `text` is not `None`.
            - **attention_mask** -- List of indices specifying which tokens should be attended to by the model (when
              `return_attention_mask=True` or if *"attention_mask"* is in `self.model_input_names` and if `text` is not
              `None`).
            - **input_features** -- Audio input features to be fed to a model. Returned when `audios` is not `None`.
        """
        if text is not None and audio is not None:
            raise ValueError(
                "Text and audios are mututally exclusive when passed to `SeamlessM4T`. Specify one or another."
            )

        # For BC.
        lang_kwargs = {key: kwargs.pop(key) for key in ("src_lang", "tgt_lang") if key in kwargs}
        if lang_kwargs:
            kwargs["text_kwargs"] = kwargs.get("text_kwargs", {}) | lang_kwargs

        return super().__call__(text=text, audio=audio, **kwargs)


__getattr__ = deprecate_attr(
    __name__,
    remove={
        "SeamlessM4TProcessorKwargs": (DeprecatedSeamlessM4TProcessorKwargs, "5.29.0"),
        "SeamlessM4TTextKwargs": (DeprecatedSeamlessM4TTextKwargs, "5.29.0"),
    },
)

__all__ = ["SeamlessM4TProcessor"]
