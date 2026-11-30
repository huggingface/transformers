# Copyright 2026 AI4Bharat and The HuggingFace Inc. team. All rights reserved.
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
"""Tokenization class for IndicTrans2."""

import json
import os
from shutil import copyfile
from typing import Any

import sentencepiece as spm

from ...tokenization_python import AddedToken, PreTrainedTokenizer
from ...tokenization_utils_sentencepiece import SentencePieceBackend
from ...utils import logging
from ...utils.import_utils import requires


logger = logging.get_logger(__name__)

VOCAB_FILES_NAMES = {
    "vocab_file": "model.SRC",
    "target_spm_file": "model.TGT",
    "source_dict_file": "dict.SRC.json",
    "target_dict_file": "dict.TGT.json",
}


@requires(backends=("sentencepiece",))
class IndicTrans2Tokenizer(SentencePieceBackend):
    """
    Construct an IndicTrans2 tokenizer. Based on [SentencePiece](https://github.com/google/sentencepiece).

    IndicTrans2 has a source and a target side, each with its own SentencePiece model and its own fairseq dictionary.
    Text is split into pieces by the SentencePiece model and every piece is mapped to an id through the dictionary;
    pieces missing from the dictionary become `unk_token`. Source sequences have the form
    `[src_lang, tgt_lang, *pieces, eos]` and are padded on the left. Targets (`text_target`) use the target model and
    dictionary, have the form `[*pieces, eos]` and are padded on the right. `decode` always uses the target
    dictionary, since generated ids are target ids.

    The language tags (for example `eng_Latn` or `hin_Deva`) are plain entries of the source dictionary, not special
    tokens. Text normalization, transliteration and placeholder handling are done outside the tokenizer by
    `IndicProcessor` from [IndicTransToolkit](https://github.com/VarunGumma/IndicTransToolkit).

    This tokenizer inherits from [`SentencePieceBackend`] which contains most of the main methods. Users should refer
    to this superclass for more information regarding those methods.

    Args:
        vocab_file (`str`):
            Source-side SentencePiece model (`model.SRC`).
        target_spm_file (`str`):
            Target-side SentencePiece model (`model.TGT`).
        source_dict_file (`str`):
            Source-side fairseq dictionary as JSON, mapping pieces and language tags to ids (`dict.SRC.json`).
        target_dict_file (`str`):
            Target-side fairseq dictionary as JSON (`dict.TGT.json`).
        src_lang (`str`, *optional*, defaults to `"eng_Latn"`):
            Language tag of the source text.
        tgt_lang (`str`, *optional*, defaults to `"hin_Deva"`):
            Language tag of the translation to generate.
        bos_token (`str`, *optional*, defaults to `"<s>"`):
            The beginning of sequence token. It is not added to sequences.
        eos_token (`str`, *optional*, defaults to `"</s>"`):
            The end of sequence token.
        unk_token (`str`, *optional*, defaults to `"<unk>"`):
            The unknown token.
        pad_token (`str`, *optional*, defaults to `"<pad>"`):
            The token used for padding.
        sp_model_kwargs (`dict`, *optional*):
            Will be passed to the `SentencePieceProcessor.__init__()` method of both SentencePiece models.

    Examples:

    ```python
    >>> from transformers import IndicTrans2Tokenizer

    >>> tokenizer = IndicTrans2Tokenizer.from_pretrained(
    ...     "ai4bharat/indictrans2-en-indic-dist-200M", src_lang="eng_Latn", tgt_lang="hin_Deva"
    ... )
    >>> inputs = tokenizer(["Hello ."], text_target=["नमस्ते ।"], return_tensors="pt", padding=True)
    ```"""

    vocab_files_names = VOCAB_FILES_NAMES
    model_input_names = ["input_ids", "attention_mask"]
    padding_side = "left"

    def __init__(
        self,
        vocab_file,
        target_spm_file,
        source_dict_file,
        target_dict_file,
        src_lang="eng_Latn",
        tgt_lang="hin_Deva",
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
        pad_token="<pad>",
        sp_model_kwargs: dict[str, Any] | None = None,
        **kwargs,
    ) -> None:
        self.target_spm_file = target_spm_file
        self.source_dict_file = source_dict_file
        self.target_dict_file = target_dict_file
        self.source_encoder = load_json(source_dict_file)
        self.target_encoder = load_json(target_dict_file)
        self.source_decoder = {v: k for k, v in self.source_encoder.items()}
        self.target_decoder = {v: k for k, v in self.target_encoder.items()}
        self.target_sp_model = spm.SentencePieceProcessor(**(sp_model_kwargs or {}))
        self.target_sp_model.Load(target_spm_file)
        self._src_lang = src_lang
        self._tgt_lang = tgt_lang
        self.current_encoder = self.source_encoder
        self.current_decoder = self.source_decoder

        if sp_model_kwargs is not None:
            kwargs["sp_model_kwargs"] = sp_model_kwargs
        super().__init__(
            vocab_file=vocab_file,
            target_spm_file=target_spm_file,
            source_dict_file=source_dict_file,
            target_dict_file=target_dict_file,
            src_lang=src_lang,
            tgt_lang=tgt_lang,
            bos_token=bos_token,
            eos_token=eos_token,
            unk_token=unk_token,
            pad_token=pad_token,
            special_tokens_pattern="prefix_suffix",
            **kwargs,
        )
        self._switch_to_input_mode()

    @property
    def src_lang(self) -> str:
        return self._src_lang

    @src_lang.setter
    def src_lang(self, new_src_lang: str) -> None:
        self._src_lang = new_src_lang
        self._switch_to_input_mode()

    @property
    def tgt_lang(self) -> str:
        return self._tgt_lang

    @tgt_lang.setter
    def tgt_lang(self, new_tgt_lang: str) -> None:
        self._tgt_lang = new_tgt_lang
        self._switch_to_input_mode()

    def get_lang_id(self, lang: str) -> int:
        if lang not in self.source_encoder:
            raise ValueError(f"Language tag {lang} is not in the source dictionary {self.source_dict_file}")
        return self.source_encoder[lang]

    @property
    def vocab_size(self) -> int:
        return len(self.source_encoder)

    def get_vocab(self) -> dict[str, int]:
        return dict(self.source_encoder, **self._added_tokens_encoder)

    def _add_tokens(self, new_tokens: list[str] | list[AddedToken], special_tokens: bool = False) -> int:
        # `SentencePieceBackend._add_tokens` takes ids from the SentencePiece model, but ids here come from the
        # dictionaries, so use the vocabulary-based lookup of the Python backend.
        return PreTrainedTokenizer._add_tokens(self, new_tokens, special_tokens=special_tokens)

    def _tokenize(self, text: str, **kwargs) -> list[str]:
        return self.current_sp_model.encode(text, out_type=str)

    def _convert_token_to_id(self, token: str) -> int:
        return self.current_encoder.get(token, self.unk_token_id)

    def _convert_id_to_token(self, index: int) -> str:
        return self.current_decoder.get(index, self.unk_token)

    def _decode(self, token_ids, **kwargs) -> str:
        self._switch_to_target_mode()
        try:
            return super()._decode(token_ids, **kwargs)
        finally:
            self._switch_to_input_mode()

    def _switch_to_input_mode(self) -> None:
        self.current_sp_model = self.sp_model
        self.current_encoder = self.source_encoder
        self.current_decoder = self.source_decoder
        self.prefix_tokens = [self.get_lang_id(self.src_lang), self.get_lang_id(self.tgt_lang)]
        self.suffix_tokens = [self.eos_token_id]
        self.padding_side = self.__dict__.pop("_source_padding_side", self.padding_side)

    def _switch_to_target_mode(self) -> None:
        self.current_sp_model = self.target_sp_model
        self.current_encoder = self.target_encoder
        self.current_decoder = self.target_decoder
        self.prefix_tokens = []
        self.suffix_tokens = [self.eos_token_id]
        # Labels are padded on the right whatever the source padding side is.
        if "_source_padding_side" not in self.__dict__:
            self._source_padding_side = self.padding_side
        self.padding_side = "right"

    def _build_translation_inputs(self, raw_inputs, src_lang: str | None, tgt_lang: str | None, **extra_kwargs):
        """Used by the translation pipeline to prepare inputs for `generate`."""
        if src_lang is None or tgt_lang is None:
            raise ValueError("Translation requires a `src_lang` and a `tgt_lang` for this model")
        self._src_lang = src_lang
        self.tgt_lang = tgt_lang
        return self(raw_inputs, add_special_tokens=True, **extra_kwargs)

    def save_vocabulary(self, save_directory: str, filename_prefix: str | None = None) -> tuple[str, ...]:
        if not os.path.isdir(save_directory):
            logger.error(f"Vocabulary path ({save_directory}) should be a directory")
            return ()
        prefix = filename_prefix + "-" if filename_prefix else ""
        sources = {
            "vocab_file": (self.vocab_file, self.sp_model),
            "target_spm_file": (self.target_spm_file, self.target_sp_model),
            "source_dict_file": (self.source_dict_file, self.source_encoder),
            "target_dict_file": (self.target_dict_file, self.target_encoder),
        }
        saved_files = []
        for name, (original_path, content) in sources.items():
            out_path = os.path.join(save_directory, prefix + VOCAB_FILES_NAMES[name])
            if os.path.isfile(original_path):
                if os.path.abspath(original_path) != os.path.abspath(out_path):
                    copyfile(original_path, out_path)
            elif isinstance(content, dict):
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(content, f, ensure_ascii=False, indent=2)
            else:
                with open(out_path, "wb") as f:
                    f.write(content.serialized_model_proto())
            saved_files.append(out_path)
        return tuple(saved_files)


def load_json(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


__all__ = ["IndicTrans2Tokenizer"]
