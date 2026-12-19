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
"""Tokenization class for HyenaDNA."""

from ...tokenization_python import PreTrainedTokenizer
from ...utils import logging


logger = logging.get_logger(__name__)


# The vocabulary of the released checkpoints: special tokens, then one token per nucleotide
VOCAB = {
    "[CLS]": 0,
    "[SEP]": 1,
    "[BOS]": 2,
    "[MASK]": 3,
    "[PAD]": 4,
    "[RESERVED]": 5,
    "[UNK]": 6,
    "A": 7,
    "C": 8,
    "G": 9,
    "T": 10,
    "N": 11,
}


class HyenaDNATokenizer(PreTrainedTokenizer):
    r"""
    Construct a HyenaDNA tokenizer, which splits a DNA sequence into single nucleotides. `A`, `C`, `G`, `T` and `N`
    each have their own token; any other character, lowercase nucleotides included, becomes `[UNK]`. `[SEP]` is
    appended to every sequence.

    This tokenizer inherits from [`PreTrainedTokenizer`] which contains most of the main methods. Users should refer
    to this superclass for more information regarding those methods.

    Args:
        bos_token (`str`, *optional*, defaults to `"[BOS]"`):
            The beginning of sequence token.
        eos_token (`str`, *optional*, defaults to `"[SEP]"`):
            The end of sequence token, appended to every sequence.
        sep_token (`str`, *optional*, defaults to `"[SEP]"`):
            The separator token.
        cls_token (`str`, *optional*, defaults to `"[CLS]"`):
            The classifier token.
        pad_token (`str`, *optional*, defaults to `"[PAD]"`):
            The token used for padding.
        mask_token (`str`, *optional*, defaults to `"[MASK]"`):
            The token used for masking values.
        unk_token (`str`, *optional*, defaults to `"[UNK]"`):
            The unknown token, used for every character outside the vocabulary.
        padding_side (`str`, *optional*, defaults to `"left"`):
            The side on which the model should have padding applied. The released checkpoints were trained with
            left padding.
    """

    model_input_names = ["input_ids"]

    def __init__(
        self,
        bos_token="[BOS]",
        eos_token="[SEP]",
        sep_token="[SEP]",
        cls_token="[CLS]",
        pad_token="[PAD]",
        mask_token="[MASK]",
        unk_token="[UNK]",
        padding_side="left",
        **kwargs,
    ):
        # The vocabulary must exist before the parent constructor registers the special tokens
        self._vocab = dict(VOCAB)
        self._ids_to_tokens = {index: token for token, index in self._vocab.items()}
        super().__init__(
            bos_token=bos_token,
            eos_token=eos_token,
            sep_token=sep_token,
            cls_token=cls_token,
            pad_token=pad_token,
            mask_token=mask_token,
            unk_token=unk_token,
            padding_side=padding_side,
            special_tokens_pattern="eos",
            **kwargs,
        )

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab, **self.added_tokens_encoder)

    def _tokenize(self, text: str) -> list[str]:
        return list(text)

    def _convert_token_to_id(self, token: str) -> int:
        return self._vocab.get(token, self._vocab[str(self.unk_token)])

    def _convert_id_to_token(self, index: int) -> str:
        return self._ids_to_tokens.get(index, str(self.unk_token))

    def convert_tokens_to_string(self, tokens: list[str]) -> str:
        return "".join(tokens)

    def save_vocabulary(self, save_directory: str, filename_prefix: str | None = None) -> tuple[str, ...]:
        # The vocabulary is fixed, so there is no vocabulary file to save
        return ()


__all__ = ["HyenaDNATokenizer"]
