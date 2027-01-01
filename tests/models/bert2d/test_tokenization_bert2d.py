# Copyright 2027 The HuggingFace Team. All rights reserved.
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

import pytest

from transformers import AutoTokenizer, Bert2DTokenizer


@pytest.fixture
def tokenizer():
    tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "ev", "##ler", "##imiz", "##den", "okul", "."]
    return Bert2DTokenizer(vocab={token: i for i, token in enumerate(tokens)})


def test_piece_positions(tokenizer):
    encoded = tokenizer("ev evler evlerimiz evlerimizden")
    assert encoded["word_ids"] == [0, 1, 2, 2, 3, 3, 3, 4, 4, 4, 4, 5]
    assert encoded["subword_ids"] == [0, 0, 0, 1, 0, 2, 1, 0, 2, 2, 1, 0]


def test_pair_resets_word_numbering(tokenizer):
    encoded = tokenizer("evler", "okul evler")
    assert encoded["word_ids"] == [0, 1, 1, 2, 0, 1, 1, 2]
    assert encoded["subword_ids"] == [0, 0, 1, 0, 0, 0, 1, 0]


@pytest.mark.parametrize("side", ["left", "right"])
def test_padding(tokenizer, side):
    tokenizer.padding_side = side
    texts = ["evler", "okul evlerimiz"]
    direct = tokenizer(texts, padding=True)
    padded = tokenizer.pad([tokenizer(text) for text in texts], padding=True)
    for key in tokenizer.model_input_names:
        assert direct[key] == padded[key]
    offset = 2 if side == "left" else 0
    assert direct["word_ids"][0][offset : offset + 4] == [0, 1, 1, 2]
    assert direct["subword_ids"][0][offset : offset + 4] == [0, 0, 1, 0]


def test_round_trip(tokenizer, tmp_path):
    tokenizer.save_pretrained(tmp_path)
    loaded = AutoTokenizer.from_pretrained(tmp_path)
    assert isinstance(loaded, Bert2DTokenizer)
    assert loaded("evler [MASK].")["input_ids"] == [2, 5, 6, 4, 10, 3]
    assert loaded("evler [MASK].")["word_ids"] == [0, 1, 1, 2, 3, 4]


def test_truncation(tokenizer):
    encoded = tokenizer("evlerimizden okul", max_length=4, truncation=True)
    assert encoded["word_ids"] == [0, 1, 1, 2]
    assert encoded["subword_ids"] == [0, 0, 1, 0]
