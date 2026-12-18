# Copyright 2021 The Fairseq Authors and The HuggingFace Inc. team. All rights reserved.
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
"""Convert Meta's fairseq BART-LS checkpoint (model_100k.pt or model_gov.pt) and dict.txt to a local Transformers directory."""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

from transformers import BartLSConfig, BartLSForConditionalGeneration, RobertaTokenizer


def convert_tokenizer(dictionary: Path, config: BartLSConfig):
    # The fairseq dictionary stores GPT-2 BPE indices in frequency order, followed by the denoising tokens.
    bpe_path = hf_hub_download("openai-community/gpt2", "tokenizer.json")
    bpe = json.loads(Path(bpe_path).read_text(encoding="utf-8"))["model"]
    pieces = {index: token for token, index in bpe["vocab"].items()}
    tokens = ["<s>", "<pad>", "</s>", "<unk>"]
    for line in dictionary.read_text(encoding="utf-8").splitlines():
        symbol, _ = line.rsplit(" ", 1)
        tokens.append(pieces[int(symbol)] if symbol.isdecimal() else symbol)

    vocab = {token: index for index, token in enumerate(tokens)}
    if len(vocab) != len(tokens) or len(tokens) != config.vocab_size:
        raise ValueError("Expected the original BART-LS dictionary with 50602 distinct entries")
    merges = [tuple(pair.split()) if isinstance(pair, str) else tuple(pair) for pair in bpe["merges"]]
    return RobertaTokenizer(
        vocab=vocab,
        merges=merges,
        extra_special_tokens=[token for token in tokens if token.startswith("<sentinel_")],
        model_max_length=config.max_position_embeddings,
    )


def convert_checkpoint(checkpoint: Path, dictionary: Path, output_dir: Path):
    config = BartLSConfig()
    tokenizer = convert_tokenizer(dictionary, config)
    # The GovReport checkpoint also contains optimizer state. Map it without reading it into RAM.
    with torch.serialization.safe_globals([argparse.Namespace]):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)["model"]

    state.pop("encoder.version", None)
    state.pop("decoder.version", None)
    shared = state["encoder.embed_tokens.weight"]
    if not torch.equal(shared, state["decoder.embed_tokens.weight"]) or not torch.equal(
        shared, state.pop("decoder.output_projection.weight")
    ):
        raise ValueError("Expected tied encoder, decoder and output projection weights")

    state["shared.weight"] = shared
    model = BartLSForConditionalGeneration(config)
    model.model.load_state_dict(state, strict=True)
    model.tie_weights()
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dictionary", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    convert_checkpoint(**vars(parser.parse_args()))
