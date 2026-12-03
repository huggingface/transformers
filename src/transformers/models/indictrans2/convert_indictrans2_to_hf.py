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

"""
Convert an original AI4Bharat IndicTrans2 checkpoint (remote-code `IndicTrans` format) to a native Transformers
checkpoint. The weight names already match, so only `config.json` and `generation_config.json` are rewritten; the
weights are loaded strictly and saved again with `save_pretrained`. The tokenizer keeps the original SentencePiece
models and dictionaries and gets a native `tokenizer_config.json`.

Reproducible Usage
==================

1) Convert a checkpoint from the Hub at the revision pinned in `ORIGINAL_REVISIONS`:

```
python src/transformers/models/indictrans2/convert_indictrans2_to_hf.py \
  --model_id ai4bharat/indictrans2-en-indic-dist-200M \
  --dst_dir indictrans2-en-indic-dist-200M-hf
```

2) Convert from a local copy of an original repository:

```
python src/transformers/models/indictrans2/convert_indictrans2_to_hf.py \
  --src_dir /path/to/indictrans2-en-indic-1B \
  --dst_dir indictrans2-en-indic-1B-hf
```
"""

import argparse
import json
import logging
import shutil
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

from transformers import GenerationConfig, IndicTrans2Config, IndicTrans2ForConditionalGeneration, IndicTrans2Tokenizer


logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

# Revisions the conversion was verified against.
ORIGINAL_REVISIONS = {
    "ai4bharat/indictrans2-en-indic-dist-200M": "2cfd0a20057756d756bf3e53528f492afc52f91a",
    "ai4bharat/indictrans2-indic-en-dist-200M": "d66a2122ad6d28184f3dc3797b652bd80ae3f65f",
    "ai4bharat/indictrans2-en-indic-1B": "89cd0007fd7b9e0693a2fd4404d187e07dac79fd",
}
# Tokenizer languages saved with each direction; users override them with `src_lang`/`tgt_lang`.
DEFAULT_LANGUAGES = {
    "en-indic": ("eng_Latn", "hin_Deva"),
    "indic-en": ("hin_Deva", "eng_Latn"),
    "indic-indic": ("hin_Deva", "tam_Taml"),
}

COPIED_KEYS = (
    "activation_dropout",
    "activation_function",
    "attention_dropout",
    "bos_token_id",
    "decoder_attention_heads",
    "decoder_ffn_dim",
    "decoder_layerdrop",
    "decoder_layers",
    "decoder_start_token_id",
    "dropout",
    "encoder_attention_heads",
    "encoder_ffn_dim",
    "encoder_layerdrop",
    "encoder_layers",
    "encoder_vocab_size",
    "eos_token_id",
    "init_std",
    "layernorm_embedding",
    "pad_token_id",
    "vocab_size",
)
# The original config spells some sizes once per side; the architecture needs both sides equal.
MERGED_KEYS = {
    "hidden_size": ("encoder_embed_dim", "decoder_embed_dim"),
    "max_position_embeddings": ("max_source_positions", "max_target_positions"),
    "vocab_size": ("vocab_size", "decoder_vocab_size"),
    "encoder_layers": ("encoder_layers", "num_hidden_layers"),
}
RENAMED_KEYS = {"share_decoder_input_output_embed": "tie_word_embeddings"}
# Switches that IndicTrans2 only supports with one value (pre-norm layers, scaled embeddings).
REQUIRED_VALUES = {
    "encoder_normalize_before": True,
    "decoder_normalize_before": True,
    "scale_embedding": True,
    "is_encoder_decoder": True,
}
# Remote-code pointers and loading metadata that must not reach the native config.
DROPPED_KEYS = {
    "_name_or_path",
    "name_or_path",
    "architectures",
    "attn_implementation",
    "auto_map",
    "model_type",
    "tokenizer_class",
    "torch_dtype",
    "transformers_version",
    "use_cache",
}


def convert_config(original: dict) -> IndicTrans2Config:
    known = set(COPIED_KEYS) | set(RENAMED_KEYS) | set(REQUIRED_VALUES) | DROPPED_KEYS
    known |= {key for pair in MERGED_KEYS.values() for key in pair}
    unknown = set(original) - known
    if unknown:
        raise ValueError(f"Unknown keys in the original config, refusing to drop them silently: {sorted(unknown)}")
    missing = ({key for pair in MERGED_KEYS.values() for key in pair} | set(RENAMED_KEYS)) - set(original)
    if missing:
        raise ValueError(f"The original config lacks keys the conversion needs: {sorted(missing)}")

    for key, value in REQUIRED_VALUES.items():
        if original.get(key, value) != value:
            raise ValueError(f"IndicTrans2 only supports `{key}={value}`, the original config has {original[key]}")

    kwargs = {key: original[key] for key in COPIED_KEYS if key in original}
    for new_key, (first, second) in MERGED_KEYS.items():
        if original[first] != original[second]:
            raise ValueError(
                f"`{first}`={original[first]} and `{second}`={original[second]} differ, but IndicTrans2 has a "
                f"single `{new_key}`"
            )
        kwargs[new_key] = original[first]
    for old_key, new_key in RENAMED_KEYS.items():
        kwargs[new_key] = original[old_key]
    return IndicTrans2Config(**kwargs)


def convert_generation_config(src_root: Path) -> GenerationConfig:
    with open(src_root / "generation_config.json", encoding="utf-8") as f:
        original = json.load(f)
    # num_beams=5 and max_length=256 are the settings of the usage example in the original model cards.
    return GenerationConfig(
        bos_token_id=original["bos_token_id"],
        decoder_start_token_id=original["decoder_start_token_id"],
        eos_token_id=original["eos_token_id"],
        pad_token_id=original["pad_token_id"],
        num_beams=5,
        max_length=256,
    )


def write_model(src_root: Path, dst_root: Path) -> IndicTrans2ForConditionalGeneration:
    with open(src_root / "config.json", encoding="utf-8") as f:
        config = convert_config(json.load(f))
    model = IndicTrans2ForConditionalGeneration(config)

    state_dict = load_file(src_root / "model.safetensors")
    if config.tie_word_embeddings and not torch.equal(
        state_dict["lm_head.weight"], state_dict["model.decoder.embed_tokens.weight"]
    ):
        raise ValueError("The config ties the head to the decoder embeddings, but the stored weights differ")
    load_result = model.load_state_dict(state_dict, strict=True)
    if load_result.missing_keys or load_result.unexpected_keys:
        raise ValueError(f"Missing: {load_result.missing_keys}, unexpected: {load_result.unexpected_keys}")

    model.generation_config = convert_generation_config(src_root)
    model.save_pretrained(dst_root)
    logger.info("Model saved to %s", dst_root)
    return model


def default_languages(name: str) -> tuple[str, str]:
    for direction, languages in DEFAULT_LANGUAGES.items():
        if direction in name:
            return languages
    raise ValueError(f"Cannot tell the translation direction of {name}; pass --src_lang and --tgt_lang")


def prepare_destination(src_root: Path, dst_root: Path, overwrite: bool) -> None:
    if src_root == dst_root or src_root.is_relative_to(dst_root) or dst_root.is_relative_to(src_root):
        raise ValueError(f"--dst_dir {dst_root} must not overlap the original checkpoint {src_root}")
    if dst_root.exists() and any(dst_root.iterdir()):
        if not overwrite:
            raise FileExistsError(f"{dst_root} already exists and is not empty. Pass --overwrite to replace it.")
        logger.info("Removing existing destination directory: %s", dst_root)
        shutil.rmtree(dst_root)


def write_tokenizer(src_root: Path, dst_root: Path, src_lang: str, tgt_lang: str) -> None:
    with open(src_root / "tokenizer_config.json", encoding="utf-8") as f:
        original = json.load(f)
    tokenizer = IndicTrans2Tokenizer(
        vocab_file=str(src_root / "model.SRC"),
        target_spm_file=str(src_root / "model.TGT"),
        source_dict_file=str(src_root / "dict.SRC.json"),
        target_dict_file=str(src_root / "dict.TGT.json"),
        src_lang=src_lang,
        tgt_lang=tgt_lang,
        model_max_length=original["model_max_length"],
        clean_up_tokenization_spaces=original["clean_up_tokenization_spaces"],
    )
    tokenizer.save_pretrained(dst_root)
    logger.info("Tokenizer saved to %s", dst_root)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert an original IndicTrans2 checkpoint to Transformers.")
    parser.add_argument(
        "--model_id", default=None, help="Original Hub repository, e.g. ai4bharat/indictrans2-en-indic-1B"
    )
    parser.add_argument("--revision", default=None, help="Hub revision; defaults to the one in ORIGINAL_REVISIONS")
    parser.add_argument("--src_dir", default=None, help="Local copy of an original repository (instead of --model_id)")
    parser.add_argument("--dst_dir", required=True, help="Destination directory for the converted checkpoint")
    parser.add_argument("--overwrite", action="store_true", help="Replace a non-empty --dst_dir")
    parser.add_argument("--src_lang", default=None, help="Default source language of the tokenizer, e.g. eng_Latn")
    parser.add_argument("--tgt_lang", default=None, help="Default target language of the tokenizer, e.g. hin_Deva")
    parser.add_argument("--push_to_hub", default=None, help="Hub repository to push the converted checkpoint to")
    args = parser.parse_args()

    if args.model_id:
        revision = args.revision or ORIGINAL_REVISIONS.get(args.model_id)
        src_root = Path(
            snapshot_download(
                args.model_id,
                revision=revision,
                allow_patterns=[
                    "config.json",
                    "generation_config.json",
                    "model.safetensors",
                    "tokenizer_config.json",
                    "model.SRC",
                    "model.TGT",
                    "dict.SRC.json",
                    "dict.TGT.json",
                ],
            )
        ).resolve()
    elif args.src_dir:
        src_root = Path(args.src_dir).resolve()
    else:
        raise ValueError("Either --model_id or --src_dir must be provided")

    src_lang, tgt_lang = args.src_lang, args.tgt_lang
    if src_lang is None or tgt_lang is None:
        default_src_lang, default_tgt_lang = default_languages(args.model_id or src_root.name)
        src_lang, tgt_lang = src_lang or default_src_lang, tgt_lang or default_tgt_lang
    dst_root = Path(args.dst_dir).resolve()
    prepare_destination(src_root, dst_root, args.overwrite)

    model = write_model(src_root, dst_root)
    write_tokenizer(src_root, dst_root, src_lang, tgt_lang)

    # Reload to check the checkpoint round-trips without remote code.
    IndicTrans2ForConditionalGeneration.from_pretrained(dst_root)
    tokenizer = IndicTrans2Tokenizer.from_pretrained(dst_root)

    if args.push_to_hub:
        model.push_to_hub(args.push_to_hub)
        tokenizer.push_to_hub(args.push_to_hub)


if __name__ == "__main__":
    main()
