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

import argparse
import json
import math
import os

from transformers import (
    AutoTokenizer,
    GenerationConfig,
    ZacFeatureExtractor,
    Zonos3SmallConfig,
    Zonos3SmallProcessor,
)


# The weights load as they are, through the `zonos3_small` entry of `conversion_mapping.py`. This script writes the
# three JSON files the checkpoint repo needs: every key the files already hold keeps its value, keys are only added.
CONFIG_RENAMES = {
    "block_attnres_block_size": "attention_residual_block_size",
    "text_pad_token_id": "audio_token_id",
    "refcomp_x": "audio_latents_per_token",
}

# config fields of the original layout the model does not read, with the only value it supports
UNUSED_CONFIG_FIELDS = {
    "refcomp_encoder": "transformer",
    "speaker_enabled": False,
    "embedding_norm": True,
}

AUDIO_TOKENIZER_REPO = "Zyphra/ZAC-1"


def read_json(directory: str, name: str) -> dict:
    with open(os.path.join(directory, name), encoding="utf-8") as f:
        return json.load(f)


def add_keys(original: dict, new: dict) -> dict:
    """`original` plus the keys of `new` it does not hold (recursively): no key is removed, no value is changed."""
    merged = dict(original)
    for key, value in new.items():
        if key not in original:
            merged[key] = value
        elif isinstance(original[key], dict) and isinstance(value, dict):
            merged[key] = add_keys(original[key], value)
        elif original[key] != value:
            raise ValueError(f"`{key}` is {original[key]!r} in the checkpoint, the port needs {value!r}.")
    return merged


def write_json(directory: str, name: str, content: dict):
    with open(os.path.join(directory, name), "w", encoding="utf-8") as f:
        f.write(json.dumps(content, indent=2, ensure_ascii=False) + "\n")


def convert_config(input_dir: str, tokenizer) -> dict:
    original = read_json(input_dir, "config.json")
    if original["model_type"] != "zonos3_small":
        raise ValueError("Expected a `zonos3_small` checkpoint.")
    unused = {**UNUSED_CONFIG_FIELDS, "codebook_sizes": [original["codebook_size"]] * original["num_codebooks"]}
    for key, supported in unused.items():
        if original[key] != supported:
            raise ValueError(f"`{key}` must be {supported!r}: the model only implements that value.")
    # the audio encoder shares the decoder's head size
    if original["refcomp_enc_head_dim"] != original["head_dim"]:
        raise ValueError("Expected `refcomp_enc_head_dim == head_dim`.")
    added = {new: original[old] for old, new in CONFIG_RENAMES.items()}
    added["audio_config"] = {
        "model_type": "zonos3_small_audio_encoder",
        "audio_latent_size": original["refcomp_latent_dim"],
        "hidden_size": original["refcomp_enc_dim"],
        # 0 means the original's derived size: 2.75 * the hidden size, rounded up to a multiple of 64
        "intermediate_size": original["refcomp_enc_ffn"] or 64 * math.ceil(2.75 * original["refcomp_enc_dim"] / 64),
        "num_hidden_layers": original["refcomp_enc_layers"],
        "num_attention_heads": original["refcomp_enc_dim"] // original["refcomp_enc_head_dim"],
        "hidden_act": original["hidden_act"],
        "rms_norm_eps": original["rms_norm_eps"],
        "qk_norm_eps": original["qk_norm_eps"],
    }
    added["audio_stream_eos_id"] = original["audio_eos_token_id"]
    added["audio_stream_bos_id"] = original["audio_pad_token_id"]
    added["audio_start_token_id"] = tokenizer.convert_tokens_to_ids("⟨audio⟩")
    if added["audio_start_token_id"] == tokenizer.unk_token_id:
        raise ValueError("The tokenizer has no `⟨audio⟩` token.")
    Zonos3SmallConfig(**{**original, **added})  # validates the merged fields
    return add_keys(original, added)


def convert_generation_config(input_dir: str, config: dict) -> dict:
    # the original decoder's audio sampling settings; text generation (ASR, chat) passes `do_sample=False`
    generation_config = GenerationConfig(
        pad_token_id=0,  # the tokenizer's `<|zonos_pad|>`
        # a sampled context-audio placeholder would open a context-audio position without audio
        suppress_tokens=[config["context_audio_token_id"]],
        do_sample=True,
        temperature=1.2,
        top_k=240,
        top_p=0.8,
        max_new_tokens=2048,
        # ZONOS3 fields: the frames and codebooks `repetition_penalty` applies to, when it is set
        repetition_window=96,
        repetition_codebooks=6,
    )
    added = generation_config.to_diff_dict()
    added.pop("transformers_version", None)
    return add_keys(read_json(input_dir, "generation_config.json"), added)


def convert_processor_config(input_dir: str, config: dict, tokenizer, audio_tokenizer_repo: str) -> dict:
    original = read_json(input_dir, "processor_config.json")
    with open(os.path.join(input_dir, "chat_template.jinja"), encoding="utf-8") as f:
        chat_template = f.read()
    processor = Zonos3SmallProcessor(
        tokenizer,
        ZacFeatureExtractor.from_pretrained(audio_tokenizer_repo),
        chat_template=chat_template,
        # the token layout comes from the model config, so `processor_config.json` and `config.json` agree
        num_codebooks=config["num_codebooks"],
        audio_stream_eos_id=config["audio_stream_eos_id"],
        audio_stream_bos_id=config["audio_stream_bos_id"],
        # the original's `refcomp_x` (listened audio) and `refcomp_x_tts` (voice references)
        audio_latents_stride=original["refcomp_x"],
        tts_audio_latents_stride=original["refcomp_x_tts"],
        audio_token=tokenizer.convert_ids_to_tokens(config["audio_token_id"]),
        context_audio_token=tokenizer.convert_ids_to_tokens(config["context_audio_token_id"]),
    )
    converted = add_keys(original, json.loads(processor.to_json_string()))
    # the codec the processor loads
    converted["audio_tokenizer"] = {
        "audio_tokenizer_class": "ZacModel",
        "audio_tokenizer_name_or_path": audio_tokenizer_repo,
    }
    return converted


def convert(input_dir: str, output_dir: str, audio_tokenizer_repo: str):
    os.makedirs(output_dir, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(input_dir)
    config = convert_config(input_dir, tokenizer)
    write_json(output_dir, "config.json", config)
    write_json(output_dir, "generation_config.json", convert_generation_config(input_dir, config))
    write_json(
        output_dir,
        "processor_config.json",
        convert_processor_config(input_dir, config, tokenizer, audio_tokenizer_repo),
    )
    print(f"Saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Write the transformers config files of a ZONOS3-Small checkpoint; its weights are not rewritten."
    )
    parser.add_argument("--input_dir", required=True, help="Local snapshot of the checkpoint.")
    parser.add_argument("--output_dir", required=True, help="Where to write the three JSON files.")
    parser.add_argument(
        "--audio_tokenizer_repo", default=AUDIO_TOKENIZER_REPO, help="ZAC-1 repo (codec and feature extractor)."
    )
    args = parser.parse_args()
    convert(args.input_dir, args.output_dir, args.audio_tokenizer_repo)
