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
import re

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from transformers import (
    AutoTokenizer,
    GenerationConfig,
    ZacFeatureExtractor,
    Zonos3SmallConfig,
    Zonos3SmallProcessor,
)
from transformers.core_model_loading import PermuteForRope


# The weights load as they are, through the `zonos3_small` entry of `conversion_mapping.py`. This script writes the
# three JSON files the checkpoint repo needs: every key the files already hold keeps its value, keys are only added.
# It also adds the wave encoder's weights (the checkpoint's `wave_encoder.safetensors`) to the last shard, and to the index.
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

WAVE_ENCODER_RENAMES = {
    "norm1": "input_layernorm",
    "norm2": "post_attention_layernorm",
    "attention_out": "self_attn.o_proj",
    "attention_scale": "self_attn_layer_scale.scale",
    "ffn_scale": "mlp_layer_scale.scale",
    "ffn.0": "mlp.fc1",
    "ffn.3": "mlp.fc2",
}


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
    added["wave_encoder_config"] = convert_wave_encoder_config(os.path.join(input_dir, original["wave_encoder"]))
    Zonos3SmallConfig(**{**original, **added})  # validates the merged fields
    return add_keys(original, added)


def convert_wave_encoder_config(path: str) -> dict:
    with safe_open(path, framework="pt") as f:
        layout = json.loads(f.metadata()["layout"])
        stages = layout["stages"]
        widths = [f.get_slice(f"{stage['prefix']}.output_proj.weight").get_shape() for stage in stages]
        depths = [
            len({key.split(".layers.")[1].split(".")[0] for key in f.keys() if f"{stage['prefix']}.layers." in key})
            for stage in stages
        ]
        mlp_size = f.get_slice(f"{stages[0]['prefix']}.layers.0.ffn.0.weight").get_shape()[0]
    hidden_sizes = [hidden_size for _, hidden_size in widths]
    return {
        "model_type": "zonos3_small_wave_encoder",
        "sampling_rate": layout["sample_rate"],
        "frame_rate": layout["sample_rate"] // layout["frame_samples"],
        "patch_sizes": [layout["patch_samples"], *(stage["merge_after"] for stage in stages[:-1])],
        "hidden_sizes": hidden_sizes,
        "depths": depths,
        "sliding_windows": [stage["context"] for stage in stages],
        "lookahead": layout["lookahead"],
        "latent_size": widths[-1][0] * stages[-1]["merge_after"],
        "head_dim": hidden_sizes[0] // stages[0]["heads"],
        "mlp_ratio": mlp_size // hidden_sizes[0],
    }


def convert_wave_encoder(path: str, config: Zonos3SmallConfig) -> dict[str, torch.Tensor]:
    """
    The wave encoder's weights under the model's names. The fused query / key / value rows are split; a stage without
    an input projection gets the identity; the columns of the input projections follow the model's order of the merged
    tokens. The query and key rows are reordered from interleaved to rotate-half RoPE with the encoder's heads, then
    back with the decoder's: loading reorders every `self_attn` projection with the decoder's `head_dim`.
    """
    wave_config = config.wave_encoder_config
    to_rotate_half = PermuteForRope(subconfig_key="wave_encoder_config")
    to_saved = PermuteForRope(inverse=True)
    state_dict = {}
    with safe_open(path, framework="pt") as f:
        prefixes = [stage["prefix"] for stage in json.loads(f.metadata()["layout"])["stages"]]
        for key in f.keys():
            stage_idx = max(
                range(len(prefixes)), key=lambda idx: len(prefixes[idx]) * key.startswith(prefixes[idx] + ".")
            )
            name, tensor = key[len(prefixes[stage_idx]) + 1 :], f.get_tensor(key)
            target = f"model.wave_encoder.stages.{stage_idx}."
            if name.endswith("qkv.weight"):
                for proj, weight in zip(("q_proj", "k_proj", "v_proj"), tensor.chunk(3)):
                    if proj != "v_proj":
                        weight = to_saved._permute_for_rope(to_rotate_half._permute_for_rope(weight, config), config)
                    state_dict[target + name.replace("qkv", f"self_attn.{proj}")] = weight.contiguous()
                continue
            for old, new in WAVE_ENCODER_RENAMES.items():
                name = re.sub(rf"\.{re.escape(old)}(\.|$)", rf".{new}\1", name)
            state_dict[target + name] = tensor
    for stage_idx, (hidden_size, patch_size) in enumerate(zip(wave_config.hidden_sizes, wave_config.patch_sizes)):
        name = f"model.wave_encoder.stages.{stage_idx}.input_proj.weight"
        weight = state_dict.get(name, torch.eye(hidden_size))
        # the original stacks the merged tokens channel by channel, the model token by token
        state_dict[name] = weight.unflatten(1, (-1, patch_size)).transpose(1, 2).flatten(1).contiguous()
    return state_dict


def convert_generation_config(input_dir: str, config: dict) -> dict:
    # the original decoder's audio sampling settings; text generation (ASR, chat) passes `do_sample=False`
    generation_config = GenerationConfig(
        pad_token_id=0,  # the tokenizer's `<|zonos_pad|>`
        # a sampled context-audio placeholder would open a context-audio position without audio
        suppress_tokens=[config["context_audio_token_id"]],
        do_sample=True,
        temperature=0.75,
        top_k=80,
        top_p=0.69,
        repetition_penalty=2.4,
        max_new_tokens=2048,
        # ZONOS3 fields: the frames and codebooks `repetition_penalty` applies to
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
        audio_latents_stride=original.get("refcomp_x_asr") or original["refcomp_x"],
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
    path = os.path.join(input_dir, config["wave_encoder"])
    state_dict = convert_wave_encoder(path, Zonos3SmallConfig(**config))
    index = read_json(input_dir, "model.safetensors.index.json")
    last_shard = max(index["weight_map"].values())
    index["weight_map"].update(dict.fromkeys(state_dict, last_shard))
    index["metadata"]["total_size"] += sum(tensor.nbytes for tensor in state_dict.values())
    state_dict.update(load_file(os.path.join(input_dir, last_shard)))
    save_file(state_dict, os.path.join(output_dir, last_shard), metadata={"format": "pt"})
    write_json(output_dir, "model.safetensors.index.json", index)
    print(f"Saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Write the transformers config files and the last shard, with the wave encoder, of a ZONOS3-Small checkpoint."
    )
    parser.add_argument("--input_dir", required=True, help="Local snapshot of the checkpoint.")
    parser.add_argument("--output_dir", required=True, help="Where to write the JSON files and the last shard.")
    parser.add_argument(
        "--audio_tokenizer_repo", default=AUDIO_TOKENIZER_REPO, help="ZAC-1 repo (codec and feature extractor)."
    )
    args = parser.parse_args()
    convert(args.input_dir, args.output_dir, args.audio_tokenizer_repo)
