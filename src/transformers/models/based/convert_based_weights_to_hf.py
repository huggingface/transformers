# Copyright 2026 The HuggingFace Team. All rights reserved.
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
"""Convert an original HazyResearch BASED checkpoint to Transformers format."""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

from transformers import BasedConfig, BasedForCausalLM


def convert_config(source):
    layer_types = ["conv"] * source["n_layer"]
    for idx in source["alt_mixer_layers"]:
        layer_types[idx] = "linear_attention"
    for idx in source["alt_mixer_2_layers"]:
        layer_types[idx] = "sliding_attention"

    # The published config counts tokenizer entries, but the embedding and LM head include padding rows.
    multiple = source["pad_vocab_size_multiple"]
    return BasedConfig(
        vocab_size=((source["vocab_size"] + multiple - 1) // multiple) * multiple,
        hidden_size=source["n_embd"],
        intermediate_size=source["n_inner"],
        num_hidden_layers=source["n_layer"],
        num_attention_heads=source["n_head"],
        rms_norm_eps=source["layer_norm_epsilon"],
        max_position_embeddings=source["mixer"]["l_max"],
        conv_kernel_size=source["mixer"]["kernel_sizes"],
        conv_hidden_size=source["mixer"]["expand_proj"] * source["n_embd"] // 2,
        feature_dim=source["alt_mixer"]["feature_dim"],
        # The reference uses FlashAttention's inclusive (window_size // 2, 0) bounds.
        sliding_window=source["alt_mixer_2"]["window_size"] // 2 + 1,
        layer_types=layer_types,
        bos_token_id=source["bos_token_id"],
        eos_token_id=source["eos_token_id"],
        tie_word_embeddings=source["tie_word_embeddings"],
    )


def convert_state_dict(state, config):
    converted = {
        "model.embed_tokens.weight": state.pop("transformer.embeddings.word_embeddings.weight"),
        "model.norm.weight": state.pop("transformer.ln_f.weight"),
        "lm_head.weight": state.pop("lm_head.weight"),
    }
    for index, layer_type in enumerate(config.layer_types):
        src = f"transformer.layers.{index}."
        dst = f"model.layers.{index}."
        converted[dst + "input_layernorm.weight"] = state.pop(src + "norm1.weight")
        converted[dst + "post_attention_layernorm.weight"] = state.pop(src + "norm2.weight")
        up, gate = state.pop(src + "mlp.fc1.weight").chunk(2, dim=0)
        converted[dst + "mlp.up_proj.weight"] = up
        converted[dst + "mlp.gate_proj.weight"] = gate
        converted[dst + "mlp.down_proj.weight"] = state.pop(src + "mlp.fc2.weight")

        src += "mixer."
        if layer_type == "conv":
            for name in ("in_proj.weight", "in_proj.bias", "out_proj.weight", "out_proj.bias"):
                converted[dst + "conv." + name] = state.pop(src + name)
            converted[dst + "conv.conv.weight"] = state.pop(src + "conv.conv.weight")
        elif layer_type == "linear_attention":
            for name in ("q", "k", "v"):
                converted[dst + f"linear_attn.{name}_proj.weight"] = state.pop(src + f"proj_{name}.weight")
            converted[dst + "linear_attn.o_proj.weight"] = state.pop(src + "out_proj.weight")
        else:
            qkv = state.pop(src + "Wqkv.weight").chunk(3, dim=0)
            for name, weight in zip(("q", "k", "v"), qkv):
                converted[dst + f"self_attn.{name}_proj.weight"] = weight
            converted[dst + "self_attn.o_proj.weight"] = state.pop(src + "out_proj.weight")
    if state:
        raise ValueError(f"Unexpected checkpoint keys: {list(state)}")
    return converted


def convert_checkpoint(checkpoint, output_dir):
    def resolve(filename):
        if Path(checkpoint).is_dir():
            return Path(checkpoint) / filename
        return Path(hf_hub_download(checkpoint, filename))

    config = convert_config(json.loads(resolve("config.json").read_text()))
    state = torch.load(resolve("pytorch_model.bin"), map_location="cpu", weights_only=True)
    with torch.device("meta"):
        model = BasedForCausalLM(config)
    model.load_state_dict(convert_state_dict(state, config), strict=True, assign=True)
    model.tie_weights()
    model.save_pretrained(output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="hazyresearch/based-360m", help="Original Hub ID or local directory")
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    convert_checkpoint(args.checkpoint, args.output_dir)
