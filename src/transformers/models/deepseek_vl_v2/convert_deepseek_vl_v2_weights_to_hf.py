# Copyright 2026 Deepseek AI and The HuggingFace Team. All rights reserved.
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
Converts an original DeepSeek-VL2 checkpoint (deepseek-ai/deepseek-vl2-tiny, -small or deepseek-vl2) to the
Transformers format.

    python src/transformers/models/deepseek_vl_v2/convert_deepseek_vl_v2_weights_to_hf.py \
        --input_dir /path/to/deepseek-vl2-tiny --output_dir /path/to/deepseek-vl2-tiny-hf
"""

import argparse
import json
import os
import re
from collections import defaultdict

import torch
from safetensors import safe_open

from transformers import (
    AutoTokenizer,
    DeepseekVLV2Config,
    DeepseekVLV2ForConditionalGeneration,
    DeepseekVLV2ImageProcessor,
    DeepseekVLV2Processor,
)


# Keys of the timm attention-pooling head; DeepSeek-VL2 reads patch tokens and never runs it.
DROPPED_PREFIXES = ("vision.attn_pool.",)

RENAMES = [
    (r"^vision\.patch_embed\.proj\.", "model.vision_tower.embeddings.patch_embedding."),
    (r"^vision\.blocks\.(\d+)\.norm1\.", r"model.vision_tower.encoder.layers.\1.layer_norm1."),
    (r"^vision\.blocks\.(\d+)\.norm2\.", r"model.vision_tower.encoder.layers.\1.layer_norm2."),
    (r"^vision\.blocks\.(\d+)\.attn\.proj\.", r"model.vision_tower.encoder.layers.\1.self_attn.out_proj."),
    (r"^vision\.blocks\.(\d+)\.mlp\.", r"model.vision_tower.encoder.layers.\1.mlp."),
    (r"^vision\.norm\.", "model.vision_tower.post_layernorm."),
    (r"^projector\.layers\.0\.", "model.multi_modal_projector.linear_1."),
    (r"^projector\.layers\.2\.", "model.multi_modal_projector.linear_2."),
    (r"^image_newline$", "model.image_newline"),
    (r"^view_seperator$", "model.view_separator"),
    (r"^language\.lm_head\.", "lm_head."),
    (r"^language\.model\.", "model.language_model."),
]
# The original "deepseek" conversation style: optional system prompt + "\n\n", then "<|User|>: ...\n\n" and
# "<|Assistant|>: ...<｜end▁of▁sentence｜>" turns; an image is "<image>\n" in front of its text.
CHAT_TEMPLATE = (
    "{{ bos_token }}"
    "{%- if messages[0]['role'] == 'system' -%}"
    "{%- set system = messages[0]['content'] if messages[0]['content'] is string "
    "else messages[0]['content'] | selectattr('type', 'equalto', 'text') | map(attribute='text') | join('') -%}"
    "{%- if system %}{{ system }}\n\n{% endif -%}"
    "{%- set messages = messages[1:] -%}"
    "{%- endif -%}"
    "{%- for message in messages -%}"
    "{%- if message['role'] == 'user' %}<|User|>: {% else %}<|Assistant|>: {% endif -%}"
    "{%- if message['content'] is string %}{{ message['content'] }}"
    "{%- else %}{%- for item in message['content'] -%}"
    "{%- if item['type'] == 'image' %}<image>\n{% elif item['type'] == 'text' %}{{ item['text'] }}{% endif -%}"
    "{%- endfor %}{%- endif -%}"
    # Emitted as an expression: trim_blocks would eat the first newline written straight after a block tag.
    "{%- if message['role'] == 'user' %}{{ '\\n\\n' }}{% else %}{{ eos_token }}{% endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt %}<|Assistant|>:{% endif -%}"
)

QKV = re.compile(r"^vision\.blocks\.(\d+)\.attn\.qkv\.(weight|bias)$")
EXPERT = re.compile(r"^language\.model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")

# DeepseekV2Config defaults of the original code (deepseek_vl2/models/configuration_deepseek.py). The released
# configs lean on them: deepseek-vl2-small omits its vocab size, MLA dims and special token ids, and deepseek-vl2
# omits its layer and head counts.
ORIGINAL_TEXT_DEFAULTS = {
    "vocab_size": 102400, "num_hidden_layers": 30, "num_attention_heads": 32, "num_key_value_heads": 32,
    "max_position_embeddings": 2048, "kv_lora_rank": 512, "q_lora_rank": 1536, "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64, "v_head_dim": 128, "first_k_dense_replace": 0, "routed_scaling_factor": 1.0,
    "norm_topk_prob": False, "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "bos_token_id": 100000,
    "eos_token_id": 100001,
}  # fmt: skip


def convert_config(original: dict, image_token_id: int) -> DeepseekVLV2Config:
    # A key the released config sets to null keeps its null (q_lora_rank: null means no query compression).
    language = {**ORIGINAL_TEXT_DEFAULTS, **original["language_config"]}
    vision = original["vision_config"]
    if vision.get("model_name") != "siglip_so400m_patch14_384":
        raise ValueError(f"Only the SigLIP so400m/384 vision tower is supported, got {vision.get('model_name')}")

    text_keys = [
        "vocab_size", "hidden_size", "intermediate_size", "moe_intermediate_size", "num_hidden_layers",
        "num_attention_heads", "num_key_value_heads", "n_routed_experts", "n_shared_experts", "num_experts_per_tok",
        "n_group", "topk_group", "topk_method", "max_position_embeddings", "bos_token_id", "eos_token_id",
    ]  # fmt: skip
    text_config = {key: language[key] for key in text_keys if language.get(key) is not None}
    text_config["routed_scaling_factor"] = language["routed_scaling_factor"]
    text_config["rms_norm_eps"] = language["rms_norm_eps"]
    text_config["rope_parameters"] = {"rope_type": "default", "rope_theta": language["rope_theta"]}
    num_dense = language["first_k_dense_replace"]

    if language.get("use_mla") is False:
        # deepseek-vl2-tiny: plain multi-head attention over a DeepSeek MoE, the text model DeepSeek-OCR-2 uses.
        text_config["model_type"] = "deepseek_ocr2_text"
        text_config["mlp_layer_types"] = ["dense"] * num_dense + ["sparse"] * (
            language["num_hidden_layers"] - num_dense
        )
    else:
        # deepseek-vl2-small and deepseek-vl2: MLA without query compression.
        text_config["model_type"] = "deepseek_v3" if language.get("topk_method") == "noaux_tc" else "deepseek_v2"
        text_config["first_k_dense_replace"] = num_dense
        for key in ["kv_lora_rank", "q_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim"]:
            text_config[key] = language.get(key)
        if text_config["model_type"] == "deepseek_v3":
            text_config["norm_topk_prob"] = language["norm_topk_prob"]

    # Spelled out: sub-config defaults only apply when no vision_config is passed at all.
    vision_config = {
        "model_type": "siglip_vision_model",
        "hidden_size": vision["width"],
        "intermediate_size": 4304,
        "num_hidden_layers": vision["layers"],
        "num_attention_heads": 16,
        "image_size": 384,
        "patch_size": vision["patch_size"],
        "vision_use_head": False,
    }
    return DeepseekVLV2Config(
        vision_config=vision_config,
        text_config=text_config,
        image_token_id=image_token_id,
    )


def convert_state_dict(input_dir: str) -> dict[str, torch.Tensor]:
    with open(os.path.join(input_dir, "model.safetensors.index.json"), encoding="utf-8") as f:
        shards = sorted(set(json.load(f)["weight_map"].values()))

    state_dict = {}
    experts = defaultdict(dict)  # layer -> {(expert, proj): tensor}
    for shard in shards:
        with safe_open(os.path.join(input_dir, shard), framework="pt") as f:
            for key in f.keys():
                if key.startswith(DROPPED_PREFIXES):
                    continue
                tensor = f.get_tensor(key)
                if match := QKV.match(key):
                    layer, kind = match.groups()
                    prefix = f"model.vision_tower.encoder.layers.{layer}.self_attn"
                    for name, part in zip(("q_proj", "k_proj", "v_proj"), tensor.chunk(3, dim=0)):
                        state_dict[f"{prefix}.{name}.{kind}"] = part.contiguous()
                elif match := EXPERT.match(key):
                    layer, expert, proj = match.groups()
                    experts[int(layer)][(int(expert), proj)] = tensor
                elif key == "vision.pos_embed":
                    state_dict["model.vision_tower.embeddings.position_embedding.weight"] = tensor.squeeze(0)
                else:
                    new_key = key
                    for pattern, replacement in RENAMES:
                        new_key, count = re.subn(pattern, replacement, new_key)
                        if count:
                            break
                    else:
                        raise ValueError(f"No conversion rule for checkpoint key {key}")
                    state_dict[new_key] = tensor

    for layer, tensors in experts.items():
        num_experts = 1 + max(expert for expert, _ in tensors)
        prefix = f"model.language_model.layers.{layer}.mlp.experts"
        state_dict[f"{prefix}.gate_up_proj"] = torch.stack(
            [torch.cat([tensors[(e, "gate_proj")], tensors[(e, "up_proj")]], dim=0) for e in range(num_experts)]
        )
        state_dict[f"{prefix}.down_proj"] = torch.stack([tensors[(e, "down_proj")] for e in range(num_experts)])
    return state_dict


def convert(input_dir: str, output_dir: str, push_to_hub: str | None = None):
    if os.path.abspath(input_dir) == os.path.abspath(output_dir):
        raise ValueError("input_dir and output_dir must differ")
    # deepseek-vl2-small ships the 102400-token DeepSeek-V2 vocabulary, tiny and deepseek-vl2 a 129280-token one,
    # so the image token id differs per checkpoint.
    # Naming `<image>` as the image token keeps it findable as `tokenizer.image_token` after a save.
    tokenizer = AutoTokenizer.from_pretrained(input_dir, model_specific_special_tokens={"image_token": "<image>"})
    with open(os.path.join(input_dir, "config.json"), encoding="utf-8") as f:
        config = convert_config(json.load(f), image_token_id=tokenizer.image_token_id)

    with torch.device("meta"):
        model = DeepseekVLV2ForConditionalGeneration(config)
    # Everything is saved in bfloat16 except what the model always loads in float32: deepseek-vl2's router bias
    # (`e_score_correction_bias`) is released in float32, and a bfloat16 round trip would lose its precision.
    keep_fp32 = model._keep_in_fp32_modules_strict
    state_dict = {
        key: tensor if any(name in key for name in keep_fp32) else tensor.to(torch.bfloat16)
        for key, tensor in convert_state_dict(input_dir).items()
    }
    missing, unexpected = model.load_state_dict(state_dict, strict=False, assign=True)
    if missing or unexpected:
        raise ValueError(f"Conversion mismatch. Missing: {missing[:10]} Unexpected: {unexpected[:10]}")
    model.save_pretrained(output_dir)

    with open(os.path.join(input_dir, "processor_config.json"), encoding="utf-8") as f:
        candidate_resolutions = json.load(f)["candidate_resolutions"]
    processor = DeepseekVLV2Processor(
        image_processor=DeepseekVLV2ImageProcessor(candidate_resolutions=candidate_resolutions),
        tokenizer=tokenizer,
        chat_template=CHAT_TEMPLATE,
    )
    processor.save_pretrained(output_dir)
    print(f"Saved {len(state_dict)} tensors, config and processor to {output_dir}")

    if push_to_hub:
        model.push_to_hub(push_to_hub)
        processor.push_to_hub(push_to_hub)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True, help="Directory with the original DeepSeek-VL2 checkpoint")
    parser.add_argument("--output_dir", required=True, help="Where to write the Transformers checkpoint")
    parser.add_argument("--push_to_hub", default=None, help="Optional Hub repo id to upload the result to")
    args = parser.parse_args()
    convert(args.input_dir, args.output_dir, args.push_to_hub)
