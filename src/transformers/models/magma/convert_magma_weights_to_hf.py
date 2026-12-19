# Copyright 2026 Microsoft Research and the HuggingFace Inc. team. All rights reserved.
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
r"""
Convert the original Magma checkpoint to a native Transformers one.

The original `microsoft/Magma-8B` builds its vision tower with `open_clip`, so its ConvNeXt weights carry timm's
names (`trunk.stem`, `trunk.stages.*.blocks.*`, `gamma`). This script renames them to [`ConvNextModel`]'s, flattens
the projector's `nn.Sequential` into the two named linears the llava family uses, and moves the learned row
separator onto the model as `image_newline`, the family's name for that tensor.

Usage:

```bash
python src/transformers/models/magma/convert_magma_weights_to_hf.py \
    --input_dir microsoft/Magma-8B \
    --output_dir Magma-8B-hf
```
"""

import argparse
import gc
import json
import os
import re

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

from transformers import (
    AutoTokenizer,
    MagmaConfig,
    MagmaForConditionalGeneration,
    MagmaImageProcessor,
    MagmaProcessor,
)


# fmt: off
VISION_KEY_MAPPING = {
    # timm builds the stem as Sequential(Conv2d, LayerNorm2d); Transformers names the two parts.
    r"^trunk\.stem\.0\.(weight|bias)$":                              r"embeddings.patch_embeddings.\1",
    r"^trunk\.stem\.1\.(weight|bias)$":                              r"embeddings.layernorm.\1",
    # Both keep the downsample as Sequential(norm, conv), so only the container is renamed.
    r"^trunk\.stages\.(\d+)\.downsample\.(\d+)\.(weight|bias)$":     r"encoder.stages.\1.downsampling_layer.\2.\3",
    r"^trunk\.stages\.(\d+)\.blocks\.(\d+)\.gamma$":                 r"encoder.stages.\1.layers.\2.layer_scale_parameter",
    r"^trunk\.stages\.(\d+)\.blocks\.(\d+)\.conv_dw\.(weight|bias)$": r"encoder.stages.\1.layers.\2.dwconv.\3",
    r"^trunk\.stages\.(\d+)\.blocks\.(\d+)\.norm\.(weight|bias)$":   r"encoder.stages.\1.layers.\2.layernorm.\3",
    r"^trunk\.stages\.(\d+)\.blocks\.(\d+)\.mlp\.fc1\.(weight|bias)$": r"encoder.stages.\1.layers.\2.pwconv1.\3",
    r"^trunk\.stages\.(\d+)\.blocks\.(\d+)\.mlp\.fc2\.(weight|bias)$": r"encoder.stages.\1.layers.\2.pwconv2.\3",
}
# fmt: on


def convert_vision_key(key: str) -> str:
    """Renames one key of the open_clip ConvNeXt trunk to its [`ConvNextModel`] name."""
    for pattern, replacement in VISION_KEY_MAPPING.items():
        new_key, replaced = re.subn(pattern, replacement, key)
        if replaced:
            return new_key
    raise ValueError(f"No mapping for vision tower key {key!r}. The checkpoint's layout may have changed.")


def convert_state_dict(original_state_dict: dict[str, torch.Tensor], config: MagmaConfig) -> dict[str, torch.Tensor]:
    new_state_dict = {}
    for key, value in original_state_dict.items():
        if key.startswith("vision_tower.clip_vision_model."):
            trunk_key = key[len("vision_tower.clip_vision_model.") :]
            new_state_dict[f"model.vision_tower.{convert_vision_key(trunk_key)}"] = value
        elif key.startswith("multi_modal_projector.proj.0."):
            new_state_dict[key.replace("multi_modal_projector.proj.0.", "model.multi_modal_projector.linear_1.")] = (
                value
            )
        elif key.startswith("multi_modal_projector.proj.2."):
            new_state_dict[key.replace("multi_modal_projector.proj.2.", "model.multi_modal_projector.linear_2.")] = (
                value
            )
        elif key == "multi_modal_projector.row_seperator":
            # `(1, 1, hidden_size)` in the original code, stored flat here as the llava family does.
            new_state_dict["model.image_newline"] = value.reshape(-1)
        elif key == "language_model.lm_head.weight":
            new_state_dict["lm_head.weight"] = value
        elif key.startswith("language_model.model."):
            new_state_dict[key.replace("language_model.model.", "model.language_model.")] = value
        else:
            raise ValueError(f"Unexpected key {key!r} in the original checkpoint.")

    # [`ConvNextModel`] ends with a layernorm that it applies only to its *pooled* output. Magma reads the dense
    # feature map instead (`clip_vis_dense` in the original code) and never pools, and open_clip keeps no equivalent
    # norm on the trunk, so the original checkpoint has nothing to put here. It is set to the identity rather than
    # left out, so the converted checkpoint loads strictly and never depends on a random initialization.
    trunk_width = config.vision_config.hidden_sizes[-1]
    dtype = config.dtype if config.dtype is not None else torch.float32
    new_state_dict["model.vision_tower.layernorm.weight"] = torch.ones(trunk_width, dtype=dtype)
    new_state_dict["model.vision_tower.layernorm.bias"] = torch.zeros(trunk_width, dtype=dtype)

    return new_state_dict


def write_model(input_dir: str, output_dir: str, push_to_hub: bool = False):
    if not os.path.isdir(input_dir):
        input_dir = snapshot_download(input_dir, allow_patterns=["*.json", "*.safetensors", "tokenizer*"])

    with open(os.path.join(input_dir, "config.json"), encoding="utf-8") as f:
        original_config = json.load(f)
    original_vision_config = original_config["vision_config"]

    config = MagmaConfig(
        text_config=original_config["text_config"],
        vision_config={
            "model_type": "convnext",
            # ConvNeXt-XXLarge, the trunk of laion/CLIP-convnext_xxlarge-laion2B-s34B-b82K-augreg.
            "depths": [3, 4, 30, 3],
            "hidden_sizes": [384, 768, 1536, 3072],
            "image_size": original_vision_config["img_size"],
        },
        image_token_index=original_config["image_token_id"],
        projector_hidden_act="gelu",  # the original `mm_projector_type` is "mlp2x_gelu"
    )
    if original_vision_config["img_anyres_strategy"] != "crop":
        raise ValueError(
            f"Only the 'crop' anyres strategy is supported, got {original_vision_config['img_anyres_strategy']!r}."
        )

    original_state_dict = {}
    for shard in sorted(f for f in os.listdir(input_dir) if f.endswith(".safetensors")):
        original_state_dict.update(load_file(os.path.join(input_dir, shard)))

    state_dict = convert_state_dict(original_state_dict, config)
    del original_state_dict
    gc.collect()

    with torch.device("meta"):
        model = MagmaForConditionalGeneration(config)
    model.load_state_dict(state_dict, strict=True, assign=True)
    model.save_pretrained(output_dir)

    tokenizer = AutoTokenizer.from_pretrained(input_dir)
    processor = MagmaProcessor(
        image_processor=MagmaImageProcessor(
            base_img_size=original_vision_config["img_size"],
            size={"height": original_vision_config["img_size"], "width": original_vision_config["img_size"]},
            max_num_crops=original_vision_config["max_num_crops"],
        ),
        tokenizer=tokenizer,
        # ConvNeXt downsamples by 4 in the stem and by 2 between each of its four stages.
        patch_size=32,
    )
    processor.save_pretrained(output_dir)

    if push_to_hub:
        model.push_to_hub(output_dir)
        processor.push_to_hub(output_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_dir",
        default="microsoft/Magma-8B",
        help="A local directory holding the original checkpoint, or its Hub repo id.",
    )
    parser.add_argument("--output_dir", required=True, help="Where to write the converted model and processor.")
    parser.add_argument("--push_to_hub", action="store_true", help="Also push the result to the Hub.")
    args = parser.parse_args()
    write_model(args.input_dir, args.output_dir, push_to_hub=args.push_to_hub)


if __name__ == "__main__":
    main()
