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
"""Convert released SHI-Labs Compact Convolutional Transformer checkpoints."""

import argparse
import re
from pathlib import Path

import torch

from transformers import BitImageProcessor, CctConfig, CctForImageClassification
from transformers.image_utils import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD


MODEL_NAMES = (
    "cct_7_3x1_32",
    "cct_7_3x1_32_sine",
    "cct_7_3x1_32_c100",
    "cct_7_3x1_32_sine_c100",
    "cct_7_7x2_224_sine",
    "cct_14_7x2_224",
    "cct_14_7x2_384",
    "cct_14_7x2_384_fl",
)


def get_cct_config(model_name: str) -> CctConfig:
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unknown model {model_name}. Choose one of {MODEL_NAMES}.")
    _, layers, tokenizer, resolution, *suffix = model_name.split("_")
    kernel_size, conv_layers = map(int, tokenizer.split("x"))
    is_small = layers == "7"
    num_labels = 10 if resolution == "32" else (102 if is_small or "fl" in suffix else 1000)
    if "c100" in suffix:
        num_labels = 100
    config = CctConfig(
        image_size=int(resolution),
        hidden_size=256 if is_small else 384,
        num_hidden_layers=int(layers),
        num_attention_heads=4 if is_small else 6,
        intermediate_size=512 if is_small else 1152,
        num_conv_layers=conv_layers,
        conv_kernel_size=kernel_size,
        conv_stride=max(1, kernel_size // 2 - 1),
        conv_padding=max(1, kernel_size // 2),
        positional_embedding="sine" if "sine" in suffix else "learnable",
    )
    config.num_labels = num_labels
    return config


def convert_state_dict(state_dict: dict[str, torch.Tensor], config: CctConfig) -> dict[str, torch.Tensor]:
    """Rename the original tokenizer/classifier weights and split fused query/key/value projections."""
    converted = {}
    for key, value in state_dict.items():
        key = key.removeprefix("module.")
        if key.startswith("tokenizer.conv_layers."):
            key = key.replace("tokenizer.conv_layers.", "cct.embeddings.patch_embeddings.conv_layers.")
            key = re.sub(r"(conv_layers\.\d+)\.0\.", r"\1.convolution.", key)
        elif key == "classifier.positional_emb":
            key = "cct.embeddings.position_embeddings"
        elif key.startswith("classifier.attention_pool."):
            key = key.replace("classifier.attention_pool.", "cct.pooler.attention_pool.")
        elif key.startswith("classifier.norm."):
            key = key.replace("classifier.norm.", "cct.layernorm.")
        elif key.startswith("classifier.fc."):
            key = key.replace("classifier.fc.", "classifier.")
        elif match := re.fullmatch(r"classifier\.blocks\.(\d+)\.self_attn\.qkv\.weight", key):
            if value.shape != (3 * config.hidden_size, config.hidden_size):
                raise ValueError(f"Unexpected fused attention weight shape for {key}: {value.shape}.")
            for name, tensor in zip(("q_proj", "k_proj", "v_proj"), value.chunk(3, dim=0)):
                converted[f"cct.layers.{match[1]}.attention.{name}.weight"] = tensor.contiguous()
            continue
        elif key.startswith("classifier.blocks."):
            key = key.replace("classifier.blocks.", "cct.layers.")
            for old, new in (
                (".pre_norm.", ".layernorm_before."),
                (".norm1.", ".layernorm_after."),
                (".self_attn.proj.", ".attention.o_proj."),
                (".linear1.", ".mlp.fc1."),
                (".linear2.", ".mlp.fc2."),
            ):
                key = key.replace(old, new)
        else:
            raise ValueError(f"Unrecognized checkpoint key: {key}")
        if key in converted:
            raise ValueError(f"Duplicate converted checkpoint key: {key}")
        converted[key] = value
    return converted


@torch.no_grad()
def convert_cct_checkpoint(model_name: str, checkpoint_path: str, output_dir: str, label_file: str | None = None):
    config = get_cct_config(model_name)
    if label_file is not None:
        import json

        with open(label_file, encoding="utf-8") as handle:
            labels = json.load(handle)
        if len(labels) != config.num_labels:
            raise ValueError("The label file must contain one label per output class.")
        config.id2label = {int(key): value for key, value in labels.items()}
        config.label2id = {value: key for key, value in config.id2label.items()}
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state_dict = checkpoint.get("state_dict", checkpoint)
    model = CctForImageClassification(config).eval()
    model.load_state_dict(convert_state_dict(state_dict, config), strict=True)
    image_size = config.image_size
    is_cifar = image_size == 32
    mean = [0.4914, 0.4822, 0.4465] if is_cifar else IMAGENET_DEFAULT_MEAN
    std = [0.2470, 0.2435, 0.2616] if is_cifar else IMAGENET_DEFAULT_STD
    if config.num_labels == 100:
        mean, std = [0.5071, 0.4867, 0.4408], [0.2675, 0.2565, 0.2761]
    elif config.num_labels == 102:
        mean, std = [0.4353, 0.3773, 0.2872], [0.2966, 0.2455, 0.2698]
    # Both ImageNet evaluation recipes use a 0.9 crop; CIFAR and Flowers use 1.0.
    crop_pct = 0.9 if config.num_labels == 1000 else 1.0
    image_processor = BitImageProcessor(
        size={"shortest_edge": int(image_size / crop_pct)},
        crop_size={"height": image_size, "width": image_size},
        image_mean=mean,
        image_std=std,
    )
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    image_processor.save_pretrained(output_dir)
    return model, image_processor


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", choices=MODEL_NAMES, required=True)
    parser.add_argument(
        "--checkpoint-path", required=True, help="Local checkpoint from SHI-Labs/Compact-Transformers."
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--label-file", help="Optional JSON mapping from class indices to class names.")
    args = parser.parse_args()
    convert_cct_checkpoint(args.model_name, args.checkpoint_path, args.output_dir, args.label_file)
