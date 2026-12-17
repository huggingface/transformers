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
"""Convert the original MASA-R50 checkpoint (`masa_r50.pth`, MMDetection format) to Transformers.

Usage:
    python convert_masa_to_hf.py --checkpoint_path masa_r50.pth --pytorch_dump_folder_path ./masa-r50
"""

import argparse
import re

import torch

from transformers import MasaConfig, MasaForObjectTracking


KEY_MAPPING = [
    (r"^backbone\.conv1\.", "masa.backbone.embedder.embedder.convolution."),
    (r"^backbone\.bn1\.", "masa.backbone.embedder.embedder.normalization."),
    (
        r"^backbone\.layer(\d)\.(\d+)\.conv(\d)\.",
        lambda m: f"masa.backbone.encoder.stages.{int(m[1]) - 1}.layers.{m[2]}.layer.{int(m[3]) - 1}.convolution.",
    ),
    (
        r"^backbone\.layer(\d)\.(\d+)\.bn(\d)\.",
        lambda m: f"masa.backbone.encoder.stages.{int(m[1]) - 1}.layers.{m[2]}.layer.{int(m[3]) - 1}.normalization.",
    ),
    (
        r"^backbone\.layer(\d)\.(\d+)\.downsample\.0\.",
        lambda m: f"masa.backbone.encoder.stages.{int(m[1]) - 1}.layers.{m[2]}.shortcut.convolution.",
    ),
    (
        r"^backbone\.layer(\d)\.(\d+)\.downsample\.1\.",
        lambda m: f"masa.backbone.encoder.stages.{int(m[1]) - 1}.layers.{m[2]}.shortcut.normalization.",
    ),
    (r"^masa_adapter\.0\.(lateral_convs|fpn_convs)\.(\d+)\.conv\.", r"masa.adapter.fpn.\1.\2.conv."),
    (r"^masa_adapter\.0\.(lateral_convs|fpn_convs)\.(\d+)\.bn\.", r"masa.adapter.fpn.\1.\2.norm."),
    (r"^masa_adapter\.1\.", "masa.adapter.deform_fusion."),
    (r"^track_head\.embed_head\.convs\.(\d+)\.conv\.", r"track_head.convs.\1.conv."),
    (r"^track_head\.embed_head\.convs\.(\d+)\.gn\.", r"track_head.convs.\1.norm."),
    (r"^track_head\.embed_head\.fcs\.0\.", "track_head.fc."),
    (r"^track_head\.embed_head\.fc_embed\.", "track_head.fc_embed."),
]
# Only needed to detect objects, the boxes are given to the model.
IGNORED_PREFIXES = ("rpn_head.", "roi_head.")


def convert_state_dict(original_state_dict):
    new_state_dict = {}
    for key, value in original_state_dict.items():
        if key.startswith(IGNORED_PREFIXES):
            continue
        for pattern, replacement in KEY_MAPPING:
            if re.match(pattern, key):
                key = re.sub(pattern, replacement, key)
                break
        else:
            raise ValueError(f"Unexpected key {key}")
        new_state_dict[key] = value
    return new_state_dict


def convert_masa_checkpoint(checkpoint_path, pytorch_dump_folder_path=None, push_to_hub=False, repo_id=None):
    original = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    original = original.get("state_dict", original)

    model = MasaForObjectTracking(MasaConfig()).eval()
    missing, unexpected = model.load_state_dict(convert_state_dict(original), strict=False)
    if missing or unexpected:
        raise ValueError(f"missing: {missing}, unexpected: {unexpected}")
    print("Checkpoint loaded successfully")

    if pytorch_dump_folder_path is not None:
        model.save_pretrained(pytorch_dump_folder_path)
    if push_to_hub:
        model.push_to_hub(repo_id)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_path", type=str, required=True, help="Path to the original masa_r50.pth")
    parser.add_argument("--pytorch_dump_folder_path", type=str, default=None)
    parser.add_argument("--push_to_hub", action="store_true")
    parser.add_argument("--repo_id", type=str, default=None)
    args = parser.parse_args()
    convert_masa_checkpoint(args.checkpoint_path, args.pytorch_dump_folder_path, args.push_to_hub, args.repo_id)
