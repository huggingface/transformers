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
import torch

from transformers.models.dyhead.modeling_dyhead import DyHeadConfig, DyHeadForObjectDetection


def convert_checkpoint(path):
    state = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
    converted = {"scales": torch.stack([state.pop(f"bbox_head.scales.{i}.scale") for i in range(5)])}
    for key, value in state.items():
        if key.startswith("neck.0."):
            key = key.removeprefix("neck.0.").replace(".conv.", ".")
        key = (
            key.removeprefix("neck.1.")
            .replace("task_attn_module.conv1.conv.", "task_attn_module.1.")
            .replace("task_attn_module.conv2.conv.", "task_attn_module.3.")
        )
        name = key.removeprefix("bbox_head.") if key.startswith("bbox_head.") else "dyhead." + key
        converted[name] = value
    model = DyHeadForObjectDetection(DyHeadConfig(num_labels=80))
    model.load_state_dict(converted, strict=True)
    return model.eval()


if __name__ == "__main__":
    import argparse

    from transformers.models.dyhead.image_processing_dyhead import DyHeadImageProcessor

    parser = argparse.ArgumentParser(description="Convert the MMDetection ATSS R50 DyHead reproduction")
    parser.add_argument("checkpoint")
    parser.add_argument("output_dir")
    args = parser.parse_args()
    convert_checkpoint(args.checkpoint).save_pretrained(args.output_dir)
    DyHeadImageProcessor().save_pretrained(args.output_dir)
