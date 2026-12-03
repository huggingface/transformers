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
"""Convert original BEiT-3 checkpoints (https://github.com/microsoft/unilm/tree/master/beit3) to the Transformers format.

Example:

```bash
python src/transformers/models/beit3/convert_beit3_original_to_pytorch.py \
    --checkpoint_path beit3_base_patch16_224.pth --task pretrain --model_size base --pytorch_dump_folder_path beit3-base
```
"""

import argparse
import re

import torch

from transformers import (
    Beit3Config,
    Beit3ForCaptioning,
    Beit3ForImageClassification,
    Beit3ForImageTextRetrieval,
    Beit3ForVisualQuestionAnswering,
    Beit3ForVisualReasoning,
    Beit3Model,
)


TASKS = {
    # task: (model class, use_final_layernorm, num_labels)
    "pretrain": (Beit3Model, True, None),
    "image_classification": (Beit3ForImageClassification, False, 1000),
    "vqa": (Beit3ForVisualQuestionAnswering, False, 3129),
    "nlvr2": (Beit3ForVisualReasoning, True, 2),
    "retrieval": (Beit3ForImageTextRetrieval, True, None),
    "captioning": (Beit3ForCaptioning, True, None),
}

SIZES = {
    "base": {"hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 12, "intermediate_size": 3072},
    "large": {"hidden_size": 1024, "num_hidden_layers": 24, "num_attention_heads": 16, "intermediate_size": 4096},
}

# (pattern, replacement), applied in order to the original keys. `.A` are the vision and `.B` the text weights.
KEY_MAPPING = [
    (r"^beit3\.text_embed\.", "text_embeddings.token_embedding."),
    (r"^beit3\.vision_embed\.proj\.", "vision_embeddings.patch_embedding."),
    (r"^beit3\.vision_embed\.", "vision_embeddings."),
    (r"^beit3\.encoder\.embed_positions\.A\.", "vision_embeddings.position_embedding."),
    (r"^beit3\.encoder\.embed_positions\.B\.", "text_embeddings.position_embedding."),
    (r"^beit3\.encoder\.layer_norm\.", "layernorm."),
    (r"^beit3\.encoder\.layers\.", "encoder.layers."),
    (r"\.inner_attn_ln\.", ".inner_attn_layernorm."),
    (r"\.ffn\.", ".mlp."),
    (r"\.A\.", ".vision."),
    (r"\.B\.", ".text."),
    # VQA head: Sequential(Linear, LayerNorm, GELU, Linear)
    (r"^head\.0\.", "classifier.dense1."),
    (r"^head\.1\.", "classifier.layernorm."),
    (r"^head\.3\.", "classifier.dense2."),
    # NLVR2 head
    (r"^head\.norm1\.", "classifier.layernorm1."),
    (r"^head\.norm2\.", "classifier.layernorm2."),
    (r"^pooler\.norm\.", "pooler.layernorm."),
    (r"^mlm_head\.", "lm_head."),
    (r"^vision_head\.", "vision_projection."),
    (r"^language_head\.", "text_projection."),
    (r"^head\.", "classifier."),
]
# pre-training heads that are not part of the released models
KEYS_TO_DROP = ("mim_head.",)  # the `mlm_head` is only used by the captioning model


def convert_state_dict(original_state_dict: dict, task: str) -> dict:
    state_dict = {}
    for key, value in original_state_dict.items():
        # the task models do not use the mask token of the pre-trained model
        if (
            key.startswith(KEYS_TO_DROP)
            or (task != "captioning" and key.startswith("mlm_head."))
            or (task != "pretrain" and key.endswith("vision_embed.mask_token"))
        ):
            continue
        new_key = key
        for pattern, replacement in KEY_MAPPING:
            new_key = re.sub(pattern, replacement, new_key)
        # the original checkpoints follow fairseq and reserve the first two position embeddings, which are never used
        if new_key.endswith("position_embedding.weight"):
            value = value[2:]
        if task != "pretrain" and new_key.startswith(("vision_embeddings", "text_embeddings", "encoder", "layernorm")):
            new_key = "beit3." + new_key
        state_dict[new_key] = value
    return state_dict


def convert_beit3_checkpoint(checkpoint_path, task, model_size, image_size, pytorch_dump_folder_path=None):
    model_class, use_final_layernorm, num_labels = TASKS[task]
    config = Beit3Config(
        **SIZES[model_size],
        image_size=image_size,
        use_final_layernorm=use_final_layernorm,
        num_labels=num_labels or 2,
    )
    original_state_dict = torch.load(checkpoint_path, map_location="cpu")
    original_state_dict = original_state_dict.get("model", original_state_dict)

    model = model_class(config).eval()
    state_dict = convert_state_dict(original_state_dict, task)
    # the position embeddings are interpolated to the fine-tuning resolution in the original fine-tuned checkpoints
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    missing = [k for k in missing if not k.endswith("position_ids")]
    if missing or unexpected:
        raise ValueError(f"Mismatch when loading the converted weights: missing={missing}, unexpected={unexpected}")

    if pytorch_dump_folder_path is not None:
        model.save_pretrained(pytorch_dump_folder_path)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_path", type=str, required=True, help="Path to the original `.pth` checkpoint.")
    parser.add_argument("--task", type=str, choices=list(TASKS), default="pretrain")
    parser.add_argument("--model_size", type=str, choices=list(SIZES), default="base")
    parser.add_argument("--image_size", type=int, default=224, help="Image resolution of the checkpoint.")
    parser.add_argument("--pytorch_dump_folder_path", type=str, default=None)
    args = parser.parse_args()
    convert_beit3_checkpoint(
        args.checkpoint_path, args.task, args.model_size, args.image_size, args.pytorch_dump_folder_path
    )
