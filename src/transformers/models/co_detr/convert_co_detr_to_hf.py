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
"""Convert the original Co-DETR (Sense-X/Co-DETR, MMDetection) ViT-L COCO checkpoint to the Transformers format.

Original checkpoints: https://huggingface.co/zongzhuofan (e.g. `zongzhuofan/co-detr-vit-large-coco`).

Only the query head used at inference is converted. The auxiliary collaborative heads of the original training recipe
(`rpn_head`, `roi_head`, `bbox_head`, `query_head.transformer.aux_pos_trans*`, `query_head.label_embedding`,
`query_head.downsample`) and the `ema_*` copies of the weights are dropped.

Usage:

```bash
python src/transformers/models/co_detr/convert_co_detr_to_hf.py \
    --checkpoint_path /path/to/pytorch_model.pth --pytorch_dump_folder_path /path/to/output
```
"""

import argparse
import json
import re

import torch
from huggingface_hub import hf_hub_download

from transformers import CoDetrConfig, CoDetrForObjectDetection
from transformers.models.co_detr.modeling_co_detr import build_rotary_embedding


# Layout of the `nn.Sequential` of each pyramid level in the original implementation:
# U = Upsample, M = MaxPool, C = Conv, N = channels-first LayerNorm, G = GELU.
# Here every `C N [G]` triplet is a single `CoDetrConvNormLayer`, and every `U` / `M` a layer of its own.
ORIGINAL_NECK_LAYOUT = {
    2: "UCNGUCNGCNGCN",
    3: "UCNGCNGCN",
    4: "CNGCN",
    5: "MCNGCN",
    6: "MCNGCNGCN",
}


def _convert_neck_key(level: int, index: int, parameter: str) -> str:
    layer = -1
    for position, kind in enumerate(ORIGINAL_NECK_LAYOUT[level]):
        if kind in "UMC":
            layer += 1
        if position == index:
            if kind == "C":
                return f"model.neck.stages.{level - 2}.layers.{layer}.convolution.{parameter}"
            if kind == "N":
                return f"model.neck.stages.{level - 2}.layers.{layer}.normalization.{parameter}"
            break
    raise ValueError(f"Unexpected parameter at index {index} in the original pyramid level p{level}")


# (regex on the original key, replacement). Applied in order, the first match wins.
ORIGINAL_TO_HF_KEYS = [
    # backbone
    (r"^backbone\.pos_embed$", "model.backbone.embeddings.position_embeddings"),
    (r"^backbone\.patch_embed\.proj\.(weight|bias)$", r"model.backbone.embeddings.projection.\1"),
    (r"^backbone\.blocks\.(\d+)\.norm1\.", r"model.backbone.layers.\1.layernorm_before."),
    (r"^backbone\.blocks\.(\d+)\.norm2\.", r"model.backbone.layers.\1.layernorm_after."),
    (r"^backbone\.blocks\.(\d+)\.attn\.q_bias$", r"model.backbone.layers.\1.attention.q_proj.bias"),
    (r"^backbone\.blocks\.(\d+)\.attn\.v_bias$", r"model.backbone.layers.\1.attention.v_proj.bias"),
    (r"^backbone\.blocks\.(\d+)\.attn\.(q|k|v)_proj\.weight$", r"model.backbone.layers.\1.attention.\2_proj.weight"),
    (r"^backbone\.blocks\.(\d+)\.attn\.proj\.", r"model.backbone.layers.\1.attention.o_proj."),
    (r"^backbone\.blocks\.(\d+)\.mlp\.w1\.", r"model.backbone.layers.\1.mlp.gate_proj."),
    (r"^backbone\.blocks\.(\d+)\.mlp\.w2\.", r"model.backbone.layers.\1.mlp.up_proj."),
    (r"^backbone\.blocks\.(\d+)\.mlp\.ffn_ln\.", r"model.backbone.layers.\1.mlp.ffn_layernorm."),
    (r"^backbone\.blocks\.(\d+)\.mlp\.w3\.", r"model.backbone.layers.\1.mlp.down_proj."),
    (r"^backbone\.out_norm\.", "model.backbone.layernorm."),
    # neck: p2..p6 -> stages 0..4, original Sequential indices -> (conv + norm) layers
    (
        r"^neck\.p(\d)\.(\d+)\.(weight|bias)$",
        lambda m: _convert_neck_key(int(m.group(1)), int(m.group(2)), m.group(3)),
    ),
    # transformer
    (r"^query_head\.transformer\.level_embeds$", "model.level_embed"),
    (r"^query_head\.transformer\.enc_output\.", "model.enc_output."),
    (r"^query_head\.transformer\.enc_output_norm\.", "model.enc_output_norm."),
    (r"^query_head\.transformer\.query_embed\.weight$", "model.query_embeddings.weight"),
    # encoder layers
    (r"^query_head\.transformer\.encoder\.layers\.(\d+)\.attentions\.0\.", r"model.encoder.layers.\1.self_attn."),
    (
        r"^query_head\.transformer\.encoder\.layers\.(\d+)\.ffns\.0\.layers\.0\.0\.",
        r"model.encoder.layers.\1.mlp.fc1.",
    ),
    (r"^query_head\.transformer\.encoder\.layers\.(\d+)\.ffns\.0\.layers\.1\.", r"model.encoder.layers.\1.mlp.fc2."),
    (
        r"^query_head\.transformer\.encoder\.layers\.(\d+)\.norms\.0\.",
        r"model.encoder.layers.\1.self_attn_layer_norm.",
    ),
    (r"^query_head\.transformer\.encoder\.layers\.(\d+)\.norms\.1\.", r"model.encoder.layers.\1.final_layer_norm."),
    # decoder layers (self-attention `in_proj_*` is split separately)
    (
        r"^query_head\.transformer\.decoder\.layers\.(\d+)\.attentions\.0\.attn\.out_proj\.",
        r"model.decoder.layers.\1.self_attn.o_proj.",
    ),
    (r"^query_head\.transformer\.decoder\.layers\.(\d+)\.attentions\.1\.", r"model.decoder.layers.\1.encoder_attn."),
    (
        r"^query_head\.transformer\.decoder\.layers\.(\d+)\.ffns\.0\.layers\.0\.0\.",
        r"model.decoder.layers.\1.mlp.fc1.",
    ),
    (r"^query_head\.transformer\.decoder\.layers\.(\d+)\.ffns\.0\.layers\.1\.", r"model.decoder.layers.\1.mlp.fc2."),
    (
        r"^query_head\.transformer\.decoder\.layers\.(\d+)\.norms\.0\.",
        r"model.decoder.layers.\1.self_attn_layer_norm.",
    ),
    (
        r"^query_head\.transformer\.decoder\.layers\.(\d+)\.norms\.1\.",
        r"model.decoder.layers.\1.encoder_attn_layer_norm.",
    ),
    (r"^query_head\.transformer\.decoder\.layers\.(\d+)\.norms\.2\.", r"model.decoder.layers.\1.final_layer_norm."),
    (r"^query_head\.transformer\.decoder\.ref_point_head\.0\.", "model.decoder.ref_point_head.layers.0."),
    (r"^query_head\.transformer\.decoder\.ref_point_head\.2\.", "model.decoder.ref_point_head.layers.1."),
    (r"^query_head\.transformer\.decoder\.norm\.", "model.decoder.layernorm."),
    # heads
    (r"^query_head\.cls_branches\.(\d+)\.", r"model.class_embed.\1."),
    (r"^query_head\.reg_branches\.(\d+)\.0\.", r"model.bbox_embed.\1.layers.0."),
    (r"^query_head\.reg_branches\.(\d+)\.2\.", r"model.bbox_embed.\1.layers.1."),
    (r"^query_head\.reg_branches\.(\d+)\.4\.", r"model.bbox_embed.\1.layers.2."),
]

# keys that exist in the original checkpoint but are not part of the inference model
KEYS_TO_DROP = [
    r"^ema_",
    r"^rpn_head\.",
    r"^roi_head\.",
    r"^bbox_head\.",
    r"^query_head\.label_embedding\.",
    r"^query_head\.downsample\.",
    r"^query_head\.transformer\.aux_pos_trans",
    r"^backbone\.rope_win\.",  # recomputed from the config
    r"^backbone\.blocks\.\d+\.attn\.rope\.",  # recomputed from the config
]

DECODER_SELF_ATTN_IN_PROJ = re.compile(
    r"^query_head\.transformer\.decoder\.layers\.(\d+)\.attentions\.0\.attn\.in_proj_(weight|bias)$"
)


def convert_state_dict(original: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    converted = {}
    for key, value in original.items():
        if any(re.search(pattern, key) for pattern in KEYS_TO_DROP):
            continue
        match = DECODER_SELF_ATTN_IN_PROJ.match(key)
        if match:  # nn.MultiheadAttention packs q, k and v in a single parameter
            layer, kind = match.groups()
            for name, chunk in zip(("q_proj", "k_proj", "v_proj"), value.chunk(3, dim=0)):
                converted[f"model.decoder.layers.{layer}.self_attn.{name}.{kind}"] = chunk
            continue
        for pattern, replacement in ORIGINAL_TO_HF_KEYS:
            if re.search(pattern, key):
                converted[re.sub(pattern, replacement, key)] = value
                break
        else:
            raise ValueError(f"Unmapped key in the original checkpoint: {key}")
    return converted


def check_rotary_buffers(original: dict[str, torch.Tensor], config: CoDetrConfig) -> None:
    """The original checkpoint stores the rotary tables of the window blocks; make sure we recompute the same."""
    backbone = config.backbone_config
    head_dim = backbone.hidden_size // backbone.num_attention_heads
    cos, sin = build_rotary_embedding(
        backbone.window_size,
        backbone.window_size,
        head_dim,
        backbone.rope_pretrain_seq_len,
        backbone.rope_theta,
        torch.device("cpu"),
    )
    for key, ref in (("backbone.rope_win.freqs_cos", cos), ("backbone.rope_win.freqs_sin", sin)):
        # the stored tables were saved with reduced precision (max deviation ~2e-4)
        torch.testing.assert_close(original[key].float(), ref, rtol=0, atol=1e-3)


@torch.no_grad()
def convert(checkpoint_path: str, pytorch_dump_folder_path: str | None = None, push_to_hub: str | None = None):
    original = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    original = original.get("state_dict", original)

    # the 80 COCO classes in the MMDetection order used by the original model
    with open(
        hf_hub_download("huggingface/label-files", "coco-detection-mmdet-id2label.json", repo_type="dataset"),
        encoding="utf-8",
    ) as f:
        id2label = {int(k): v for k, v in json.load(f).items()}
    config = CoDetrConfig(id2label=id2label)
    check_rotary_buffers(original, config)

    model = CoDetrForObjectDetection(config).eval()
    state_dict = convert_state_dict(original)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        raise ValueError(f"Conversion mismatch. missing={missing}, unexpected={unexpected}")
    print("All keys converted and loaded (strict).")

    if pytorch_dump_folder_path is not None:
        model.save_pretrained(pytorch_dump_folder_path)
        print(f"Saved to {pytorch_dump_folder_path}")
    if push_to_hub is not None:
        model.push_to_hub(push_to_hub)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_path", type=str, required=True, help="Path to the original `pytorch_model.pth`.")
    parser.add_argument(
        "--pytorch_dump_folder_path", type=str, default=None, help="Where to save the converted model."
    )
    parser.add_argument("--push_to_hub", type=str, default=None, help="Hub repo id to push the converted model to.")
    args = parser.parse_args()
    convert(args.checkpoint_path, args.pytorch_dump_folder_path, args.push_to_hub)
