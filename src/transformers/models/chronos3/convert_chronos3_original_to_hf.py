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

"""Convert an original `amazon/chronos-3-*` checkpoint to Transformers format."""

import argparse
import json
import os
import re

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

from transformers import Chronos3Config, Chronos3ModelForPrediction


def convert_state_dict(orig_state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Rename original `chronos-forecasting` Chronos-3 state dict keys to HF `Chronos3ModelForPrediction` keys."""
    converted: dict[str, torch.Tensor] = {}

    for key, value in orig_state_dict.items():
        new_key = key

        # ResidualBlock linear layer rename: hidden_layer -> input_layer
        new_key = new_key.replace(".hidden_layer.", ".input_layer.")

        # Backbone submodules live under `model.` in Chronos3ModelForPrediction
        backbone_prefixes = (
            "shared.",
            "input_patch_embedding.",
            "encoder.",
            "text.",
            "frame.",
        )
        if new_key.startswith(backbone_prefixes):
            new_key = f"model.{new_key}"

        # Encoder block rename
        new_key = re.sub(
            r"^model\.encoder\.block\.(\d+)\.layer\.0\.layer_norm\.", r"model.layers.\1.time_norm.", new_key
        )
        new_key = re.sub(
            r"^model\.encoder\.block\.(\d+)\.layer\.0\.self_attention\.", r"model.layers.\1.time_attn.", new_key
        )
        new_key = re.sub(r"^model\.encoder\.block\.(\d+)\.layer\.1\.", r"model.layers.\1.group_attn.", new_key)
        new_key = re.sub(
            r"^model\.encoder\.block\.(\d+)\.layer\.2\.layer_norm\.", r"model.layers.\1.ffn_norm.", new_key
        )
        new_key = re.sub(r"^model\.encoder\.block\.(\d+)\.layer\.2\.mlp\.wi\.", r"model.layers.\1.mlp.fc1.", new_key)
        new_key = re.sub(r"^model\.encoder\.block\.(\d+)\.layer\.2\.mlp\.wo\.", r"model.layers.\1.mlp.fc2.", new_key)
        new_key = new_key.replace("model.encoder.final_layer_norm.", "model.final_layer_norm.")

        # Aggregation head layer pairs: [attn, ff, attn, ff, ...] -> layers.{i}.time_* / ffn_norm / mlp
        agg_match = re.match(r"^aggregation_head\.layers\.(\d+)\.(.*)$", new_key)
        if agg_match:
            raw_idx = int(agg_match.group(1))
            rest = agg_match.group(2)
            layer_idx = raw_idx // 2
            if raw_idx % 2 == 0:
                rest = rest.replace("layer_norm.", "time_norm.").replace("self_attention.", "time_attn.")
            else:
                rest = (
                    rest.replace("layer_norm.", "ffn_norm.")
                    .replace("mlp.wi.", "mlp.fc1.")
                    .replace("mlp.wo.", "mlp.fc2.")
                )
            new_key = f"aggregation_head.layers.{layer_idx}.{rest}"

        # Attention projection renames: .q/.k/.v/.o -> .q_proj/.k_proj/.v_proj/.o_proj
        new_key = re.sub(r"\.(time_attn|self_attention)\.(q|k|v|o)\.", r".\1.\2_proj.", new_key)

        converted[new_key] = value

    return converted


def convert_config(orig_config: dict) -> Chronos3Config:
    """Convert an original `amazon/chronos-3-*` config.json dict to `Chronos3Config`."""
    chronos_cfg = orig_config.get("chronos_config", {})
    text_cfg = orig_config.get("text_config") or {}
    return Chronos3Config(
        hidden_size=orig_config["d_model"],
        head_dim=orig_config["d_kv"],
        intermediate_size=orig_config["d_ff"],
        num_hidden_layers=orig_config["num_layers"],
        num_attention_heads=orig_config["num_heads"],
        num_key_value_heads=orig_config["num_heads"],
        hidden_dropout=orig_config.get("dropout_rate", 0.0),
        attention_dropout=orig_config.get("dropout_rate", 0.0),
        rms_norm_eps=orig_config.get("layer_norm_epsilon", 1e-6),
        rope_parameters={"rope_type": "default", "rope_theta": orig_config.get("rope_theta", 10000.0)},
        logn_ref_time=float(orig_config.get("logn_ref_time", 129.0)),
        logn_ref_group=float(orig_config.get("logn_ref_group", 16.0)),
        use_aggregation_head=orig_config.get("use_aggregation_head", False),
        aggregation_head_num_layers=orig_config.get("aggregation_head_num_layers", 2),
        context_length=chronos_cfg.get("context_length", 32768),
        patch_size=chronos_cfg.get("input_patch_size", 16),
        quantiles=tuple(chronos_cfg["quantiles"]),
        use_reg_token=chronos_cfg.get("use_reg_token", True),
        use_arcsinh=chronos_cfg.get("use_arcsinh", True),
        max_output_patches=chronos_cfg.get("max_output_patches", 64),
        time_encoding_scale=chronos_cfg.get("time_encoding_scale"),
        text_embed_dim=text_cfg.get("embed_dim"),
        scale_hint_distance=text_cfg.get("scale_hint_distance"),
        num_row_tags=text_cfg.get("num_row_tags"),
        anchor_skips_unobserved_rows=text_cfg.get("anchor_skips_unobserved_rows", True),
    )


def verify_parity(local_dir: str, hf_model: Chronos3ModelForPrediction) -> None:
    """Compare converted HF model outputs against `chronos.chronos3.Chronos3Model` in float32."""
    from transformers import AutoConfig

    orig_register = AutoConfig.register
    AutoConfig.register = lambda *args, **kwargs: None
    try:
        from chronos.chronos3 import Chronos3Model as RefChronos3Model
        from chronos.chronos3.text.encoding import Chronos3TextInputs
    finally:
        AutoConfig.register = orig_register

    ref_model = RefChronos3Model.from_pretrained(local_dir, dtype=torch.float32).eval()
    hf_eval = hf_model.to(torch.float32).eval()

    torch.manual_seed(0)
    past_values = torch.randn(2, 128, dtype=torch.float32)
    past_values[0, :7] = float("nan")
    group_ids = torch.tensor([0, 0], dtype=torch.long)
    future_cov = torch.randn(2, 32, dtype=torch.float32)
    future_cov[:, :16] = float("nan")
    future_values = torch.randn(2, 32, dtype=torch.float32)

    with torch.no_grad():
        hf_uni = hf_eval(past_values=past_values[:1], num_output_patches=2)
        ref_uni = ref_model(context=past_values[:1], num_output_patches=2)
        torch.testing.assert_close(hf_uni.quantile_preds, ref_uni.quantile_preds, atol=1e-4, rtol=1e-4)

        hf_grp = hf_eval(
            past_values=past_values,
            group_ids=group_ids,
            future_covariates=future_cov,
            future_values=future_values,
            num_output_patches=2,
        )
        ref_grp = ref_model(
            context=past_values,
            group_ids=group_ids,
            future_covariates=future_cov,
            future_target=future_values,
            num_output_patches=2,
        )
        torch.testing.assert_close(hf_grp.quantile_preds, ref_grp.quantile_preds, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(hf_grp.loss, ref_grp.loss, atol=1e-4, rtol=1e-4)

        if hf_eval.aggregation_head is not None:
            agg_mask = torch.ones(2, 2, 32, dtype=torch.float32)
            agg_mask[:, 0, 16:] = 0.0
            hf_agg = hf_eval(
                past_values=past_values,
                group_ids=group_ids,
                future_values=future_values,
                aggregation_mask=agg_mask,
                num_output_patches=2,
            )
            ref_agg = ref_model(
                context=past_values,
                group_ids=group_ids,
                future_target=future_values,
                aggregation_mask=agg_mask,
                num_output_patches=2,
            )
            torch.testing.assert_close(hf_agg.aggregate_preds, ref_agg.aggregate_preds, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(hf_agg.loss, ref_agg.loss, atol=1e-4, rtol=1e-4)

        if hf_eval.config.text_embed_dim is not None:
            text_embeds = torch.randn(2, 4, hf_eval.config.text_embed_dim, dtype=torch.float32)
            text_mask = torch.tensor([[True, True, False, False], [True, True, True, False]])
            scale_hints = (
                torch.tensor([[50.0], [float("nan")]], dtype=torch.float32)
                if hf_eval.config.scale_hint_distance is not None
                else None
            )
            row_tags = torch.tensor([-1, 0], dtype=torch.long) if hf_eval.config.num_row_tags is not None else None
            hf_txt = hf_eval(
                past_values=past_values,
                group_ids=group_ids,
                text_embeds=text_embeds,
                text_mask=text_mask,
                scale_hints=scale_hints,
                row_tags=row_tags,
                num_output_patches=2,
            )
            ref_txt = ref_model(
                context=past_values,
                group_ids=group_ids,
                text=Chronos3TextInputs(
                    embeds=text_embeds, mask=text_mask, scale_hints=scale_hints, row_tags=row_tags
                ),
                num_output_patches=2,
            )
            torch.testing.assert_close(hf_txt.quantile_preds, ref_txt.quantile_preds, atol=1e-4, rtol=1e-4)

    print("Verification passed: HF model matches reference Chronos3Model.")


def convert_checkpoint(repo_or_path: str, output_dir: str, dtype: str | None = None, verify: bool = False) -> None:
    if os.path.isdir(repo_or_path):
        local_dir = repo_or_path
    else:
        local_dir = snapshot_download(repo_id=repo_or_path, allow_patterns=["config.json", "model.safetensors"])

    with open(os.path.join(local_dir, "config.json"), encoding="utf-8") as f:
        orig_config = json.load(f)

    config = convert_config(orig_config)
    orig_state_dict = load_file(os.path.join(local_dir, "model.safetensors"))
    state_dict = convert_state_dict(orig_state_dict)

    model = Chronos3ModelForPrediction(config)
    model.load_state_dict(state_dict, strict=True)
    if verify:
        verify_parity(local_dir, model)
    target_dtype = dtype or orig_config.get("dtype")
    if target_dtype is not None:
        model = model.to(getattr(torch, target_dtype))

    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir, safe_serialization=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_id", type=str, default="amazon/chronos-3-tiny", help="HF repo id or local dir.")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for converted checkpoint.")
    parser.add_argument("--dtype", type=str, default=None, choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--verify", action="store_true", help="Verify outputs match chronos.chronos3.Chronos3Model.")
    args = parser.parse_args()
    convert_checkpoint(args.repo_id, args.output_dir, dtype=args.dtype, verify=args.verify)


if __name__ == "__main__":
    main()
