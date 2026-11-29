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
"""Convert an original TimeH2O checkpoint (as loaded by the `h2ofm` package) to the Transformers format.

Usage:

```bash
python src/transformers/models/timeh2o/convert_timeh2o_original_to_hf.py \
    --checkpoint h2oai/timeh2o-v1 --output_dir ./timeh2o-v1-hf [--verify]
```
"""

import argparse
import json
import re

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from transformers import TimeH2OConfig, TimeH2OModelForPrediction


# Original key pattern -> Transformers key, applied in order.
KEY_MAPPING = [
    (r"^embed\.", "model.embed_patches."),
    (r"^blocks\.", "model.layers."),
    (r"\.attn_norm\.", ".input_layernorm."),
    (r"\.variate_norm\.", ".variate_layernorm."),
    (r"\.ff_norm\.", ".post_attention_layernorm."),
    (r"\.attn\.", ".self_attn."),
    (r"\.ff\.", ".mlp."),
    (r"(self_attn|variate_attn)\.(q|k|v|o)\.", r"\1.\2_proj."),
    (r"\.wi_0\.", ".gate_proj."),
    (r"\.wi_1\.", ".up_proj."),
    (r"\.wo\.", ".down_proj."),
    (r"^skip_lambdas$", "model.skip_weights"),
    (r"^future_covariates\.", "model.future_covariate_embedding."),
    (r"^final_norm\.", "model.norm."),
    (r"^head\.", "quantile_head."),
]

CONFIG_MAPPING = {
    "d_model": "hidden_size",
    "d_ff": "intermediate_size",
    "num_layers": "num_hidden_layers",
    "num_heads": "num_attention_heads",
    "patch_size": "patch_length",
    "context_length": "context_length",
    "max_horizon": "horizon_length",
    "lookahead_patches": "lookahead_patches",
    "flip_equivariant": "flip_equivariant",
    "variate_attention": "variate_attention",
    "variate_attention_every": "variate_attention_every",
    "future_covariate_embed": "future_covariate_embed",
}


def convert_key(key: str) -> str:
    for pattern, replacement in KEY_MAPPING:
        key = re.sub(pattern, replacement, key)
    return key


def convert_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {convert_key(key): value for key, value in state_dict.items()}


def convert_config(original: dict) -> TimeH2OConfig:
    if original.get("variable_patch_sizes"):
        print("Note: `variable_patch_sizes` is not supported yet; the default patch size will be used.")
    kwargs = {new: original[old] for old, new in CONFIG_MAPPING.items() if old in original}
    return TimeH2OConfig(**kwargs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="h2oai/timeh2o-v1", help="Hub repo id of the original checkpoint.")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--push_to_hub", default=None, help="Optional Hub repo id to push the converted model to.")
    parser.add_argument("--verify", action="store_true", help="Compare the outputs against the `h2ofm` package.")
    args = parser.parse_args()

    with open(hf_hub_download(args.checkpoint, "config.json"), encoding="utf-8") as f:
        original_config = json.load(f)
    config = convert_config(original_config)
    state_dict = convert_state_dict(load_file(hf_hub_download(args.checkpoint, "model.safetensors")))

    model = TimeH2OModelForPrediction(config)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        raise ValueError(f"Missing keys: {missing}\nUnexpected keys: {unexpected}")
    model.eval()

    if args.verify:
        from h2ofm import TimeH2O

        original = TimeH2O.from_pretrained(args.checkpoint, device="cpu")
        series = torch.sin(torch.arange(512, dtype=torch.float32) / 10)[None] * 3 + 1
        horizon = config.horizon_length
        expected = original.forecast(series[0].numpy(), horizon=horizon).quantiles  # (horizon, quantiles)
        with torch.no_grad():
            actual = model(past_values=series).quantile_predictions[0].T.numpy()
        max_diff = abs(actual - expected).max()
        print(f"Max absolute difference vs h2ofm: {max_diff:.2e}")
        if max_diff > 1e-4:
            raise ValueError("Converted model does not match the original implementation.")

    model.save_pretrained(args.output_dir)
    print(f"Saved converted model to {args.output_dir}")
    if args.push_to_hub:
        model.push_to_hub(args.push_to_hub)


if __name__ == "__main__":
    main()
