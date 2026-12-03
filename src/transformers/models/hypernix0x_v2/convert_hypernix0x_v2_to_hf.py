# Copyright 2026 The HyperNix Authors and The HuggingFace Inc. team. All rights reserved.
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
"""Convert a HyperNix0xV2 folder (what `hnx brew` saves: `config.json` and `model.safetensors`) to Transformers.

```bash
python src/transformers/models/hypernix0x_v2/convert_hypernix0x_v2_to_hf.py --input_dir my-model --output_dir my-model-hf
```

A `tokenizer.json` (and `tokenizer_config.json`) next to the weights is copied. A character-level model (one saved
with `char_vocab.json`) has no Transformers tokenizer; convert its weights, and encode text with HyperNix.
"""

import argparse
import json
import re
import shutil
from pathlib import Path

from safetensors.torch import load_file

from transformers import HyperNix0xV2Config, HyperNix0xV2ForCausalLM


RENAMES = [
    (r"^embed\.embed\.weight$", "model.embed_tokens.weight"),
    (r"^blocks\.(\d+)\.norm1\.weight$", r"model.layers.\1.input_layernorm.weight"),
    (r"^blocks\.(\d+)\.norm2\.weight$", r"model.layers.\1.post_attention_layernorm.weight"),
    (r"^blocks\.(\d+)\.attn\.(q|k|v|o)_proj\.weight$", r"model.layers.\1.self_attn.\2_proj.weight"),
    (r"^blocks\.(\d+)\.ffn\.(gate|up|down)_proj\.weight$", r"model.layers.\1.mlp.\2_proj.weight"),
    (r"^norm_out\.weight$", "model.norm.weight"),
    (r"^lm_head\.weight$", "lm_head.weight"),
]


def convert_config(native: dict) -> HyperNix0xV2Config:
    """The Transformers config for a HyperNix `BrewerConfig` dict."""
    if native.get("attention_type") == "mha":
        native = {**native, "n_kv_heads": native["n_heads"]}
    d_ff = native.get("d_ff") or ((int(native["d_model"] * 8 / 3) + 255) & ~255)
    return HyperNix0xV2Config(
        vocab_size=native["vocab_size"],
        hidden_size=native["d_model"],
        intermediate_size=d_ff,
        num_hidden_layers=native["n_layers"],
        num_attention_heads=native["n_heads"],
        num_key_value_heads=native["n_kv_heads"],
        max_position_embeddings=native["max_seq_len"],
        rope_parameters={"rope_type": "default", "rope_theta": float(native.get("rope_theta", 500_000.0))},
        rms_norm_eps=native.get("norm_eps", 1e-5),
        tie_word_embeddings=native.get("tie_embeddings", True),
        sliding_window=native.get("sliding_window_size", 4096) if native.get("use_sliding_window", True) else None,
        attention_dropout=native.get("dropout", 0.0),
    )


def convert_state_dict(state: dict) -> dict:
    out = {}
    for key, value in state.items():
        key = key.removeprefix("_orig_mod.")
        for pattern, replacement in RENAMES:
            new, hits = re.subn(pattern, replacement, key)
            if hits:
                out[new] = value
                break
        else:
            raise ValueError(f"Unexpected tensor in a HyperNix0xV2 checkpoint: {key}")
    return out


def convert(input_dir: str, output_dir: str, safe_serialization: bool = True) -> None:
    src, dst = Path(input_dir), Path(output_dir)
    native = json.loads((src / "config.json").read_text())
    if native.get("arch", "hypernix0x-v2") not in ("hypernix0x-v2", ""):
        raise ValueError(
            f"{src} holds a {native['arch']} model; use convert_hypernix0x_v3_to_hf.py for V3-family ones"
        )
    config = convert_config(native)
    model = HyperNix0xV2ForCausalLM(config)
    state = convert_state_dict(load_file(str(src / "model.safetensors")))
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if not (k == "lm_head.weight" and config.tie_word_embeddings)]
    if missing or unexpected:
        raise ValueError(f"Checkpoint does not match its config: missing {missing}, unexpected {unexpected}")
    model.tie_weights()
    model.save_pretrained(dst, safe_serialization=safe_serialization)
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        if (src / name).is_file():
            shutil.copy(src / name, dst / name)
    print(f"Saved HyperNix0xV2ForCausalLM to {dst}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input_dir", required=True, help="A HyperNix0xV2 model folder.")
    parser.add_argument("--output_dir", required=True, help="Where to write the Transformers model.")
    args = parser.parse_args()
    convert(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
