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
"""Convert a HyperNix0xV3, V3-2 or V3-3 folder (what `hnx brew` saves) to Transformers.

```bash
python src/transformers/models/hypernix0x_v3/convert_hypernix0x_v3_to_hf.py --input_dir my-v3 --output_dir my-v3-hf
```

The folder's `config.json` says which of the three it is (its `arch`). A `tokenizer.json` (and
`tokenizer_config.json`) next to the weights is copied.
"""

import argparse
import json
import re
import shutil
from pathlib import Path

from safetensors.torch import load_file


ARCHS = {
    "hypernix0x-v3": ("HyperNix0xV3Config", "HyperNix0xV3ForCausalLM"),
    "hypernix0x-v3-2": ("HyperNix0xV32Config", "HyperNix0xV32ForCausalLM"),
    "hypernix0x-v3-3": ("HyperNix0xV33Config", "HyperNix0xV33ForCausalLM"),
}

# One V3 block: HyperNix's names → Transformers'.
LAYER = [
    (r"norm1\.weight$", "tidepool_norm.weight"),
    (r"norm2\.weight$", "keel_norm.weight"),
    (r"norm3\.weight$", "mlp_norm.weight"),
    (r"gate1$", "tidepool_gate"),
    (r"gate2$", "keel_gate"),
    (r"tidepool\.", "self_attn."),
    (r"keel\.", "keel."),
    (r"ffn\.", "mlp."),
]


def _layer(rest: str) -> str:
    for pattern, replacement in LAYER:
        if re.match(pattern, rest):
            return re.sub(pattern, replacement, rest, count=1)
    raise ValueError(f"Unexpected tensor in a HyperNix0xV3 block: {rest}")


def convert_key(key: str) -> str:
    key = key.removeprefix("_orig_mod.")
    fixed = {
        "embed.weight": "model.embed_tokens.weight",
        "norm_out.weight": "model.norm.weight",
        "lm_head.weight": "lm_head.weight",
        "inject_norm.weight": "model.inject_norm.weight",
        "inject_scale": "model.inject_scale",
        "loop_embed.weight": "model.loop_embed.weight",
        "tool_gate.weight": "model.tool_gate.weight",
        "tool_gate.bias": "model.tool_gate.bias",
    }
    if key in fixed:
        return fixed[key]
    if m := re.match(r"blocks\.(\d+)\.(.+)$", key):  # V3
        return f"model.layers.{m[1]}.{_layer(m[2])}"
    if m := re.match(r"(prelude|core|coda)\.(\d+)\.skip\.(weight|bias)$", key):  # V3-2, V3-3
        return f"model.{m[1]}.{m[2]}.skip_gate.{m[3]}"
    if m := re.match(r"(prelude|core|coda)\.(\d+)\.block\.(.+)$", key):
        return f"model.{m[1]}.{m[2]}.layer.{_layer(m[3])}"
    if m := re.match(r"tool\.(.+)$", key):
        return f"model.tool_layer.{_layer(m[1])}"
    raise ValueError(f"Unexpected tensor in a HyperNix0xV3-family checkpoint: {key}")


def convert_config(native: dict) -> dict:
    """Transformers config arguments for a HyperNix V3-family `config.json`."""
    out = {
        "vocab_size": native["vocab_size"],
        "hidden_size": native["d_model"],
        "num_attention_heads": native["n_heads"],
        "num_key_value_heads": native["n_kv_heads"],
        "head_dim": native.get("head_dim") or None,
        "intermediate_size": native.get("d_ff") or None,
        "max_position_embeddings": native["max_seq_len"],
        "rope_parameters": {"rope_type": "default", "rope_theta": float(native.get("rope_theta", 500_000.0))},
        "window_size": native.get("window", 256),
        "chunk_size": native.get("chunk", 64),
        "max_summaries": native.get("max_summaries", 0),
        "num_slots": native.get("n_slots", 16),
        "slot_dim": native.get("slot_dim") or None,
        "num_experts": native.get("n_experts", 0),
        "num_experts_per_tok": native.get("experts_active", 2),
        "rms_norm_eps": native.get("norm_eps", 1e-5),
        "hidden_dropout": native.get("dropout", 0.0),
        "tie_word_embeddings": native.get("tie_embeddings", True),
    }
    if native.get("arch") == "hypernix0x-v3":
        out["num_hidden_layers"] = native["n_layers"]
        return out
    out.update(
        num_prelude_layers=native.get("n_prelude", 2),
        num_core_layers=native.get("n_core", 2),
        num_loops=native.get("n_loops", 3),
        num_coda_layers=native.get("n_coda", 2),
        max_loops=native.get("max_loops") or None,
        loop_exit_threshold=native.get("loop_exit_threshold", 0.0),
        layer_drop=native.get("layer_drop", 0.1),
        early_exit_weight=native.get("early_exit_weight", 0.1),
        skip_cost=native.get("skip_cost", 1e-3),
        skip_threshold=native.get("skip_threshold", 0.0),
        tool_layer=native.get("tool_layer", True),
        tool_token_ids=native.get("tool_token_ids"),
        tool_threshold=native.get("tool_threshold", 0.5),
        tool_gate_weight=native.get("tool_gate_weight", 0.1),
    )
    if native.get("arch") == "hypernix0x-v3-3":
        out.update(
            kv_bits=float(native.get("kv_bits", 3.0)),
            kv_key_quant=native.get("kv_key_quant", "mse"),
            kv_recent=native.get("kv_recent", 32),
            kv_qat=native.get("kv_qat", 0.25),
            kv_seed=native.get("kv_seed", 0),
        )
    return out


def convert(input_dir: str, output_dir: str) -> None:
    import transformers

    src, dst = Path(input_dir), Path(output_dir)
    native = json.loads((src / "config.json").read_text())
    arch = str(native.get("arch", "")).lower()
    if arch not in ARCHS:
        raise ValueError(f"{src} is not a HyperNix0xV3-family model (arch {arch!r})")
    config_name, model_name = ARCHS[arch]
    config = getattr(transformers, config_name)(**convert_config(native))
    model = getattr(transformers, model_name)(config)
    state = {convert_key(k): v for k, v in load_file(str(src / "model.safetensors")).items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if not (k == "lm_head.weight" and config.tie_word_embeddings)]
    if missing or unexpected:
        raise ValueError(f"Checkpoint does not match its config: missing {missing}, unexpected {unexpected}")
    model.tie_weights()
    model.save_pretrained(dst)
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        if (src / name).is_file():
            shutil.copy(src / name, dst / name)
    print(f"Saved {model_name} to {dst}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input_dir", required=True, help="A HyperNix0xV3, V3-2 or V3-3 model folder.")
    parser.add_argument("--output_dir", required=True, help="Where to write the Transformers model.")
    args = parser.parse_args()
    convert(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
