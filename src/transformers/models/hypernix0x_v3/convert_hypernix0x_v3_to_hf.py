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
"""Convert a HyperNix0xV3, V3-2, V3-3, V4, V4.1 or V4.2 (and their MoE forms) folder (what `hnx brew` saves) to
Transformers.

```bash
python src/transformers/models/hypernix0x_v3/convert_hypernix0x_v3_to_hf.py --input_dir my-v3 --output_dir my-v3-hf
```

The folder's `config.json` says which it is (its `arch`). Only the config changes: `model.safetensors`
is copied as it is, since Transformers renames HyperNix's tensor names as it loads them (see `conversion_mapping.py`).
The tokenizer is copied, and given a `tokenizer_config.json` naming its end-of-text token if it has none.
"""

import argparse
import json
import shutil
from pathlib import Path


ARCHS = {
    "hypernix0x-v3": ("HyperNix0xV3Config", "HyperNix0xV3ForCausalLM"),
    "hypernix0x-v3-2": ("HyperNix0xV32Config", "HyperNix0xV32ForCausalLM"),
    "hypernix0x-v3-3": ("HyperNix0xV33Config", "HyperNix0xV33ForCausalLM"),
    "hypernix0x-v4": ("HyperNix0xV4Config", "HyperNix0xV4ForCausalLM"),
    "hypernix0x-v4-moe": ("HyperNix0xV4Config", "HyperNix0xV4ForCausalLM"),
    "hypernix0x-v4.1": ("HyperNix0xV41Config", "HyperNix0xV41ForCausalLM"),
    "hypernix0x-v4.1-moe": ("HyperNix0xV41Config", "HyperNix0xV41ForCausalLM"),
    "hypernix0x-v4.2": ("HyperNix0xV42Config", "HyperNix0xV42ForCausalLM"),
    "hypernix0x-v4.2-moe": ("HyperNix0xV42Config", "HyperNix0xV42ForCausalLM"),
}

END_OF_TEXT = ("<|endoftext|>", "</s>", "<eos>", "<|end_of_text|>")


def _engram_table_size(weights: Path | None) -> int | None:
    """The rows of the first Engram hash table, read from the `sizes` buffer saved with the weights."""
    if weights is None or not weights.is_file():
        return None
    from safetensors import safe_open

    with safe_open(str(weights), framework="pt") as f:
        names = sorted(name for name in f.keys() if name.endswith("engram.sizes"))
        return int(f.get_tensor(names[0])[0]) if names else None


def convert_v4_config(native: dict, weights: Path | None = None) -> dict:
    """Transformers config arguments for a HyperNix0xV4 `config.json`. HyperNix sizes the Engram tables from the
    model's parameter budget; the weights' `sizes` buffer records the result."""
    d_model, n_heads, attn_heads = native["d_model"], native.get("n_heads", 4), native.get("attn_heads", 8)
    orders = native.get("ngram_orders", [2, 3])
    every = native.get("attn_every", 2)
    n_layers = native["n_layers"]
    return {
        "vocab_size": native["vocab_size"],
        "hidden_size": d_model,
        "intermediate_size": native.get("d_ff") or None,
        "num_hidden_layers": n_layers,
        "max_position_embeddings": native.get("max_seq_len", 4096),
        "linear_num_heads": n_heads,
        "linear_head_dim": native.get("head_dim") or None,
        "linear_conv_kernel": native.get("conv_size", 4),
        "linear_chunk_size": native.get("chunk_size", 64),
        "erase_range": native.get("erase_range", 1.0),
        "decay_floor": native.get("decay_floor", -1.0),
        "layer_types": [
            "sliding_attention" if every and (i + 1) % every == 0 else "linear_attention" for i in range(n_layers)
        ],
        "num_attention_heads": attn_heads,
        "num_key_value_heads": native.get("n_kv_heads", 2),
        "head_dim": native.get("attn_head_dim") or None,
        "sliding_window": native.get("window", 2048),
        "rope_parameters": {"rope_type": "default", "rope_theta": float(native.get("rope_theta", 10_000.0))},
        "ngram_orders": orders,
        "ngram_heads": native.get("ngram_heads", 4),
        "ngram_dim": native.get("ngram_dim") or None,
        "ngram_table_size": native.get("ngram_table") or _engram_table_size(weights) or 4099,
        "ngram_layers": native.get("ngram_layers"),
        "ngram_conv": native.get("ngram_conv", 4),
        "ngram_seed": native.get("ngram_seed", 0),
        "num_experts": native.get("n_experts", 0),
        "num_experts_per_tok": native.get("experts_active", 2),
        "num_shared_experts": native.get("n_shared_experts", 1),
        "moe_intermediate_size": native.get("expert_d_ff") or None,
        "router_aux_loss_coef": native.get("router_aux_weight", 0.01),
        "rms_norm_eps": native.get("norm_eps", 1e-6),
        "hidden_dropout": native.get("dropout", 0.0),
        "tie_word_embeddings": native.get("tie_embeddings", True),
    }


def convert_v41_config(native: dict, weights: Path | None = None) -> dict:
    """Transformers config arguments for a HyperNix0xV4.1 `config.json`: V4's, plus Tidepool, Keel and looping."""
    out = convert_v4_config(native, weights)
    n_layers = native["n_layers"]
    attention = [i for i, kind in enumerate(out["layer_types"]) if kind == "sliding_attention"]
    types = [str(t).lower() for t in native.get("attn_types", ["swa", "tidepool"])]
    prelude, coda = native.get("n_prelude", -1), native.get("n_coda", -1)
    out.update(
        tidepool_layers=[layer for j, layer in enumerate(attention) if types[j % len(types)] == "tidepool"],
        chunk_size=native.get("tide_chunk", 64),
        max_summaries=native.get("max_summaries", 0),
        num_slots=native.get("n_slots", 16),
        slot_dim=native.get("slot_dim") or None,
        num_prelude_layers=n_layers // 4 if prelude < 0 else prelude,
        num_coda_layers=n_layers // 4 if coda < 0 else coda,
        num_loops=native.get("n_loops", 2),
        max_loops=native.get("max_loops") or None,
    )
    return out


def convert_v42_config(native: dict, weights: Path | None = None) -> dict:
    """Transformers config arguments for a HyperNix0xV4.2 `config.json`: V4.1's, plus its five switches."""
    out = convert_v41_config(native, weights)
    out.update(
        value_residual=native.get("value_residual", True),
        attn_gate=native.get("attn_gate", True),
        qk_norm=native.get("qk_norm", True),
        canon_kernel=native.get("canon_kernel", 4),
        ln_scaling=native.get("ln_scaling", True),
    )
    return out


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


def _eos_token(tokenizer_json: Path) -> str | None:
    added = json.loads(tokenizer_json.read_text(encoding="utf-8")).get("added_tokens") or []
    names = {token.get("content") for token in added}
    return next((name for name in END_OF_TEXT if name in names), None)


def convert(input_dir: str, output_dir: str) -> None:
    import transformers

    src, dst = Path(input_dir), Path(output_dir)
    native = json.loads((src / "config.json").read_text(encoding="utf-8"))
    arch = str(native.get("arch", "")).lower()
    if arch not in ARCHS:
        raise ValueError(f"{src} is not a HyperNix0xV3-family, V4, V4.1 or V4.2 model (arch {arch!r})")
    config_name, model_name = ARCHS[arch]
    dst.mkdir(parents=True, exist_ok=True)
    tokenizer = src / "tokenizer.json" if (src / "tokenizer.json").is_file() else src / "tokenizer" / "tokenizer.json"
    eos = _eos_token(tokenizer) if tokenizer.is_file() else None
    eos_id = None
    if eos is not None:
        eos_id = next(
            t["id"] for t in json.loads(tokenizer.read_text(encoding="utf-8"))["added_tokens"] if t["content"] == eos
        )
    weights = src / "model.safetensors"
    if arch.startswith("hypernix0x-v4.2"):
        arguments = convert_v42_config(native, weights)
    elif arch.startswith("hypernix0x-v4.1"):
        arguments = convert_v41_config(native, weights)
    elif arch.startswith("hypernix0x-v4"):
        arguments = convert_v4_config(native, weights)
    else:
        arguments = convert_config(native)
    config = getattr(transformers, config_name)(**arguments, eos_token_id=eos_id, pad_token_id=eos_id)
    config.architectures = [model_name]
    config.save_pretrained(dst)
    shutil.copy(src / "model.safetensors", dst / "model.safetensors")
    if tokenizer.is_file():
        shutil.copy(tokenizer, dst / "tokenizer.json")
        existing = tokenizer.parent / "tokenizer_config.json"
        if existing.is_file():
            shutil.copy(existing, dst / "tokenizer_config.json")
        else:
            (dst / "tokenizer_config.json").write_text(
                json.dumps(
                    {
                        "tokenizer_class": "PreTrainedTokenizerFast",
                        "bos_token": None,
                        "eos_token": eos,
                        "pad_token": eos,
                        "model_max_length": config.max_position_embeddings,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
    # Loading it is the check: the renames, the config and the weights have to agree.
    model = getattr(transformers, model_name).from_pretrained(dst)
    print(f"Saved {model_name} ({sum(p.numel() for p in model.parameters()):,} parameters) to {dst}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input_dir", required=True, help="A HyperNix0xV3, V3-2 or V3-3 model folder.")
    parser.add_argument("--output_dir", required=True, help="Where to write the Transformers model.")
    args = parser.parse_args()
    convert(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
