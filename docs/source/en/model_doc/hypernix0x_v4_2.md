<!--Copyright 2026 The HyperNix Authors and The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contains specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->
*This model was contributed to Hugging Face Transformers on 2026-12-22.*

# HyperNix0xV4.2

HyperNix0xV4.2 is [HyperNix0xV4.1](hypernix0x_v4_1) with five changes that research on small language models found
helpful, each with its own config switch and all on by default:

| Setting | What it does |
| --- | --- |
| `value_residual` | Every sliding-window attention layer after the first mixes its values with the first one's: `v = a·v + (1−a)·v_first`, with `a` learned per layer and starting at ½ ([ResFormer](https://huggingface.co/papers/2410.17897)). |
| `attn_gate` | A sigmoid gate per attention head, computed from the layer's input, scales that head's output before the output projection ([Gated Attention](https://huggingface.co/papers/2505.06708)). |
| `qk_norm` | Queries and keys are RMS-normalised per head before the rotary embedding. |
| `canon_kernel` | Canon layers: a causal depthwise convolution over the last few tokens, added after the norm in front of the token mixer and in front of the feed-forward block ([Physics of Language Models, Part 4.1](https://huggingface.co/papers/2512.17351)). |
| `ln_scaling` | Each norm's output is scaled by `1/√(layer+1)`. |

A new model starts close to V4.1: the Canon convolutions start at zero, the value mix and the head gates at ½. The
value residual, the head gate and QK-norm are on the sliding-window layers; the Tidepool layers are V4.1's.

This port keeps no cache, refuses padded batches, and needs `input_ids` for the Engram memory, as V4 and V4.1 do.

## Loading HyperNix checkpoints

A folder saved by `hnx brew new -E v4.2` (or `-E v4.2-moe`) loads as HyperNix saved it, with V4.1's renamings. The
conversion script writes the Transformers `config.json` and copies the weights and tokenizer:

```bash
python src/transformers/models/hypernix0x_v3/convert_hypernix0x_v3_to_hf.py --input_dir my-v42 --output_dir my-v42-hf
```

The model gives the same logits as HyperNix's own implementation, with any of the five switches on or off.

## HyperNix0xV42Config

[[autodoc]] HyperNix0xV42Config

## HyperNix0xV42Model

[[autodoc]] HyperNix0xV42Model
    - forward

## HyperNix0xV42ForCausalLM

[[autodoc]] HyperNix0xV42ForCausalLM
    - forward
