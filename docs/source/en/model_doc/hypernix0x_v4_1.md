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

# HyperNix0xV4.1

HyperNix0xV4.1 is [HyperNix0xV4](hypernix0x_v4) with three things brought back from the
[HyperNix0xV3 family](hypernix0x_v3):

- **Tidepool attention** on the layers `tidepool_layers` names (by default every second attention layer): the exact
  last `sliding_window` tokens and one salience-pooled summary per earlier chunk of `chunk_size` tokens, in
  one softmax. The other attention layers are V4's sliding-window attention.
- **Keel memory** on every Tidepool layer: `num_slots` latent slots every token reads and every completed chunk
  rewrites, added through a learned gate.
- **A looped core**: `num_prelude_layers` layers run once, the core runs `num_loops` times with shared weights (each
  pass adds the prelude's normalised output back, and an embedding of the pass number), and `num_coda_layers` layers
  run once. `model(input_ids, loops=n)` runs from 1 to `max_loops` passes.

Gated DeltaNet-2, the Engram n-gram memory and the SwiGLU or mixture-of-experts feed-forward are V4's.

This port keeps no cache, so HyperNix's TurboQuant cache settings (`kv_bits` and the like) do not apply; `generate`
recomputes the sequence at every step. Padded batches are refused, and the Engram memory needs `input_ids`.

## Loading HyperNix checkpoints

A folder saved by `hnx brew new -E v4.1` (or `-E v4.1-moe`) loads as HyperNix saved it: Transformers renames
`embed`, `blocks`, `norm_out`, `compress`, `inject_norm`, `inject_scale` and `loop_embed` as it loads them. The
conversion script writes the Transformers `config.json` and copies the weights and tokenizer:

```bash
python src/transformers/models/hypernix0x_v3/convert_hypernix0x_v3_to_hf.py --input_dir my-v41 --output_dir my-v41-hf
```

The model gives the same logits as HyperNix's own implementation, for every number of loops.

## HyperNix0xV41Config

[[autodoc]] HyperNix0xV41Config

## HyperNix0xV41Model

[[autodoc]] HyperNix0xV41Model
    - forward

## HyperNix0xV41ForCausalLM

[[autodoc]] HyperNix0xV41ForCausalLM
    - forward
