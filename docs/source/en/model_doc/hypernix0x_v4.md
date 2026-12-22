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

# HyperNix0xV4

HyperNix0xV4 is a hybrid of linear attention and sliding-window attention with a hashed n-gram memory:

- **Gated DeltaNet-2** is the main token mixer: a delta-rule state per head, with a key-side erase gate and a
  value-side write gate, a learned per-channel decay, and short causal convolutions on queries, keys and values. It
  runs in its chunkwise-parallel form (a unit-triangular solve within each chunk of `linear_chunk_size` tokens, the
  float32 state across chunks).
- **Sliding-window attention** every `attn_every`-th layer: grouped-query attention over the last `sliding_window`
  tokens, with rotary embeddings on adjacent channel pairs.
- **Engram**: at an early layer and the middle one, hashed lookups of the 2- and 3-grams ending at each token (over
  token ids compressed so that case, accent and spacing variants share a row), gated by the hidden state, convolved and
  added to the residual stream.
- A SwiGLU feed-forward, or a mixture of experts with shared experts every token uses plus top-k routed ones.

### How it differs from other models in Transformers

- Like Qwen3-Next and Kimi Linear it mixes linear attention with softmax attention, but its linear layers are Gated
  DeltaNet-2, which separates erasing (`erase_proj`) from writing (`write_proj`).
- Engram is a parametric memory keyed by the literal n-gram, not by the hidden state: its table rows are looked up by
  hashing token ids with fixed per-layer multipliers, which are saved with the weights. The token compression
  (`compress`, a token-id map) is saved with them too.

This port keeps no cache: `generate` recomputes the sequence at every step. Padded batches are refused, since the
Gated DeltaNet-2 state would read the padding; run sequences of different lengths separately. The Engram memory needs
`input_ids`, so `inputs_embeds` alone is refused when the model has one.

## Loading HyperNix checkpoints

HyperNix (`hnx brew new -E v4`) saves a model as a folder with `config.json` and `model.safetensors`. Transformers
renames HyperNix's tensor names (`embed.weight`, `blocks.0.mixer.q_proj.weight`, `norm_out.weight`, `compress`) as it
loads them, so the weights load as HyperNix saved them. The conversion script writes a Transformers `config.json` (and
tokenizer files) and copies the weights:

```bash
python src/transformers/models/hypernix0x_v3/convert_hypernix0x_v3_to_hf.py --input_dir my-v4 --output_dir my-v4-hf
```

The model gives the same logits as HyperNix's own implementation.

## HyperNix0xV4Config

[[autodoc]] HyperNix0xV4Config

## HyperNix0xV4Model

[[autodoc]] HyperNix0xV4Model
    - forward

## HyperNix0xV4ForCausalLM

[[autodoc]] HyperNix0xV4ForCausalLM
    - forward
