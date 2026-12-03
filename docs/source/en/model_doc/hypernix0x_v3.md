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
*This model was contributed to Hugging Face Transformers on 2026-12-03.*

# HyperNix0xV3

HyperNix0xV3 replaces attention over the whole context with two layers that split the work:

- **Tidepool attention**: each query attends, in one softmax, to the last `window_size` tokens exactly (rotary keys)
  and to one *summary* per earlier chunk of `chunk_size` tokens: a salience-weighted pool of the chunk's (unrotated)
  keys and values, with a bias that lets salient chunks win more of the softmax. `max_summaries` keeps only the most
  salient. A query costs `O(window + T / chunk)` instead of `O(T)`.
- **Keel state**: a few latent slots per layer that every token reads and every completed chunk rewrites through a
  learned keep gate.

Each layer is RMSNorm → Tidepool → gated residual, RMSNorm → Keel → gated residual, RMSNorm → SwiGLU (or a top-k
mixture of experts) → residual.

### How it differs from other models in Transformers

- Sliding-window attention (Mistral, Gemma) drops everything outside the window. Tidepool keeps it, compressed to one
  learned summary per chunk, and scores those summaries in the same softmax as the exact window, so distant context
  stays visible at a cost of `T / chunk_size` extra keys per query.
- Summaries are pooled from unrotated keys, so they carry no position; only the exact window uses rotary embeddings.
- Keel is a small recurrent memory inside each layer: its slots are updated once per completed chunk (not per token,
  as in RWKV- or Mamba-style recurrences), and every token reads them through attention over the slots.
- The Tidepool and Keel residuals are scaled by learned per-channel gates.

[`ray0rf1re/hyperNix.4-nano-hf`](https://huggingface.co/ray0rf1re/hyperNix.4-nano-hf) is a trained 3.48M-parameter
HyperNix0xV3 (4 layers, hidden size 192), chat-tuned with a ChatML template.

This port keeps no KV cache: `generate` recomputes the sequence at every step, as HyperNix's reference does.
[HyperNix0xV3-3](hypernix0x_v3_3) adds a compact cache. Padded batches are refused, since chunk summaries would pool
padding; run sequences of different lengths separately.

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("ray0rf1re/hyperNix.4-nano-hf")
tokenizer = AutoTokenizer.from_pretrained("ray0rf1re/hyperNix.4-nano-hf")

inputs = tokenizer("The tide pool is full of small creatures that", return_tensors="pt")
out = model.generate(**inputs, max_new_tokens=20, do_sample=False)
print(tokenizer.decode(out[0], skip_special_tokens=True))
```

## Loading HyperNix checkpoints

HyperNix (`hnx brew`) saves a model as a folder with `config.json` and `model.safetensors`. Transformers renames
HyperNix's tensor names (`blocks.0.tidepool.q_proj.weight`, `prelude.0.block.*`, `embed.weight`, ...) as it loads them,
so the weights load as HyperNix saved them, and `save_pretrained` writes them back under the same names. Only a
Transformers `config.json` (and tokenizer files) is needed; the conversion script writes them and copies the weights:

```bash
python src/transformers/models/hypernix0x_v3/convert_hypernix0x_v3_to_hf.py --input_dir my-model --output_dir my-model-hf
```

A `tokenizer.json` next to the weights is copied. The model gives the same logits as HyperNix's own implementation.

## HyperNix0xV3Config

[[autodoc]] HyperNix0xV3Config

## HyperNix0xV3Model

[[autodoc]] HyperNix0xV3Model
    - forward

## HyperNix0xV3ForCausalLM

[[autodoc]] HyperNix0xV3ForCausalLM
    - forward
