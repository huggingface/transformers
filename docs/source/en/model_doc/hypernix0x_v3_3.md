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

# HyperNix0xV3-3

HyperNix0xV3-3 is [HyperNix0xV3-2](hypernix0x_v3_2) (same weights, name for name) with a compact KV cache, so it
decodes one token at a time. `HyperNix0xV33Cache` keeps, for every layer and every pass of the looped core, the last
`window_size - 1` keys and values, one summary per chunk, the chunk in progress and the Keel state.

The newest `kv_recent` tokens are kept exactly. Older window entries and every summary are stored with
[TurboQuant](https://arxiv.org/abs/2504.19874) at `kv_bits` (3 by default). TurboQuant applies a fixed random rotation,
then rounds each coordinate to a Lloyd-Max codebook for the known law of a rotated unit vector's coordinates, so it
stores no per-block scales, only one fp16 norm per vector. With `kv_key_quant="prod"`, keys spend one bit on a QJL sign
sketch of the residual, which makes attention scores unbiased. Fractional `kv_bits` give each KV head's outlier
channels one bit more. A summary that no query head can rank in its top `max_summaries` again is dropped for good.

With `kv_bits=0` the cache is lossless: decoding through it gives the full pass's logits. In training, with probability
`kv_qat`, the keys and values are read through the quantizer (straight-through), so the model learns to tolerate it.

```python
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained("ray0rf1re/hyperNix.4-nano-v3-3-hf")
out = model.generate(input_ids, max_new_tokens=100, return_dict_in_generate=True)
print(out.cache.stats())  # bytes held, against an every-token cache
```

### How it differs from other caches in Transformers

`HyperNix0xV33Cache` is not a per-token key/value cache. It holds what Tidepool and Keel read: a rolling exact window,
one summary per chunk, the partial chunk and the Keel slots, per layer and per loop pass. Unlike Transformers' quantized
caches (quanto, HQQ), which quantize per group with stored scales and zero points, it uses TurboQuant's data-oblivious
rotation and fixed codebook, keeping only one norm per vector.

[`ray0rf1re/hyperNix.4-nano-v3-3-hf`](https://huggingface.co/ray0rf1re/hyperNix.4-nano-v3-3-hf) holds the same weights
as the V3-2 checkpoint, with `kv_bits=3`.

The cache cannot be cropped, so assisted decoding is not supported. Padded batches are refused.

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("ray0rf1re/hyperNix.4-nano-v3-3-hf")
tokenizer = AutoTokenizer.from_pretrained("ray0rf1re/hyperNix.4-nano-v3-3-hf")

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

## HyperNix0xV33Config

[[autodoc]] HyperNix0xV33Config

## HyperNix0xV33Cache

[[autodoc]] HyperNix0xV33Cache

## HyperNix0xV33Model

[[autodoc]] HyperNix0xV33Model
    - forward

## HyperNix0xV33ForCausalLM

[[autodoc]] HyperNix0xV33ForCausalLM
    - forward
