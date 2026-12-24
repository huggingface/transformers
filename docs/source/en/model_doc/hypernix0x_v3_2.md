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

# HyperNix0xV3-2

HyperNix0xV3-2 arranges [HyperNix0xV3](hypernix0x_v3)'s layers as a prelude, a core run `num_loops` times with shared
weights (the prelude's output re-injected and a pass embedding added on every pass), and a coda, then one gated
tool-calling layer.

- **Looped core**: depth `prelude + core × loops + coda` for the parameters of `prelude + core + coda`. `loops` is also
  an inference dial: `model(input_ids, loops=n)` or `model.generate(..., loops=n)` runs up to `max_loops` passes.
- **Layer skipping**: depth dropout and early-exit losses in training; at inference a causal per-token skip gate
  (`skip_threshold`) and a per-token loop exit (`loop_exit_threshold`).
- **Tool layer**: a per-token gate decides how much of the last layer each token uses; with `tool_token_ids` it is
  taught to open inside tool calls. It is skipped when no token wants it.

### How it differs from other models in Transformers

Its layers are HyperNix0xV3's. What is new is the depth: a looped core with shared weights, like a universal or
recurrent-depth transformer, where every pass re-injects the prelude's output (normed and scaled) and adds a learned
pass embedding. Each prelude, core and coda layer has a causal skip gate, a sigmoid over the running mean of the
sequence so far, that scales its update; layers can be skipped per token at inference.

[`ray0rf1re/hyperNix.4-nano-v3-2-hf`](https://huggingface.co/ray0rf1re/hyperNix.4-nano-v3-2-hf) is not separately
trained: it is hyperNix.4-nano's four trained layers laid out as a 1-layer prelude, a 2-layer core run once and a
1-layer coda, with skip gates held open, so it computes the same function as the V3 checkpoint.

In training, the loss adds the early-exit, skip-gate and tool-gate terms. Like V3, this port keeps no KV cache
([HyperNix0xV3-3](hypernix0x_v3_3) adds one) and refuses padded batches.

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("ray0rf1re/hyperNix.4-nano-v3-2-hf")
tokenizer = AutoTokenizer.from_pretrained("ray0rf1re/hyperNix.4-nano-v3-2-hf")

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

## HyperNix0xV32Config

[[autodoc]] HyperNix0xV32Config

## HyperNix0xV32Model

[[autodoc]] HyperNix0xV32Model
    - forward

## HyperNix0xV32ForCausalLM

[[autodoc]] HyperNix0xV32ForCausalLM
    - forward
