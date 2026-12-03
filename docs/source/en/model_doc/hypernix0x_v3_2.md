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

In training, the loss adds the early-exit, skip-gate and tool-gate terms. Like V3, this port keeps no KV cache
([HyperNix0xV3-3](hypernix0x_v3_3) adds one) and refuses padded batches.

## Converting a HyperNix checkpoint

HyperNix (`hnx brew`) saves a model as a folder with `config.json` and `model.safetensors`. Convert it with:

```bash
python src/transformers/models/hypernix0x_v3/convert_hypernix0x_v3_to_hf.py --input_dir my-model --output_dir my-model-hf
```

A `tokenizer.json` next to the weights is copied. The converted model gives the same logits as HyperNix's own.

## HyperNix0xV32Config

[[autodoc]] HyperNix0xV32Config

## HyperNix0xV32Model

[[autodoc]] HyperNix0xV32Model
    - forward

## HyperNix0xV32ForCausalLM

[[autodoc]] HyperNix0xV32ForCausalLM
    - forward
