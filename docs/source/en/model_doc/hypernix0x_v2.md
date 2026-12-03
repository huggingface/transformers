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

<div style="float: right;">
    <div class="flex flex-wrap space-x-1">
        <img alt="FlashAttention" src="https://img.shields.io/badge/%E2%9A%A1%EF%B8%8E%20FlashAttention-eae0c8?style=flat">
        <img alt="SDPA" src="https://img.shields.io/badge/SDPA-DE3412?style=flat&logo=pytorch&logoColor=white">
    </div>
</div>

# HyperNix0xV2

HyperNix0xV2 is the decoder [HyperNix](https://github.com/trail-b1az3r/HyperNix-pip) trains with its Brewer: grouped-query
attention with rotary embeddings, a SwiGLU feed-forward and RMSNorm, with full attention on even layers and a sliding
window on odd ones. Architecturally it is [Ministral](ministral)'s alternating pattern with a 1:1 ratio, so it gets that
model's attention backends and KV cache unchanged.

## Converting a HyperNix checkpoint

HyperNix (`hnx brew`) saves a model as a folder with `config.json` and `model.safetensors`. Convert it with:

```bash
python src/transformers/models/hypernix0x_v2/convert_hypernix0x_v2_to_hf.py --input_dir my-model --output_dir my-model-hf
```

A `tokenizer.json` next to the weights is copied. The converted model gives the same logits as HyperNix's own.

## HyperNix0xV2Config

[[autodoc]] HyperNix0xV2Config

## HyperNix0xV2Model

[[autodoc]] HyperNix0xV2Model
    - forward

## HyperNix0xV2ForCausalLM

[[autodoc]] HyperNix0xV2ForCausalLM
    - forward

## HyperNix0xV2ForSequenceClassification

[[autodoc]] HyperNix0xV2ForSequenceClassification
    - forward

## HyperNix0xV2ForTokenClassification

[[autodoc]] HyperNix0xV2ForTokenClassification
    - forward

## HyperNix0xV2ForQuestionAnswering

[[autodoc]] HyperNix0xV2ForQuestionAnswering
    - forward
