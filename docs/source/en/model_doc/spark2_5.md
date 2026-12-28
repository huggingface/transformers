<!--Copyright 2026 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contain specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->
*This model was contributed to Hugging Face Transformers on 2026-12-28.*

# Spark2_5

## Overview

Spark2_5 is a dense decoder-only language model powering the Spark-X2.6 series. It combines grouped-query attention
with a fused q/k/v projection and a per-head sigmoid output gate, a 3:1 pattern of sliding-window (512 tokens) and
full attention layers, and per-layer-type RoPE: full-attention layers use a large base (5e6) with partial rotary
(25% of the head dim), sliding layers use base 1e4 with full rotary. The feed-forward block is a GELU-gated MLP and
the input/output embeddings are tied.

Checkpoints: [XHToken/Spark-X2.6-4B](https://huggingface.co/XHToken/Spark-X2.6-4B) and
[XHToken/Spark-X2.6-1.7B](https://huggingface.co/XHToken/Spark-X2.6-1.7B).

## Usage example

```python
from transformers import AutoTokenizer, Spark2_5ForCausalLM

model = Spark2_5ForCausalLM.from_pretrained("XHToken/Spark-X2.6-1.7B", dtype="auto", device_map="auto")
tokenizer = AutoTokenizer.from_pretrained("XHToken/Spark-X2.6-1.7B")

inputs = tokenizer("Hello, my name is", return_tensors="pt").to(model.device)
generate_ids = model.generate(**inputs, max_new_tokens=30)
print(tokenizer.batch_decode(generate_ids, skip_special_tokens=True)[0])
```

## Spark2_5Config

[[autodoc]] Spark2_5Config

## Spark2_5Model

[[autodoc]] Spark2_5Model
    - forward

## Spark2_5ForCausalLM

[[autodoc]] Spark2_5ForCausalLM
    - forward
