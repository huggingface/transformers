<!--Copyright 2026 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contains specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->
*This model was published in HF papers on 2025-06-09 and contributed to Hugging Face Transformers on 2026-12-18.*

<div style="float: right;">
    <div class="flex flex-wrap space-x-1">
        <img alt="FlashAttention" src="https://img.shields.io/badge/%E2%9A%A1%EF%B8%8E%20FlashAttention-eae0c8?style=flat">
        <img alt="SDPA" src="https://img.shields.io/badge/SDPA-DE3412?style=flat&logo=pytorch&logoColor=white">
        <img alt="Tensor parallelism" src="https://img.shields.io/badge/Tensor%20parallelism-06b6d4?style=flat&logoColor=white">
    </div>
</div>

# MiniCPM

MiniCPM and [MiniCPM4](https://huggingface.co/papers/2506.07900) are decoder-only language models from OpenBMB. They share a dense decoder with grouped-query attention, SwiGLU feed-forward layers, RMS normalization, and scaling for embeddings, residual branches, and logits. The original MiniCPM checkpoints use standard RoPE, and the MiniCPM4 checkpoints use LongRoPE.

Use [`AutoModelForCausalLM`] for checkpoints that declare `model_type="minicpm"`, such as MiniCPM4-8B and MiniCPM4.1-8B. Load checkpoints that omit `model_type`, such as the original MiniCPM 1B and 2B checkpoints and MiniCPM4-0.5B, directly with [`MiniCPMForCausalLM`].

The original code can be found at [OpenBMB/MiniCPM](https://github.com/OpenBMB/MiniCPM).

This model was contributed by [Sushmanth Reddy](https://github.com/sushmanthreddy).

The following checkpoints use the native [`MiniCPMForCausalLM`] implementation.

- [`openbmb/MiniCPM-1B-sft-bf16`](https://huggingface.co/openbmb/MiniCPM-1B-sft-bf16)
- [`openbmb/MiniCPM-2B-sft-bf16`](https://huggingface.co/openbmb/MiniCPM-2B-sft-bf16)
- [`openbmb/MiniCPM4-0.5B`](https://huggingface.co/openbmb/MiniCPM4-0.5B)
- [`openbmb/MiniCPM4-8B`](https://huggingface.co/openbmb/MiniCPM4-8B)
- [`openbmb/MiniCPM4.1-8B`](https://huggingface.co/openbmb/MiniCPM4.1-8B), an updated 8B checkpoint with a 65,536-token context window and hybrid reasoning support

> [!NOTE]
> This implementation supports dense attention. The optional InfLLM-v2 sparse inference mode described by OpenBMB is not supported.

The example below loads MiniCPM4 without custom model code.

```python
from transformers import AutoTokenizer, MiniCPMForCausalLM


checkpoint = "openbmb/MiniCPM4-0.5B"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = MiniCPMForCausalLM.from_pretrained(checkpoint, dtype="auto", device_map="auto")

inputs = tokenizer("Large language models are", return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=32, do_sample=False)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

## MiniCPMConfig

[[autodoc]] MiniCPMConfig

## MiniCPMModel

[[autodoc]] MiniCPMModel
    - forward

## MiniCPMForCausalLM

[[autodoc]] MiniCPMForCausalLM
    - forward

## MiniCPMForSequenceClassification

[[autodoc]] MiniCPMForSequenceClassification
    - forward

## MiniCPMPreTrainedModel

[[autodoc]] MiniCPMPreTrainedModel
