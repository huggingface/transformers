<!--Copyright 2026 the HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.


⚠️ Note that this file is in Markdown but contain specific syntax for our doc-builder (similar to MDX) that may not be rendered properly in your Markdown viewer.

-->
*This model was contributed to Hugging Face Transformers on 2026-12-01.*

<div style="float: right;">
    <div class="flex flex-wrap space-x-1">
        <img alt="FlashAttention" src="https://img.shields.io/badge/%E2%9A%A1%EF%B8%8E%20FlashAttention-eae0c8?style=flat">
        <img alt="SDPA" src="https://img.shields.io/badge/SDPA-DE3412?style=flat&logo=pytorch&logoColor=white">
    </div>
</div>

# Param2Moe

Param2Moe is the architecture of [Param-2-17B-MoE-A2.4B](https://huggingface.co/bharatgenai/Param2-17B-A2.4B-Thinking), a Mixture of Experts (MoE) language model with 17B total parameters and 2.4B active per token, developed by [BharatGen AI](https://huggingface.co/bharatgenai). It supports English, Hindi, and 21 Indian languages.

Key architectural features:

- **Grouped-query attention** (32 query heads, 8 key/value heads) with QK normalization and full rotary position embeddings.
- **Hybrid Mixture of Experts**: the first layer uses a dense MLP, the remaining layers route each token to 6 of 64 experts, plus 2 shared experts that are always active.
- **Sigmoid routing** with an expert bias correction and a routed scaling factor.

The architecture is the same as [GLM-4-MoE](./glm4_moe), with different parameter and config names. The auto classes load it with the GLM-4-MoE implementation ([`Glm4MoeModel`] and [`Glm4MoeForCausalLM`]), so only [`Param2MoeConfig`] is specific to Param2Moe. The released checkpoints are converted to the GLM-4-MoE names when loading and back when saving.

The example below demonstrates how to generate text with the [`AutoModelForCausalLM`] class.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer


tokenizer = AutoTokenizer.from_pretrained("bharatgenai/Param2-17B-A2.4B-Thinking")
model = AutoModelForCausalLM.from_pretrained("bharatgenai/Param2-17B-A2.4B-Thinking", device_map="auto")

messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is the BharatGen Mission?"},
]
inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
output = model.generate(**inputs.to(model.device), max_new_tokens=300, do_sample=False)
print(tokenizer.decode(output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=False))
```

## Param2MoeConfig

[[autodoc]] Param2MoeConfig
