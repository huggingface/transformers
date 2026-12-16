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
*This model was contributed to Hugging Face Transformers on 2026-12-08.*

<div style="float: right;">
    <div class="flex flex-wrap space-x-1">
        <img alt="FlashAttention" src="https://img.shields.io/badge/%E2%9A%A1%EF%B8%8E%20FlashAttention-eae0c8?style=flat">
        <img alt="SDPA" src="https://img.shields.io/badge/SDPA-DE3412?style=flat&logo=pytorch&logoColor=white">
    </div>
</div>

# Ling 2

Ling 2 (`BailingMoeV2`) is the architecture of the Ling 2.0 Mixture of Experts (MoE) language models developed by [inclusionAI](https://huggingface.co/inclusionAI), from [Ling-mini-2.0](https://huggingface.co/inclusionAI/Ling-mini-2.0) (16B total, 1.4B active per token) to [Ling-1T](https://huggingface.co/inclusionAI/Ling-1T). The Ring 2.0 reasoning models (for example [Ring-mini-2.0](https://huggingface.co/inclusionAI/Ring-mini-2.0)) use the same architecture.

Key architectural features:

- **Grouped-query attention** with QK normalization and rotary position embeddings on half of each head.
- **Hybrid Mixture of Experts**: the first layers use a dense MLP, the remaining layers route each token to 8 of 256 experts, plus a shared expert that is always active.
- **Sigmoid routing** with an expert bias correction, group-limited expert selection and a routed scaling factor.

The architecture is the same as [GLM-4-MoE](./glm4_moe), with different parameter and config names. The auto classes load it with the GLM-4-MoE implementation ([`Glm4MoeModel`] and [`Glm4MoeForCausalLM`]), so only [`BailingMoeConfig`] is specific to Ling 2. The released checkpoints are converted to the GLM-4-MoE names when loading and back when saving.

> [!NOTE]
> Ling 1.x checkpoints (`BailingMoeForCausalLM`) share the `bailing_moe` model type but use softmax routing, so they are not supported and must be loaded with `trust_remote_code=True`.

The example below demonstrates how to generate text with the [`AutoModelForCausalLM`] class.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer


tokenizer = AutoTokenizer.from_pretrained("inclusionAI/Ling-mini-2.0")
model = AutoModelForCausalLM.from_pretrained("inclusionAI/Ling-mini-2.0", device_map="auto")

messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Give me a short introduction to large language models."},
]
inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
output = model.generate(**inputs.to(model.device), max_new_tokens=300, do_sample=False)
print(tokenizer.decode(output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True))
```

## BailingMoeConfig

[[autodoc]] BailingMoeConfig
