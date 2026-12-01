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

# Param2Moe

## Overview

Param2Moe was released by the [BharatGen AI](https://huggingface.co/bharatgenai) team as **Param-2-17B-MoE-A2.4B**, a Hybrid Mixture-of-Experts language model with 17B total parameters and only 2.4B active per token. It is pretrained from scratch on ~22 trillion tokens across two phases, with an emphasis on linguistic diversity — supporting English, Hindi, and 21 Indian languages. The model ships as an early post-training checkpoint with reasoning, tool calling, math, and code capabilities.

The original model can be found [here](https://huggingface.co/bharatgenai/Param2-17B-A2.4B-Thinking).

Key architectural features:

- **Grouped-query attention** (32 query heads, 8 key/value heads) with QK normalization and full rotary position embeddings.
- **Hybrid Mixture of Experts**: the first layer uses a dense MLP, the remaining layers route each token to 6 of 64 experts, plus 2 shared experts that are always active.
- **Sigmoid routing** with an expert bias correction and a routed scaling factor.

The architecture is the same as [GLM-4-MoE](./glm4_moe), with different parameter and config names. The auto classes load it with the GLM-4-MoE implementation ([`Glm4MoeModel`] and [`Glm4MoeForCausalLM`]), so only [`Param2MoeConfig`] is specific to Param2Moe. The released checkpoints are converted to the GLM-4-MoE names when loading and back when saving.

Tips:

- **Memory**: Loading the full model requires ~34 GB of GPU memory in bfloat16.
- **Context**: Maximum supported length is 32768 tokens.
- **Decoding**: Set `skip_special_tokens=False` to preserve `<think>...</think>` reasoning tags in Thinking checkpoint outputs. Use `do_sample=False` for deterministic/evaluation runs.
- **Safety**: The model has not undergone RLHF or safety alignment. Fine-tune and evaluate it before production use.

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
