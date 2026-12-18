<!--Copyright 2026 Microsoft and The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contain specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->
*This model was contributed to Hugging Face Transformers on 2026-12-18.*

<div style="float: right;">
    <div class="flex flex-wrap space-x-1">
        <img alt="FlashAttention" src="https://img.shields.io/badge/%E2%9A%A1%EF%B8%8E%20FlashAttention-eae0c8?style=flat">
        <img alt="SDPA" src="https://img.shields.io/badge/SDPA-DE3412?style=flat&logo=pytorch&logoColor=white">
    </div>
</div>

# AionInstruct

[Aion Instruct](https://huggingface.co/microsoft/Aion-1.0-Instruct-2.3B) is a 2.3B-parameter instruction-tuned language model from the Microsoft Windows Applied Sciences Group. It is built for on-device text use cases such as summarization, rewriting and chat, and handles contexts of up to 32,768 tokens.

Key architectural features:

- **Hybrid attention**: 21 of the 28 layers attend to a sliding window of the last 2048 tokens, and the other 7 layers attend to the whole context.
- **Rotary position embeddings for each attention type**: the full-attention layers extend their context with YaRN (a factor of 16 over 2048 positions), while the sliding-window layers keep un-scaled RoPE. Both use `rope_theta=32000`.
- **Grouped-query attention with QK normalization**: 24 query heads and 8 key-value heads of dimension 128, with an RMSNorm on each query and key head.
- **SwiGLU MLP** and tied input and output embeddings.

The example below demonstrates how to generate text with [`Pipeline`] or the [`AutoModelForCausalLM`] class.

<hfoptions id="usage">
<hfoption id="Pipeline">

```python
import torch
from transformers import pipeline


pipe = pipeline(
    task="text-generation",
    model="microsoft/Aion-1.0-Instruct-2.3B",
    dtype=torch.bfloat16,
    device_map="auto",
)
messages = [{"role": "user", "content": "Give me a short introduction to large language models."}]
print(pipe(messages, max_new_tokens=256)[0]["generated_text"][-1]["content"])
```

</hfoption>
<hfoption id="AutoModel">

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


tokenizer = AutoTokenizer.from_pretrained("microsoft/Aion-1.0-Instruct-2.3B")
model = AutoModelForCausalLM.from_pretrained(
    "microsoft/Aion-1.0-Instruct-2.3B", dtype=torch.bfloat16, device_map="auto"
)

messages = [{"role": "user", "content": "Give me a short introduction to large language models."}]
inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=256)
print(tokenizer.decode(outputs[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True))
```

</hfoption>
</hfoptions>

## Notes

- The chat template writes the current date in the system prompt. Pass `current_date="YYYY-MM-DD"` to [`~PreTrainedTokenizerBase.apply_chat_template`] to set it, for example to make prompts reproducible. The template also accepts `model_identity` and `knowledge_cutoff`.
- Tools passed with `apply_chat_template(..., tools=tools)` are described in the system prompt, and the model calls them with `<|tool_call|>{"name": "<function-name>", "arguments": {...}}<|/tool_call|>`.

## AionInstructConfig

[[autodoc]] AionInstructConfig

## AionInstructModel

[[autodoc]] AionInstructModel
    - forward

## AionInstructForCausalLM

[[autodoc]] AionInstructForCausalLM
    - forward
