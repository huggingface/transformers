<!--Copyright 2026 the HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contain specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->
*This model was contributed to Hugging Face Transformers on 2026-12-08.*

<div style="float: right;">
    <div class="flex flex-wrap space-x-1">
        <img alt="FlashAttention" src="https://img.shields.io/badge/%E2%9A%A1%EF%B8%8E%20FlashAttention-eae0c8?style=flat">
        <img alt="SDPA" src="https://img.shields.io/badge/SDPA-DE3412?style=flat&logo=pytorch&logoColor=white">
    </div>
</div>

# Olmicro

[Olmicro](https://allenai.org/papers/olmicro) is a suite of five fully open base language models from Ai2, from 275M to 2.7B parameters, built as a testbed for language modeling research. All sizes share one architecture, one data mix and one training recipe, and every intermediate checkpoint is released as a branch of the model repository.

The architecture is a hybrid in the style of [OLMo Hybrid](./olmo_hybrid). Every fifth layer is softmax attention and the other layers are Gated DeltaNet linear attention. Compared to OLMo Hybrid, the attention layers use no positional encoding, an elementwise sigmoid gate on the attention output and a QK norm per head. Every layer normalizes the input and the output of both the mixer and the MLP, and the token embeddings are scaled by `sqrt(hidden_size)` and normalized before the first layer.

You can find all the original Olmicro checkpoints under the [Olmicro](https://huggingface.co/collections/allenai/olmicro-6afa148b120d5e7cae0286e1) collection.

> [!TIP]
> Install [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) for fast Gated DeltaNet kernels on GPU. Without it the model uses a slower PyTorch fallback.

The example below demonstrates how to generate text with [`Pipeline`], [`AutoModel`] and from the command line.

<hfoptions id="usage">
<hfoption id="Pipeline">

```python
import torch
from transformers import pipeline

pipe = pipeline(
    task="text-generation",
    model="allenai/olmicro-275m-base",
    dtype=torch.bfloat16,
    device=0,
)

result = pipe("Plants create energy through a process known as")
print(result)
```

</hfoption>
<hfoption id="AutoModel">

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("allenai/olmicro-275m-base")
model = AutoModelForCausalLM.from_pretrained(
    "allenai/olmicro-275m-base",
    dtype=torch.bfloat16,
    device_map="auto",
)

inputs = tokenizer("Plants create energy through a process known as", return_tensors="pt").to(model.device)
output = model.generate(**inputs, max_new_tokens=50)
print(tokenizer.decode(output[0], skip_special_tokens=True))
```

</hfoption>
<hfoption id="transformers CLI">

```bash
echo -e "Plants create energy through a process known as" | transformers run --task text-generation --model allenai/olmicro-275m-base --device 0
```

</hfoption>
</hfoptions>

## Notes

- Intermediate checkpoints are branches of each model repository, named `stage<k>-step<NNNNNNN>`. Load one with `revision`.

    ```python
    model = AutoModelForCausalLM.from_pretrained("allenai/olmicro-275m-base", revision="stage1-step0081000")
    ```

- Use left padding for batched generation. See [Padding side](../llm_tutorial#padding-side).

## OlmicroConfig

[[autodoc]] OlmicroConfig

## OlmicroModel

[[autodoc]] OlmicroModel
    - forward

## OlmicroForCausalLM

[[autodoc]] OlmicroForCausalLM
    - forward
