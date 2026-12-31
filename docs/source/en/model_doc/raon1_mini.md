<!--Copyright 2026 the HuggingFace Inc. team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contains specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->
*This model was contributed to Hugging Face Transformers on 2026-12-16.*

## Overview

Raon-1 mini is a 28.8B mixture-of-experts model from KRAFTON with 4.3B active parameters. It combines three components:

- **Raon Delta Attention (RDA)** in 18 of the 25 layers. RDA is the Kimi Delta Attention of [Kimi Linear](./kimi_linear)
  with separate gates to erase from and to write to the recurrent state. The other layers use Multi-head Latent
  Attention (MLA) without positional encoding and with a gate on the output.
- **Hyper-connections** with 4 residual streams. As in [DeepSeek-V4](./deepseek_v4), the matrix that mixes the streams is
  doubly stochastic, but it is parametrized to be so instead of being normalized iteratively.
- **Mixture of experts** with 128 experts, 6 of which are selected per token by a sigmoid router, and a shared expert.
  All the MLPs use SiTU-GLU, a SwiGLU whose linear factors are softcapped.

The experts of [KRAFTON/Raon-1-mini](https://huggingface.co/KRAFTON/Raon-1-mini) are stored in MXFP8, see
[Fine-grained FP8](../quantization/finegrained_fp8).

## Usage examples

```python
from transformers import AutoModelForCausalLM, AutoTokenizer


model_id = "KRAFTON/Raon-1-mini"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto")

messages = [{"role": "user", "content": "Tell me about the french revolution."}]
inputs = tokenizer.apply_chat_template(
    messages, add_generation_prompt=True, return_dict=True, return_tensors="pt"
).to(model.device)
generated_ids = model.generate(**inputs, max_new_tokens=128)
print(tokenizer.decode(generated_ids[0, inputs.input_ids.shape[1] :], skip_special_tokens=True))
```

## Notes

- Use left padding for batched generation. See [Padding side](../llm_tutorial#padding-side).
- Pass `reasoning_effort` to [`~GenerationMixin.generate`] to choose how much the model thinks: `"low"`, `"medium"`,
  `"high"` (default), `"xhigh"` or `"max"`. It applies to the whole batch. To turn thinking off, pass
  `enable_thinking=False` to the chat template and `reasoning_effort="none"` to [`~GenerationMixin.generate`].
- The generation config of the checkpoint sets `presence_penalty=1.5`, which lowers the scores of the tokens that were
  already generated. Pass another value to [`~GenerationMixin.generate`] to change it, `presence_penalty=0` turns it off.

## Raon1MiniConfig

[[autodoc]] Raon1MiniConfig

## Raon1MiniModel

[[autodoc]] Raon1MiniModel
    - forward

## Raon1MiniForCausalLM

[[autodoc]] Raon1MiniForCausalLM
    - forward
