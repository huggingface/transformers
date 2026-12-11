<!--Copyright 2026 Amazon and The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in
compliance with the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is
distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contains specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->
*This model was contributed to Hugging Face Transformers on 2026-12-01.*
<div style="float: right;">
    <div class="flex flex-wrap space-x-1">
        <img alt="FlashAttention" src="https://img.shields.io/badge/%E2%9A%A1%EF%B8%8E%20FlashAttention-eae0c8?style=flat">
        <img alt="SDPA" src="https://img.shields.io/badge/SDPA-DE3412?style=flat&logo=pytorch&logoColor=white">
    </div>
</div>

# Ergo

Ergo is a Mixture of Experts (MoE) language model developed by Amazon FMR.

Key architectural features:

- **Local and global attention**: every fourth layer attends to the whole context and uses no position embeddings. The other layers attend to the last 512 tokens and use rotary position embeddings. Attention is grouped-query attention with QK normalization.
- **Sparse Mixture of Experts**: 256 routed experts with 8 active per token, plus 1 shared expert. Experts are MLPs with a squared ReLU activation, each followed by its own RMSNorm. The first layer uses a dense MLP.
- **Sigmoid routing** with a bias that only affects which experts are selected, and a routed scaling factor.
- **Gated residual connections**: attention and the MLP are normalized on both their input and their output, and added to the residual stream through a learned gate per hidden dimension.

The residual stream, embeddings, normalization layers, residual gates and router weights are kept in `float32`.
The language modeling head computes FP32 logits; its weights are stored in BF16 in `Amazon-FMR/Ergo-bf16`.

The weights are released under the [Amazon Ergo Open Weight License](https://huggingface.co/Amazon-FMR/Ergo/blob/main/LICENSE.md).

The example below demonstrates how to generate text with the [`AutoModelForCausalLM`] class.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


tokenizer = AutoTokenizer.from_pretrained("Amazon-FMR/Ergo")
model = AutoModelForCausalLM.from_pretrained("Amazon-FMR/Ergo", dtype=torch.bfloat16, device_map="auto")

inputs = tokenizer("The capital of France is", return_tensors="pt").to(model.device)
output = model.generate(**inputs, max_new_tokens=32)
print(tokenizer.decode(output[0], skip_special_tokens=True))
```

Support for loading Ergo with `from_pretrained(..., distributed_config=...)` is still in development.
In the meantime, the [FSDP2 and expert parallelism example](https://gist.github.com/jfc4050/5b2a48692323560130a389bd86a431f1) shows a temporary workaround for loading Ergo for distributed training.

## Chat format

The chat format of Ergo is built from control tokens, such as `<ctrl0>` and `<ctrl100>`, that mark the start and end of a turn, of a reasoning block and of a tool call. The checkpoint ships a chat template that builds the prompt and a response template that parses the generated message.

```python
messages = [{"role": "user", "content": "What is the capital of France?"}]
inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(model.device)

output = model.generate(**inputs, max_new_tokens=512)
response_ids = output[0, inputs["input_ids"].shape[1] :]
message = tokenizer.parse_response(response_ids, prefix=inputs["input_ids"][0])
print(message.get("reasoning_content"), message.get("content"), message.get("tool_calls"))
```

Pass `enable_thinking=False` to make the model answer without a reasoning block, and `tools=[...]` to offer tools.

A control token written in a message is encoded as a control token. Pass `sanitize_control_tokens=True` to encode it as text when the messages come from an untrusted source.

The [`TextGenerationPipeline`] returns the same message for a chat.

```python
from transformers import pipeline


generator = pipeline("text-generation", model=model, tokenizer=tokenizer)
message = generator(messages, max_new_tokens=512)[0]["generated_text"][-1]
```

## Training without returning logits

With PyTorch 2.14 or later, pass `skip_logits=True` when only the causal language modeling loss is needed.
The output head uses chunked cross-entropy while preserving Ergo's FP32 projection and gradient computation.
For very short batches with a trainable head, it automatically uses the ordinary loss to avoid extra gradient buffers.
Labels are shifted as usual, and `-100` labels are ignored. Use an unquantized model such as
`Amazon-FMR/Ergo-bf16`, loaded for training.

```python
model.train()
outputs = model(**inputs, labels=inputs["input_ids"], use_cache=False, skip_logits=True)
outputs.loss.backward()
assert outputs.logits is None
loss_value = outputs.loss.detach()  # Keep only a detached value for logging.
del outputs
```

Repeated backward calls are supported. On the chunked path, precomputed head-gradient buffers remain allocated while
the loss is referenced, even after backward. In custom training loops, release `outputs` and any other references to its
loss before the next forward; keep only detached values or scalars for logging.

This option supports the default loss with `logits_to_keep=0`. Tensor parallelism, quantized or adapter-wrapped
output heads, and higher-order differentiation are not supported. It is opt-in on each forward call;
ordinary forwards and generation continue returning logits.

## ErgoConfig

[[autodoc]] ErgoConfig

## ErgoTokenizer

[[autodoc]] ErgoTokenizer

## ErgoModel

[[autodoc]] ErgoModel
    - forward

## ErgoForCausalLM

[[autodoc]] ErgoForCausalLM
    - forward
