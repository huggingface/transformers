<!--Copyright 2026 Baidu and The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contains specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->
*This model was contributed to Hugging Face Transformers on 2026-12-22.*

# ERNIE 5.5

ERNIE 5.5-Flash is a mixture-of-experts language model from Baidu, with 512 routed experts (top-10) plus a shared
expert and a 1M-token context. Every decoder block is wrapped in Manifold-Constrained Hyper-Connections (mHC). Its main
components are:

* **Hybrid attention.** Most layers use Heavily Compressed Attention (`"heavily_compressed_attention"`): a 128-token
  sliding window plus a 128x compressed KV pool. Every 7th layer uses Multi-head Latent Attention over the sliding
  window plus the `index_topk` older tokens chosen by a learned indexer (`"indexed_attention"`). The schedule is stored
  in `config.layer_types`; the per-layer `compress_ratios` of the original configs are converted when the config is
  loaded.
* **Head mixing and output gate.** Both attention types apply low-rank Virtual Head Attention (VHA) post-mixing,
  followed by a sigmoid gate.
* **Latent MoE.** The routed experts run in a smaller `moe_hidden_size` space (`moe_latent_size` in the original
  checkpoints). `mlp_layer_types` selects the dense or routed MoE MLP in each layer.
* **SiTU activation.** A soft-capped SwiGLU: `tanh(g / 4) * 4 * sigmoid(g) * tanh(u / 25) * 25`.
* **Multimax.** A separate module applies a learned piecewise-quadratic reshaping to the LM head's fp32 logits.

The architecture is described in the [ERNIE 5.5 Flash Base](https://ernie.baidu.com/release/ernie-5-5-flash-base/) and
[ERNIE 5.5 Flash Preview](https://ernie.baidu.com/release/ernie-5-5-flash-preview/) technical reports.

The multi-token prediction layer of the original checkpoints is not loaded.

## Usage

Base model

```py
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "baidu/ERNIE-5.5-Flash-Base"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto")

inputs = tokenizer("The capital of France is", return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=64)
print(tokenizer.decode(outputs[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True))
```

The Chat model ship their own chat tokenizer, so load it with `trust_remote_code=True`:

```py
model_id = "baidu/ERNIE-5.5-Flash-Preview"
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto")

messages = [{"role": "user", "content": "Introduce Beijing in one sentence."}]
input_ids = tokenizer.apply_chat_template(
    messages, add_generation_prompt=True, return_tensors="pt", return_dict=True, enable_thinking=False
)["input_ids"].to(model.device)
outputs = model.generate(input_ids, max_new_tokens=256, do_sample=False)
print(tokenizer.decode(outputs[0, input_ids.shape[1] :], skip_special_tokens=True))
```

The FP8 checkpoints (block-wise `float8_e4m3fn` weights) load with [`FineGrainedFP8Config`] from their
`quantization_config`.

## Ernie5_5_MoeConfig

[[autodoc]] Ernie5_5_MoeConfig

## Ernie5_5_MoeModel

[[autodoc]] Ernie5_5_MoeModel
    - forward

## Ernie5_5_MoeForCausalLM

[[autodoc]] Ernie5_5_MoeForCausalLM
    - forward
