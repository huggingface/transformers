<!--Copyright 2026 the HuggingFace Inc. team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

-->
*This model was contributed to Hugging Face Transformers on 2026-10-13.*

# Ling 3

## Overview

Ling 3 Flash is a family of hybrid Mixture-of-Experts language models from InclusionAI. Ling 3.0 Flash groups five
Kimi Delta Attention (KDA) layers with one Multi-head Latent Attention (MLA) layer, while Ling 3.1 Flash groups seven
KDA layers with one MLA layer and uses a low-rank query projection in MLA. The MLA blocks use interleaved rotary
embeddings and a head-wise output gate, while the feed-forward blocks combine routed and shared experts.

The native Transformers architecture is exposed as `BailingHybridForCausalLM` and uses the checkpoint model type
`bailing_hybrid`. Native support for Ling 3.0 Flash and Ling 3.1 Flash means either model can be loaded without
`trust_remote_code=True`.

Ling 3.1 Flash is distributed in block-wise FP8. Native FP8 execution requires a compatible `kernels` installation.

The checkpoint's `expert_swiglu_limit_list` and `share_expert_swiglu_limit_list` control per-layer clipping in routed
and shared experts. Positive limits clip the gate after SiLU and bound the up projection symmetrically; zero or
omitted limits disable clipping.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer


model_id = "inclusionAI/Ling-3.1-flash"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto", dtype="auto")

messages = [{"role": "user", "content": "Introduce the Ling model family."}]
inputs = tokenizer.apply_chat_template(
    messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
).to(model.device)
output = model.generate(**inputs, max_new_tokens=128)
print(tokenizer.decode(output[0][inputs.input_ids.shape[1] :], skip_special_tokens=True))
```

The KDA layers include a pure PyTorch fallback. If the `flash-linear-attention` package is installed, its optimized
kernels are used automatically on CUDA and XPU. The `causal-conv1d` package is used automatically on CUDA only.
Installing `kernels` enables compatible Hub kernels when available,
including the KDA and causal conv1d kernels on both CUDA and XPU.

## BailingHybridConfig

[[autodoc]] BailingHybridConfig

## BailingHybridModel

[[autodoc]] BailingHybridModel
    - forward

## BailingHybridForCausalLM

[[autodoc]] BailingHybridForCausalLM
    - forward
