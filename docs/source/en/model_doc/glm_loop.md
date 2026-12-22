<!--Copyright 2026 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->
*This model was contributed to Hugging Face Transformers on 2026-12-23.*

# GLM-5.4

[GLM-5.4](https://huggingface.co/zai-org/GLM-5.4) is Z.ai first flagship model built on the Loop Transformer architecture, reaching intelligence levels comparable to 2T-3T parameter models. 

GLM-5.4 marks the start of **Generalized Coding**, where code becomes the foundation for solving a much wider range of tasks and unlocking new capabilities.


Load the model and its processor from the same [zai-org/GLM-5.4](https://huggingface.co/zai-org/GLM-5.4) repository on the Hugging Face Hub.

```python
from transformers import AutoModelForImageTextToText, AutoProcessor

checkpoint = "zai-org/GLM-5.4"
model = AutoModelForImageTextToText.from_pretrained(checkpoint, device_map="auto")
processor = AutoProcessor.from_pretrained(checkpoint)
```

## Architecture

The Loop Architecture.

![model_54](https://raw.githubusercontent.com/zai-org/GLM-5/refs/heads/main/resources/model_54.png)

For more detail, check Z,ai [blog](https://z.ai/blog/glm-5.4)

## GlmLoopConfig

[[autodoc]] GlmLoopConfig

## GlmLoopTextConfig

[[autodoc]] GlmLoopTextConfig

## GlmLoopVisionConfig

[[autodoc]] GlmLoopVisionConfig

## GlmLoopModel

[[autodoc]] GlmLoopModel

## GlmLoopVisionModel

[[autodoc]] GlmLoopVisionModel

## GlmLoopForConditionalGeneration

[[autodoc]] GlmLoopForConditionalGeneration

## GlmLoopTextModel

[[autodoc]] GlmLoopTextModel

## GlmLoopForCausalLM

[[autodoc]] GlmLoopForCausalLM
