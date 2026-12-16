<!--Copyright 2026 The HuggingFace Team. All rights reserved.
Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at
http://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.
⚠️ Note that this file is in Markdown but contain specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.
-->
*This model was contributed to Hugging Face Transformers on 2026-11-26.*

# LLaVA-OneVision-1.5

## Overview

LLaVA-OneVision-1.5 was introduced in [LLaVA-OneVision-1.5: Fully Open Framework for Democratized Multimodal Training](https://huggingface.co/papers/2509.23661).
It combines a native resolution vision encoder with a Qwen3 language backbone. The vision encoder adds a learned class token to each image, applies full attention, removes the class token, and merges spatial patches into visual features for the language model. The language backbone uses ordinary one dimensional rotary positions for the combined image and text sequence.

Transformers supports the [4B Instruct](https://huggingface.co/Deep-VLM/LLaVA-OneVision-1.5-4B-Instruct-hf) and [8B Instruct](https://huggingface.co/Deep-VLM/LLaVA-OneVision-1.5-8B-Instruct-hf) checkpoints.

The paper describes the work as follows:

*The [paper's abstract](https://huggingface.co/papers/2509.23661) describes an open framework for training vision-language models from scratch at a reduced cost. The [latest revision](https://huggingface.co/papers/2509.23661v3) reports 85 million pretraining examples, 22 million instruction examples, and a training budget of $16,000 using offline parallel packing. In their evaluation, the 8B model exceeds Qwen2.5-VL-7B on 18 out of 27 benchmarks, while the 4B model exceeds Qwen2.5-VL-3B on all 27. The latest revision also describes a lightweight reinforcement learning stage that improves multimodal reasoning.*

## Usage

> [!NOTE]
> For batched generation, set `processor.tokenizer.padding_side = "left"` before preparing the inputs.

```python
from transformers import AutoModelForImageTextToText, AutoProcessor

model_id = "Deep-VLM/LLaVA-OneVision-1.5-4B-Instruct-hf"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(model_id, device_map="auto")

messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "image",
                "url": "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/pipeline-cat-chonk.jpeg",
            },
            {"type": "text", "text": "Describe the image."},
        ],
    },
]

inputs = processor.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt",
).to(model.device)

output = model.generate(**inputs, max_new_tokens=64)

processor.batch_decode(output[:, inputs.input_ids.shape[1] :], skip_special_tokens=True)
```

## LlavaOnevision15Config

[[autodoc]] LlavaOnevision15Config

## LlavaOnevision15VisionConfig

[[autodoc]] LlavaOnevision15VisionConfig

## LlavaOnevision15VisionModel

[[autodoc]] LlavaOnevision15VisionModel
    - forward

## LlavaOnevision15Model

[[autodoc]] LlavaOnevision15Model
    - forward
    - get_image_embeds
    - get_video_embeds

## LlavaOnevision15ForConditionalGeneration

[[autodoc]] LlavaOnevision15ForConditionalGeneration
    - forward
