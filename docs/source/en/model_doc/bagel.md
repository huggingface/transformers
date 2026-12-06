<!--Copyright 2026 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an
"AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contains specific syntax for our doc-builder (similar to MDX) that may not
be rendered properly in your Markdown viewer.

-->
*This model was published in HF papers on 2025-05-20 and contributed to Hugging Face Transformers on 2026-12-06.*

# BAGEL

[BAGEL](https://huggingface.co/papers/2505.14683) is ByteDance Seed's unified multimodal model for image understanding
and generation. It pairs a Qwen2 language model, split into understanding and generation experts
(Mixture-of-Transformers), with a SigLIP vision encoder and a VAE.

Transformers supports **image understanding** only: the SigLIP encoder and the understanding expert. The generation
expert and VAE weights in the checkpoint are skipped when loading.

This port builds on the earlier work of [yaswanth19](https://github.com/yaswanth19) in
[#38569](https://github.com/huggingface/transformers/pull/38569).

## Usage

```python
from transformers import AutoModelForImageTextToText, AutoProcessor

model_id = "ByteDance-Seed/BAGEL-7B-MoT"
model = AutoModelForImageTextToText.from_pretrained(model_id, dtype="bfloat16", device_map="auto")
processor = AutoProcessor.from_pretrained(model_id)

messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "image",
                "url": "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/pipeline-cat-chonk.jpeg",
            },
            {"type": "text", "text": "Describe this image."},
        ],
    }
]
inputs = processor.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
).to(model.device)

generated_ids = model.generate(**inputs, max_new_tokens=128)
print(processor.decode(generated_ids[0, inputs.input_ids.shape[1] :], skip_special_tokens=True))
```

## BagelConfig

[[autodoc]] BagelConfig

## BagelTextConfig

[[autodoc]] BagelTextConfig

## BagelVisionConfig

[[autodoc]] BagelVisionConfig

## BagelImageProcessor

[[autodoc]] BagelImageProcessor
    - preprocess

## BagelImageProcessorPil

[[autodoc]] BagelImageProcessorPil
    - preprocess

## BagelProcessor

[[autodoc]] BagelProcessor
    - __call__

## BagelTextModel

[[autodoc]] BagelTextModel
    - forward

## BagelVisionModel

[[autodoc]] BagelVisionModel
    - forward

## BagelModel

[[autodoc]] BagelModel
    - forward

## BagelForConditionalGeneration

[[autodoc]] BagelForConditionalGeneration
    - forward
