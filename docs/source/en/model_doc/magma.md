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
*This model was contributed to Hugging Face Transformers on 2026-12-17.*

<div style="float: right;">
  <div class="flex flex-wrap space-x-1">
        <img alt="FlashAttention" src="https://img.shields.io/badge/%E2%9A%A1%EF%B8%8E%20FlashAttention-eae0c8?style=flat">
        <img alt="SDPA" src="https://img.shields.io/badge/SDPA-DE3412?style=flat&logo=pytorch&logoColor=white">
  </div>
</div>

# Magma

[Magma](https://huggingface.co/papers/2502.13130) is a multimodal agentic foundation model, trained on images, videos
and robotics data so that it can both describe what it sees and act on it, from UI navigation to robot manipulation.

Architecturally Magma follows the [LLaVA-NeXT](./llava_next) recipe with one notable substitution: its vision tower is
the **convolutional** ConvNeXt-XXLarge trunk of
[laion/CLIP-convnext_xxlarge-laion2B-s34B-b82K-augreg](https://huggingface.co/laion/CLIP-convnext_xxlarge-laion2B-s34B-b82K-augreg)
rather than a vision transformer, and its language model is
[Llama 3 8B Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct).

An image is resized onto the grid of `base_img_size` crops that best matches its aspect ratio — at most
`max_num_crops` crops in all — and each crop is encoded separately. Because the vision tower is convolutional, the
crops' feature maps tile back into one larger feature grid, and a learned `image_newline` vector marks the end of
every row of that grid before it is flattened for the language model. This is why [`MagmaImageProcessor`] returns
`image_sizes` holding each image's crop grid as `(rows, cols)`, and not its pixel size as the rest of the LLaVA family
does.

You can find the original Magma checkpoint under [microsoft/Magma-8B](https://huggingface.co/microsoft/Magma-8B).

> [!TIP]
> Click on the Magma models in the right sidebar for more examples of how to apply Magma to different multimodal
> tasks.

The example below demonstrates how to generate text based on an image with the [`AutoModel`] class.

```python
import torch
from transformers import AutoProcessor, MagmaForConditionalGeneration

processor = AutoProcessor.from_pretrained("microsoft/Magma-8B-hf")
model = MagmaForConditionalGeneration.from_pretrained(
    "microsoft/Magma-8B-hf",
    dtype=torch.bfloat16,
    device_map="auto",
)

conversation = [
    {
        "role": "user",
        "content": [
            {
                "type": "image",
                "url": "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/pipeline-cat-chonk.jpeg",
            },
            {"type": "text", "text": "What is shown in this image?"},
        ],
    },
]
inputs = processor.apply_chat_template(
    conversation,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
).to(model.device, torch.bfloat16)

output = model.generate(**inputs, max_new_tokens=100)
print(processor.decode(output[0], skip_special_tokens=True))
```

## Notes

- The number of placeholder tokens an image needs depends on the crop grid it lands on, so it is computed per image:
  a `(rows, cols)` grid of crops yields `rows * features_per_crop_side` feature rows, each holding
  `cols * features_per_crop_side` features plus one `image_newline`. [`MagmaProcessor`] expands `<image>` for you.
- `MagmaConfig.vision_feature_select_strategy` only accepts `"full"` in practice: a ConvNeXt trunk has no `CLS` token
  to drop.
- [`ConvNextModel`] ends with a layernorm used only for its pooled output. Magma reads the dense feature map and
  never pools, so the original checkpoint has no weights for it and
  `convert_magma_weights_to_hf.py` writes it as the identity.

## MagmaConfig

[[autodoc]] MagmaConfig

## MagmaImageProcessor

[[autodoc]] MagmaImageProcessor
    - preprocess

## MagmaProcessor

[[autodoc]] MagmaProcessor
    - __call__

## MagmaModel

[[autodoc]] MagmaModel

## MagmaForConditionalGeneration

[[autodoc]] MagmaForConditionalGeneration
    - forward
    - get_image_features
