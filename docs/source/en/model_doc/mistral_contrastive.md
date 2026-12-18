<!--Copyright 2026 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contains specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->
*This model was contributed to Hugging Face Transformers on 2026-12-12.*

<div style="float: right;">
    <div class="flex flex-wrap space-x-1">
        <img alt="FlashAttention" src="https://img.shields.io/badge/%E2%9A%A1%EF%B8%8E%20FlashAttention-eae0c8?style=flat">
        <img alt="SDPA" src="https://img.shields.io/badge/SDPA-DE3412?style=flat&logo=pytorch&logoColor=white">
    </div>
</div>

# Mistral Multimodal Embed

## Overview

Mistral Multimodal Embed (also called Clipstral) was proposed in
[Clipstral: Image, Video, and Multilingual Text Embedder](https://huggingface.co/papers/2611.40240) by the Mistral AI
team. It is a contrastive dual encoder that maps text, images and videos into one shared embedding space, for
retrieval, zero-shot classification and clustering.

The abstract from the paper is the following:

*Embedding images, videos and text in a shared space enables retrieval, curation and zero-shot classification over large media collections. Real collections are heterogeneous, with images and videos across a wide range of resolutions and descriptions that can be long and multilingual. Yet, no compact open model excels at both retrieval and classification across this full range. We introduce Clipstral, a 1.2B open-weight dual encoder built for this setting. The vision tower is a vision transformer that can process images at their native resolution and aspect ratio, and extends to video through a lightweight spatio-temporal encoder that attends jointly to the patch tokens of all frames; the text tower embeds text of any length in many languages. Under one zero-shot protocol covering 37 image and video benchmarks at four resolutions, we compare Clipstral with 13 open-weight encoders up to 4B parameters. Clipstral is the strongest image and video retriever, leading on long-caption and multilingual retrieval, and ranks second on image and video classification, behind models 1.7-2x larger. Accuracy holds across all tested resolutions (224-1036 px), and the model pushes the accuracy-size Pareto frontier for image and video classification and retrieval. We also introduce V\*-classification, a zero-shot benchmark of small details in native high-resolution images. On full images, every evaluated model scores within 10 points of chance on this benchmark, exposing fine-detail recognition as an open problem. The model weights, inference code and benchmark are released under an open license.*

The model has three encoders that share one embedding space:

- The text tower is a Mistral decoder. It reads the text causally and is pooled on the first EOS token.
- The vision tower is a [Pixtral](./pixtral) encoder that works at native resolution. Its patches go through a 2x2
  patch merger and are max-pooled.
- Videos go through an extra encoder that attends jointly over the merged tokens of all their frames, with a 3D
  (time, height, width) rotary position embedding, before the same max pooling and projection as images.

Embeddings are L2-normalized and compared with a cosine similarity scaled by a learned temperature.

You can find the original checkpoint at [mistralai/mistral-multimodal-embed-1B](https://huggingface.co/mistralai/mistral-multimodal-embed-1B).
It loads natively, without `trust_remote_code`.

The example below scores an image against a few captions.

```python
import torch
from transformers import AutoModel, AutoProcessor
from transformers.image_utils import load_image

model = AutoModel.from_pretrained("mistralai/mistral-multimodal-embed-1B", dtype=torch.bfloat16, device_map="auto")
processor = AutoProcessor.from_pretrained("mistralai/mistral-multimodal-embed-1B")

image = load_image("http://images.cocodataset.org/val2017/000000039769.jpg")
captions = ["two cats sleeping on a couch", "a dog playing in the snow", "a city at night"]
inputs = processor(text=captions, images=image, padding=True, return_tensors="pt").to(model.device, model.dtype)

with torch.no_grad():
    outputs = model(**inputs)
print(outputs.logits_per_image.softmax(dim=-1))
```

Text, image and video embeddings can also be computed on their own, for example to build a retrieval index.

```python
text_inputs = processor(text=captions, padding=True, return_tensors="pt").to(model.device)
text_embeds = model.get_text_features(**text_inputs).pooler_output

image_inputs = processor(images=[image], return_tensors="pt").to(model.device, model.dtype)
image_embeds = model.get_image_features(**image_inputs).pooler_output

# A video can be a local path, a URL or an array of frames: 16 frames are sampled from it
video = "https://huggingface.co/datasets/hf-internal-testing/fixtures_videos/resolve/main/tennis.mp4"
video_inputs = processor(videos=[video], return_tensors="pt").to(model.device, model.dtype)
video_embeds = model.get_video_features(**video_inputs).pooler_output
```

## Notes

> [!WARNING]
> The model was trained with OpenCV's `INTER_AREA` resize. The image and video processors here use a bicubic resize
> (torchvision, or PIL), so expect a small numerical drift of the image and video embeddings compared with the
> original preprocessing. Video frames are also sampled with the library's default sampler, which picks slightly
> different frames than the original one (evenly spaced from the first to the last frame). Text embeddings are not
> affected.

- `get_*_features` return the projected embeddings in `pooler_output`, before normalization. Normalize them before
  computing cosine similarities.
- Images are resized so that their longest side is 448 pixels and both sides are multiples of 28, then padded into
  one batch. `image_sizes` holds their real sizes, so padding
  never changes the embeddings. Videos use a longest side of 224.
- Videos of different sizes are padded the same way and their sizes are returned in `video_sizes`. Batched videos need
  the same number of frames, which frame sampling (on by default, 16 frames) ensures.
- Pass `padding=True` to the processor to batch texts of different lengths.

## MistralContrastiveConfig

[[autodoc]] MistralContrastiveConfig

## MistralContrastiveTemporalConfig

[[autodoc]] MistralContrastiveTemporalConfig

## MistralContrastiveImageProcessor

[[autodoc]] MistralContrastiveImageProcessor
    - preprocess

## MistralContrastiveVideoProcessor

[[autodoc]] MistralContrastiveVideoProcessor
    - preprocess

## MistralContrastiveProcessor

[[autodoc]] MistralContrastiveProcessor
    - __call__

## MistralContrastiveTemporalModel

[[autodoc]] MistralContrastiveTemporalModel
    - forward

## MistralContrastiveModel

[[autodoc]] MistralContrastiveModel
    - forward
    - get_text_features
    - get_image_features
    - get_video_features
