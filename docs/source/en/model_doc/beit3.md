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
*This model was published in HF papers on 2022-08-22 and contributed to Hugging Face Transformers on 2026-12-03.*

<div style="float: right;">
    <div class="flex flex-wrap space-x-1">
            <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-DE3412?style=flat&logo=pytorch&logoColor=white">
            <img alt="FlashAttention" src="https://img.shields.io/badge/%E2%9A%A1%EF%B8%8E%20FlashAttention-eae0c8?style=flat">
            <img alt="SDPA" src="https://img.shields.io/badge/SDPA-DE3412?style=flat&logo=pytorch&logoColor=white">
    </div>
</div>

# BEiT-3

[BEiT-3](https://huggingface.co/papers/2208.10442) (Image as a Foreign Language: BEiT Pretraining for All Vision and Vision-Language Tasks) is a general-purpose multimodal foundation model from Microsoft. It treats images as a "foreign language" (Imglish): images and texts are both turned into token sequences and encoded by one **Multiway Transformer**, which is pretrained with a single objective, masked "language" modeling on images, texts and image-text pairs.

Each Multiway Transformer block shares the self-attention between modalities but routes every token to a modality-specific expert: *vision* weights for image tokens and *text* weights for text tokens. The block uses pre-LayerNorm with the additional sub-LayerNorms of [Magneto](https://huggingface.co/papers/2210.06423). A single backbone can therefore be used as an image encoder, a text encoder, or a fusion encoder of `[image tokens | text tokens]`, which makes BEiT-3 suitable for image classification, visual question answering (VQA), visual reasoning (NLVR2), and image-text retrieval.

The original code is available at [microsoft/unilm](https://github.com/microsoft/unilm/tree/master/beit3), the backbone implementation is based on [torchscale](https://github.com/microsoft/torchscale).

> [!TIP]
> The image-only checkpoints of BEiT-3 are also available in [timm](https://huggingface.co/timm), which can be loaded with [`TimmWrapperModel`]. The [`Beit3Model`] here additionally includes the text tower and the fusion encoder.

## Usage

Images and texts are prepared with [`Beit3Processor`], which wraps an image processor and an [`XLMRobertaTokenizer`]. Texts have to be padded to the maximum length used during fine-tuning (64 tokens) and the `attention_mask` only refers to the text tokens.

```python
import requests
import torch
from PIL import Image

from transformers import AutoProcessor, Beit3ForImageTextRetrieval

model = Beit3ForImageTextRetrieval.from_pretrained("omkar334/beit3-base-patch16-384-coco-retrieval", dtype=torch.float32)
processor = AutoProcessor.from_pretrained("omkar334/beit3-base-patch16-384-coco-retrieval")

url = "http://images.cocodataset.org/val2017/000000039769.jpg"
image = Image.open(requests.get(url, stream=True).raw)
texts = ["two cats lying on a couch", "a dog on the beach"]

inputs = processor(images=image, text=texts, padding="max_length", max_length=64, return_tensors="pt")
with torch.no_grad():
    outputs = model(**inputs)

print(outputs.logits_per_image.softmax(dim=-1))
```

Image and text embeddings can be computed separately, e.g. to index a large collection of images, with [`~Beit3ForImageTextRetrieval.get_image_features`] and [`~Beit3ForImageTextRetrieval.get_text_features`]. The L2-normalized embeddings are in the `pooler_output`.

## Notes

- BEiT-3 checkpoints are specific to the image resolution they were fine-tuned at (224, 384, 480, ...). The `image_size` of the config has to match the processor's `size`. To run a model at another resolution, set `interpolate_pos_encoding=True` in the forward pass: the position embeddings of the patches are then resampled bicubically, like the original implementation does when fine-tuning at a new resolution (the `[CLS]` position is unchanged).
- The original checkpoints were trained with the fairseq convention of reserving the first two position embeddings. They are removed when converting the checkpoints with `convert_beit3_original_to_pytorch.py`, so `config.max_position_embeddings` is `1022`.
- `Beit3Model` returns the hidden states of `[image tokens | text tokens]` (image tokens first, the first one being the image `[CLS]`) when given both `pixel_values` and `input_ids`, or those of one modality alone.

## Beit3Config

[[autodoc]] Beit3Config

## Beit3Processor

[[autodoc]] Beit3Processor

## Beit3Model

[[autodoc]] Beit3Model
    - forward

## Beit3ForImageClassification

[[autodoc]] Beit3ForImageClassification
    - forward

## Beit3ForVisualQuestionAnswering

[[autodoc]] Beit3ForVisualQuestionAnswering
    - forward

## Beit3ForVisualReasoning

[[autodoc]] Beit3ForVisualReasoning
    - forward

## Beit3ForImageTextRetrieval

[[autodoc]] Beit3ForImageTextRetrieval
    - forward
    - get_image_features
    - get_text_features

## Beit3ForCaptioning

[[autodoc]] Beit3ForCaptioning
    - forward

## Beit3Backbone

[[autodoc]] Beit3Backbone
    - forward
