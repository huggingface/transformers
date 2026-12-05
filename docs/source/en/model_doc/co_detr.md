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
*This model was published in HF papers on 2022-11-22 and contributed to Hugging Face Transformers on 2026-11-30.*

# Co-DETR

## Overview

Co-DETR was proposed in [DETRs with Collaborative Hybrid Assignments Training](https://huggingface.co/papers/2211.12860)
by Zhuofan Zong, Guanglu Song and Yu Liu.

Co-DETR improves the training of DETR-style detectors by supervising the encoder with several auxiliary heads that use
one-to-many label assignments (e.g. Faster R-CNN's RPN / ROI head and ATSS) next to the usual one-to-one Hungarian
matching of the decoder. The auxiliary heads are only used during training and are discarded at inference, so the model
that is run at test time is a plain DETR-like detector without any non-maximum suppression in the network.

The Transformers implementation covers the **inference model of the DINO query head**, as used by the released
ViT-L checkpoints:

- an EVA-02 style ViT-L backbone (2D rotary position embeddings, SwiGLU feed-forward, window attention in 3 out of 4
  blocks) followed by a simple feature pyramid producing 5 levels (strides 4 to 64),
- a 6-layer multi-scale deformable attention encoder,
- two-stage query selection (1500 queries) with "mixed" selection, i.e. learned content queries and reference boxes
  selected from the encoder output, and a 6-layer DINO-style decoder with iterative box refinement.

The auxiliary collaborative heads (RPN / ROI / ATSS) and the query denoising used during training are **not**
implemented, so [`CoDetrForObjectDetection`] does not compute a loss.

The original code can be found [here](https://github.com/Sense-X/Co-DETR) and the original checkpoints are available
under the [zongzhuofan](https://huggingface.co/zongzhuofan) organization (in the original MMDetection format, convert them
with the script below).

## Usage

```python
>>> import requests
>>> import torch
>>> from PIL import Image

>>> from transformers import AutoImageProcessor, AutoModelForObjectDetection

>>> url = "http://images.cocodataset.org/val2017/000000039769.jpg"
>>> image = Image.open(requests.get(url, stream=True).raw)

>>> # converted from the official `zongzhuofan/co-detr-vit-large-coco` checkpoint with `convert_co_detr_to_hf.py`
>>> checkpoint = "omkar334/co-detr-vit-large-coco-hf"
>>> image_processor = AutoImageProcessor.from_pretrained(checkpoint)
>>> model = AutoModelForObjectDetection.from_pretrained(checkpoint)

>>> inputs = image_processor(images=image, return_tensors="pt")
>>> with torch.no_grad():
...     outputs = model(**inputs)

>>> results = image_processor.post_process_object_detection(
...     outputs, target_sizes=torch.tensor([image.size[::-1]]), threshold=0.5
... )[0]
>>> for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
...     print(f"{model.config.id2label[label.item()]}: {score:.2f} {[round(v, 1) for v in box.tolist()]}")
cat: 0.88 [346.3, 24.9, 639.9, 372.6]
cat: 0.87 [11.2, 54.3, 316.8, 473.3]
remote: 0.84 [40.1, 73.6, 175.5, 117.2]
remote: 0.83 [333.5, 76.9, 370.3, 187.3]
couch: 0.75 [0.4, 1.1, 639.8, 474.3]
```

The image processor reproduces the test pipeline of the original implementation: the image is resized (keeping its aspect
ratio) to fit in `1280 x 2048`, normalized with the ImageNet statistics and padded to a multiple of 32.

## Converting the original checkpoints

```bash
python src/transformers/models/co_detr/convert_co_detr_to_hf.py \
    --checkpoint_path /path/to/pytorch_model.pth \
    --pytorch_dump_folder_path /path/to/converted/co-detr-vit-large-coco
```

## Notes

- The published AP of the original model is obtained with soft-NMS on the query head outputs (`test_cfg` of the original
  config). [`~CoDetrImageProcessor.post_process_object_detection`] only keeps the top-k scores (and applies a
  threshold) like the other DETR models, which is what the network itself is trained for.
- The rotary embedding tables of the window attention blocks are recomputed from the configuration. The original
  checkpoints store them with reduced precision, which leads to tiny (~1e-3 relative) differences in the backbone
  features compared to the original implementation.

## CoDetrConfig

[[autodoc]] CoDetrConfig

## CoDetrViTConfig

[[autodoc]] CoDetrViTConfig

## CoDetrImageProcessor

[[autodoc]] CoDetrImageProcessor
    - preprocess
    - post_process_object_detection

## CoDetrViTModel

[[autodoc]] CoDetrViTModel
    - forward

## CoDetrModel

[[autodoc]] CoDetrModel
    - forward

## CoDetrForObjectDetection

[[autodoc]] CoDetrForObjectDetection
    - forward
