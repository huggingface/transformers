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

# MASA

## Overview

MASA (Matching Anything by Segmenting Anything) was proposed in [Matching Anything by Segmenting Anything](https://huggingface.co/papers/2406.04221) by Siyuan Li, Lei Ke, Martin Danelljan, Luigi Piccinelli, Mattia Segu, Luc Van Gool and Fisher Yu (CVPR 2024).

MASA learns instance-level appearance embeddings from unlabeled images, using the masks of the Segment Anything Model as supervision. The embeddings are produced by a *MASA adapter* (a feature pyramid followed by modulated deformable fusion blocks) and a small embedding head applied on RoI-aligned features of given boxes. Boxes can come from any detector; the embeddings of the same object in different frames are close to each other, which makes it possible to track any object with the [`MasaTracker`].

This implementation covers the `MASA-R50` model, that takes boxes as input (the variants where the adapter is plugged on Grounding DINO / SAM are not included). It needs `torchvision` for the deformable convolutions and the RoI alignment.

- Original code: https://github.com/siyuanliii/masa
- Checkpoints: https://huggingface.co/dereksiyuanli/masa

## Usage

```python
import torch
from transformers import MasaForObjectTracking, MasaTracker

model = MasaForObjectTracking.from_pretrained("dereksiyuanli/masa").eval()
tracker = MasaTracker()

for pixel_values, boxes, scores in video_frames:  # pixel_values: normalized, resized, padded to a multiple of 32
    with torch.no_grad():
        embeddings = model(pixel_values=pixel_values, boxes=[boxes]).embeddings[0]
    tracks = tracker.update(boxes, scores, embeddings)
    print(tracks["track_ids"], tracks["boxes"])
```

## MasaConfig

[[autodoc]] MasaConfig

## MasaModel

[[autodoc]] MasaModel
    - forward

## MasaForObjectTracking

[[autodoc]] MasaForObjectTracking
    - forward

## MasaTracker

[[autodoc]] MasaTracker
    - update
    - reset

## MasaImageProcessor

[[autodoc]] MasaImageProcessor
    - preprocess
