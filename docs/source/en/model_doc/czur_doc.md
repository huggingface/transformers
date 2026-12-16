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

# CZUR Doc

## Overview

CZUR Doc crops and dewarps document images. A corner detector locates the document,
then a perspective transform crops the page. The Stage1 geometry network predicts
an inverse UV grid that maps the flattened page back to the source image.
Postprocessing combines this grid with the inverse crop transform to sample the
original image at the requested output size.

This integration uses the corner detector and Stage1 geometry branch from
[CZUR-Research/czur_doc_small](https://huggingface.co/CZUR-Research/czur_doc_small).
It provides geometric correction only; shadow removal and Stage2 enhancement are
not included.

Install the additional vision dependencies before running the examples:

```bash
pip install timm torchvision opencv-python
```

## Usage

### Single input inference

Load the original CZUR checkpoint with `CZURDocModel.from_czur_pretrained()`.
The method accepts a Hugging Face model ID or a local bundle directory. For a
model ID, it downloads and caches the configuration, crop weights, and Stage1
weights. Stage2 weights are not downloaded.

The example below reads `data/document.jpg`, as in the original CZUR CLI example,
and saves the cropped and dewarped image.

```python
import torch
from PIL import Image

from transformers.models.czur_doc import CZURDocImageProcessor, CZURDocModel

model = CZURDocModel.from_czur_pretrained(
    "CZUR-Research/czur_doc_small",
    device="cpu",  # Use "cuda" to run the networks on a GPU.
)
image_processor = CZURDocImageProcessor(blur_uv=model.config.blur_uv)

image = Image.open("data/document.jpg")
inputs = image_processor(images=image, detector=model.detector, return_tensors="pt")

with torch.inference_mode():
    outputs = model(pixel_values=inputs["pixel_values"].to(model.device))

results = image_processor.post_process_document_rectification(
    outputs.last_hidden_state,
    inputs["original_images"],
    inputs["crop_metadata"],
    max_side=3000,
    fill="white",
)
Image.fromarray(results[0]["images"]).save("rectified.png")
```

Only `pixel_values` is passed to the model and moved to its device. Original
images and crop metadata remain on the CPU for postprocessing. The model input
is RGB float data resized to 512 × 512. The result is an RGB `uint8` NumPy array
with shape `(height, width, 3)`, ready for `Image.fromarray()`.

The output preserves the detected crop's aspect ratio. `max_side` limits its
longest side without upscaling; omit it to use the crop's full dimensions.
`fill` controls pixels mapped outside the source image and accepts `"white"`,
`"black"`, or `"replicate"`.

### Batched inference

Pass a list of images to the image processor. Each image is cropped separately,
then the resized inputs are stacked for Stage1 inference. Final images can have
different sizes.

```python
import torch
from PIL import Image

from transformers.models.czur_doc import CZURDocImageProcessor, CZURDocModel

model = CZURDocModel.from_czur_pretrained("CZUR-Research/czur_doc_small", device="cpu")
image_processor = CZURDocImageProcessor(blur_uv=model.config.blur_uv)

images = [Image.open("data/document.jpg"), Image.open("data/magazine.jpg")]
inputs = image_processor(images=images, detector=model.detector, return_tensors="pt")

with torch.inference_mode():
    outputs = model(pixel_values=inputs["pixel_values"].to(model.device))

results = image_processor.post_process_document_rectification(
    outputs.last_hidden_state,
    inputs["original_images"],
    inputs["crop_metadata"],
    max_side=3000,
)
for index, result in enumerate(results):
    Image.fromarray(result["images"]).save(f"rectified_{index}.png")
```

### Crop and loading options

By default, images without a reliable document detection retain their full
source extent before dewarping. Pass `on_no_document="error"` to the image
processor to raise an exception instead.

To dewarp an image without corner detection, load the model with `crop=False`
and call the image processor with `crop=False`. This also omits the crop weight
download. To provide your own corners, pass `document_corners=[corners]`, with
one finite `(4, 2)` array in source-image pixel coordinates per image.

For perspective cropping without UV dewarping, pass `dewarp=False` to
`post_process_document_rectification()`.

`from_czur_pretrained()` also accepts `cache_dir`, `revision`, `token`,
`force_download`, and `local_files_only`. Set `local_files_only=True` to use a
previously cached checkpoint offline.

### Save and load with Auto classes

The original CZUR bundle has its own configuration and separate component weights.
After importing it, save a Transformers checkpoint to load it with Auto classes:

```python
from transformers import AutoImageProcessor, AutoModel

model.save_pretrained("czur_transformers")
image_processor.save_pretrained("czur_transformers")

model = AutoModel.from_pretrained("czur_transformers", use_kernels=False)
image_processor = AutoImageProcessor.from_pretrained("czur_transformers", backend="pil")
```

## CZURDocConfig

[[autodoc]] CZURDocConfig

## CZURDocModel

[[autodoc]] CZURDocModel
    - forward
    - from_czur_pretrained

## CZURDocImageProcessor

[[autodoc]] CZURDocImageProcessor
    - preprocess
    - post_process_document_rectification

## CZURDocOutput

[[autodoc]] CZURDocOutput
