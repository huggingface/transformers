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
*This model was contributed to Hugging Face Transformers on 2026-12-16.*

# CZUR Doc

## Overview

CZUR Doc crops and dewarps document images. A corner detector locates the document,
then a perspective transform crops the page. The Stage1 geometry network predicts
an inverse UV grid that maps the flattened page back to the source image.
Postprocessing combines this grid with the inverse crop transform to sample the
original image at the requested output size.

This integration uses the corner detector and Stage1 geometry branch from
[CZUR-Research/czur_doc_small_hf](https://huggingface.co/CZUR-Research/czur_doc_small_hf).
It provides geometric correction only; shadow removal and Stage2 enhancement are
not included.

Install the additional vision dependencies before running the examples:

```bash
pip install timm torchvision
# Only needed for automatic corner detection:
pip install opencv-python
```

## Usage

### Single input inference

Load the converted checkpoint with `AutoModel`.

The example below reads `data/document.jpg`, as in the original CZUR CLI example,
and saves the cropped and dewarped image.

```python
from PIL import Image

from transformers import AutoModel

checkpoint = "CZUR-Research/czur_doc_small_hf"
model = AutoModel.from_pretrained(checkpoint, use_kernels=False).eval()
image = Image.open("data/document.jpg")
outputs = model.predict(image, max_side=3000, fill="white")
results = outputs.images
Image.fromarray(results[0]["images"]).save("rectified.png")
```

The model moves its `pixel_values` input to its device while original images
and crop metadata remain on the CPU for postprocessing. The model input is RGB
float data resized to 512 × 512. The result is an RGB `uint8` NumPy array with
shape `(height, width, 3)`, ready for `Image.fromarray()`.

The output preserves the detected crop's aspect ratio. `max_side` limits its
longest side without upscaling; omit it to use the crop's full dimensions.
`fill` controls pixels mapped outside the source image and accepts `"white"`,
`"black"`, or `"replicate"`.

CZUR Doc currently supports float32 inference. Running the model with
`torch.bfloat16` is not supported.

### Batched inference

Pass a list of images to `model.predict`. Each image is detected and cropped
separately, then the resized inputs are stacked for Stage1 inference. Final
images can have different sizes.

```python
from PIL import Image

from transformers import AutoModel

checkpoint = "CZUR-Research/czur_doc_small_hf"
model = AutoModel.from_pretrained(checkpoint, use_kernels=False).eval()
images = [Image.open("data/document.jpg"), Image.open("data/magazine.jpg")]
outputs = model.predict(images, max_side=3000)
results = outputs.images
for index, result in enumerate(results):
    Image.fromarray(result["images"]).save(f"rectified_{index}.png")
```

### Crop and loading options

By default, images without a reliable document detection retain their full
source extent before dewarping. Pass `on_no_document="error"` to
`model.predict` to raise an exception instead.

Constructing `CZURDocConfig()` uses the published checkpoint's architecture, including the detector.
Use `CZURDocConfig(crop_config=None)` to construct a geometry-only model.

The image processor and geometry stage do not require OpenCV. To dewarp an image
without corner detection, pass `crop=False` to `model.predict()`. This skips
detection but does not change the checkpoint files downloaded. To provide your
own corners, pass `document_corners=[corners]`, with one finite `(4, 2)` array
in source-image pixel coordinates per image.

Final rectification uses bilinear sampling at 1/32-pixel coordinate precision
for all image sizes. Results can differ slightly from OpenCV builds that use
continuous coordinates for floating-point maps.

For perspective cropping without UV dewarping, pass `dewarp=False` to
`post_process_document_rectification()`.

`AutoModel.from_pretrained()` and `AutoImageProcessor.from_pretrained()` accept
`cache_dir`, `revision`, `token`, `force_download`, and `local_files_only`.
Set `local_files_only=True` to use a previously cached checkpoint offline.

### Load the image processor directly

The model's `predict()` method creates the processor it needs internally. Use
`AutoImageProcessor` directly when you need the lower-level preprocessing and
post-processing APIs:

```python
from transformers import AutoImageProcessor

checkpoint = "CZUR-Research/czur_doc_small_hf"
image_processor = AutoImageProcessor.from_pretrained(checkpoint, backend="pil")
```

## CZURDocConfig

[[autodoc]] CZURDocConfig

## CZURDocCropConfig

[[autodoc]] CZURDocCropConfig

## CZURDocUVConfig

[[autodoc]] CZURDocUVConfig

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
