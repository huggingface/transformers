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

# CZUR Doc Dewarp

## Overview

CZUR Doc Dewarp dewarps already-cropped document pages. It predicts an inverse UV
grid and resamples the input page directly. Prepare the page crop before
inference; the model handles geometry correction within that crop.

Install the additional vision dependencies with `pip install timm torchvision`.
OpenCV is not required.

## Usage

```python
import torch
from PIL import Image

from transformers import CZURDocDewarpModel

device = "cuda:0" if torch.cuda.is_available() else "cpu"
model = CZURDocDewarpModel.from_pretrained("CZUR-Research/czur_doc_dewarp").to(device).eval()
with Image.open("cropped_document.png") as source:
    image = source.convert("RGB")

outputs = model.predict(image, max_side=3000, fill="white")
Image.fromarray(outputs.images[0]).save("dewarped.png")
```

`predict()` accepts a PIL image, an RGB `uint8` NumPy array in HWC format,
or an RGB `uint8` tensor in CHW format, with values in `[0, 255]`.
It performs preprocessing, model inference, and image rectification internally.
Pass the original cropped image directly to `predict()`; preprocessed
`pixel_values` are float tensors in `[0, 1]` and belong in `model.forward()`.

Use the full-resolution cropped page as input. The model resizes a copy to its
configured inference size (512 × 512 for the published Small model), then
resamples the original crop. Output is an RGB `uint8` NumPy array per image.
The output dimensions follow the input crop unless `max_side` limits the
longest side without upscaling. For coordinates outside the input image,
`fill` accepts `"white"`, `"black"`, or `"replicate"`.

Pass a list of pre-cropped pages to batch inference. Pages may have different
sizes, and results follow input order. Set `return_images=False` to return
only the inverse UV grids. The returned `CZURDocDewarpOutput` contains:

- `last_hidden_state`: an inverse UV grid tensor of shape
  `(batch_size, uv_size, uv_size, 2)` in normalized pixel-center coordinates.
- `images`: a list of dewarped RGB `uint8` NumPy arrays in HWC format, or
  `None` when `return_images=False`.

Read each output image from `outputs.images[i]`. To move the predicted grids
to the CPU, use `outputs.last_hidden_state.cpu()`. CZUR Doc Dewarp currently supports
float32 inference.

### Save and reload a dewarp-only checkpoint

Importing an original CZUR bundle fetches its manifest and Stage 1 weights,
not the detector or enhancement weights. The saved Transformers checkpoint
contains only geometry parameters and buffers.

```python
import torch

from transformers import AutoImageProcessor, AutoModel, CZURDocDewarpImageProcessor, CZURDocDewarpModel

model = CZURDocDewarpModel.from_czur_pretrained("/path/to/original_czur_bundle")
size = model.config.uv_config.input_size
processor = CZURDocDewarpImageProcessor(size={"height": size, "width": size}, blur_uv=model.config.blur_uv)
model.save_pretrained("czur_doc_dewarp")
processor.save_pretrained("czur_doc_dewarp")

device = "cuda:0" if torch.cuda.is_available() else "cpu"
model = AutoModel.from_pretrained("czur_doc_dewarp", low_cpu_mem_usage=False).to(device).eval()
processor = AutoImageProcessor.from_pretrained("czur_doc_dewarp")
```

Use `from_czur_pretrained()` for original schema-3 bundles and
`from_pretrained()` for converted Transformers checkpoints. Both loaders
also accept local directories. After reloading, call `model.predict(image)`
as in the first example. `predict()` constructs its own image processor from
the model configuration; load the saved processor when using the individual
preprocessing and postprocessing steps below.

### Use the image processor separately

`predict` builds its processor from the model configuration. To control the
steps yourself, use a matching image processor to preprocess the crop, pass
its RGB floats in `[0, 1]` to the model (no external ImageNet normalization),
then pass the predicted grid and original crops to
`post_process_document_rectification`.

```python
import torch
from PIL import Image

from transformers import AutoImageProcessor, AutoModel

device = "cuda:0" if torch.cuda.is_available() else "cpu"
model = AutoModel.from_pretrained("czur_doc_dewarp", low_cpu_mem_usage=False).to(device).eval()
processor = AutoImageProcessor.from_pretrained("czur_doc_dewarp")
with Image.open("cropped_document.png") as source:
    image = source.convert("RGB")

inputs = processor.preprocess(image, return_tensors="pt")
with torch.inference_mode():
    uv = model(inputs.pixel_values.to(model.device)).last_hidden_state
dewarped_images = processor.post_process_document_rectification(
    uv, inputs.original_images, max_side=3000, fill="white"
)
Image.fromarray(dewarped_images[0]).save("dewarped.png")
```

Move only `pixel_values` to the model device. Keep `original_images` on the
CPU for postprocessing. `preprocess()` returns `pixel_values` and
`original_images`; the postprocessor returns a list of image arrays.

When migrating from the combined pipeline, prepare the perspective crop
before inference. The dewarp-only API no longer accepts `crop`,
`document_corners`, `on_no_document`, or `dewarp`, and no longer uses
`crop_metadata` or nested `images` dictionaries.

## CZURDocDewarpConfig

[[autodoc]] CZURDocDewarpConfig

## CZURDocDewarpUVConfig

[[autodoc]] CZURDocDewarpUVConfig

## CZURDocDewarpModel

[[autodoc]] CZURDocDewarpModel
    - forward
    - predict
    - from_czur_pretrained

## CZURDocDewarpImageProcessor

[[autodoc]] CZURDocDewarpImageProcessor
    - preprocess
    - post_process_document_rectification

## CZURDocDewarpOutput

[[autodoc]] CZURDocDewarpOutput
