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

CZUR Doc dewarps document pages that have already been cropped using four
corners outside the model. It predicts an inverse UV grid and resamples the
input page directly. It does not detect corners, apply another perspective
crop, or perform appearance enhancement.

Install the additional vision dependencies with `pip install timm torchvision`.
OpenCV is not required.

## Usage

```python
from PIL import Image

from transformers import CZURDocModel

model = CZURDocModel.from_czur_pretrained("CZUR-Research/czur_doc_small")
image = Image.open("cropped_document.png")
outputs = model.predict(image, max_side=3000)
Image.fromarray(outputs.images[0]).save("dewarped.png")
```

Use the full-resolution cropped page as input. The model resizes a copy to its
configured inference size (512 × 512 for the published Small model), then
resamples the original crop. Output is an RGB `uint8` NumPy array per image.
The output dimensions follow the input crop unless `max_side` limits the
longest side without upscaling. For coordinates outside the input image,
`fill` accepts `"white"`, `"black"`, or `"replicate"`.

Pass a list of pre-cropped pages to batch inference. Pages may have different
sizes, and results follow input order. Set `return_images=False` to return
only the inverse UV grids. CZUR Doc currently supports float32 inference.

### Save and reload a dewarp-only checkpoint

Importing an original CZUR bundle fetches its manifest and Stage 1 weights,
not the detector or enhancement weights. The saved Transformers checkpoint
contains only geometry parameters and buffers.

```python
from transformers import AutoImageProcessor, AutoModel, CZURDocImageProcessor

size = model.config.uv_config.input_size
processor = CZURDocImageProcessor(size={"height": size, "width": size}, blur_uv=model.config.blur_uv)
model.save_pretrained("czurdoc-dewarp")
processor.save_pretrained("czurdoc-dewarp")

model = AutoModel.from_pretrained("czurdoc-dewarp", use_kernels=False)
processor = AutoImageProcessor.from_pretrained("czurdoc-dewarp", backend="pil")
```

The legacy combined `CZUR-Research/czur_doc_small_hf` checkpoint can still be
loaded with `AutoModel`, which uses only its geometry weights. Its original
download still contains detector weights. Use the conversion above to create
a clean dewarp-only checkpoint.

### Use the image processor separately

`predict` builds its processor from the model configuration. To control the
steps yourself, use a matching image processor to preprocess the crop, pass
its RGB floats in `[0, 1]` to the model (no external ImageNet normalization),
then pass the predicted grid and original crops to
`post_process_document_rectification`.

```python
import torch

inputs = processor(image)
with torch.inference_mode():
    uv = model(inputs.pixel_values.to(model.device)).last_hidden_state
dewarped_images = processor.post_process_document_rectification(uv, inputs.original_images)
```

Do not pass `crop`, `document_corners`, `on_no_document`, or `dewarp` to
`predict`. When migrating from the combined pipeline, prepare the perspective
crop before inference and read the output array directly from
`outputs.images[i]`.

## CZURDocConfig

[[autodoc]] CZURDocConfig

## CZURDocUVConfig

[[autodoc]] CZURDocUVConfig

## CZURDocModel

[[autodoc]] CZURDocModel
    - forward
    - predict
    - from_czur_pretrained

## CZURDocImageProcessor

[[autodoc]] CZURDocImageProcessor
    - preprocess
    - post_process_document_rectification

## CZURDocOutput

[[autodoc]] CZURDocOutput
