<!--Copyright 2026 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->
*This model was published in HF papers on 2021-04-12 and contributed to Hugging Face Transformers on 2026-12-02.*

# Compact Convolutional Transformer (CCT)

The Compact Convolutional Transformer was introduced in [Escaping the Big Data Paradigm with Compact Transformers](https://huggingface.co/papers/2104.05704).
CCT combines a convolutional tokenizer with a transformer encoder and learned attention pooling over the output sequence.
It does not use a classification token. Unlike a standard ViT block, each CCT block normalizes the residual stream before the feed-forward residual connection.

The implementation supports the released CCT-7 and CCT-14 image classifiers, configurable convolutional tokenizers, stochastic depth, and learnable, sinusoidal, or no positional embeddings.
The original code, checkpoints, and evaluation recipes are available in [SHI-Labs/Compact-Transformers](https://github.com/SHI-Labs/Compact-Transformers).

## Convert an original checkpoint

Download a checkpoint from the original repository, then run the converter from a Transformers checkout:

```bash
python src/transformers/models/cct/convert_cct_original_pytorch_checkpoint_to_pytorch.py \
    --model-name cct_7_3x1_32 \
    --checkpoint-path /path/to/cct_7_3x1_32_cifar10_300epochs.pth \
    --output-dir ./converted-cct
```

The converter accepts all eight named checkpoints in the original implementation, splits the combined query/key/value weights, and saves the native model and image processor.
It loads weights strictly and uses the dataset-specific normalization and evaluation crop from the original recipes.
Use `--label-file` with a JSON object mapping class indices to names to save descriptive class labels; otherwise the configuration uses `LABEL_0`, `LABEL_1`, and so on.
No remote model code is required to load the converted directory.

## Image classification

```python
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

processor = AutoImageProcessor.from_pretrained("./converted-cct")
model = AutoModelForImageClassification.from_pretrained("./converted-cct").eval()
inputs = processor(Image.open("image.png").convert("RGB"), return_tensors="pt")

with torch.no_grad():
    logits = model(**inputs).logits

predicted_class = logits.argmax(-1).item()
print(model.config.id2label[predicted_class])
```

For a different input resolution, set `interpolate_pos_encoding=True` in the model call to interpolate the positional embedding grid. Models configured with `positional_embedding="none"` accept different resolutions without interpolation.
[`CctModel`] returns both the final token sequence and its learned attention-pooled representation.
The shared [`BitImageProcessor`] and [`BitImageProcessorPil`] handle preprocessing.

## CctConfig

[[autodoc]] CctConfig

## CctModel

[[autodoc]] CctModel
    - forward

## CctForImageClassification

[[autodoc]] CctForImageClassification
    - forward
