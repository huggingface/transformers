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
*This model was contributed to Hugging Face Transformers on 2026-12-02.*

<div style="float: right;">
    <div class="flex flex-wrap space-x-1">
<img alt="SDPA" src="https://img.shields.io/badge/SDPA-DE3412?style=flat&logo=pytorch&logoColor=white">    </div>
</div>

# Molmo3

Molmo3 is a family of open vision-language models by AllenAI for images, multiple images and videos. It builds on
[Molmo2](./molmo2): a SigLIP2 vision transformer, an attention-pooling adapter and a Qwen3-style decoder, with
bidirectional attention between the tokens of each image. Molmo3 adds a grounding head: points, depths, tracks and
segmentation masks are not written as numbers in the text, but picked by the head while generating. After each
grounding token (`<|POINT_PATCH|>`, `<|POINT_SUBPATCH|>`, `<|POINT_LOC|>`, `<|SEG_MASK|>`), the head selects an image
token, a ViT patch within it and a location within the patch (or predicts a mask around the selected token), and
feeds the selection back into the embedding of the next token.

## Usage example

### Image-text-to-text generation

```python
import torch

from transformers import AutoProcessor, Molmo3ForConditionalGeneration

model_id = "allenai/Molmo3-4B"
processor = AutoProcessor.from_pretrained(model_id)
model = Molmo3ForConditionalGeneration.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")

messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "url": "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.19.3/skimage/data/astronaut.png"},
            {"type": "text", "text": "Describe this image."},
        ],
    }
]
inputs = processor.apply_chat_template(
    messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
).to(model.device)
generated_ids = model.generate(**inputs, max_new_tokens=128, do_sample=False)
print(processor.decode(generated_ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True))
```

### Pointing and segmentation

Generate with `return_dict_in_generate=True` to get the selections of the grounding head (`output.grounding`, one
[`Molmo3GroundingOutput`] per sequence), and turn them into pixel coordinates and masks with
[`~Molmo3Processor.post_process_grounding`]:

```python
from transformers.image_utils import load_image

image = load_image("https://raw.githubusercontent.com/scikit-image/scikit-image/v0.19.3/skimage/data/coffee.png")
messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": "Point to the spoon."}]}]
inputs = processor.apply_chat_template(
    messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
).to(model.device)

output = model.generate(**inputs, max_new_tokens=64, do_sample=False, return_dict_in_generate=True)
generated_ids = output.sequences[:, inputs["input_ids"].shape[1] :]

print(processor.decode(generated_ids[0], skip_special_tokens=True))  # <points coords="1">spoon.</points>
groundings = processor.post_process_grounding(
    generated_ids, output.grounding, inputs, target_sizes=[[(image.height, image.width)]]
)
print(groundings[0][0]["label"], groundings[0][0]["points"])  # spoon. tensor([[366.8, 281.5]])
```

[`~Molmo3Processor.post_process_grounding`] returns, for each sequence, one dict per grounding tag of its answer, in
text order, with its `type`, its `label` (the text the tag encloses, if any) and the fields below. A tag pointing to
both images and a video yields one element per consecutive group of image or video points.

| `type` | Fields |
|---|---|
| `points`, `trace` | `image_index` `(num_points,)`, the image of each point, and `points` `(num_points, 2)`, its `(x, y)` |
| `points_3d` | `image_index`, `points` and `depth` `(num_points,)` in meters, NaN where the model gives none |
| `points_normal` | `image_index`, `points`, `normals` `(num_points, 3)`, NaN where unattainable, and `flags` `(num_points,)` |
| `video_points` | `timestamps` `(num_points,)` in seconds and `points` |
| `video_tracks` | `timestamps`, `points` and `object_ids` `(num_points,)` |
| `segmentation` | `image_index` `(num_masks,)` and `masks`, one boolean tensor per mask |
| `boxes_3d` | `image_index`, `points` (the `(x, y)` each box center projects to), `depth` `(num_boxes,)` in meters, `sizes` `(num_boxes, 3)` (width, height, length in meters), `rotations` `(num_boxes, 3, 3)` (object to camera), `reference_points` `(num_boxes, 2)` (the point on the object the model pointed at first, NaN where it gave none) and, with a predicted camera, `centers` `(num_boxes, 3)` in meters in the camera frame |
| `video_boxes_3d` | as `boxes_3d`, with `timestamps` and `object_ids` instead of `image_index` |
| `camera` | `image_index` and `fovs` `(num_cameras, 2)`, the horizontal and vertical field of view in degrees predicted for each image |

`target_sizes` holds the `(height, width)` of the images and videos of each
prompt, in placeholder order. Without it, coordinates are fractions of the image size, in `[0, 1]`. For a prompt with
a video, call the processor with `return_metadata=True` and pass its `video_metadata`, which gives the time of each
frame.

The processor gives videos to the model as images: it packs crops and frames into `pixel_values` in placeholder
order and pads pooling windows to the widest in the batch. To precompute features, call
[`~Molmo3ForConditionalGeneration.get_image_features`] on those packed inputs.

### 3D boxes

Ask for 3D boxes with "Find the 3D boxes for {label}.", or on a video with "Build 3D boxes for {label} and track
them.". [`~Molmo3Processor.post_process_grounding`] returns them as `boxes_3d` (or `video_boxes_3d`, with `timestamps`
and `object_ids`): `points` is the pixel each box center projects to, `depth` its distance in meters, `sizes` the
width, height and length in meters and `rotations` the object-to-camera rotation. When the model also predicts the
camera (a `camera` element with the field of view of each image), `centers` holds the box centers in the camera frame.

### Multi-turn chat

To continue a chat, parse each answer into a message with [`~Molmo3Processor.parse_response`], which takes the prompt
as `prefix`. The model's points and masks are tokens whose positions are not part of the text, so with the `grounding`
of the answer the message also holds them, which [`~ProcessorMixin.apply_chat_template`] passes back to the model:

```python
messages += [
    processor.parse_response(generated_ids[0], prefix=inputs["input_ids"][0], grounding=output.grounding[0]),
    {"role": "user", "content": "Now point to the cup."},
]
inputs = processor.apply_chat_template(
    messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
).to(model.device)
```

The `grounding` of a message is plain lists of image token indices, so a chat can be saved as JSON and continued later, with the same
images and processor settings. A prompt formatted with `tokenize=False` loses it: pass the `grounding` of each answer
to the processor instead, one list per text (`processor(text=[prompt], images=..., grounding=[[answer["grounding"]]])`).

The processor gives the model these indices as `grounding_indices`, of shape `(batch_size, sequence_length, 3)`: the
`(pooled_patch_index, subpatch_index, location)` selected by each grounding token of the prompt, at the position of the
token after it, and -1 elsewhere. The model adds each selection to the embedding at its position.

### Points in the prompt

Give points in a `points` content block, in pixels of the image (`x`, `y`) or as fractions of its size (`x_norm`,
`y_norm`), with the index of their image (`mm_ix`), or the `time` of their frame for a video. The chat template writes
them as the model writes points, and the processor computes what they point at:

```python
points = {"type": "points", "coordinates": [{"mm_ix": 0, "x": 205, "y": 128}, {"mm_ix": 0, "x": 460, "y": 102}]}
messages = [
    {
        "role": "user",
        "content": [{"type": "image", "image": image}, {"type": "text", "text": "How far are these points from the camera? "}, points],
    }
]
inputs = processor.apply_chat_template(
    messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
).to(model.device)
```

### Notes

- With images or videos, the grounding head keeps a state per batch row across the decoding steps, so beam search,
  `num_return_sequences > 1`, assisted decoding and decoding without cache are not supported.
- Flash Attention is not supported: the tokens of each image attend to each other bidirectionally.

## Molmo3Config

[[autodoc]] Molmo3Config

## Molmo3VisionConfig

[[autodoc]] Molmo3VisionConfig

## Molmo3AdapterConfig

[[autodoc]] Molmo3AdapterConfig

## Molmo3TextConfig

[[autodoc]] Molmo3TextConfig

## Molmo3Processor

[[autodoc]] Molmo3Processor
    - __call__
    - post_process_grounding
    - parse_response

## Molmo3ImageProcessor

[[autodoc]] Molmo3ImageProcessor
    - __call__
    - preprocess

## Molmo3VideoProcessor

[[autodoc]] Molmo3VideoProcessor
    - __call__

## Molmo3Model

[[autodoc]] Molmo3Model
    - forward

## Molmo3TextModel

[[autodoc]] Molmo3TextModel
    - forward

## Molmo3Adapter

[[autodoc]] Molmo3Adapter
    - forward

## Molmo3VisionModel

[[autodoc]] Molmo3VisionModel
    - forward

## Molmo3ForConditionalGeneration

[[autodoc]] Molmo3ForConditionalGeneration
    - forward
    - generate

## Molmo3GroundingOutput

[[autodoc]] models.molmo3.generation_molmo3.Molmo3GroundingOutput

## Molmo3GroundingLogitsProcessor

[[autodoc]] models.molmo3.generation_molmo3.Molmo3GroundingLogitsProcessor
    - __call__
