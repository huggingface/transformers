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

[Molmo3](https://allenai.org/papers/molmo3) is a family of open vision-language models from the Allen Institute for AI
(Ai2), focused on spatial and 3D understanding and grounding. It takes single images, multiple images and videos. The
architecture is the one of [Molmo2](./molmo2): a vision transformer initialized from SigLIP 2, an adapter that pools
patch features into image tokens, and a text decoder initialized from Qwen3.

Molmo3 adds a grounding head. The model does not write coordinates as text. It generates grounding tokens, as
introduced by [MolmoPoint](https://allenai.org/papers/molmopoint). After `<|POINT_PATCH|>`, the head selects an image
token or ends the list of points. After `<|POINT_SUBPATCH|>`, it selects a ViT patch inside that image token. After
`<|POINT_LOC|>`, it selects a location inside that patch. The features of each selection are added to the embedding of
the next token. After `<|SEG_MASK|>`, the head predicts a segmentation mask around the selected image token.

With this head, Molmo3 can point to objects in images and videos, track objects in videos, segment objects in images,
estimate the depth or the surface normal at a point, and predict 3D boxes.

You can find all the original Molmo3 checkpoints under the [Molmo3](https://huggingface.co/collections/allenai/molmo3)
collection.

## Usage example

### Image-text-to-text generation

The example below demonstrates how to generate text based on an image with [`Pipeline`] or the [`AutoModel`] class.
The other examples on this page reuse the `processor` and `model` of the [`AutoModel`] tab.

> [!WARNING]
> With images or videos, [`~GenerationMixin.generate`] supports greedy decoding and sampling, with one sequence per
> prompt and `use_cache=True`. Beam search, `num_return_sequences > 1`, assisted decoding and `use_cache=False` raise
> an error because the grounding head keeps a state for each sequence.

<hfoptions id="usage">
<hfoption id="Pipeline">

```python
import torch

from transformers import pipeline

pipeline = pipeline(task="image-text-to-text", model="allenai/Molmo3-4B", dtype=torch.bfloat16, device_map="auto")

messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "url": "https://huggingface.co/datasets/hf-internal-testing/test-images/resolve/main/skimage/astronaut.png"},
            {"type": "text", "text": "Describe this image."},
        ],
    }
]
pipeline(text=messages, max_new_tokens=128, return_full_text=False)
```

</hfoption>
<hfoption id="AutoModel">

```python
import torch

from transformers import AutoModelForImageTextToText, AutoProcessor

processor = AutoProcessor.from_pretrained("allenai/Molmo3-4B")
model = AutoModelForImageTextToText.from_pretrained("allenai/Molmo3-4B", dtype=torch.bfloat16, device_map="auto")

messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "url": "https://huggingface.co/datasets/hf-internal-testing/test-images/resolve/main/skimage/astronaut.png"},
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

</hfoption>
</hfoptions>

### Pointing and segmentation

Pass `return_dict_in_generate=True` to [`~GenerationMixin.generate`] to also get `grounding`, one
[`Molmo3GroundingOutput`] per sequence with the indices selected by the grounding head.
[`~Molmo3Processor.post_process_grounding`] converts them to pixel coordinates and masks.

```python
from transformers.image_utils import load_image

image = load_image("https://huggingface.co/datasets/hf-internal-testing/test-images/resolve/main/skimage/coffee.png")
messages = [
    {
        "role": "user",
        "content": [{"type": "image", "image": image}, {"type": "text", "text": "Point to the spoon."}],
    }
]
inputs = processor.apply_chat_template(
    messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
).to(model.device)

output = model.generate(**inputs, max_new_tokens=64, do_sample=False, return_dict_in_generate=True)
generated_ids = output.sequences[:, inputs["input_ids"].shape[1] :]
print(processor.decode(generated_ids[0], skip_special_tokens=True))
# <points coords="1">spoon</points>

results = processor.post_process_grounding(
    generated_ids, output.grounding, inputs, target_sizes=[[(image.height, image.width)]]
)
element = results[0][0]
print(element["type"], element["label"], element["points"])
# points spoon tensor([[366.8, 281.5]])
```

The prompt decides the type of the output. The prompts below are from the
[model card](https://huggingface.co/allenai/Molmo3-4B).

| Prompt | Output `type` |
|---|---|
| "Point to the cat's eyes." | `points` |
| "Segment the cat." | `segmentation` |
| "Point to the spoon and tell me how far each is from the camera." | `points_3d` |
| "Point to the table and give the surface normal at each." | `points_normal` |
| "Find the 3D boxes for cup." | `camera` and `boxes_3d` |
| "Give the horizontal and vertical field of view of this image, in degrees." | `camera` |
| "Track the penguin on the left." on a video | `video_tracks` |

[`~Molmo3Processor.post_process_grounding`] returns a list of dicts for each sequence, in the order of the tags in the
generated text. Each dict has a `type`, a `label` (the text inside the tag, or `None`) and the fields below.

| `type` | Tag | Fields |
|---|---|---|
| `points` | `<points>` on images | `points` `(num_points, 2)`, the `(x, y)` of each point, and `image_index` `(num_points,)`, the image of each point |
| `trace` | `<trace>` on images | `points` and `image_index` |
| `video_points` | `<points>` or `<trace>` on a video | `points` and `timestamps` `(num_points,)`, in seconds |
| `video_tracks` | `<tracks>` on a video | `points`, `timestamps` and `object_ids` `(num_points,)` |
| `points_3d` | `<points3d>` | `points`, `image_index` and `depth` `(num_points,)` in meters, NaN where the answer gives no depth |
| `points_normal` | `<pointsn>` | `points`, `image_index`, `normals` `(num_points, 3)` and `flags` `(num_points,)`, 1 where the normal is missing or could not be estimated |
| `segmentation` | `<seg>` on images | `masks`, a list with one boolean tensor per mask, and `image_index` `(num_masks,)` |
| `boxes_3d`, `video_boxes_3d` | `<box3d>`, or `<tracks>` of boxes on a video | see [3D boxes](#3d-boxes) |
| `camera` | `<camera>` | `fovs` `(num_cameras, 2)`, the horizontal and vertical field of view in degrees, and `image_index` |

When the model finds nothing (for example "Point to the dogs." on an image without dogs), the tag still gives a dict,
with no rows: an empty `points` tensor, or an empty list of `masks`.

`target_sizes` gives the `(height, width)` of each image and video of each prompt, in the order they appear in the
prompt. Coordinates are then in pixels, and masks have that size. Without `target_sizes`, coordinates are fractions of
the image size, in `[0, 1]`.

> [!WARNING]
> `post_process_grounding` does not decode 2D boxes (`<bboxes>` tags), and decodes segmentation masks for images only.
> If `max_new_tokens` cuts an answer inside a grounding tag, `post_process_grounding` and `parse_response` drop that
> tag.

> [!TIP]
> For batched generation, pass a list of conversations and `processor_kwargs={"padding": True}` to
> [`~ProcessorMixin.apply_chat_template`], and give `target_sizes` one list per conversation.

### Multi-turn conversations

To continue a conversation, convert each answer to a message with [`~Molmo3Processor.parse_response`] and pass the
`grounding` of that answer. The message keeps the selected indices of its points and masks, and
[`~ProcessorMixin.apply_chat_template`] passes them back to the model. The example below continues the pointing
example.

```python
answer = processor.parse_response(generated_ids[0], prefix=inputs["input_ids"][0], grounding=output.grounding[0])
print(answer["grounding"])
# {'point_indices': [[578, 0, 1]], 'mask_indices': []}

messages += [answer, {"role": "user", "content": "Now point to the cup."}]
inputs = processor.apply_chat_template(
    messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
).to(model.device)
output = model.generate(**inputs, max_new_tokens=64, do_sample=False, return_dict_in_generate=True)
```

The `grounding` of a message is made of plain lists, so a conversation can be saved as JSON and continued later. The
indices refer to the image tokens of the prompt, so keep the same images, in the same order, with the same processor
settings.

If you format the chat with `tokenize=False` and call the processor separately, pass the `grounding` of each answer to
the processor, one list per text: `processor(text=[prompt], images=[image], grounding=[[answer["grounding"]]])`.

### Points in the prompt

A user message can contain points in a `points` block. Give each point in pixels (`x`, `y`) or as fractions of the
image size (`x_norm`, `y_norm`), with `mm_ix`, the index of its image. On a video, give `time` in seconds instead of
`mm_ix`. The chat template writes the points as grounding tokens, and the processor computes the image token, ViT patch
and location of each point.

```python
image = load_image("https://huggingface.co/datasets/hf-internal-testing/test-images/resolve/main/skimage/astronaut.png")
points = {
    "type": "points",
    "coordinates": [
        {"mm_ix": 0, "x_norm": 0.4, "y_norm": 0.25},
        {"mm_ix": 0, "x_norm": 0.9, "y_norm": 0.2},
        {"mm_ix": 0, "x_norm": 0.4, "y_norm": 0.9},
    ],
}
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": "How far are these points from the camera? "},
            points,
        ],
    }
]
inputs = processor.apply_chat_template(
    messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
).to(model.device)

output = model.generate(**inputs, max_new_tokens=64, do_sample=False, return_dict_in_generate=True)
generated_ids = output.sequences[:, inputs["input_ids"].shape[1] :]
element = processor.post_process_grounding(
    generated_ids, output.grounding, inputs, target_sizes=[[(image.height, image.width)]]
)[0][0]
print(element["type"], element["points"])
# points_3d tensor([[460.5, 101.6], [204.5, 129.4], [204.5, 460.5]])
```

`element["depth"]` is the depth of each point in meters. The processor sorts the points in image token order, row by
row, so the prompt lists the point at `(0.9, 0.2)` first and the answer uses the same order.

### Video pointing

Add a `video` block to the chat and pass `return_metadata=True` to the processor. The processor then returns the
`video_metadata` that [`~Molmo3Processor.post_process_grounding`] needs to find the timestamp of each frame. Pop
`video_metadata` from the inputs before calling [`~GenerationMixin.generate`].

```python
messages = [
    {
        "role": "user",
        "content": [
            {"type": "video", "url": "https://storage.googleapis.com/oe-training-public/demo_videos/many_penguins.mp4"},
            {"type": "text", "text": "Point to the penguins."},
        ],
    }
]
inputs = processor.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
    processor_kwargs={"return_metadata": True},
)
video_metadata = inputs.pop("video_metadata")
inputs = inputs.to(model.device)

output = model.generate(**inputs, max_new_tokens=512, do_sample=False, return_dict_in_generate=True)
generated_ids = output.sequences[:, inputs["input_ids"].shape[1] :]
results = processor.post_process_grounding(generated_ids, output.grounding, inputs, video_metadata=video_metadata)
for element in results[0]:
    print(element["type"], element["timestamps"], element["points"])
```

Without `target_sizes`, the points are fractions of the frame width and height.

### 3D boxes

Ask for 3D boxes with "Find the 3D boxes for {label}." on an image. A `boxes_3d` element has one row per box:

- `points` `(num_boxes, 2)`: the pixel that the box center projects to.
- `depth` `(num_boxes,)`: the depth of the box center, in meters.
- `sizes` `(num_boxes, 3)`: the width, height and length of the box, in meters.
- `rotations` `(num_boxes, 3, 3)`: the rotation from the object frame to the camera frame.
- `reference_points` `(num_boxes, 2)`: the point on the object that the model gives before the box, NaN when there is
  none.
- `image_index` `(num_boxes,)`: the image of each box.

When the answer also has a `<camera hfov=... vfov=...>` tag, the results include a `camera` element, and `boxes_3d`
has `centers` `(num_boxes, 3)`: the box centers in meters, in the camera frame (X right, Y down, Z forward).

Molmo3 is not trained to track 3D boxes in a video. The prompt "Build 3D boxes for {label} and track them." returns a
`video_boxes_3d` element, with `timestamps` and `object_ids` instead of `image_index`, and without `centers`. Its
`points` change from frame to frame, but `depth`, `sizes` and `rotations` are the same in every frame of an object. For
a 3D box in every frame, pass each frame as an image.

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
