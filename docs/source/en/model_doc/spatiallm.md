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
*This model was published in HF papers on 2025-06-09 and contributed to Hugging Face Transformers on 2026-12-23.*

# SpatialLM

<div class="flex flex-wrap space-x-1">
<img alt="SDPA" src="https://img.shields.io/badge/SDPA-DE3412?style=flat&logo=pytorch&logoColor=white">
</div>

## Overview

[SpatialLM](https://huggingface.co/papers/2506.07491) reads the 3D scan of a room, given as a colored point cloud, and writes its layout as text: the walls, doors and windows, and an oriented bounding box with a category for each object. The point cloud can come from a video, an RGB-D camera or a LiDAR sensor.

The model has the usual architecture of a multimodal language model. A [Sonata](https://huggingface.co/papers/2503.16429) encoder, which is a self-supervised Point Transformer V3, turns the point cloud into a sequence of features. A projector maps them to the hidden size of the language model, [Qwen2](./qwen2) or [Llama](./llama) depending on the checkpoint.

The original SpatialLM1.1 checkpoints, [SpatialLM1.1-Qwen-0.5B](https://huggingface.co/manycore-research/SpatialLM1.1-Qwen-0.5B) and [SpatialLM1.1-Llama-1B](https://huggingface.co/manycore-research/SpatialLM1.1-Llama-1B), can be loaded directly. SpatialLM1.0 has a different encoder and is not supported. The original code is available at [manycore-research/SpatialLM](https://github.com/manycore-research/SpatialLM).

> [!WARNING]
> The weights of the encoder are under the non-commercial CC-BY-NC-4.0 license. Check the license of each checkpoint before using it.

## Usage tips

- The point cloud must be in meters, with the `z` axis pointing up and the walls roughly aligned with the `x` and `y` axes. The model supports scenes of up to 32 meters.
- The original implementation removes the noise of the scan before using the model, for example with `voxel_down_sample(0.025)` and `remove_statistical_outlier(15, std_ratio=2.0)` from Open3D. This step is not part of [`SpatialLMProcessor`].
- The prompt must contain the definition of the elements that the model writes, as in the example below. Replace the task by `Detect walls, doors, windows.` or `Detect boxes.` to detect fewer elements, or replace `boxes` by categories such as `bed, chair`.
- [`AutoProcessor`] can't be used with the original checkpoints, because they don't have the configuration of a processor. Create a [`SpatialLMProcessor`] as in the example below. Once it is saved with [`~ProcessorMixin.save_pretrained`], [`AutoProcessor`] can load it.
- The chat template of the checkpoints only supports messages whose content is a string.
- The number of tokens of a point cloud depends on its size. [`SpatialLMProcessor`] repeats the `<|point_pad|>` token as many times as needed. Each prompt can only have one point cloud.
- For training, set the labels of the `<|point_pad|>` and padding tokens to `-100`, so that the loss ignores them.
- The encoder is loaded in full precision, whatever the `dtype` of the language model. Flash attention is only available for the language model, with `attn_implementation={"text_config": "flash_attention_2"}`.
- The Qwen checkpoint is used with the system message of the example below, and the Llama checkpoint without a system message. The chat template of the Llama checkpoint already adds the `<|begin_of_text|>` token. Tokenize with [`~ProcessorMixin.apply_chat_template`] as in the example, because tokenizing the formatted text separately adds it a second time.
- During training, the space-filling curves that order the points are shuffled in each stage of the encoder. The original implementation also shuffles them during inference, which makes its outputs random even with greedy decoding.

## Usage example

```python
import numpy as np
from huggingface_hub import hf_hub_download
from transformers import (
    AutoModelForMultimodalLM,
    AutoTokenizer,
    SpatialLMFeatureExtractor,
    SpatialLMProcessor,
)


checkpoint = "manycore-research/SpatialLM1.1-Qwen-0.5B"
# The checkpoint does not have the configuration of a processor
processor = SpatialLMProcessor(
    feature_extractor=SpatialLMFeatureExtractor(),
    tokenizer=AutoTokenizer.from_pretrained(checkpoint, padding_side="left"),
)
model = AutoModelForMultimodalLM.from_pretrained(checkpoint, device_map="auto")

# Array of shape `(num_points, 6)`: `xyz` position in meters, and `rgb` color between 0 and 255
path = hf_hub_download("manycore-research/SpatialLM-Testset", "pcd/scene0000_00.ply", repo_type="dataset")
with open(path, "rb") as file:
    header, data = file.read().split(b"end_header\n", maxsplit=1)
num_points = int(header.split(b"element vertex ")[1].split()[0])
points = np.frombuffer(data, dtype=[("position", "<f4", 3), ("color", "u1", 4)], count=num_points)
point_cloud = np.concatenate([points["position"], points["color"][:, :3]], axis=1)
# The processor ignores these points, so the origin must not depend on them
point_cloud = point_cloud[np.isfinite(point_cloud).all(axis=1)]

code_template = """@dataclass
class Wall:
    ax: int
    ay: int
    az: int
    bx: int
    by: int
    bz: int
    height: int
    thickness: int

@dataclass
class Door:
    wall_id: str
    position_x: int
    position_y: int
    position_z: int
    width: int
    height: int

@dataclass
class Window:
    wall_id: str
    position_x: int
    position_y: int
    position_z: int
    width: int
    height: int

@dataclass
class Bbox:
    class: str
    position_x: int
    position_y: int
    position_z: int
    angle_z: int
    scale_x: int
    scale_y: int
    scale_z: int"""
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {
        "role": "user",
        "content": "<|point_start|><|point_pad|><|point_end|>Detect walls, doors, windows, boxes. "
        f"The reference code is as followed: {code_template}",
    },
]
inputs = processor.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
    processor_kwargs={"point_clouds": point_cloud},
).to(model.device)

output = model.generate(**inputs, max_new_tokens=4096, do_sample=True, temperature=0.6, top_p=0.95, top_k=10)
text = processor.decode(output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)

# Convert the text to meters, in the coordinate system of the point cloud
layout = processor.post_process_layout(text, origins=[point_cloud[:, :3].min(axis=0)])[0]
print(layout)
```

## SpatialLMConfig

[[autodoc]] SpatialLMConfig

## SpatialLMQwenConfig

[[autodoc]] SpatialLMQwenConfig

## SpatialLMLlamaConfig

[[autodoc]] SpatialLMLlamaConfig

## SpatialLMPointConfig

[[autodoc]] SpatialLMPointConfig

## SpatialLMFeatureExtractor

[[autodoc]] SpatialLMFeatureExtractor
    - __call__

## SpatialLMProcessor

[[autodoc]] SpatialLMProcessor
    - __call__
    - post_process_layout

## SpatialLMPointModel

[[autodoc]] SpatialLMPointModel
    - forward

## SpatialLMModel

[[autodoc]] SpatialLMModel
    - forward
    - get_point_features

## SpatialLMForConditionalGeneration

[[autodoc]] SpatialLMForConditionalGeneration
    - forward
    - get_point_features
