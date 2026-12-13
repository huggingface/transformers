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

*This model was published in HF papers on 2026-05-25 and contributed to Hugging Face Transformers on 2026-12-11.*

# LLaVA-OneVision-2

<div class="flex flex-wrap space-x-1">
<img alt="FlashAttention" src="https://img.shields.io/badge/%E2%9A%A1%EF%B8%8E%20FlashAttention-eae0c8?style=flat">
<img alt="SDPA" src="https://img.shields.io/badge/SDPA-DE3412?style=flat&logo=pytorch&logoColor=white">
</div>

## Overview

LLaVA-OneVision-2 was introduced in [LLaVA-OneVision-2: Towards Next-Generation Perceptual Intelligence](https://huggingface.co/papers/2605.25979) by Xiang An, Yin Xie, Feilong Tang, Yunyao Yan, Huajie Tan, Didi Zhu, Changrui Chen, Xiuwei Zhao, Bin Qin, Kaicheng Yang, Yifei Shen, Yuanhan Zhang, Kaichen Zhang, Wenkang Zhang, Zheng Cheng, Nansen Zhang, Chunsheng Wu, Chunjiang Ge, Zimin Ran, Dehua Song, Chunyuan Li, Shikun Feng, Ming Hu, Zhangquan Chen, Junbo Niu, Bo Li, Ziyong Feng, Ziwei Liu, Zongyuan Ge, and Jiankang Deng.

LLaVA-OneVision-2 is an open vision-language model for image understanding, long-video understanding, and spatial reasoning. It combines a native-resolution OneVision-Encoder, a lightweight vision-language connector, and an autoregressive text decoder. Images, sampled video frames, and codec-derived visual canvases share the same visual encoder, which uses spatiotemporal positions. Codec-stream tokenization uses compression signals and motion residuals to allocate visual tokens to relevant video content.

The original implementation is available in the [official repository](https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2).

The release includes training code, data resources, and recipes alongside the [8B Instruct checkpoint](https://huggingface.co/lmms-lab-encoder/LLaVA-OneVision-2-8B-Instruct). The training recipe combines open image supervision, re-captioned videos, and spatial data. The [paper](https://huggingface.co/papers/2605.25979) studies video question answering, temporal grounding, spatial grounding, tracking, and manipulation-trace reasoning, and introduces JumpScore to evaluate fine-grained grounding in repeated motion.

<img src="https://raw.githubusercontent.com/EvolvingLMMs-Lab/LLaVA-OneVision-2/5837d88ac60bd922a38464938f9a24ebfc2a2e2f/asset/method_unified_encoder_light.svg" alt="OneVision-Encoder processes images, sampled video frames, and codec canvases with a shared encoder and three-axis positions." width="1000"/>

<small>Shared vision encoder illustrated by the <a href="https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2/tree/5837d88ac60bd922a38464938f9a24ebfc2a2e2f">official project</a>. The full model architecture is shown in <a href="https://arxiv.org/html/2605.25979v1#S2.F2">Figure 2 of the paper</a>.</small>

## Usage

Use a Transformers build with native LLaVA-OneVision-2 support. The examples use `accelerate` for automatic device placement.

### Multiple-image quickstart

Pass image and text items in a conversation. `apply_chat_template()` loads the images, formats the prompt, and prepares model inputs.

```python
from transformers import AutoModelForImageTextToText, AutoProcessor

model_id = "lmms-lab-encoder/LLaVA-OneVision-2-8B-Instruct"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(model_id, device_map="auto")

messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "image",
                "url": "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/pipeline-cat-chonk.jpeg",
            },
            {
                "type": "image",
                "url": "https://huggingface.co/microsoft/kosmos-2-patch14-224/resolve/main/snowman.jpg",
            },
            {"type": "text", "text": "Describe the differences between these two images."},
        ],
    }
]
inputs = processor.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
).to(model.device)
generated_ids = model.generate(**inputs, max_new_tokens=64, do_sample=False)
print(processor.batch_decode(generated_ids[:, inputs.input_ids.shape[-1]:], skip_special_tokens=True))
```

### Adjust the pixel budget

Set `size` in `images_kwargs` to bound the pixel area of each image. A lower `longest_edge` can reduce the number of visual tokens.

```python
inputs = processor.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt",
    processor_kwargs={"images_kwargs": {"size": {"shortest_edge": 3136, "longest_edge": 200704}}},
).to(model.device)
```

For sampled video, set `size` in `videos_kwargs` to bound the pixel area per frame.

### Video inference with sampled frames

Reuse the model and processor from the quickstart. Install TorchCodec with FFmpeg for video decoding. Pass a video URL to the chat template so the processor can fetch the clip, sample frames during decoding, and add their timestamps to the prompt.

```python
messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "video",
                "url": "https://huggingface.co/datasets/raushan-testing-hf/videos-test/resolve/main/sample_demo_1.mp4",
            },
            {"type": "text", "text": "Describe what happens in this video."},
        ],
    }
]
inputs = processor.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt",
    processor_kwargs={
        "videos_kwargs": {
            "num_frames": 24,
            "size": {"shortest_edge": 3136, "longest_edge": 200704},
        }
    },
).to(model.device)
generated_ids = model.generate(**inputs, max_new_tokens=64, do_sample=False)
print(processor.batch_decode(generated_ids[:, inputs.input_ids.shape[-1]:], skip_special_tokens=True))
```

### Video inference with codec canvases

For codec preprocessing, install `codec-video-prep` and make sure `ffmpeg` and `ffprobe` are on `PATH`. Pass the local path of an encoded video file. The backend builds visual canvases and retains each patch's source position for spatiotemporal encoding.

The codec backend derives its sampling budget from `target_canvas` and uses `size["longest_edge"]` to set the canvas pixel budget.

```python
messages = [
    {
        "role": "user",
        "content": [
            {"type": "video", "path": "path/to/video.mp4"},
            {"type": "text", "text": "Describe what happens in this video."},
        ],
    }
]
inputs = processor.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt",
    processor_kwargs={
        "videos_kwargs": {
            "video_backend": "codec",
            "do_sample_frames": False,
            "size": {"shortest_edge": 3136, "longest_edge": 50176},
            "codec_config": {
                "target_canvas": 8,
                "group_size": 8,
                "images_per_group": 4,
                "min_group_frames": 8,
                "max_group_frames": 8,
            },
        }
    },
).to(model.device)
```

Pass these inputs to `model.generate()` and decode the generated tokens as in the sampled-frame example. The number of usable canvases depends on the clip and how the codec backend groups the sampled frames.

<img src="https://raw.githubusercontent.com/EvolvingLMMs-Lab/LLaVA-OneVision-2/5837d88ac60bd922a38464938f9a24ebfc2a2e2f/asset/method_codec_selection_light.svg" alt="Illustration comparing dense uniform frame sampling with codec-aligned selection of dense I-frame patches and sparse P-frame patches." width="900"/>

<small>Codec patch selection from the <a href="https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2/tree/5837d88ac60bd922a38464938f9a24ebfc2a2e2f">official project</a>. The displayed token budget and temporal coverage are illustrative rather than fixed processor settings.</small>

## LlavaOnevision2Config

[[autodoc]] LlavaOnevision2Config

## LlavaOnevision2VisionConfig

[[autodoc]] LlavaOnevision2VisionConfig

## LlavaOnevision2VideoProcessor

[[autodoc]] LlavaOnevision2VideoProcessor

## LlavaOnevision2Processor

[[autodoc]] LlavaOnevision2Processor

## LlavaOnevision2VisionModel

[[autodoc]] LlavaOnevision2VisionModel
    - forward

## LlavaOnevision2Model

For direct feature extraction, use the flattened patches `(num_patches, patch_dim)` and matching grid returned by the processor. For videos, also pass `patch_positions_videos` to preserve the source coordinates.

[[autodoc]] LlavaOnevision2Model
    - forward
    - get_image_features
    - get_video_features

## LlavaOnevision2ForConditionalGeneration

[[autodoc]] LlavaOnevision2ForConditionalGeneration
    - forward
    - get_image_features
    - get_video_features
