<!--Copyright 2026 The Qwen Team and The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contains specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->
*This model was contributed to Hugging Face Transformers on 2026-12-03.*

# Qwen4 MoE

Qwen4 MoE uses the mixture-of-experts and per-layer embedding architecture described in [Qwen4-Exp](qwen4_exp).

Use [`Qwen4MoeForCausalLM`] for text generation and [`Qwen4MoeForConditionalGeneration`] for image and video inputs.

## Qwen4MoeConfig

[[autodoc]] Qwen4MoeConfig

## Qwen4MoeTextConfig

[[autodoc]] Qwen4MoeTextConfig

## Qwen4MoeVisionConfig

[[autodoc]] Qwen4MoeVisionConfig

## Qwen4MoeVisionModel

[[autodoc]] Qwen4MoeVisionModel
    - forward

## Qwen4MoeTextModel

[[autodoc]] Qwen4MoeTextModel
    - forward

## Qwen4MoeModel

[[autodoc]] Qwen4MoeModel
    - forward
    - get_image_embeds
    - get_video_embeds

## Qwen4MoeForCausalLM

[[autodoc]] Qwen4MoeForCausalLM
    - forward

## Qwen4MoeForConditionalGeneration

[[autodoc]] Qwen4MoeForConditionalGeneration
    - forward
