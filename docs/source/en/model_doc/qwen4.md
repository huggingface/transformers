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

# Qwen4

Qwen4 uses Gated DeltaNet and Qwen Sparse Attention with GatedResidual connections and a dense SwiGLU feed-forward network.

Use [`Qwen4ForCausalLM`] for text generation and [`Qwen4ForConditionalGeneration`] for image and video inputs.

## Qwen4Config

[[autodoc]] Qwen4Config

## Qwen4TextConfig

[[autodoc]] Qwen4TextConfig

## Qwen4VisionConfig

[[autodoc]] Qwen4VisionConfig

## Qwen4VisionModel

[[autodoc]] Qwen4VisionModel
    - forward

## Qwen4TextModel

[[autodoc]] Qwen4TextModel
    - forward

## Qwen4Model

[[autodoc]] Qwen4Model
    - forward

## Qwen4ForCausalLM

[[autodoc]] Qwen4ForCausalLM
    - forward

## Qwen4ForConditionalGeneration

[[autodoc]] Qwen4ForConditionalGeneration
    - forward
