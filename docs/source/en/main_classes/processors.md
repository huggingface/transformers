<!--Copyright 2020 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contains specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->

# Processors

## Multi-modal processors

Any multi-modal model will require an object to encode or decode the data that groups several modalities (among text,
vision and audio). This is handled by objects called processors, which group together two or more processing objects
such as tokenizers (for the text modality), image processors (for vision) and feature extractors (for audio).

Those processors inherit from the following base class that implements the saving and loading functionality:

[[autodoc]] ProcessorMixin
    - __call__
    - prepare_inputs_layout
    - validate_inputs
    - get_text_with_replacements
    - create_mm_token_type_ids
    - apply_chat_template

### Processing kwargs

Processor `__call__` methods accept keyword arguments organized by modality. The following TypedDict classes define
the available keyword arguments for each modality. Model-specific processors may subclass these to add or override
fields.

[[autodoc]] ProcessingKwargs

[[autodoc]] TextKwargs

[[autodoc]] ImagesKwargs

[[autodoc]] VideosKwargs

[[autodoc]] AudioKwargs

## Decision processors

Decision processors use a tokenizer or multimodal processor and a [`DecisionConfig`] to turn requests into model
inputs. Pass `targets` to include labels for training. See the [JEV training example](../model_doc/jev#training).

[[autodoc]] DecisionProcessor
    - __call__
    - render
    - prepare_batch
