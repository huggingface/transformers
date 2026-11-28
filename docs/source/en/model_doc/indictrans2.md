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
*This model was contributed to Hugging Face Transformers on 2026-11-28.*

# IndicTrans2

<div class="flex flex-wrap space-x-1">
<img alt="FlashAttention" src="https://img.shields.io/badge/%E2%9A%A1%EF%B8%8E%20FlashAttention-eae0c8?style=flat">
<img alt="SDPA" src="https://img.shields.io/badge/SDPA-DE3412?style=flat&logo=pytorch&logoColor=white">
</div>

## Overview

IndicTrans2 is AI4Bharat's family of translation models between English and the 22 scheduled languages of India, introduced in *IndicTrans2: Towards High-Quality and Accessible Machine Translation Models for all 22 Scheduled Indian Languages*. The architecture is a pre-norm transformer encoder-decoder with sinusoidal positions, close to [M2M100](./m2m_100), with two differences: the source and target sides have separate vocabularies, and the distilled checkpoints apply a layer norm to the embeddings.

| Checkpoint | Direction |
|---|---|
| [ai4bharat/indictrans2-en-indic-dist-200M](https://huggingface.co/ai4bharat/indictrans2-en-indic-dist-200M) | English to Indic |
| [ai4bharat/indictrans2-indic-en-dist-200M](https://huggingface.co/ai4bharat/indictrans2-indic-en-dist-200M) | Indic to English |
| [ai4bharat/indictrans2-en-indic-1B](https://huggingface.co/ai4bharat/indictrans2-en-indic-1B) | English to Indic |

## Usage tips

- The source text is `"<src_lang> <tgt_lang> <text>"`, for example `"eng_Latn hin_Deva Hello ."`, where the text has already gone through AI4Bharat's `IndicProcessor` (normalization, transliteration of Indic scripts to Devanagari, entity placeholders). That preprocessing and the matching postprocessing of the output are not part of Transformers.
- The encoder vocabulary (`encoder_vocab_size`) and the decoder vocabulary (`vocab_size`) are separate tables, so [`~PreTrainedModel.resize_token_embeddings`] is not supported.
- The distilled checkpoints tie the output projection to the decoder embeddings (`tie_word_embeddings=True`); the 1B checkpoints do not and have no embedding layer norm (`layernorm_embedding=False`).

## IndicTrans2Config

[[autodoc]] IndicTrans2Config

## IndicTrans2Model

[[autodoc]] IndicTrans2Model
    - forward

## IndicTrans2ForConditionalGeneration

[[autodoc]] IndicTrans2ForConditionalGeneration
    - forward
