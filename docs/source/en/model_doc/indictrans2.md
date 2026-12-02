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
*This model was published in HF papers on 2023-05-25 and contributed to Hugging Face Transformers on 2026-11-28.*

<div class="flex flex-wrap space-x-1">
<img alt="FlashAttention" src="https://img.shields.io/badge/%E2%9A%A1%EF%B8%8E%20FlashAttention-eae0c8?style=flat">
<img alt="SDPA" src="https://img.shields.io/badge/SDPA-DE3412?style=flat&logo=pytorch&logoColor=white">
</div>

# IndicTrans2

## Overview

The IndicTrans2 model was proposed in [IndicTrans2: Towards High-Quality and Accessible Machine Translation Models for all 22 Scheduled Indian Languages](https://huggingface.co/papers/2305.16307) by Jay Gala, Pranjal A Chitale, A K Raghavan, Varun Gumma, Sumanth Doddapaneni, Aswanth Kumar M, Janki Atul Nawale, Anupama Sujatha, Ratish Puduppully, Vivek Raghavan, Pratyush Kumar, Mitesh M Khapra, Raj Dabre and Anoop Kunchukuttan of [AI4Bharat](https://huggingface.co/ai4bharat).

IndicTrans2 translates between English and the 22 scheduled languages of India. The architecture is a pre-norm transformer encoder-decoder with sinusoidal positions, close to [M2M100](./m2m_100), with two differences: the source and target sides have separate vocabularies, and the distilled checkpoints apply a layer norm to the embeddings.

| Checkpoint | Direction |
|---|---|
| [ai4bharat/indictrans2-en-indic-dist-200M](https://huggingface.co/ai4bharat/indictrans2-en-indic-dist-200M) | English to Indic |
| [ai4bharat/indictrans2-indic-en-dist-200M](https://huggingface.co/ai4bharat/indictrans2-indic-en-dist-200M) | Indic to English |
| [ai4bharat/indictrans2-en-indic-1B](https://huggingface.co/ai4bharat/indictrans2-en-indic-1B) | English to Indic |

This model was contributed by [SeanPeppers](https://huggingface.co/SeanPeppers). The original code can be found [here](https://github.com/AI4Bharat/IndicTrans2).

## Usage

The Hub repositories above still hold the original remote-code checkpoints, so convert one first; the script writes the model and tokenizer files.

<!-- TODO: load the Hub ids directly once the converted files are merged into the ai4bharat repositories, and drop the conversion step. -->

```bash
python src/transformers/models/indictrans2/convert_indictrans2_to_hf.py \
  --model_id ai4bharat/indictrans2-en-indic-dist-200M --dst_dir indictrans2-en-indic-dist-200M
```

[`IndicTrans2Tokenizer`] adds the language tags itself, so pass the text through AI4Bharat's `IndicProcessor` from [IndicTransToolkit](https://github.com/VarunGumma/IndicTransToolkit) with `is_target=True`, which skips the tag prefix, and give the languages to the tokenizer.

```python
from IndicTransToolkit.processor import IndicProcessor
from transformers import AutoTokenizer, IndicTrans2ForConditionalGeneration

checkpoint = "indictrans2-en-indic-dist-200M"  # the converted checkpoint
tokenizer = AutoTokenizer.from_pretrained(checkpoint, src_lang="eng_Latn", tgt_lang="hin_Deva")
model = IndicTrans2ForConditionalGeneration.from_pretrained(checkpoint)
processor = IndicProcessor(inference=True)

sentences = ["Hello.", "When I was young, I used to go to the park every day."]
batch = processor.preprocess_batch(sentences, src_lang="eng_Latn", tgt_lang="hin_Deva", is_target=True)
inputs = tokenizer(batch, padding=True, return_tensors="pt")
generated_ids = model.generate(**inputs, num_beams=5, max_length=256)
translations = processor.postprocess_batch(
    tokenizer.batch_decode(generated_ids, skip_special_tokens=True), lang="hin_Deva"
)
print(translations)  # ['नमस्कार।', 'जब मैं छोटा था, मैं हर दिन पार्क जाता था।']
```

## Usage tips

- The conversion script saves `src_lang`/`tgt_lang` defaults that match the checkpoint's direction (`eng_Latn` to `hin_Deva` for en-indic, `hin_Deva` to `eng_Latn` for indic-en); pass `--src_lang`/`--tgt_lang` to change them.
- Call `preprocess_batch` before every `postprocess_batch`: postprocessing pops the entity placeholders (URLs, emails, numbers) that preprocessing queued and waits for them otherwise.
- The tokenizer builds `[src_lang, tgt_lang, *tokens, </s>]` and pads on the right; the original tokenizer padded on the left, which gives the same outputs because the encoder positions skip padding. Set `src_lang` and `tgt_lang` on the tokenizer to change direction or target language. The tags are ordinary source tokens, not special tokens.
- `text_target` uses the target SentencePiece model and dictionary. `decode` and `convert_ids_to_tokens` always use the target dictionary, because generated ids are target ids.
- `decoder_input_ids` and `labels` index the target vocabulary, so build them with `text_target`. Like M2M100, IndicTrans2 uses the `eos_token_id` as the `decoder_start_token_id`.
- New tokens cannot be added when their ids would fall inside the target dictionary (en-indic checkpoints), since source and target ids share one range.
- The converted generation config uses the authors' decoding settings, `num_beams=5` and `max_length=256`.
- The encoder vocabulary (`encoder_vocab_size`) and the decoder vocabulary (`vocab_size`) are separate tables, so [`~PreTrainedModel.resize_token_embeddings`] is not supported.
- The distilled checkpoints tie the output projection to the decoder embeddings (`tie_word_embeddings=True`); the 1B checkpoints do not and have no embedding layer norm (`layernorm_embedding=False`).

## IndicTrans2Config

[[autodoc]] IndicTrans2Config

## IndicTrans2Tokenizer

[[autodoc]] IndicTrans2Tokenizer

## IndicTrans2Model

[[autodoc]] IndicTrans2Model
    - forward

## IndicTrans2ForConditionalGeneration

[[autodoc]] IndicTrans2ForConditionalGeneration
    - forward
