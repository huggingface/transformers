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
*This model was published in HF papers on 2022-09-21 and contributed to Hugging Face Transformers on 2026-12-18.*

# BART-LS

[BART-LS](https://huggingface.co/papers/2209.10052) adapts [BART](./bart) to long documents. Each encoder layer attends within non-overlapping blocks of 1,024 tokens. The last four layers also attend across blocks by averaging projected keys and values over overlapping windows of 18 tokens with stride 12. The decoder uses standard BART attention.

## Load the pretrained model

The [pretrained BART-LS checkpoint](https://huggingface.co/joshuaxia/bart-ls) is a community conversion of Meta's denoising model. Use `model.get_encoder()` for feature extraction, including when passing a model to `pipeline("feature-extraction", ...)`. For summarization, use the [GovReport checkpoint](#summarize-a-long-report).

```python
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("joshuaxia/bart-ls")
model = AutoModelForSeq2SeqLM.from_pretrained("joshuaxia/bart-ls")
inputs = tokenizer("The team published <sentinel_0> on Friday.", return_tensors="pt")
encoded = model.get_encoder()(**inputs)
print(encoded.last_hidden_state.shape)
```

## Convert the original checkpoint

Download [model_100k.pt](https://dl.fbaipublicfiles.com/lsbart/model_100k.pt) and [dict.txt](https://dl.fbaipublicfiles.com/lsbart/dict.txt) from the [original project](https://github.com/facebookresearch/bart_ls). From a Transformers checkout, run the following command. The converter reads the GPT-2 byte-pair merges from [openai-community/gpt2](https://huggingface.co/openai-community/gpt2) and uses the original dictionary to assign token IDs, including 341 sentinel tokens.

```bash
python src/transformers/models/bart_ls/convert_bart_ls_original_checkpoint_to_pytorch.py \
    --checkpoint model_100k.pt --dictionary dict.txt --output_dir ./bart-ls
```

## Summarize a long report

Download Meta's [GovReport checkpoint](https://dl.fbaipublicfiles.com/lsbart/model_gov.pt) and use the same dictionary as above.

```bash
python src/transformers/models/bart_ls/convert_bart_ls_original_checkpoint_to_pytorch.py \
    --checkpoint model_gov.pt --dictionary dict.txt --output_dir ./bart-ls-govreport
```

Save the report as `report.txt`. The example truncates reports longer than the encoder's context window and uses the beam search settings from [Meta's generation script](https://github.com/facebookresearch/bart_ls/blob/main/fairseq-py/scripts/summarization/long_generate.py).

```python
from pathlib import Path

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("./bart-ls-govreport")
model = AutoModelForSeq2SeqLM.from_pretrained("./bart-ls-govreport")
report = Path("report.txt").read_text(encoding="utf-8")
inputs = tokenizer(report, truncation=True, max_length=16384, return_tensors="pt")
outputs = model.generate(
    **inputs, num_beams=4, min_new_tokens=60, max_new_tokens=1023, length_penalty=3.0, no_repeat_ngram_size=3
)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

## Usage notes

- The encoder accepts up to 16,384 tokens. Use right padding and pass the attention mask. The model handles incomplete blocks internally.
- The decoder accepts up to 1,024 tokens, including cached tokens. For long inputs, pass `decoder_input_ids` or `labels` when calling the model directly. Without either, the model shifts the source tokens to construct the decoder input.
- With eager attention and `output_attentions=True`, encoder attention weights describe local blocks. The batch and block dimensions are folded together. Pooling attention weights are not returned.

## BartLSConfig

[[autodoc]] BartLSConfig

## BartLSModel

[[autodoc]] BartLSModel
    - forward

## BartLSForConditionalGeneration

[[autodoc]] BartLSForConditionalGeneration
    - forward
