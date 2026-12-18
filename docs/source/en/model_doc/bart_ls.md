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

## Convert the original checkpoint

Download [model_100k.pt](https://dl.fbaipublicfiles.com/lsbart/model_100k.pt) and [dict.txt](https://dl.fbaipublicfiles.com/lsbart/dict.txt) from the [original project](https://github.com/facebookresearch/bart_ls). From a Transformers checkout, run the following command. The converter reads the GPT-2 byte-pair merges from [openai-community/gpt2](https://huggingface.co/openai-community/gpt2) and uses the original dictionary to assign token IDs, including 341 sentinel tokens.

```bash
python src/transformers/models/bart_ls/convert_bart_ls_original_checkpoint_to_pytorch.py \
    --checkpoint model_100k.pt --dictionary dict.txt --output_dir ./bart-ls
```

The pretrained checkpoint is trained for denoising. Fine-tune it on document-summary pairs before using it for summarization.

```python
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("./bart-ls")
model = AutoModelForSeq2SeqLM.from_pretrained("./bart-ls")
inputs = tokenizer("The team published <sentinel_0> on Friday.", return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=32)
print(tokenizer.decode(outputs[0]))
```

## Usage notes

- The encoder accepts up to 16,384 tokens. Use right padding and pass the attention mask. The model handles incomplete blocks internally.
- The decoder accepts up to 1,024 tokens. For long inputs, pass `decoder_input_ids` or `labels` when calling the model directly. Without either, the model shifts the source tokens to construct the decoder input.
- With eager attention and `output_attentions=True`, encoder attention weights describe local blocks. The batch and block dimensions are folded together. Pooling attention weights are not returned.

## BartLSConfig

[[autodoc]] BartLSConfig

## BartLSModel

[[autodoc]] BartLSModel
    - forward

## BartLSForConditionalGeneration

[[autodoc]] BartLSForConditionalGeneration
    - forward
