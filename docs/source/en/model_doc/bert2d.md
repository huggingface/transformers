<!--Copyright 2027 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.
-->
*This model was contributed to Hugging Face Transformers on 2027-01-01.*

# Bert2D

[Bert2D](https://ieeexplore.ieee.org/document/10542953) uses the [BERT](bert) encoder with two learned position embeddings. One identifies the word in the sentence. The other identifies a WordPiece within that word. This lets the model represent suffixes in languages such as Turkish while keeping all pieces of a word at the same sentence position.

The following example predicts a masked token with the [Turkish checkpoint](https://huggingface.co/yigitbekir/Bert2D-cased-Turkish-128K-WWM-NSW2).

```python
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

checkpoint = "yigitbekir/Bert2D-cased-Turkish-128K-WWM-NSW2"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = AutoModelForMaskedLM.from_pretrained(checkpoint)
inputs = tokenizer("Çocuklarımızdan [MASK] bekliyoruz.", return_tensors="pt")

with torch.no_grad():
    logits = model(**inputs).logits
scores = logits[inputs["input_ids"] == tokenizer.mask_token_id]
print(tokenizer.decode(scores.argmax(dim=-1)))
```

## Word and subword positions

Pass the complete tokenizer output to the model. [`Bert2DTokenizer`] adds two fields to the usual BERT inputs.

- `word_ids` counts words starting at zero, including special tokens. Continuation pieces share the preceding word's position. The count restarts for the second sequence in a pair.
- `subword_ids` assigns 0 to a word's first piece, 1 to its last continuation piece, and 2 to intermediate pieces. A word consisting of a single token gets 0.

For example, the checkpoint splits `Çocuklarımızdan` into two pieces. Including the special tokens, the tokenizer returns `word_ids=[0, 1, 1, 2]` and `subword_ids=[0, 0, 1, 0]`. Padding uses zero for both fields.

Without explicit positions, the model treats each token as a separate word and defaults to zero for each within-word position. When using `inputs_embeds`, pass both fields to preserve WordPiece boundaries.

## Bert2DConfig

[[autodoc]] Bert2DConfig

## Bert2DTokenizer

[[autodoc]] Bert2DTokenizer

## Bert2DModel

[[autodoc]] Bert2DModel
    - forward

## Bert2DForMaskedLM

[[autodoc]] Bert2DForMaskedLM
    - forward

## Bert2DForPreTraining

[[autodoc]] Bert2DForPreTraining
    - forward
