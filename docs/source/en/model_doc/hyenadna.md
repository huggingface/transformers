<!--Copyright 2026 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in
compliance with the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is
distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contains specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->
*This model was published in HF papers on 2023-06-27 and contributed to Hugging Face Transformers on 2026-12-16.*

# HyenaDNA

[HyenaDNA](https://huggingface.co/papers/2306.15794) is a genomic foundation model pretrained on the human reference
genome (hg38) with next-nucleotide prediction. It reads DNA one nucleotide at a time, and its context reaches 1 million
nucleotides.

HyenaDNA replaces attention with the [Hyena](https://huggingface.co/papers/2302.10866) operator, which is
subquadratic in the sequence length. Each layer projects its input to three branches mixed by a short causal
convolution, then gates the value branch, convolves it with a long filter that spans the whole sequence, and gates it
again. The long filter is implicit: a small MLP with sine activations generates it from a positional encoding, and an
exponential decay window is applied to it. The long convolution is computed with FFTs, so every layer sees the whole
sequence at a cost of O(L log L).

You can find all the original HyenaDNA checkpoints under the [LongSafari](https://huggingface.co/LongSafari)
organization. Their names give the longest sequence each one supports: `hyenadna-tiny-1k-seqlen-hf` supports 1,024
nucleotides and `hyenadna-large-1m-seqlen-hf` supports 1 million.

This model was contributed by [whizwak](https://huggingface.co/whizwak). The original code can be found
[here](https://github.com/HazyResearch/hyena-dna).

The example below shows how to predict the next nucleotide with the [`AutoModelForCausalLM`] class.

```py
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("LongSafari/hyenadna-tiny-1k-seqlen-hf")
model = AutoModelForCausalLM.from_pretrained("LongSafari/hyenadna-tiny-1k-seqlen-hf")

# The tokenizer appends `[SEP]`, so drop it to predict the nucleotide that follows the sequence
input_ids = tokenizer("ACTGACTGACTGACTG", return_tensors="pt")["input_ids"][:, :-1]
with torch.no_grad():
    logits = model(input_ids).logits
print(tokenizer.decode(logits[0, -1].argmax()))
```

The example below shows how to get one embedding per nucleotide with the [`AutoModel`] class, for example to train a
classifier on top of them.

```py
import torch
from transformers import AutoModel, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("LongSafari/hyenadna-small-32k-seqlen-hf")
model = AutoModel.from_pretrained("LongSafari/hyenadna-small-32k-seqlen-hf")

inputs = tokenizer(["ACTG" * 1000, "GATTACA" * 500], padding=True, return_tensors="pt")
with torch.no_grad():
    embeddings = model(**inputs).last_hidden_state  # (batch_size, sequence_length, hidden_size)
```

## Notes

- The tokenizer has one token for each of `A`, `C`, `G`, `T` and `N`. Any other character, lowercase nucleotides
  included, becomes `[UNK]`, so uppercase your sequences first. `[SEP]` is appended to every sequence.
- The model has no attention mask, so padding tokens are processed like any other token. The tokenizer pads on the
  left, as in pretraining, which keeps the end of every sequence aligned. [`HyenaDNAForSequenceClassification`]
  classifies each sequence from its last non-padding token.
- An input can't be longer than `config.max_position_embeddings`, the length of the long filters of the checkpoint.
- The model has no cache: [`~GenerationMixin.generate`] runs the whole sequence again for every new nucleotide.

## HyenaDNAConfig

[[autodoc]] HyenaDNAConfig

## HyenaDNATokenizer

[[autodoc]] HyenaDNATokenizer

## HyenaDNAModel

[[autodoc]] HyenaDNAModel
    - forward

## HyenaDNAForCausalLM

[[autodoc]] HyenaDNAForCausalLM
    - forward

## HyenaDNAForSequenceClassification

[[autodoc]] HyenaDNAForSequenceClassification
    - forward
