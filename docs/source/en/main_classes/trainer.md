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

# Trainer

The [`Trainer`] class provides an API for feature-complete training in PyTorch, and it supports distributed training on multiple GPUs/TPUs, mixed precision for [NVIDIA GPUs](https://nvidia.github.io/apex/), [AMD GPUs](https://rocm.docs.amd.com/en/latest/rocm.html), and [`torch.amp`](https://pytorch.org/docs/stable/amp.html) for PyTorch. [`Trainer`] goes hand-in-hand with the [`TrainingArguments`] class, which offers a wide range of options to customize how a model is trained. Together, these two classes provide a complete training API.

[`Seq2SeqTrainer`] and [`Seq2SeqTrainingArguments`] inherit from the [`Trainer`] and [`TrainingArguments`] classes and they're adapted for training models for sequence-to-sequence tasks such as summarization or translation.

<Tip warning={true}>

The [`Trainer`] class is optimized for 🤗 Transformers models and can have surprising behaviors
when used with other models. When using it with your own model, make sure:

- your model always return tuples or subclasses of [`~utils.ModelOutput`]
- your model can compute the loss if a `labels` argument is provided and that loss is returned as the first
  element of the tuple (if your model returns tuples)
- your model can accept multiple label arguments (use `label_names` in [`TrainingArguments`] to indicate their name to the [`Trainer`]) but none of them should be named `"label"`

</Tip>

## Trainer[[api-reference]]

[[autodoc]] Trainer
    - all

## Seq2SeqTrainer

To evaluate a decoder-only model with generated text, set `predict_with_generate=True`.
Give the trainer the full example to compute loss, and the prompt alone to generate an answer.

In this example, `[11, 12]` is the prompt and `[21, 22]` is the expected answer.
The `-100` values in `labels` tell the loss calculation to ignore the prompt tokens.

```python
import torch

batch = {
    # Full example, used to compute loss.
    "input_ids": torch.tensor([[11, 12, 21, 22]]),
    "attention_mask": torch.tensor([[1, 1, 1, 1]]),
    "labels": torch.tensor([[-100, -100, 21, 22]]),
    # Prompt, used to generate an answer.
    "generation_input_ids": torch.tensor([[11, 12]]),
    "generation_attention_mask": torch.tensor([[1, 1]]),
}
```

Generation starts from `[11, 12]`. The returned predictions contain only the newly generated tokens,
followed by padding. Use `max_new_tokens` to limit the answer length. The returned labels still include
the `-100` values, so your metric function should ignore them.

When batching prompts of different lengths, your data collator should pad them on the left,
separately from the full examples. Set `generation_attention_mask` to `1` for prompt tokens and `0`
for padding. Both generation fields are kept even when `remove_unused_columns=True`.

If you omit `generation_input_ids`, the trainer generates from the full `input_ids` and returns
the input tokens together with the generated answer. It does not use `labels` to find the prompt.

[[autodoc]] Seq2SeqTrainer
    - evaluate
    - predict

## TrainingArguments

[[autodoc]] TrainingArguments
    - all

## Seq2SeqTrainingArguments

[[autodoc]] Seq2SeqTrainingArguments
    - all
