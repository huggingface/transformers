# CodeReviewer

[CodeReviewer](https://huggingface.co/papers/2203.09095) uses a T5 encoder and decoder to model code changes. It can be fine-tuned for change quality estimation, review comment generation and code refinement. The [Microsoft implementation](https://github.com/microsoft/CodeBERT/tree/master/CodeReviewer) uses a RoBERTa tokenizer with additional diff markers.

## Training

The [published checkpoint](https://huggingface.co/microsoft/codereviewer) declares the T5 architecture. Use the explicit CodeReviewer classes to access the additional objectives. Loading the base checkpoint with the sequence classification class initializes a new classifier. Pass the number of labels explicitly because the checkpoint metadata describes a single label.

```python
import torch
from transformers import CodeReviewerForSequenceClassification, RobertaTokenizer

checkpoint = "microsoft/codereviewer"
tokenizer = RobertaTokenizer.from_pretrained(checkpoint)
model = CodeReviewerForSequenceClassification.from_pretrained(checkpoint, num_labels=2)
batch = tokenizer("<start><del>return x<add>return x + 1<end>", return_tensors="pt")
loss = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask, labels=torch.tensor([1])).loss
```

The classifier pools the first encoder token. Fine-tune it before using the scores. For review generation use `CodeReviewerForConditionalGeneration` with decoder `labels`. To jointly train the encoder to predict diff markers, pass `encoder_labels` aligned with the source tokens. Each target is a vocabulary ID. Use `-100` to exclude positions from either objective. Omitting `encoder_labels` avoids the auxiliary vocabulary projection during generation.

## CodeReviewerConfig

[[autodoc]] CodeReviewerConfig

## CodeReviewerModel

[[autodoc]] CodeReviewerModel
    - forward

## CodeReviewerEncoderModel

[[autodoc]] CodeReviewerEncoderModel
    - forward

## CodeReviewerForSequenceClassification

[[autodoc]] CodeReviewerForSequenceClassification
    - forward

## CodeReviewerForConditionalGeneration

[[autodoc]] CodeReviewerForConditionalGeneration
    - forward
