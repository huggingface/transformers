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
*This model was contributed to Hugging Face Transformers on 2026-12-27.*

# Chronos-3

## Overview

Chronos-3 is a family of pretrained time series forecasting models developed by Amazon Science. It supports univariate, multivariate (via group attention with `group_ids`), and covariate-informed forecasting over contexts up to 32,768 steps, outputting probabilistic forecasts across 103 quantile levels.

Chronos-3 also supports optional text steering by prepending precomputed text embeddings (from an external frozen text encoder such as `Qwen/Qwen3-Embedding-0.6B`) alongside a learned frame token that summarizes the series scale.

## Usage tips

- Original `amazon/chronos-3-*` checkpoints use non-canonical config/weight names. Convert a checkpoint first with `src/transformers/models/chronos3/convert_chronos3_original_to_hf.py` (and pass `--output_dir` to `from_pretrained(...)`) until converted Hub checkpoints are published.
- For text-conditioned forecasting, compute embeddings externally and pass them via `text_embeds`, `text_mask`, `scale_hints`, and `row_tags`. The text encoder is not bundled inside the Chronos-3 checkpoint.
- Use `group_ids` to group target and covariate series that should attend to each other through group self-attention.
- Pass `aggregation_mask` on models with `use_aggregation_head=True` to obtain sum, max, and min quantile forecasts over subsets of forecast steps.

```python
import torch
from transformers import AutoModelForTimeSeriesPrediction

model = AutoModelForTimeSeriesPrediction.from_pretrained("amazon/chronos-3-base")
past_values = torch.randn(2, 128)
outputs = model(past_values=past_values, num_output_patches=2)
quantile_preds = outputs.quantile_preds  # (batch_size, num_quantiles, num_output_patches * patch_size)
```

For text-conditioned forecasting, encode your series description externally with `Qwen/Qwen3-Embedding-0.6B` and pass the resulting embeddings via `text_embeds` and `text_mask`:

```python
import torch
from transformers import AutoModel, AutoModelForTimeSeriesPrediction, AutoTokenizer

encoder_id = "Qwen/Qwen3-Embedding-0.6B"
tokenizer = AutoTokenizer.from_pretrained(encoder_id)
text_encoder = AutoModel.from_pretrained(encoder_id)

instruction = (
    "Instruct: Represent the description of a time series' augmentation "
    "(spikes, jumps, level shifts, trends, variance-scale changes, volatility regimes "
    "and bursts including recurring bursts, seasonality, clipping) for forecasting conditioning.\n\nQuery: "
)
text = "This is variate <variate_0>. Expect a sharp upward spike in the first week."
inputs = tokenizer(instruction + text, padding=True, padding_side="right", return_tensors="pt", return_offsets_mapping=True)
ends = inputs.pop("offset_mapping")[0, :, 1].tolist()

with torch.no_grad():
    hidden = text_encoder(**inputs).last_hidden_state[0].float()

# Pool tokens after the instruction into the anchor sentence mean and the remaining text mean
tokens = [i for i, end in enumerate(ends) if end > len(instruction)]
anchor_end = len(instruction) + text.index(".") + 1
k = sum(0 < ends[i] <= anchor_end for i in tokens)
text_embeds = torch.stack([hidden[tokens[:k]].mean(0), hidden[tokens[k:]].mean(0)]).unsqueeze(0)
text_mask = torch.ones(1, text_embeds.shape[1], dtype=torch.bool)

model = AutoModelForTimeSeriesPrediction.from_pretrained("amazon/chronos-3-base")
past_values = torch.randn(1, 128)
with torch.no_grad():
    outputs = model(past_values=past_values, num_output_patches=2, text_embeds=text_embeds, text_mask=text_mask)
quantile_preds = outputs.quantile_preds
```

To compute the training loss (for fine-tuning), pass `future_values` (and optionally `aggregation_mask` when `use_aggregation_head=True`):

```python
model.train()
future_values = torch.randn(1, 32)  # num_output_patches * patch_size
outputs = model(past_values=past_values, num_output_patches=2, future_values=future_values)
loss = outputs.loss
loss.backward()
```

## Chronos3Config

[[autodoc]] Chronos3Config

## Chronos3Output

[[autodoc]] Chronos3Output

## Chronos3OutputForPrediction

[[autodoc]] Chronos3OutputForPrediction

## Chronos3Model

[[autodoc]] Chronos3Model
    - forward

## Chronos3ModelForPrediction

[[autodoc]] Chronos3ModelForPrediction
    - forward
