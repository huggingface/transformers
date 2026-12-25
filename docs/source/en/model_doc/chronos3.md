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

# Chronos-3

## Overview

Chronos-3 is a family of pretrained time series forecasting models developed by Amazon Science. It supports univariate, multivariate (via group attention with `group_ids`), and covariate-informed forecasting over contexts up to 32,768 steps, outputting probabilistic forecasts across 103 quantile levels.

Chronos-3 also supports optional text steering by prepending precomputed text embeddings (from an external frozen text encoder such as `Qwen/Qwen3-Embedding-0.6B`) alongside a learned frame token that summarizes the series scale.

## Usage tips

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

## Chronos3Config

[[autodoc]] Chronos3Config

## Chronos3Model

[[autodoc]] Chronos3Model
    - forward

## Chronos3ModelForPrediction

[[autodoc]] Chronos3ModelForPrediction
    - forward
