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
*This model was released on 2026-10-22 and added to Hugging Face Transformers on 2026-11-29.*

<div style="float: right;">
    <div class="flex flex-wrap space-x-1">
        <img alt="SDPA" src="https://img.shields.io/badge/SDPA-DE3412?style=flat&logo=pytorch&logoColor=white">
    </div>
</div>

# TimeH2O

## Overview

TimeH2O is a time-series foundation model from [H2O.ai](https://h2o.ai) for zero-shot probabilistic forecasting. It is a
decoder-only patch transformer that predicts nine quantiles (0.1 to 0.9) for every future step, and handles
univariate, multivariate and covariate-informed forecasting with one set of weights.

The main architectural pieces are:

- a causal per-patch scaler: every patch is standardized with the statistics of the history up to that patch and
  `asinh`-transformed, and the horizon's statistics are refined from the model's own median forecast,
- causal attention along time with rotary position embeddings and a learned per-dimension query scale,
- cross-variate (group) attention between a target and its covariates, with an optional lookahead on known future
  covariates,
- U-Net style skip connections between the first and second half of the decoder,
- an optional flip-equivariant parametrization: negating the input series negates the forecast and mirrors the
  quantiles.

The original code can be found in the [`h2ofm`](https://github.com/h2oai/h2ofm) package (Apache-2.0). The original
checkpoints load directly with `from_pretrained`, and the forecasts match `h2ofm`'s `TimeH2O.forecast`.

By default the forecast averages one pass per trained patch size (16, 8, 4 and 2 steps) whose context window holds
the history, as `h2ofm` does. Pass `patch_ensemble=False` for a single, faster pass at the default patch size, or
`patch_length=...` for a single pass at another trained size.

> [!NOTE]
> The code is released under the Apache-2.0 license, but the [`h2oai/timeh2o-v1`](https://huggingface.co/h2oai/timeh2o-v1)
> weights are released under the H2O.ai model non-commercial license. Accept the license on the model page before
> downloading them.

## Usage example

```python
import torch

from transformers import TimeH2OModelForPrediction


model = TimeH2OModelForPrediction.from_pretrained("h2oai/timeh2o-v1")

past_values = torch.sin(torch.arange(200) / 10)[None]  # (batch_size, sequence_length), NaN marks missing values

with torch.no_grad():
    outputs = model(past_values=past_values, horizon_length=24)

outputs.mean_predictions  # (1, 24), the median forecast
outputs.quantile_predictions  # (1, 9, 24), quantiles 0.1 to 0.9
```

To forecast a target with covariates, put them in the same batch, give them the same `group_ids`, and mark the rows
whose future values are known with `future_covariate_mask`:

```python
target = torch.randn(1, 200).cumsum(-1)
price = torch.randn(1, 200 + 24)  # known over history and horizon

outputs = model(
    past_values=torch.cat([target, price[:, :200]]),
    group_ids=torch.tensor([0, 0]),
    future_covariate_mask=torch.tensor([False, True]),
    future_covariate_values=torch.cat([torch.full((1, 24), float("nan")), price[:, 200:]]),
    horizon_length=24,
)
target_forecast = outputs.quantile_predictions[0]
```

## TimeH2OConfig

[[autodoc]] TimeH2OConfig

## TimeH2OModel

[[autodoc]] TimeH2OModel
    - forward

## TimeH2OModelForPrediction

[[autodoc]] TimeH2OModelForPrediction
    - forward
