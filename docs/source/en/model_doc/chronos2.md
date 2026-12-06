# Chronos-2

Chronos-2 is an encoder-only model from Amazon for zero-shot probabilistic time-series forecasting. It applies temporal attention within each series and group attention across related series. A group can contain multiple forecast targets, past-only covariates, and known-future covariates. The published checkpoint accepts up to 8,192 historical time steps and predicts up to 1,024 future time steps in one pass. See the [checkpoint](https://huggingface.co/amazon/chronos-2), [technical report](https://arxiv.org/abs/2510.15821), and [original implementation](https://github.com/amazon-science/chronos-forecasting).

## Forecasting

Use one row per series. With no `group_ids`, each row is forecast independently. Assign the same group ID to series that should share information. To add a known-future covariate, include its history as a row in `context` and its future values in the corresponding row of `future_covariates`. Use NaNs for missing history and unavailable future values. The output includes a forecast for each input row, so select the rows that correspond to your targets.

```python
import torch
from transformers import AutoModelForTimeSeriesPrediction

model = AutoModelForTimeSeriesPrediction.from_pretrained("amazon/chronos-2")

# The first row is the target. The second row is a related covariate.
time = torch.arange(128, dtype=torch.float32)
context = torch.stack((time + 5 * time.sin(), time.sin()))
future_time = torch.arange(128, 160, dtype=torch.float32)
future_covariates = torch.stack((torch.full_like(future_time, torch.nan), future_time.sin()))

with torch.inference_mode():
    output = model(
        context=context,
        group_ids=torch.tensor([0, 0]),
        future_covariates=future_covariates,
        num_output_patches=2,
    )

# Two 16-step output patches give a 32-step forecast at each quantile.
median_forecast = output.quantile_preds[0, model.config.quantiles.index(0.5)]
```

## Scaling and tokenization

The paper calls the historical values **V** and the future values **W**. In the API, `context` supplies **V** and `future_covariates` supplies the observed entries of **W**. The implementation uses one series per row, while the paper writes one time step per row. The per-series historical mean and standard deviation are **μ** and **σ**, and the time index and observation mask are **j** and **m**. [Technical report, Section 3.1](https://arxiv.org/html/2510.15821v1#S3.SS1)

Pass numeric tensors directly to the model. Encode any categorical covariates as numbers before constructing the tensors. The model standardizes each series using its observed history and uses the same statistics for its future values. The published checkpoint applies an `arcsinh` transform after standardization.

The model patches history and future separately, padding on the left for history and on the right for the future. For each patch, it combines scaled values, relative time indices, and an observation mask. A learned residual network projects these features into one continuous embedding per patch. The published checkpoint inserts a learned register token between history and future embeddings.

## Chronos2Config

[[autodoc]] Chronos2Config

## Chronos2Model

[[autodoc]] Chronos2Model
    - forward
