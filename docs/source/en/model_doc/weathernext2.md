<!--Copyright 2026 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contain specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->
*This model was published in HF papers on 2025-06-12 and contributed to Hugging Face Transformers on 2026-12-03.*

# WeatherNext 2

Google DeepMind and Google Research developed WeatherNext 2, published the [technical report](https://huggingface.co/papers/2506.10772),
and released the original JAX checkpoints on [Google Cloud Storage](https://console.cloud.google.com/storage/browser/dm_graphcast/weathernext2).
The Transformers port is a community effort. This model was contributed by the Hugging Face team.

WeatherNext 2 is a global medium-range weather forecasting model. It advances the atmosphere by 6 hours per forward pass
on a 0.25° latitude/longitude grid (1° for Mini). It predicts temperature, geopotential, wind, and humidity at 13 pressure
levels, along with surface fields, precipitation, and tropical cyclone diagnostics.

The model encodes the grid, projects it onto an icosahedral mesh, applies local transformer attention, and decodes
back onto the grid. Geometry carries positional information. Each ensemble member is defined by a 32-dimensional
noise vector that conditions the normalization layers.

The [original code](https://github.com/google-deepmind/weathernext) is on GitHub. The converted PyTorch checkpoints
are available in the
[WeatherNext2 collection](https://huggingface.co/collections/weathernext-community/weathernext2-6b116717b61e0de8575b5508).

| Checkpoint | Resolution | Params | Notes |
|---|---|---|---|
| [weathernext-community/weathernext2-mini](https://huggingface.co/weathernext-community/weathernext2-mini) | 1° | 56.7M | runs on modest hardware; `main` and `<2023` revisions |
| [weathernext-community/weathernext2](https://huggingface.co/weathernext-community/weathernext2) | 0.25° | 183.8M | also predicts 100m winds |
| [weathernext-community/weathernext-cyclones](https://huggingface.co/weathernext-community/weathernext-cyclones) | 0.25° | 183.8M | operational cyclone model; `main`, `<2024`, `<2023` revisions |

Each 0.25° release has four independently trained checkpoints. The default repositories above serve run 1, and the
numbered repositories serve runs 2–4. Load both the model and feature extractor from the same repository and revision.

| Checkpoint | Training runs |
|---|---|
| WeatherNext 2 | [1 (default)](https://huggingface.co/weathernext-community/weathernext2), [2](https://huggingface.co/weathernext-community/weathernext2-model2), [3](https://huggingface.co/weathernext-community/weathernext2-model3), [4](https://huggingface.co/weathernext-community/weathernext2-model4) |
| WeatherNext Cyclones | [1 (default)](https://huggingface.co/weathernext-community/weathernext-cyclones), [2](https://huggingface.co/weathernext-community/weathernext-cyclones-model2), [3](https://huggingface.co/weathernext-community/weathernext-cyclones-model3), [4](https://huggingface.co/weathernext-community/weathernext-cyclones-model4) |

For a multi-model ensemble, load each run in turn and pool its forecasts. Each Cyclones run supports the same revisions
as the default Cyclones repository. The examples below use the smaller Mini checkpoint.

## Getting initial conditions

The checkpoints are fine-tuned for ECMWF HRES analysis. For other initialization times,
[Earth2Studio](https://github.com/NVIDIA/earth2studio) provides weather data sources. Supply two chronological
frames six hours apart, on the checkpoint's grid with ascending latitude and the configured pressure levels.
Include all configured input variables. Provide `geopotential_at_surface` and `land_sea_mask` once as static
fields of shape `[latitudes, longitudes]`, aligned with the forecast inputs. The land-sea mask describes the
surface on that grid. The feature extractor loads the model's separate mesh attention mask from the checkpoint.
[`~WeatherNext2FeatureExtractor.compute_forcings`] derives the clock forcings; they do not need fetching.

```python
import numpy as np
from transformers import WeatherNext2FeatureExtractor

processor = WeatherNext2FeatureExtractor.from_pretrained("weathernext-community/weathernext2-mini")
conditioning_times = np.array([["2024-10-06T18:00", "2024-10-07T00:00"]], dtype="datetime64[s]").astype(np.int64)
forcings = processor.compute_forcings(conditioning_times)
```

## Usage

[`WeatherNext2FeatureExtractor`] normalizes physical inputs, derives forecast-time forcings, and decodes predictions
back into physical units. It accepts NumPy arrays or tensors and returns PyTorch tensors by default.

The example below downloads the 1° HRES sample from the
[official demo](https://github.com/google-deepmind/weathernext/blob/main/docs/weathernext2/wn2_demo.ipynb), also used
by Earth2Studio. Install the dependencies to read it:

```bash
pip install h5netcdf xarray
```

```python
from urllib.parse import quote

import numpy as np
import torch
import xarray
from transformers import WeatherNext2FeatureExtractor, WeatherNext2ForWeatherForecasting


def load_example(processor, resolution):
    """Downloads an HRES sample and returns the conditioning state and the valid time of the first forecast."""
    data_path = (
        "weathernext2/dataset/source-hres_forecast_init-2024-10-07 00:00:00_"
        f"res-{resolution}_levels-13_steps-01.nc"
    )
    data_file = f"weathernext2-example-{resolution}.nc"
    torch.hub.download_url_to_file("https://storage.googleapis.com/dm_graphcast/" + quote(data_path), data_file)
    example_batch = xarray.load_dataset(data_file).sortby("lat")

    # Two chronological conditioning frames, with the model's pressure levels and axis order.
    frames = slice(0, processor.num_input_timesteps)
    initial = example_batch.isel(time=frames).sel(level=processor.pressure_levels)
    initial = initial.transpose("batch", "time", "level", "lat", "lon")
    state = {}
    for name in processor.input_variables:
        if name not in processor.forcing_variables:
            state[name] = initial[name].values.astype(np.float32)
    conditioning_times = initial.datetime.values.astype("datetime64[s]").astype(np.int64)
    state.update(processor.compute_forcings(conditioning_times))

    # Forcings use the predicted step's timestamp, not the last input frame's.
    valid_time = example_batch.datetime.isel(time=processor.num_input_timesteps).values
    return state, valid_time.astype("datetime64[s]").astype(np.int64)


model = WeatherNext2ForWeatherForecasting.from_pretrained("weathernext-community/weathernext2-mini", device_map="auto")
processor = WeatherNext2FeatureExtractor.from_pretrained("weathernext-community/weathernext2-mini")
state, valid_time = load_example(processor, resolution="1.0")

inputs = processor(
    state, seconds_since_epoch=valid_time, generator=torch.Generator().manual_seed(0)
).to(device=model.device, dtype=model.dtype)
with torch.no_grad():
    outputs = model(**inputs)

forecast = processor.postprocess_forecasts(outputs.prediction, state)
print(forecast["2m_temperature"].shape)  # torch.Size([1, 181, 360])
```

### Ensembles

Each member is one draw of the 32-dimensional noise vector through the same weights, so an ensemble is a batch.
[`~WeatherNext2GenerationMixin.generate`] builds it: `num_members` repeats every initial condition and gives each member
its own noise. By default, all members run together in one forward pass per forecast step.

```python
outputs = model.generate(
    state=state,
    feature_extractor=processor,
    seconds_since_epoch=valid_time,
    num_steps=1,
    num_members=8,
    generator=torch.Generator().manual_seed(0),
)
print(outputs.forecasts[0]["2m_temperature"].shape)  # torch.Size([8, 181, 360])
```

For a direct model forward, the processor can repeat the normalized inputs instead:

```python
inputs = processor(
    state, seconds_since_epoch=valid_time, num_members=8, generator=torch.Generator().manual_seed(0)
).to(device=model.device, dtype=model.dtype)
with torch.no_grad():
    outputs = model(**inputs)
```

To run members sequentially, pass `batch_size=1` to `generate`. This limits the rows evaluated together without
changing their order or noise draws. The returned forecasts and conditioning states still hold the full ensemble.

### Autoregressive rollout

[`~WeatherNext2GenerationMixin.generate`] prepares inputs, runs the model, postprocesses each forecast and advances
the conditioning state. Each 6-hour step draws fresh noise.

```python
state = {name: torch.as_tensor(values).to(model.device) for name, values in state.items()}

outputs = model.generate(
    state=state,
    feature_extractor=processor,
    seconds_since_epoch=valid_time,
    num_steps=20,  # 5 days
)
frames = outputs.forecasts
state = outputs.state
```

`seconds_since_epoch` is the valid time of the first generated forecast, not the last conditioning frame.

### Tropical cyclones

`weathernext-community/weathernext-cyclones` predicts 17 cyclone diagnostics, including existence probability,
intensity and wind radii, alongside the weather fields. With the imports and `load_example` from [Usage](#usage),
the following uses the 0.25° HRES sample to generate one 6-hour forecast in physical units:

```python
model = WeatherNext2ForWeatherForecasting.from_pretrained("weathernext-community/weathernext-cyclones", device_map="auto")
processor = WeatherNext2FeatureExtractor.from_pretrained("weathernext-community/weathernext-cyclones")
state, valid_time = load_example(processor, resolution="0.25")

inputs = processor(
    state, seconds_since_epoch=valid_time, generator=torch.Generator().manual_seed(0)
).to(device=model.device, dtype=model.dtype)
with torch.no_grad():
    outputs = model(**inputs)
forecast = processor.postprocess_forecasts(outputs.prediction, state)
print(forecast["cyclone_exists_gaussian_unit_mode"].shape)  # torch.Size([1, 721, 1440])
```

## Fine-tuning

The loss is the original unbiased ensemble CRPS, with latitude, pressure-level and checkpoint-specific variable
weights. Pass physical target fields for the next step, shaped `(batch, (levels,) latitudes, longitudes)`:

```python
inputs = processor(state, seconds_since_epoch=valid_time, targets=targets, num_members=2).to(model.device)
model.train()
loss = model(**inputs).loss
loss.backward()
```

The processor normalizes targets as residuals where appropriate and groups at least two independent members per
initial condition. Missing cyclone targets are masked in both CRPS terms. The conversion script preserves
the checkpoint's `loss_weights` and `vars_with_nan_targets`.

## Notes

- Member `m` of initial condition `i` is row `i * num_members + m`. Forecast steps and members can be set in
  `model.generation_config` or a [`WeatherNext2GenerationConfig`] passed to `generate`; explicit arguments override them.
  For fixed per-member draws, pass `noise` shaped `(num_steps, initial_batch_size * num_members, noise_channels)` to
  `generate`.
- With Hub kernels enabled, graph networks and conditioned encoders use `graph_config.chunk_size`, while the
  forecasting head uses `chunk_size`, following [Faster-WeatherNext](https://github.com/Raymondlol/Faster-WeatherNext).
  Set both to `None` to disable kernel tiling. The regular PyTorch path is not tiled.
- The grid-to-mesh and mesh-to-grid graphs are persistent buffers in `model.geometry`, and the banded mesh mask is
  `attention_mask.safetensors`, which the feature extractor loads and adds to the model inputs. Building them needs
  `scipy` and `trimesh` and takes minutes at 0.25°, so the conversion script does it once and loading needs neither.
  A model built from a config gets placeholder geometry.
- Attention and graph aggregation accumulate in fp32. Lower-precision inference is not reference-equivalent and
  should be validated against forecast metrics. The released checkpoints use fp32; for optional
  bf16 inference, load with `dtype=torch.bfloat16`. `generate` casts its inputs to `model.dtype`; for a direct
  forward, cast the processor outputs yourself.
- The 1° Mini checkpoints need substantially less memory than the 0.25° checkpoints. Use `generate(batch_size=1)`
  to bound per-forward working memory. Retaining the full ensemble's state and forecasts still scales with its size.
- The forecasting head reads only the grid output, so `model.mesh_to_grid.mesh_node_update` receives no gradient,
  matching the unused final mesh update in the original implementation.
- Model weights are released by Google DeepMind under CC-BY-4.0, separately from the Apache-2.0 code.

## Faster inference with a fused kernel

With a compatible version of [`kernels`](https://github.com/huggingface/kernels) installed, loading on a supported
accelerator enables tiled grid operations and fused banded mesh attention by default. The fused attention kernel is
used with `sdpa`. These inference kernels fall back to PyTorch on CPU or under autograd. Pass `use_kernels=False`
to use the PyTorch implementation.

```python
from transformers import WeatherNext2ForWeatherForecasting

model = WeatherNext2ForWeatherForecasting.from_pretrained("weathernext-community/weathernext2", device_map="auto")
```

## WeatherNext2Config

[[autodoc]] WeatherNext2Config

## WeatherNext2FeatureExtractor

[[autodoc]] WeatherNext2FeatureExtractor
    - __call__
    - postprocess_forecasts
    - advance_state
    - compute_forcings

## WeatherNext2GenerationConfig

[[autodoc]] WeatherNext2GenerationConfig

## WeatherNext2GenerationMixin

[[autodoc]] WeatherNext2GenerationMixin
    - generate

## WeatherNext2GenerationOutput

[[autodoc]] WeatherNext2GenerationOutput

## WeatherNext2Model

[[autodoc]] WeatherNext2Model
    - forward

## WeatherNext2ForWeatherForecasting

[[autodoc]] WeatherNext2ForWeatherForecasting
    - forward
