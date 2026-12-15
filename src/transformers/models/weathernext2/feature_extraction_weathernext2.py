# Copyright 2026 Google DeepMind and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Feature extractor for WeatherNext 2.

Turns a physical atmospheric state - a mapping of named variables on a lat/lon grid - into the flat
normalized tensors the model consumes, and turns the model's normalized output back into physical
units. It also owns the two things the network itself has no notion of: the normalization statistics
and the calendar forcings.

Inputs may be any array-like and are converted to tensors once, with `torch.as_tensor`, which does not
copy. Everything is computed and returned in torch, so an autoregressive rollout stays on the device
its state lives on.
"""

import copy
import math
import os
from collections.abc import Mapping
from typing import Any

from ...feature_extraction_utils import BatchFeature, FeatureExtractionMixin
from ...utils import TensorType, is_torch_available, logging
from ...utils.hub import cached_file
from ...utils.import_utils import requires


if is_torch_available():
    import torch
    from safetensors.torch import load_file, save_file


logger = logging.get_logger(__name__)

SECONDS_PER_DAY = 24 * 3600
AVERAGE_DAYS_PER_YEAR = 365.24219


def get_year_progress(seconds_since_epoch: "torch.Tensor") -> "torch.Tensor":
    """Position within the year, in `[0, 1)`.

    Computed in float64: float32 resolves Unix seconds only to about two minutes.
    """
    years = seconds_since_epoch.double() / SECONDS_PER_DAY / AVERAGE_DAYS_PER_YEAR
    return torch.remainder(years, 1.0).float()


def get_day_progress(seconds_since_epoch: "torch.Tensor", longitude: "torch.Tensor") -> "torch.Tensor":
    """Local position within the day at each longitude, in `[0, 1)`."""
    greenwich = torch.remainder(seconds_since_epoch, SECONDS_PER_DAY).double() / SECONDS_PER_DAY
    offsets = torch.deg2rad(longitude.double()) / (2 * math.pi)
    return torch.remainder(greenwich[..., None] + offsets, 1.0).float()


class WeatherNext2ChannelLayoutMixin:
    """Channel layouts shared by [`WeatherNext2Config`] and [`WeatherNext2FeatureExtractor`].

    Each entry is `(variable, time offset in hours or None, number of levels)`.
    """

    input_variables: list[str] | tuple[str, ...]
    target_variables: list[str] | tuple[str, ...]
    forcing_variables: list[str] | tuple[str, ...]
    atmospheric_variables: list[str] | tuple[str, ...]
    static_variables: list[str] | tuple[str, ...]
    global_variables: list[str] | tuple[str, ...]
    pressure_levels: list[int] | tuple[int, ...]
    num_input_timesteps: int
    time_step_hours: int

    def num_levels(self, variable: str) -> int:
        return len(self.pressure_levels) if variable in self.atmospheric_variables else 1

    @property
    def past_time_offsets(self) -> list[int]:
        """Hours, relative to the initialization time, of each conditioning frame."""
        return [-(self.num_input_timesteps - 1 - i) * self.time_step_hours for i in range(self.num_input_timesteps)]

    @property
    def input_channel_layout(self) -> list[tuple[str, int | None, int]]:
        """Channels the grid encoder consumes, after the three spatial features.

        Dynamic input variables appear once per past time step, static variables once with no time,
        and forcings once at the predicted time step.
        """
        layout = []
        for variable in self.input_variables:
            if variable in self.static_variables:
                layout.append((variable, None, self.num_levels(variable)))
            else:
                layout.extend((variable, offset, self.num_levels(variable)) for offset in self.past_time_offsets)

        for variable in self.forcing_variables:
            layout.append((variable, self.time_step_hours, self.num_levels(variable)))

        return layout

    @property
    def mesh_channel_layout(self) -> list[tuple[str, int | None, int]]:
        """Channels the mesh encoder consumes, after the three spatial features.

        Only the variables with no spatial extent reach the mesh encoder directly.
        """
        return [entry for entry in self.input_channel_layout if entry[0] in self.global_variables]

    @property
    def target_channel_layout(self) -> list[tuple[str, int | None, int]]:
        return [(variable, self.time_step_hours, self.num_levels(variable)) for variable in self.target_variables]


@requires(backends=("torch",))
class WeatherNext2FeatureExtractor(WeatherNext2ChannelLayoutMixin, FeatureExtractionMixin):
    r"""
    Constructs a WeatherNext 2 feature extractor.

    Args:
        input_variables (`list[str]`):
            Variables the model consumes, in channel order.
        target_variables (`list[str]`):
            Variables the model predicts, in channel order.
        forcing_variables (`list[str]`):
            Variables supplied for the predicted time step. These are all derived from the clock, so this class
            computes them itself in [`~WeatherNext2FeatureExtractor.compute_forcings`].
        atmospheric_variables (`list[str]`):
            Variables that carry a pressure-level dimension.
        static_variables (`list[str]`):
            Input variables that do not change over time.
        global_variables (`list[str]`):
            Variables with neither a latitude nor a longitude dimension.
        pressure_levels (`list[int]`):
            Pressure levels in hPa, ascending.
        mean_by_level (`dict[str, float | list[float]]`):
            Per-variable mean used to normalize inputs, and to unnormalize predictions of variables that are not
            themselves inputs.
        stddev_by_level (`dict[str, float | list[float]]`):
            Per-variable standard deviation, used the same way.
        diffs_stddev_by_level (`dict[str, float | list[float]]`):
            Per-variable standard deviation of the one-step difference. Predictions of variables that are also inputs
            are residuals scaled by this.
        nan_fill_values (`dict[str, float]`, *optional*):
            Value substituted for missing data, per variable, before normalization; the prediction is masked out
            again wherever the input was missing. `sea_surface_temperature` is undefined over land and the network
            cannot ingest NaNs, so it is filled with a fixed temperature rather than with its own mean.
        num_input_timesteps (`int`, *optional*, defaults to 2):
            Number of past states the model conditions on.
        time_step_hours (`int`, *optional*, defaults to 6):
            Hours advanced by one forward pass.
        grid_latitudes (`int`, *optional*, defaults to 721):
            Number of latitudes, from -90 to 90 inclusive.
        grid_longitudes (`int`, *optional*, defaults to 1440):
            Number of longitudes, from 0 eastwards.
        noise_channels (`int`, *optional*, defaults to 32):
            Size of the noise vector defining each ensemble member.
        attention_mask (`torch.BoolTensor`, *optional*):
            Exact banded mesh mask, saved separately as `attention_mask.safetensors`.
    """

    model_input_names = ["grid_features", "global_features", "attention_mask", "noise"]

    def __init__(
        self,
        input_variables: list[str],
        target_variables: list[str],
        forcing_variables: list[str],
        atmospheric_variables: list[str],
        static_variables: list[str],
        global_variables: list[str],
        pressure_levels: list[int],
        mean_by_level: dict[str, float | list[float]],
        stddev_by_level: dict[str, float | list[float]],
        diffs_stddev_by_level: dict[str, float | list[float]],
        nan_fill_values: dict[str, float] | None = None,
        num_input_timesteps: int = 2,
        time_step_hours: int = 6,
        grid_latitudes: int = 721,
        grid_longitudes: int = 1440,
        noise_channels: int = 32,
        attention_mask: "torch.Tensor | None" = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.input_variables = input_variables
        self.target_variables = target_variables
        self.forcing_variables = forcing_variables
        self.atmospheric_variables = atmospheric_variables
        self.static_variables = static_variables
        self.global_variables = global_variables
        self.pressure_levels = pressure_levels
        self.mean_by_level = mean_by_level
        self.stddev_by_level = stddev_by_level
        self.diffs_stddev_by_level = diffs_stddev_by_level
        self.nan_fill_values = nan_fill_values or {}
        self.num_input_timesteps = num_input_timesteps
        self.time_step_hours = time_step_hours
        self.grid_latitudes = grid_latitudes
        self.grid_longitudes = grid_longitudes
        self.noise_channels = noise_channels
        self.attention_mask = attention_mask

    def to_dict(self):
        output = copy.deepcopy({key: value for key, value in self.__dict__.items() if key != "attention_mask"})
        output["feature_extractor_type"] = self.__class__.__name__
        return output

    def save_pretrained(self, save_directory, push_to_hub=False, **kwargs):
        files = super().save_pretrained(save_directory, push_to_hub=False, **kwargs)
        if self.attention_mask is not None:
            mask_file = os.path.join(save_directory, "attention_mask.safetensors")
            save_file({"attention_mask": self.attention_mask.detach().cpu().contiguous()}, mask_file)
            files.append(mask_file)
        if push_to_hub:
            self.push_to_hub(kwargs.pop("repo_id", os.path.basename(os.path.normpath(save_directory))), **kwargs)
        return files

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        output = super().from_pretrained(pretrained_model_name_or_path, **kwargs)
        feature_extractor = output[0] if kwargs.get("return_unused_kwargs") else output
        hub_kwargs = ("revision", "token", "cache_dir", "subfolder", "local_files_only", "force_download")
        mask_file = cached_file(
            pretrained_model_name_or_path,
            "attention_mask.safetensors",
            **{key: kwargs[key] for key in hub_kwargs if key in kwargs},
        )
        feature_extractor.attention_mask = load_file(mask_file)["attention_mask"]
        return output

    @property
    def latitudes(self) -> "torch.Tensor":
        return torch.linspace(-90.0, 90.0, self.grid_latitudes, dtype=torch.float64)

    @property
    def longitudes(self) -> "torch.Tensor":
        return torch.arange(self.grid_longitudes, dtype=torch.float64) * (360.0 / self.grid_longitudes)

    @staticmethod
    def _to_tensors(values: Mapping[str, Any]) -> dict[str, "torch.Tensor"]:
        """Converts every field to a float32 tensor once, without copying tensors that already are."""
        return {name: torch.as_tensor(field, dtype=torch.float32) for name, field in values.items()}

    def _statistic(self, table: Mapping[str, Any], variable: str) -> "torch.Tensor | None":
        """Per-level statistic for a variable, or `None` if it has none.

        The cyclone diagnostics are already dimensionless and carry no statistics; the original
        implementation leaves such variables untouched, so we do the same.
        """
        if variable not in table:
            logger.warning_once(f"No normalization statistic for {variable!r}; leaving it unscaled.")
            return None
        value = torch.as_tensor(table[variable], dtype=torch.float32).reshape(-1)
        expected = self.num_levels(variable)
        if value.shape != (expected,):
            raise ValueError(f"Statistic for {variable!r} has shape {tuple(value.shape)}, expected ({expected},).")

        return value.reshape(-1, 1, 1)

    def normalize(self, values: "torch.Tensor", variable: str) -> "torch.Tensor":
        """Maps a variable to roughly zero mean and unit variance, level by level.

        Missing values are replaced first, in physical units, so that the substituted value lands
        wherever the statistics put it rather than on zero.
        """
        if variable in self.nan_fill_values:
            values = torch.nan_to_num(values, nan=self.nan_fill_values[variable])

        mean = self._statistic(self.mean_by_level, variable)
        if mean is not None:
            values = values - mean.to(values.device)

        stddev = self._statistic(self.stddev_by_level, variable)
        if stddev is not None:
            values = values / stddev.to(values.device)

        return values

    def unnormalize(self, values: "torch.Tensor", variable: str) -> "torch.Tensor":
        """Inverse of [`~WeatherNext2FeatureExtractor.normalize`], without the NaN filling."""
        stddev = self._statistic(self.stddev_by_level, variable)
        if stddev is not None:
            values = values * stddev.to(values.device)

        mean = self._statistic(self.mean_by_level, variable)
        if mean is not None:
            values = values + mean.to(values.device)

        return values

    def compute_forcings(self, seconds_since_epoch: "torch.Tensor") -> dict[str, "torch.Tensor"]:
        """Clock-derived variables at the given times.

        `year_progress_*` is a single number per time; `day_progress_*` varies with longitude, since
        it encodes local solar time. They are computed on the CPU, in float64 where it matters (not every
        accelerator has float64), and are moved to the state's device by the callers.

        Args:
            seconds_since_epoch (`torch.Tensor`):
                A tensor containing the number of seconds elapsed since the Unix epoch, which is converted to a CPU-
                based integer64 tensor before processing.

        Returns:
            `dict[str, torch.Tensor]`: A dictionary mapping the keys `year_progress_sin`, `year_progress_cos`,
            `day_progress_sin`, and `day_progress_cos` to their corresponding computed tensors.
        """
        seconds_since_epoch = torch.as_tensor(seconds_since_epoch).to("cpu", torch.int64)
        year = get_year_progress(seconds_since_epoch) * (2 * math.pi)
        day = get_day_progress(seconds_since_epoch, self.longitudes) * (2 * math.pi)
        return {
            "year_progress_sin": torch.sin(year),
            "year_progress_cos": torch.cos(year),
            "day_progress_sin": torch.sin(day),
            "day_progress_cos": torch.cos(day),
        }

    def _batch_size(self, state: Mapping[str, Any], forcings: Mapping[str, Any]) -> int:
        """Number of ensemble members in a call, taken from the first variable that carries a batch axis.

        Static fields have no batch axis, so they cannot be used; every other input does, and they must agree.
        """
        sizes = set()
        for source in (state, forcings):
            for name, values in source.items():
                if name not in self.static_variables and values.ndim > 0:
                    sizes.add(values.shape[0])

        if len(sizes) != 1:
            raise ValueError(f"Inconsistent batch sizes across the inputs: {sorted(sizes)}.")
        return sizes.pop()

    def _field(
        self, state: Mapping[str, Any], variable: str, time_index: int | None, batch_size: int = 1
    ) -> "torch.Tensor":
        """Extracts `[batch, levels, lat, lon]` for one variable at one conditioning frame."""
        values = state[variable]
        if variable in self.static_variables:
            # Static fields carry no batch axis of their own, so they are shared by every member.
            values = values.reshape(-1, 1, self.grid_latitudes, self.grid_longitudes)
            return values.expand(batch_size, 1, self.grid_latitudes, self.grid_longitudes)

        values = values[:, time_index]
        if variable in self.global_variables:
            # [batch] -> broadcast over the whole grid.
            return values.reshape(-1, 1, 1, 1).expand(values.shape[0], 1, self.grid_latitudes, self.grid_longitudes)
        if values.ndim == 3:
            # [batch, lat, lon] or [batch, lon] for the longitude-only forcings.
            if values.shape[-2:] == (self.grid_latitudes, self.grid_longitudes):
                return values[:, None]
        if values.ndim == 2 and values.shape[-1] == self.grid_longitudes:
            return values[:, None, None].expand(values.shape[0], 1, self.grid_latitudes, self.grid_longitudes)

        return values

    def sample_noise(
        self,
        batch_size: int,
        generator: "torch.Generator | None" = None,
        device: "torch.device | str | None" = None,
    ) -> "torch.Tensor":
        """Samples one standard normal noise vector per ensemble member."""
        return torch.randn(
            batch_size,
            self.noise_channels,
            generator=generator,
            device=generator.device if generator is not None else device,
            dtype=torch.float32,
        ).to(device=device)

    def __call__(
        self,
        state: Mapping[str, Any],
        seconds_since_epoch: "torch.Tensor | None" = None,
        forcings: Mapping[str, Any] | None = None,
        return_tensors: str | TensorType | None = TensorType.PYTORCH,
        device: "torch.device | str | None" = None,
        attention_mask: "torch.Tensor | None" = None,
        num_members: int = 1,
        noise: "torch.Tensor | None" = None,
        generator: "torch.Generator | None" = None,
        targets: Mapping[str, Any] | None = None,
    ) -> BatchFeature:
        """Encodes a physical state into model inputs.

        Args:
            state (`Mapping[str, array]`):
                Physical values keyed by variable name. Time-varying variables have shape
                `[batch, num_input_timesteps, (levels,) latitudes, longitudes]`, static variables `[latitudes,
                longitudes]`, and variables with no spatial extent `[batch, num_input_timesteps]`. Longitude-only
                variables such as `day_progress_sin` may be `[batch, num_input_timesteps, longitudes]`.
            seconds_since_epoch (`torch.Tensor` of shape `(batch,)`, *optional*):
                Valid time of the *predicted* step, as Unix seconds, used to derive the forcings. Required unless
                `forcings` is given.
            forcings (`Mapping[str, array]`, *optional*):
                Precomputed forcings for the predicted step, overriding `seconds_since_epoch`.
            return_tensors (`str` or [`~utils.TensorType`], *optional*, defaults to `"pt"`):
                Framework of the returned tensors.
            device (`torch.device` or `str`, *optional*):
                Device to encode on. Defaults to the device of `state` when it holds tensors, and to the CPU
                otherwise, so an autoregressive rollout that starts on an accelerator stays there.
            attention_mask (`torch.BoolTensor` of shape `(num_blocks, 1, block_size, 3 * block_size)`, *optional*):
                Exact banded mesh geometry, shared by all ensemble members. Defaults to the processor's mask.
                It is moved to the input device without normalization or ensemble repetition.
            num_members (`int`, *optional*, defaults to 1):
                Repeat each initial condition along the batch axis for an ensemble. The geometry mask is shared.
            noise (`torch.FloatTensor` of shape `(batch * num_members, noise_channels)`, *optional*):
                Noise defining each ensemble member. Independent standard normal vectors are sampled if omitted.
            generator (`torch.Generator`, *optional*):
                Generator used to sample noise. Draws are made on its device and transferred to the input device.
            targets (`Mapping[str, array]`, *optional*):
                Physical target fields for one forecast step, shaped `[batch, (levels,) latitudes, longitudes]`.
                With at least two members, returns normalized `labels` shaped
                `[batch, num_members, channels, latitudes, longitudes]` for ensemble CRPS training.

        Returns:
            [`BatchFeature`] with `grid_features` of shape `[batch, channels, latitudes, longitudes]` and
            `global_features` of shape `[batch, global_channels]`, and `noise` of shape `[batch, noise_channels]`.
        """
        if num_members < 1:
            raise ValueError(f"`num_members` must be at least 1, got {num_members}.")
        if targets is not None and num_members < 2:
            raise ValueError("Training with ensemble CRPS requires `num_members >= 2`.")
        if forcings is None:
            if seconds_since_epoch is None:
                raise ValueError("Pass either `seconds_since_epoch` or `forcings`.")
            forcings = self.compute_forcings(seconds_since_epoch)

        # The clock forcings and any static fields are built on the host, so every channel is moved to
        # one device before they are concatenated.
        if device is None:
            tensors = (values for values in state.values() if isinstance(values, torch.Tensor))
            device = next((values.device for values in tensors), torch.device("cpu"))

        state = self._to_tensors(state)
        forcings = {name: values[:, None] for name, values in self._to_tensors(forcings).items()}
        batch_size = self._batch_size(state, forcings)

        grid_channels = []
        global_channels = []
        for variable, offset, _ in self.input_channel_layout:
            if offset is not None and offset > 0:
                field = self._field(forcings, variable, 0, batch_size)
            elif offset is None:
                field = self._field(state, variable, None, batch_size)
            else:
                field = self._field(state, variable, self.past_time_offsets.index(offset), batch_size)

            field = self.normalize(field.to(device), variable)
            grid_channels.append(field)
            if variable in self.global_variables:
                global_channels.append(field[..., 0, 0])

        data = {
            "grid_features": torch.cat(grid_channels, dim=1),
            "global_features": torch.cat(global_channels, dim=1),
        }
        if num_members > 1:
            data = {name: values.repeat_interleave(num_members, dim=0) for name, values in data.items()}

        if noise is None:
            noise = self.sample_noise(batch_size * num_members, generator=generator, device=device)
        data["noise"] = torch.as_tensor(noise, dtype=torch.float32, device=device)

        if attention_mask is None:
            attention_mask = self.attention_mask
        if attention_mask is not None:
            data["attention_mask"] = attention_mask.to(device=device)

        if targets is not None:
            labels = self.preprocess_targets(targets, state).to(device)
            data["labels"] = labels[:, None].expand(-1, num_members, -1, -1, -1)

        return BatchFeature(data=data, tensor_type=return_tensors)

    def preprocess_targets(self, targets: Mapping[str, Any], state: Mapping[str, Any]) -> "torch.Tensor":
        """Encodes one physical forecast step into normalized labels, preserving missing cyclone targets.

        Target fields have shape `[batch, (levels,) latitudes, longitudes]`; `state` has the conditioning
        frames passed to `__call__`. Inputs and targets use the same configured NaN filling before residual
        normalization. The result has shape `[batch, channels, latitudes, longitudes]`.
        """
        targets = self._to_tensors(targets)
        state = self._to_tensors(state)
        batch_size = self._batch_size(state, {})

        channels = []
        for variable, _, levels in self.target_channel_layout:
            values = targets[variable]
            if values.ndim == 3:
                values = values[:, None]
            if values.shape != (batch_size, levels, self.grid_latitudes, self.grid_longitudes):
                raise ValueError(f"Target {variable!r} has an incompatible shape: {tuple(values.shape)}.")

            if variable in self.nan_fill_values:
                values = values.masked_fill(values.isnan(), self.nan_fill_values[variable])
            if variable in self.input_variables and variable not in self.static_variables:
                last_frame = self._field(state, variable, -1, batch_size).to(values.device)
                if variable in self.nan_fill_values:
                    last_frame = last_frame.masked_fill(last_frame.isnan(), self.nan_fill_values[variable])
                values = values - last_frame
                scale = self._statistic(self.diffs_stddev_by_level, variable)
                if scale is not None:
                    values = values / scale.to(values.device)
            else:
                values = self.normalize(values, variable)
            channels.append(values)

        return torch.cat(channels, dim=1)

    def postprocess_forecasts(
        self, prediction: Any, state: Mapping[str, Any] | None = None
    ) -> dict[str, "torch.Tensor"]:
        """Decodes the model's normalized output into physical units.

        Variables that also appear in the inputs are predicted as normalized residuals and need the last
        conditioning frame added back, so `state` is required whenever any target is also an input.

        Args:
            prediction (`array` of shape `(batch, channels, latitudes, longitudes)`):
                [`WeatherNext2ForecastOutput.prediction`].
            state (`Mapping[str, array]`, *optional*):
                The same state that was passed to `__call__`. Required when an input variable is
                also a forecast target because those targets are decoded as residuals.

        Returns:
            `dict[str, torch.Tensor]`: physical values keyed by variable, shaped `[batch, (levels,) lat, lon]`, on
            the device of `prediction`.
        """
        prediction = torch.as_tensor(prediction, dtype=torch.float32).detach()
        expected_shape = (
            sum(levels for _, _, levels in self.target_channel_layout),
            self.grid_latitudes,
            self.grid_longitudes,
        )
        if prediction.ndim != 4 or tuple(prediction.shape[1:]) != expected_shape:
            raise ValueError(
                f"`prediction` has shape {tuple(prediction.shape)}, expected "
                f"(batch_size, {expected_shape[0]}, {expected_shape[1]}, {expected_shape[2]})."
            )

        residual_targets = set(self.target_variables).intersection(self.input_variables) - set(self.static_variables)
        if state is None and residual_targets:
            raise ValueError(
                "`state` is required to decode residual targets: " + ", ".join(sorted(residual_targets)) + "."
            )

        if state is not None:
            state = self._to_tensors(state)

        outputs = {}
        offset = 0
        for variable, _, levels in self.target_channel_layout:
            values = prediction[:, offset : offset + levels]
            offset += levels

            if state is not None and variable in state and variable not in self.static_variables:
                residual_scale = self._statistic(self.diffs_stddev_by_level, variable)
                last_frame = state[variable][:, -1].to(values.device)
                if last_frame.ndim == 3:
                    last_frame = last_frame[:, None]
                if residual_scale is not None:
                    values = values * residual_scale.to(values.device)
                values = values + last_frame
            else:
                values = self.unnormalize(values, variable)

            if state is not None and variable in self.nan_fill_values and variable in state:
                # The land mask is constant across the conditioning frames, so any frame will do.
                missing = state[variable].to(values.device).isnan().any(dim=1)
                if missing.ndim == values.ndim - 1:
                    missing = missing[:, None]
                values = torch.where(missing, torch.nan, values)

            if levels == 1:
                values = values[:, 0]
            outputs[variable] = values

        return outputs

    def advance_state(
        self,
        state: Mapping[str, Any],
        forecast: Mapping[str, "torch.Tensor"],
        seconds_since_epoch: "torch.Tensor",
    ) -> dict[str, "torch.Tensor"]:
        """Builds the conditioning state for the next autoregressive step.

        Drops the oldest frame, appends the forecast, and recomputes the clock variables. Targets that are not also
        inputs (precipitation, the cyclone diagnostics) are simply discarded.

        Args:
            state (`Mapping[str, array]`):
                The state the forecast was produced from.
            forecast (`Mapping[str, array]`):
                Physical values from [`~WeatherNext2FeatureExtractor.postprocess_forecasts`].
            seconds_since_epoch (`torch.Tensor` of shape `(batch,)`):
                Valid time of `forecast`, which is the same value that was passed to `__call__` to produce it. The
                appended frame is stamped with it, so advancing the clock before calling this puts the physical
                fields and the clock variables a step out of sync.

        Returns:
            `dict[str, torch.Tensor]`: A dictionary containing the updated state tensors for all input variables, where
            static variables are kept unchanged and dynamic variables are shifted forward in time.
        """
        state = self._to_tensors(state)
        forecast = self._to_tensors(forecast)
        forcings = self.compute_forcings(seconds_since_epoch)

        next_state = {}
        for variable in self.input_variables:
            previous = state[variable]
            if variable in self.static_variables:
                next_state[variable] = previous
                continue

            source = forcings if variable in forcings else forecast
            latest = source[variable].to(previous.device)[:, None]
            next_state[variable] = torch.cat([previous[:, 1:], latest], dim=1)

        return next_state


__all__ = ["WeatherNext2FeatureExtractor"]
