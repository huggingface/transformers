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
"""WeatherNext 2 model configuration"""

from huggingface_hub.dataclasses import strict

from ...configuration_utils import PreTrainedConfig
from ...utils import auto_docstring
from ...utils.type_validators import positive_int_field


ATMOSPHERIC_VARIABLES = (
    "temperature",
    "geopotential",
    "u_component_of_wind",
    "v_component_of_wind",
    "vertical_velocity",
    "specific_humidity",
)
STATIC_VARIABLES = ("geopotential_at_surface", "land_sea_mask")
GLOBAL_VARIABLES = ("year_progress_sin", "year_progress_cos")

CYCLONE_VARIABLES = (
    "cyclone_exists_gaussian_unit_mode",
    "cyclone_all_wind_disc",
    "cyclone_usa_wind_disc",
    "cyclone_usa_r34_ne_radius_disc",
    "cyclone_usa_r34_se_radius_disc",
    "cyclone_usa_r34_sw_radius_disc",
    "cyclone_usa_r34_nw_radius_disc",
    "cyclone_usa_r50_ne_radius_disc",
    "cyclone_usa_r50_se_radius_disc",
    "cyclone_usa_r50_sw_radius_disc",
    "cyclone_usa_r50_nw_radius_disc",
    "cyclone_usa_r64_ne_radius_disc",
    "cyclone_usa_r64_se_radius_disc",
    "cyclone_usa_r64_sw_radius_disc",
    "cyclone_usa_r64_nw_radius_disc",
    "cyclone_usa_rmw_disc",
    "cyclone_usa_pres_disc",
)

DEFAULT_INPUT_VARIABLES = (
    "temperature",
    "geopotential",
    "u_component_of_wind",
    "v_component_of_wind",
    "vertical_velocity",
    "specific_humidity",
    "2m_temperature",
    "mean_sea_level_pressure",
    "10m_v_component_of_wind",
    "10m_u_component_of_wind",
    "sea_surface_temperature",
    "100m_u_component_of_wind",
    "100m_v_component_of_wind",
    "geopotential_at_surface",
    "land_sea_mask",
    "year_progress_sin",
    "year_progress_cos",
    "day_progress_sin",
    "day_progress_cos",
)
DEFAULT_TARGET_VARIABLES = DEFAULT_INPUT_VARIABLES[:13] + ("total_precipitation_6hr",) + CYCLONE_VARIABLES
# CRPS weights of the original checkpoint, keyed by target variable.
DEFAULT_LOSS_WEIGHTS = {
    "100m_u_component_of_wind": 0.05,
    "100m_v_component_of_wind": 0.05,
    "10m_u_component_of_wind": 0.05,
    "10m_v_component_of_wind": 0.05,
    "2m_temperature": 1.0,
    "geopotential": 0.5,
    "mean_sea_level_pressure": 0.1,
    "sea_surface_temperature": 0.1,
    "total_precipitation_6hr": 0.1,
    **dict.fromkeys(CYCLONE_VARIABLES, 1.0),
    "cyclone_exists_gaussian_unit_mode": 10.0,
    "cyclone_all_wind_disc": 10.0,
    "cyclone_usa_wind_disc": 10.0,
    "cyclone_usa_pres_disc": 10.0,
}
# Cyclone diagnostics other than existence are only defined where a cyclone is present.
DEFAULT_VARS_WITH_NAN_TARGETS = CYCLONE_VARIABLES[1:]
DEFAULT_FORCING_VARIABLES = ("year_progress_sin", "year_progress_cos", "day_progress_sin", "day_progress_cos")
DEFAULT_PRESSURE_LEVELS = (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000)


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


@auto_docstring(custom_intro="Configuration for the grid/mesh graph networks and conditioned encoder/decoder MLPs.")
@strict
class WeatherNext2GraphConfig(PreTrainedConfig):
    r"""
    hidden_size (`int`, *optional*, defaults to 768):
        Latent width of the grid and mesh nodes. Must match `WeatherNext2Config.hidden_size`.
    edge_hidden_size (`int`, *optional*, defaults to 32):
        Latent width of the grid/mesh graph edges.
    noise_channels (`int`, *optional*, defaults to 32):
        Width of the shared noise conditioning. Must match `WeatherNext2Config.noise_channels`.
    num_edge_spatial_features (`int`, *optional*, defaults to 4):
        Number of spatial features describing each grid/mesh edge.
    chunk_size (`int`, *optional*, defaults to 32768):
        Number of rows per inference tile for the graph networks and conditioned encoders when
        `use_kernels=True`. `None` disables their tiling.
    aggregate_normalization (`float`, *optional*, defaults to 4.0):
        Constant dividing summed grid-to-mesh messages. `None` disables normalization.
    """

    hidden_size: int = 768
    edge_hidden_size: int = 32
    noise_channels: int = 32
    num_edge_spatial_features: int = 4
    hidden_act: str = "silu"
    layer_norm_eps: float = 1e-5
    chunk_size: int | None = positive_int_field(default=32768)
    aggregate_normalization: float | int | None = 4.0


@auto_docstring(checkpoint="weathernext-community/weathernext2")
@strict
class WeatherNext2Config(WeatherNext2ChannelLayoutMixin, PreTrainedConfig):
    r"""
    graph_config (`WeatherNext2GraphConfig` or `dict`, *optional*):
        Configuration of the graph networks and conditioned encoder/decoder MLPs.
    num_node_spatial_features (`int`, *optional*, defaults to 3):
        Number of spatial features describing each grid or mesh node.
    noise_channels (`int`, *optional*, defaults to 32):
        Dimension of the global noise vector, and of the conditioning vector it is projected to.
    hidden_act (`str`, *optional*, defaults to `"gelu_pytorch_tanh"`):
        Activation of the mesh transformer feed-forward layer. The original implementation calls `jax.nn.gelu`,
        which defaults to the tanh approximation.
    mesh_splits (`int`, *optional*, defaults to 6):
        Number of times the base icosahedron is subdivided. `n` splits give `10 * 4**n + 2` mesh nodes, so 5 gives
        10242 nodes and 6 gives 40962.
    attention_k_hop (`int`, *optional*, defaults to 32):
        Radius, in mesh edges, of the local attention neighbourhood. Each mesh node attends to every node reachable
        within this many hops.
    ball_query_radius_fraction (`float`, *optional*, defaults to 0.6):
        Radius used to connect grid points to mesh nodes, as a fraction of the longest mesh edge.
    num_grid_to_mesh_edges (`int`, *optional*, defaults to 1618841):
        Number of grid-to-mesh edges the ball query produces. Follows from the mesh and the grid, but cannot be
        derived in closed form, so checkpoints record it: it is the shape the geometry buffers are allocated with
        before they are loaded.
    attention_bandwidth (`int`, *optional*, defaults to 10273):
        Width of the banded mesh adjacency after the reverse Cuthill-McKee ordering, recorded for the same reason.
    grid_latitudes (`int`, *optional*, defaults to 721):
        Number of latitudes, from -90 to 90 inclusive.
    grid_longitudes (`int`, *optional*, defaults to 1440):
        Number of longitudes, from 0 eastwards.
    input_variables (`tuple(str)`, *optional*):
        Variables fed to the model, in the channel order the model expects.
    target_variables (`tuple(str)`, *optional*):
        Variables the model predicts, in the channel order it produces.
    forcing_variables (`tuple(str)`, *optional*):
        Variables known ahead of time and supplied for the *predicted* time step.
    atmospheric_variables (`tuple(str)`, *optional*):
        Subset of the variables that has a pressure-level dimension.
    static_variables (`tuple(str)`, *optional*):
        Subset of the input variables that is constant in time.
    global_variables (`tuple(str)`, *optional*):
        Subset of the variables that has neither a latitude nor a longitude dimension. These are broadcast over the
        grid and additionally fed to the mesh encoder.
    pressure_levels (`tuple(int)`, *optional*):
        Pressure levels in hPa, ascending.
    num_input_timesteps (`int`, *optional*, defaults to 2):
        Number of past states the model conditions on.
    time_step_hours (`int`, *optional*, defaults to 6):
        Hours advanced by one forward pass.
    sigmoid_shifted_outputs (`dict[str, float]`, *optional*):
        Target variables that get `sigmoid(x - shift)` applied after decoding, mapped to their shift.
    chunk_size (`int`, *optional*, defaults to 32768):
        Number of grid points per forecasting-head inference tile when `use_kernels=True`. `None` disables
        head tiling. Graph networks and conditioned encoders use `graph_config.chunk_size`.
    loss_weights (`dict[str, float]`, *optional*):
        Per-variable CRPS weights. Unspecified variables have weight 1, and an empty dictionary requests uniform
        weights. Defaults to the original checkpoint's weights for the variables in `target_variables`.
    vars_with_nan_targets (`list[str]`, *optional*):
        Variables whose missing targets are excluded from both CRPS terms. Defaults to the cyclone diagnostics
        other than existence that are in `target_variables`.

    ```python
    >>> from transformers import WeatherNext2Config, WeatherNext2Model

    >>> configuration = WeatherNext2Config()
    >>> model = WeatherNext2Model(configuration)
    >>> configuration = model.config
    ```"""

    model_type = "weathernext2"
    sub_configs_defaults = {"graph_config": WeatherNext2GraphConfig}
    base_model_tp_plan = {
        "mesh_transformer.layers.*.self_attn.q_proj": "colwise",
        "mesh_transformer.layers.*.self_attn.k_proj": "colwise",
        "mesh_transformer.layers.*.self_attn.v_proj": "colwise",
        "mesh_transformer.layers.*.self_attn.o_proj": "rowwise",
        "mesh_transformer.layers.*.mlp.fc1": "colwise",
        "mesh_transformer.layers.*.mlp.fc2": "rowwise",
    }

    graph_config: dict | WeatherNext2GraphConfig | None = None
    hidden_size: int = 768
    intermediate_size: int = 3072
    num_hidden_layers: int = 24
    num_attention_heads: int = 6
    num_node_spatial_features: int = 3
    noise_channels: int = 32
    hidden_act: str = "gelu_pytorch_tanh"

    mesh_splits: int = 6
    attention_k_hop: int = 32
    ball_query_radius_fraction: float = 0.6
    num_grid_to_mesh_edges: int = 1618841
    attention_bandwidth: int = 10273

    grid_latitudes: int = 721
    grid_longitudes: int = 1440

    input_variables: list[str] | tuple[str, ...] = DEFAULT_INPUT_VARIABLES
    target_variables: list[str] | tuple[str, ...] = DEFAULT_TARGET_VARIABLES
    forcing_variables: list[str] | tuple[str, ...] = DEFAULT_FORCING_VARIABLES
    atmospheric_variables: list[str] | tuple[str, ...] = ATMOSPHERIC_VARIABLES
    static_variables: list[str] | tuple[str, ...] = STATIC_VARIABLES
    global_variables: list[str] | tuple[str, ...] = GLOBAL_VARIABLES
    pressure_levels: list[int] | tuple[int, ...] = DEFAULT_PRESSURE_LEVELS

    num_input_timesteps: int = 2
    time_step_hours: int = 6
    sigmoid_shifted_outputs: dict[str, float] | None = None

    initializer_range: float = 0.02
    layer_norm_eps: float = 1e-5
    attention_dropout: float = 0.0
    chunk_size: int | None = positive_int_field(default=32768)
    loss_weights: dict[str, float | int] | None = None
    vars_with_nan_targets: list[str] | tuple[str, ...] | None = None

    def __post_init__(self, **kwargs):
        if self.sigmoid_shifted_outputs is None:
            self.sigmoid_shifted_outputs = {}
            if "cyclone_exists_gaussian_unit_mode" in self.target_variables:
                self.sigmoid_shifted_outputs["cyclone_exists_gaussian_unit_mode"] = 2.0
        if self.loss_weights is None:
            self.loss_weights = {k: v for k, v in DEFAULT_LOSS_WEIGHTS.items() if k in self.target_variables}
        if self.vars_with_nan_targets is None:
            self.vars_with_nan_targets = tuple(v for v in DEFAULT_VARS_WITH_NAN_TARGETS if v in self.target_variables)
        super().__post_init__(**kwargs)

    def validate_architecture(self):
        """Part of `@strict`-powered validation. Validates the architecture of the config."""
        if self.graph_config.hidden_size != self.hidden_size:
            raise ValueError(
                f"The graph_config.hidden_size ({self.graph_config.hidden_size}) must match hidden_size ({self.hidden_size})."
            )
        if self.graph_config.noise_channels != self.noise_channels:
            raise ValueError(
                f"The graph_config.noise_channels ({self.graph_config.noise_channels}) must match "
                f"noise_channels ({self.noise_channels})."
            )
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"The hidden size ({self.hidden_size}) is not a multiple of the number of attention "
                f"heads ({self.num_attention_heads})."
            )

        unknown_static = set(self.static_variables) - set(self.input_variables)
        if unknown_static:
            raise ValueError(f"`static_variables` {sorted(unknown_static)} are not in `input_variables`.")

        unknown_shifted = set(self.sigmoid_shifted_outputs or {}) - set(self.target_variables)
        if unknown_shifted:
            raise ValueError(f"`sigmoid_shifted_outputs` {sorted(unknown_shifted)} are not in `target_variables`.")

        loss_variables = set(self.loss_weights or {}) | set(self.vars_with_nan_targets)
        unknown_loss_variables = loss_variables - set(self.target_variables)
        if unknown_loss_variables:
            raise ValueError(f"Loss variables {sorted(unknown_loss_variables)} are not in `target_variables`.")

    @property
    def num_grid_input_channels(self) -> int:
        return self.num_node_spatial_features + sum(levels for _, _, levels in self.input_channel_layout)

    @property
    def num_mesh_input_channels(self) -> int:
        return self.num_node_spatial_features + sum(levels for _, _, levels in self.mesh_channel_layout)

    @property
    def num_output_channels(self) -> int:
        return sum(levels for _, _, levels in self.target_channel_layout)

    @property
    def num_grid_points(self) -> int:
        return self.grid_latitudes * self.grid_longitudes

    @property
    def num_mesh_nodes(self) -> int:
        return 10 * 4**self.mesh_splits + 2


__all__ = ["WeatherNext2Config"]
