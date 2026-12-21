# Copyright 2026 IBM and the HuggingFace Inc. team. All rights reserved.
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
"""Granite Switch: a Granite model that carries its LoRA adapters and routes them per token."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field, fields, replace
from typing import Any

import torch
from huggingface_hub.dataclasses import strict
from torch import nn

from ... import initialization as init
from ...cache_utils import Cache, DynamicCache, DynamicLayer, StaticLayer
from ...configuration_utils import ALLOWED_ATTN_LAYER_TYPES, PreTrainedConfig
from ...generation import GenerationMixin
from ...integrations import use_experts_implementation
from ...masking_utils import create_causal_mask
from ...modeling_layers import GradientCheckpointingLayer
from ...modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel, slice_logits_to_keep
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring, can_return_tuple
from ...utils.deprecation import deprecate_kwarg
from ...utils.generic import merge_with_config_defaults
from ...utils.import_utils import is_torchdynamo_compiling
from ...utils.output_capturing import capture_outputs
from ..granitemoehybrid.configuration_granitemoehybrid import GraniteMoeHybridConfig
from ..granitemoehybrid.modeling_granitemoehybrid import (
    GraniteMoeHybridMLP,
    GraniteMoeHybridRMSNorm,
    GraniteMoeHybridRotaryEmbedding,
    apply_rotary_pos_emb,
    eager_attention_forward,
    rotate_half,
)


# The switch model is attention-only. The hybrid parent fills an unset `layer_types` with
# all-`"linear_attention"` (mamba), which would size the per-layer cache wrongly, so the value
# is pinned here instead. It must be a key of the dynamic-cache layer-type mapping.
ATTENTION_LAYER_TYPE = "full_attention"

# The first decoder layer's cache also keeps the switch state of every cached position, so a decode
# step routes from that state instead of replaying the sequence. This in-memory layer type is what
# makes `DynamicCache` and `StaticCache` build that layer; on disk it is written as a plain
# attention layer, so the checkpoint is unchanged.
SWITCH_STATE_LAYER_TYPE = "granite_switch_attention"

# Layer slots that a checkpoint with adapters counts in its on-disk `num_hidden_layers` and
# `layer_types` on top of the decoder layers. vLLM routes with two attention heads that it gives
# KV-cache layers of their own; routing here reads the ids directly and has no layers, so the
# config drops the slots on load and writes them back on save, and the file stays loadable by vLLM.
SWITCH_LAYER_SLOTS = 2


@auto_docstring(checkpoint="ibm-granite/granite-switch-4.1-3b-preview")
@strict
class GraniteSwitchConfig(GraniteMoeHybridConfig):
    r"""
    num_hidden_layers (`int`, *optional*, defaults to 42):
        Number of decoder layers. With adapters, the value in `config.json` also counts the switch's two
        layer slots (a 40-layer checkpoint lists 42); they are removed on load and added back on save.
    layer_types (`list[str]`, *optional*):
        Layer type of each decoder layer, all `"full_attention"` by default. With adapters, the value in
        `config.json` starts with one entry per switch slot, like `num_hidden_layers`.
    num_adapters (`int`, *optional*, defaults to 12):
        Number of adapter slots. Each slot holds a LoRA adapter or a probe head. Adapter index 0 is the base model.
        With `0`, the adapter lists are dropped and the model runs as its base.
    adapter_token_ids (`list[int]`, *optional*):
        Control token of each slot: `adapter_token_ids[i]` selects adapter `i + 1`. Required when
        `num_adapters > 0`.
    adapter_substitute_token_ids (`list[int]`, *optional*):
        Token ids that replace the control tokens before the embedding lookup. Same length as
        `adapter_token_ids`.
    adapter_names (`list[str]`, *optional*):
        Name of each adapter slot.
    max_lora_rank (`int`, *optional*, defaults to 32):
        Rank every adapter's weights are zero-padded to.
    adapter_ranks (`list[int]`, *optional*):
        LoRA rank of each adapter. The maximum must equal `max_lora_rank`.
    lora_target_modules (`list[str]`, *optional*):
        Projections that carry LoRA weights, from `qkv_proj`, `o_proj`, `shared_input_linear` and
        `shared_output_linear`. Defaults to all four.
    adapter_kinds (`list[str]`, *optional*):
        What each slot holds, `"lora"` (the default) or `"probe"`.
    probe_label_token_ids (`list[list[int] | None]`, *optional*):
        Token ids of each probe's labels, in the order of the head's outputs, and `None` for LoRA slots.
        Required when any slot is a probe.
    probe_read_layers (`list[int | None]`, *optional*):
        Zero-based decoder layer each probe reads. `None` reads the final normalized hidden state.
    shadow_streams (`list[dict]`, *optional*):
        One entry per adapter slot, saying what it runs: `{"type": "lora"}`, or a probe as `{"type": "probe",
        "read_layer": ..., "head_row": ..., "output": {"mode": "select", "token_ids": [...]}}`. When given,
        `adapter_kinds`, `probe_label_token_ids` and `probe_read_layers` are derived from it, each probe reads row
        `head_row` of the probe bank, and the adapter banks hold rows for the LoRA slots only. Without it every slot
        has a row in every bank, and a probe's row is its slot.
    num_lora_rows (`int`, *optional*):
        Number of rows in each adapter bank. Derived: the number of LoRA slots with `shadow_streams`, otherwise
        `num_adapters`.
    dual_stream (`bool`, *optional*, defaults to `False`):
        Whether the adapters are Shadow Residual adapters, which run a frozen base stream next to the
        adapter stream.
    cross_stream_rank (`int`, *optional*):
        Rank of the per-layer `cross_stream` projection. Required when `dual_stream=True`.
    shared_intermediate_size (`int`, *optional*):
        Width of the dense MLP. Defaults to `intermediate_size`.
    position_embedding_type (`str`, *optional*, defaults to `"rope"`):
        Positional embedding type, `None` or `"rope"`.

    Example:

    ```python
    >>> from transformers import GraniteSwitchConfig, GraniteSwitchModel

    >>> # Initializing a Granite Switch configuration
    >>> configuration = GraniteSwitchConfig()

    >>> # Initializing a model from the configuration
    >>> model = GraniteSwitchModel(configuration)

    >>> # Accessing the model configuration
    >>> configuration = model.config
    ```"""

    model_type = "granite_switch"

    # The parent aliases `layers_block_type` onto `layer_types` for hybrid checkpoints. Granite
    # Switch is attention-only and ships neither name under an alias, so the indirection is retired
    # rather than inherited.
    attribute_map = AttributeError()

    # Base model defaults are those of ibm-granite/granite-switch-4.1-3b-preview.
    vocab_size: int = 100365
    hidden_size: int = 2560
    intermediate_size: int = 8192
    num_hidden_layers: int = 42
    num_attention_heads: int = 40
    num_key_value_heads: int | None = 8
    max_position_embeddings: int = 131072
    initializer_range: float = 0.1
    rms_norm_eps: float = 1e-5
    pad_token_id: int | None = 100256
    bos_token_id: int | None = 100257
    eos_token_id: int | list[int] | None = 100257
    tie_word_embeddings: bool = True
    embedding_multiplier: int | float | None = 12.0
    logits_scaling: int | float | None = 10.0
    residual_multiplier: int | float | None = 0.22
    attention_multiplier: int | float | None = 0.015625
    default_theta = 10_000_000.0

    # Adapter defaults are the twelve adapters of the same checkpoint.
    num_adapters: int = 12
    adapter_token_ids: list[int] | None = field(default_factory=lambda: list(range(100352, 100364)))
    adapter_substitute_token_ids: list[int] | None = field(default_factory=lambda: [100264] * 5 + [27] * 6 + [100264])
    adapter_names: list[str] | None = field(
        default_factory=lambda: [
            "citations",
            "query_rewrite",
            "query_clarification",
            "hallucination_detection",
            "answerability",
            "factuality-detection",
            "policy-guardrails",
            "factuality-correction",
            "guardian-core",
            "uncertainty",
            "requirement-check",
            "context-attribution",
        ]
    )
    max_lora_rank: int = 32
    adapter_ranks: list[int] | None = field(default_factory=lambda: [16, 32, 32, 16, 16, 32, 16, 32, 16, 32, 16, 16])
    lora_target_modules: list[str] | None = None

    adapter_kinds: list[str] | None = None
    probe_label_token_ids: list[list[int] | None] | None = None
    probe_read_layers: list[int | None] | None = None
    shadow_streams: list[dict] | None = None
    num_lora_rows: int | None = None

    dual_stream: bool = False
    cross_stream_rank: int | None = None

    # The parent's fixed 1024 default is the wrong width for a dense base, so an unset value is
    # resolved to `intermediate_size` in `__post_init__` instead.
    shared_intermediate_size: int | None = None
    position_embedding_type: str | None = "rope"
    layer_types: list[str] | None = None
    # Some bases set `head_dim != hidden_size // num_attention_heads`, and the fused `qkv_proj`
    # output width is sized from it. Resolved in `__post_init__` so the value a checkpoint was built
    # against is serialized rather than re-derived by every reader.
    head_dim: int | None = None

    # The parent's plans shard its expert bank, which this model does not have.
    base_model_tp_plan = None
    base_model_ep_plan = None

    # Fields declared by GraniteMoeHybridConfig that Granite Switch does not use: it is dense and
    # attention-only, so no layer carries an expert bank or mamba state.
    num_local_experts = AttributeError()
    num_experts_per_tok = AttributeError()
    output_router_logits = AttributeError()
    router_aux_loss_coef = AttributeError()
    mamba_n_heads = AttributeError()
    mamba_n_groups = AttributeError()
    mamba_d_state = AttributeError()
    mamba_d_head = AttributeError()
    mamba_d_conv = AttributeError()
    mamba_expand = AttributeError()
    mamba_chunk_size = AttributeError()
    mamba_conv_bias = AttributeError()
    mamba_proj_bias = AttributeError()
    time_step_limit = AttributeError()

    @classmethod
    def from_dict(cls, config_dict: dict[str, Any], **kwargs):
        """Reject SingleSwitch checkpoints, which were sized for a different decoder-layer count.

        A SingleSwitch checkpoint counts one switch layer slot in `num_hidden_layers` where this model
        drops `SWITCH_LAYER_SLOTS`, so it would load one decoder layer short. This is the one seam
        that still sees the raw on-disk config, so the rejection lives here. SingleSwitch checkpoints
        carry no `switch_type`, so a checkpoint with adapters must mark itself as the current engine:
        `switch_type: "multi"` (written by `to_dict`) or `ms_code_m` (written by the original Granite
        Switch composer). The marker is stripped before delegating, so it never reaches the parent.
        """
        if config_dict.get("num_adapters", 0) > 0:
            switch_type = config_dict.get("switch_type")
            if switch_type != "multi" and (switch_type is not None or "ms_code_m" not in config_dict):
                raise ValueError(
                    "This checkpoint was built for the SingleSwitch engine, which has been removed. It was "
                    "sized for a different decoder-layer count; rebuild it from its source adapters."
                )
        if "switch_type" in config_dict:
            config_dict = {k: v for k, v in config_dict.items() if k != "switch_type"}
        config = super().from_dict(config_dict, **kwargs)
        return config

    def __post_init__(self, **kwargs):
        # A pre-fusion Shadow Residual checkpoint carries unfused Q/K/V and gate/up weights, which
        # would load into the fused model with silently mismatched keys. `PreTrainedConfig` keeps
        # unknown keys, so the marker survives to here and the rejection has to be explicit.
        if kwargs.get("unfused_qkv"):
            raise ValueError(
                "This checkpoint sets unfused_qkv=True, so it carries the old unfused Shadow Residual "
                "weight layout. Only the fused layout is supported: qkv_proj and shared_mlp.input_linear "
                "must be single pre-fused tensors. Rebuild the checkpoint."
            )

        if self.num_adapters == 0:
            # The adapter lists default to the checkpoint's twelve adapters, which a config without adapters must not
            # carry.
            self.adapter_token_ids = self.adapter_substitute_token_ids = None
            self.adapter_names = self.adapter_ranks = None

        if self.num_adapters > 0:
            if self.num_hidden_layers <= SWITCH_LAYER_SLOTS:
                raise ValueError(
                    f"num_hidden_layers ({self.num_hidden_layers}) must exceed the {SWITCH_LAYER_SLOTS} switch "
                    "layer slots it counts when num_adapters > 0."
                )
            self.num_hidden_layers -= SWITCH_LAYER_SLOTS
            if self.layer_types is not None:
                self.layer_types = self.layer_types[SWITCH_LAYER_SLOTS:]

        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads

        if self.layer_types is None:
            self.layer_types = [ATTENTION_LAYER_TYPE] * self.num_hidden_layers
        if self.num_adapters > 0:
            self.layer_types = [SWITCH_STATE_LAYER_TYPE] + list(self.layer_types[1:])

        if self.shared_intermediate_size is None:
            self.shared_intermediate_size = self.intermediate_size

        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads

        if self.shadow_streams is not None:
            self._resolve_shadow_streams()
        if self.adapter_kinds is None:
            self.adapter_kinds = ["lora"] * self.num_adapters

        # A checkpoint with `shadow_streams` keeps adapter bank rows for its LoRA slots only; an older one gave every
        # slot a row, and a probe slot's row stays zero. The values on disk are overwritten, as they are derived.
        if self.shadow_streams is not None:
            lora_slots = [slot for slot, kind in enumerate(self.adapter_kinds) if kind == "lora"]
        else:
            lora_slots = list(range(self.num_adapters))
        self.num_lora_rows = len(lora_slots)

        if self.lora_target_modules is None:
            self.lora_target_modules = (
                ["o_proj", "qkv_proj", "shared_input_linear", "shared_output_linear"] if self.num_lora_rows > 0 else []
            )

        # The hybrid parent's `__post_init__` resolves mamba geometry from fields this config
        # retires, so skip it and delegate straight to the base implementation.
        PreTrainedConfig.__post_init__(self, **kwargs)

    def to_dict(self) -> dict[str, Any]:
        output = super().to_dict()
        # Serialize the counts `__post_init__` converted from, so a reload converts them once more.
        # `switch_type` tells `from_dict` this is not a SingleSwitch checkpoint.
        if self.num_adapters > 0:
            output["switch_type"] = "multi"
            output["num_hidden_layers"] = self.num_hidden_layers + SWITCH_LAYER_SLOTS
            decoder_layer_types = [ATTENTION_LAYER_TYPE] + output["layer_types"][1:]
            output["layer_types"] = [ATTENTION_LAYER_TYPE] * SWITCH_LAYER_SLOTS + decoder_layer_types
        return output

    def _resolve_shadow_streams(self):
        """Derive the per-slot probe fields from the `shadow_streams` entries, which are what the model reads."""
        entries = self.shadow_streams
        if len(entries) != self.num_adapters:
            raise ValueError(
                f"shadow_streams must hold one entry per adapter slot, {self.num_adapters} in all; got {entries!r}."
            )
        kinds = [entry.get("type") for entry in entries]
        if self.adapter_kinds is not None and list(self.adapter_kinds) != kinds:
            raise ValueError(f"adapter_kinds {self.adapter_kinds} disagree with the shadow_streams types {kinds}.")
        self.adapter_kinds = kinds
        self.probe_label_token_ids = [
            list((entry.get("output") or {}).get("token_ids") or []) if kind == "probe" else None
            for entry, kind in zip(entries, kinds)
        ]
        self.probe_read_layers = [
            entry.get("read_layer") if kind == "probe" else None for entry, kind in zip(entries, kinds)
        ]

    def validate_shadow_streams(self):
        """Part of `@strict`-powered validation. Checks the probe entries name distinct rows and a supported output."""
        if self.shadow_streams is None:
            return
        head_rows = []
        for slot, entry in enumerate(self.shadow_streams):
            if entry.get("type") != "probe":
                continue
            head_row = entry.get("head_row")
            if not isinstance(head_row, int) or isinstance(head_row, bool) or head_row < 0:
                raise ValueError(f"shadow_streams[{slot}].head_row must be a non-negative int; got {head_row!r}.")
            head_rows.append(head_row)
            mode = (entry.get("output") or {}).get("mode", "select")
            if mode != "select":
                raise ValueError(
                    f"shadow_streams[{slot}].output.mode is {mode!r}, but only 'select' is supported: the probe's "
                    "verdict replaces the logits of its control token with the scores of its label tokens."
                )
        if len(set(head_rows)) != len(head_rows):
            raise ValueError(f"The probe slots of shadow_streams must not share a head_row; got {head_rows}.")

    def validate_layer_type(self):
        """Part of `@strict`-powered validation. Also admits the switch-state layer type of the first layer."""
        if self.layer_types is None:
            return
        allowed = (*ALLOWED_ATTN_LAYER_TYPES, SWITCH_STATE_LAYER_TYPE)
        if not all(layer_type in allowed for layer_type in self.layer_types):
            raise ValueError(f"The `layer_types` entries must be in {allowed} but got {self.layer_types}")
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"`num_hidden_layers` ({self.num_hidden_layers}) must be equal to the number of `layer_types` "
                f"({len(self.layer_types)})"
            )

    def validate_architecture(self):
        """Part of `@strict`-powered validation. Checks the adapter population is self-consistent."""
        if self.num_adapters < 0:
            raise ValueError(f"num_adapters must be >= 0, got {self.num_adapters}")

        if self.num_adapters == 0:
            return

        if self.adapter_token_ids is None:
            raise ValueError(
                "adapter_token_ids is required when num_adapters > 0: every adapter needs a control token "
                "for the switch to route on."
            )
        if len(self.adapter_token_ids) != self.num_adapters:
            raise ValueError(
                f"adapter_token_ids length ({len(self.adapter_token_ids)}) must equal num_adapters "
                f"({self.num_adapters})."
            )
        if len(set(self.adapter_token_ids)) != len(self.adapter_token_ids):
            raise ValueError(f"adapter_token_ids must be unique; got {self.adapter_token_ids}")

        if self.adapter_substitute_token_ids is None:
            raise ValueError(
                "adapter_substitute_token_ids is required when num_adapters > 0. Every adapter needs a "
                "substitute token id whose embedding replaces the control-token embedding before the "
                "decoder runs."
            )
        if len(self.adapter_substitute_token_ids) != len(self.adapter_token_ids):
            raise ValueError(
                "adapter_token_ids and adapter_substitute_token_ids must have the same length; got "
                f"{len(self.adapter_token_ids)} and {len(self.adapter_substitute_token_ids)}."
            )
        if any(token_id < 0 for token_id in self.adapter_substitute_token_ids):
            raise ValueError(
                "adapter_substitute_token_ids must all be >= 0 (real token ids); got "
                f"{self.adapter_substitute_token_ids}"
            )

        if self.adapter_ranks is None:
            raise ValueError("adapter_ranks must be provided when num_adapters > 0")
        if len(self.adapter_ranks) != self.num_adapters:
            raise ValueError(
                f"adapter_ranks length ({len(self.adapter_ranks)}) must equal num_adapters ({self.num_adapters})"
            )
        if max(self.adapter_ranks) != self.max_lora_rank:
            raise ValueError(
                f"max(adapter_ranks)={max(self.adapter_ranks)} must equal max_lora_rank={self.max_lora_rank}. "
                "Adapter weights are zero-padded to max_lora_rank on disk, so the two must agree or the "
                "padding width is wrong."
            )

    def validate_probes(self):
        """Part of `@strict`-powered validation. Checks the probe slots are fully described."""
        if len(self.adapter_kinds) != self.num_adapters:
            raise ValueError(
                f"adapter_kinds length ({len(self.adapter_kinds)}) must equal num_adapters ({self.num_adapters})."
            )
        invalid_kinds = [kind for kind in self.adapter_kinds if kind not in ("lora", "probe")]
        if invalid_kinds:
            raise ValueError(f"adapter_kinds values must be 'lora' or 'probe'; got invalid entries {invalid_kinds}")

        if self.probe_label_token_ids is None:
            if "probe" in self.adapter_kinds:
                raise ValueError(
                    "adapter_kinds declares a probe slot but probe_label_token_ids is unset. A probe reports "
                    "its verdict as a label word, so the token id of every label is required."
                )
        else:
            if len(self.probe_label_token_ids) != self.num_adapters:
                raise ValueError(
                    f"probe_label_token_ids length ({len(self.probe_label_token_ids)}) must equal num_adapters "
                    f"({self.num_adapters}); it is indexed by adapter slot, with None on the LoRA slots."
                )
            for slot, (kind, label_ids) in enumerate(zip(self.adapter_kinds, self.probe_label_token_ids)):
                if kind == "probe":
                    if not label_ids:
                        raise ValueError(f"probe slot {slot} must declare its label token ids; got {label_ids!r}.")
                    if any(token_id < 0 for token_id in label_ids):
                        raise ValueError(
                            f"probe_label_token_ids[{slot}] must all be >= 0 (real token ids); got {label_ids}"
                        )
                elif label_ids:
                    raise ValueError(f"LoRA slot {slot} must have no label token ids; got {label_ids!r}.")

        if self.probe_read_layers is not None:
            if len(self.probe_read_layers) != self.num_adapters:
                raise ValueError(
                    f"probe_read_layers length ({len(self.probe_read_layers)}) must equal num_adapters "
                    f"({self.num_adapters})."
                )
            for slot, (kind, layer) in enumerate(zip(self.adapter_kinds, self.probe_read_layers)):
                if layer is None:
                    continue
                if kind != "probe":
                    raise ValueError(f"LoRA slot {slot} must have no read layer; got {layer!r}.")
                if not 0 <= layer < self.num_hidden_layers:
                    raise ValueError(
                        f"probe_read_layers[{slot}] = {layer!r} must be an int in 0..{self.num_hidden_layers - 1}; "
                        "leave it None to read the final normalized hidden state."
                    )

    def validate_shadow_residual(self):
        """Part of `@strict`-powered validation. Checks the Shadow Residual fields agree."""
        if self.dual_stream and self.cross_stream_rank is None:
            raise ValueError(
                "cross_stream_rank is required when dual_stream is True: the cross_stream injection site "
                "must be allocated."
            )
        if not self.dual_stream and self.cross_stream_rank is not None:
            raise ValueError(
                f"cross_stream_rank must be None when dual_stream is False; got {self.cross_stream_rank}. "
                "The cross_stream site only exists in a Shadow Residual checkpoint."
            )


def route_control_tokens(
    input_ids: torch.Tensor,
    control_token_ids: torch.Tensor,
    substitute_token_ids: torch.Tensor,
    carry: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Latest control token wins: every position gets the adapter of the last control token at or before it.
    Positions before the chunk's first control token keep `carry`, the adapter active before the chunk, or
    `0` (base model) at the start of a sequence. Control tokens are then swapped for their substitute ids,
    so the decoder never embeds them.

        input_ids:        Tell me <|answerability|> x  y  <|uncertainty|> z
        adapter_indices:   0   0          1         1  1        2         2
    """
    is_control = input_ids[..., None] == control_token_ids
    has_control = is_control.any(-1)
    control_index = is_control.long().argmax(-1)
    positions = torch.arange(input_ids.shape[-1], device=input_ids.device)
    last_control = torch.where(has_control, positions, -1).cummax(-1)[0]
    no_control_yet = 0 if carry is None else carry[:, None]
    adapter_indices = torch.where(
        last_control >= 0, control_index.gather(-1, last_control.clamp(min=0)) + 1, no_control_yet
    )
    input_ids = torch.where(has_control, substitute_token_ids[control_index], input_ids)
    return adapter_indices, input_ids


@dataclass
class GraniteSwitchState:  # trf-ignore: TRF031
    """
    Per-position switch state, saved in the cache. Every field is `[batch_size, seq_len, ...]`, so the cache
    applies crop, beam reorder, batch select and batch repeat to every field without knowing what it means.
    """

    # The adapter each cached position ran on, `0` for the base model. The only field latest-wins routing needs.
    adapter_index: torch.Tensor

    def last(self) -> torch.Tensor:
        """The carry for the next chunk: the adapter of the last cached position, `[batch_size]`."""
        return self.adapter_index[:, -1].long()


def map_switch_state(state: GraniteSwitchState, function: Callable[[torch.Tensor], torch.Tensor]):
    """Apply `function` to every field of `state`, which is how the cache treats it like the K/V."""
    return replace(
        state, **{state_field.name: function(getattr(state, state_field.name)) for state_field in fields(state)}
    )


class GraniteSwitchInference(nn.Module, ABC):
    """Given the switch state so far and the current token(s), decide the adapter of each token."""

    @abstractmethod
    def forward(
        self, input_ids: torch.Tensor, state: GraniteSwitchState | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, GraniteSwitchState]:
        """
        Args:
            input_ids (`torch.Tensor` of shape `(batch_size, seq_len)`):
                The current token(s): the whole prompt in prefill, one token in decode.
            state (`GraniteSwitchState`, *optional*):
                The state of the already-cached positions, or `None` at the start of a sequence.

        Returns:
            `adapter_indices` (`[batch_size, seq_len]`, `0` for the base model), `input_ids` with control tokens
            swapped for their substitute ids, and the `GraniteSwitchState` of these positions, which the cache
            appends. Running a chunk at once must give the same outputs and state as running it token by token.
        """


class GraniteSwitchCummaxInference(GraniteSwitchInference):  # trf-ignore: TRF061
    """Latest-wins routing. The state is just the adapter of each position."""

    def __init__(self, config: GraniteSwitchConfig):
        super().__init__()
        self.control_token_ids = nn.Buffer(torch.tensor(config.adapter_token_ids), persistent=False)
        self.substitute_token_ids = nn.Buffer(torch.tensor(config.adapter_substitute_token_ids), persistent=False)
        # Not used by routing, which decides adapter indices; the model maps those to adapter bank rows with it.
        self.lora_row = nn.Buffer(build_lora_row_table(config), persistent=False)

    def forward(self, input_ids, state=None):
        # Under `device_map` offloading the buffers stay where the root module was placed, which need not be
        # where the ids arrive.
        device = input_ids.device
        carry = None if state is None else state.last().to(device)
        adapter_indices, input_ids = route_control_tokens(
            input_ids, self.control_token_ids.to(device), self.substitute_token_ids.to(device), carry
        )
        return adapter_indices, input_ids, GraniteSwitchState(adapter_index=adapter_indices.to(torch.int32))


class GraniteSwitchDynamicLayer(DynamicLayer):
    """
    A `DynamicLayer` that also keeps the `GraniteSwitchState` of every cached position. It knows nothing about
    routing: each cache operation applies to every state field the same way it applies to the K/V.
    """

    _layer_type = SWITCH_STATE_LAYER_TYPE

    def __init__(self, **kwargs):
        super().__init__()
        self.switch_state: GraniteSwitchState | None = None

    def update_switch_state(self, new_state: GraniteSwitchState) -> None:
        """Append the state of the new positions."""
        if self.switch_state is None:
            self.switch_state = new_state
        else:
            self.switch_state = replace(
                new_state,
                **{
                    state_field.name: torch.cat(
                        [getattr(self.switch_state, state_field.name), getattr(new_state, state_field.name)], 1
                    )
                    for state_field in fields(new_state)
                },
            )

    def get_switch_state(self) -> GraniteSwitchState | None:
        """The state of the cached positions, or `None` when nothing is cached."""
        return self.switch_state

    def reset(self) -> None:
        super().reset()
        self.switch_state = None

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        super().reorder_cache(beam_idx)
        if self.switch_state is not None:
            self.switch_state = map_switch_state(
                self.switch_state, lambda field: field.index_select(0, beam_idx.to(field.device))
            )

    def crop(self, tokens_to_remove: int) -> None:
        super().crop(tokens_to_remove)
        if tokens_to_remove != 0 and self.switch_state is not None:
            self.switch_state = map_switch_state(self.switch_state, lambda field: field[:, : -abs(tokens_to_remove)])

    def batch_repeat_interleave(self, repeats: int) -> None:
        super().batch_repeat_interleave(repeats)
        if self.switch_state is not None:
            self.switch_state = map_switch_state(self.switch_state, lambda field: field.repeat_interleave(repeats, 0))

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        super().batch_select_indices(indices)
        if self.switch_state is not None:
            self.switch_state = map_switch_state(self.switch_state, lambda field: field[indices, ...])


class GraniteSwitchStaticLayer(StaticLayer):
    """
    A `StaticLayer` that also keeps the `GraniteSwitchState` of every cached position, in buffers preallocated to
    `max_cache_len` and written in place, so a compiled decode step can be captured in a CUDA graph.
    """

    _layer_type = SWITCH_STATE_LAYER_TYPE

    def __init__(self, max_cache_len: int, **kwargs):
        super().__init__(max_cache_len=max_cache_len)
        self.switch_state: GraniteSwitchState | None = None
        # A tensor, like `cumulative_length`, so writing at it does not recompile.
        self.switch_state_length = torch.tensor(0, dtype=torch.long)

    def lazy_initialization_switch_state(self, new_state: GraniteSwitchState) -> None:
        self.switch_state = map_switch_state(
            new_state,
            lambda field: torch.zeros(
                (field.shape[0], self.max_cache_len, *field.shape[2:]), dtype=field.dtype, device=field.device
            ),
        )
        self.switch_state_length = self.switch_state_length.to(new_state.adapter_index.device)
        # Prefill is never compiled, and that is where this runs, as for the K/V.
        if not is_torchdynamo_compiling():
            for state_field in fields(self.switch_state):
                torch._dynamo.mark_static_address(getattr(self.switch_state, state_field.name))
            torch._dynamo.mark_static_address(self.switch_state_length)

    def update_switch_state(self, new_state: GraniteSwitchState) -> None:
        """Write the state of the new positions in place, after the cached ones."""
        if self.switch_state is None:
            self.lazy_initialization_switch_state(new_state)
        seq_len = new_state.adapter_index.shape[1]
        positions = torch.arange(seq_len, device=self.switch_state_length.device) + self.switch_state_length
        self.switch_state_length.add_(seq_len)
        for state_field in fields(new_state):
            getattr(self.switch_state, state_field.name).index_copy_(
                1, positions, getattr(new_state, state_field.name)
            )

    def get_switch_state(self) -> GraniteSwitchState | None:
        """
        The state of the last cached position only, `[batch_size, 1, ...]`, because the buffers have a fixed
        length and slicing them to the cached length would change shape every step. That is all `last()` reads.
        An empty cache, including one that was reset, gives all zeros, which is the base model.
        """
        if self.switch_state is None:
            return None
        last_position = (self.switch_state_length - 1).clamp(min=0).view(1)
        has_state = self.switch_state_length > 0
        return map_switch_state(
            self.switch_state,
            lambda field: torch.where(has_state, field.index_select(1, last_position), torch.zeros_like(field[:, :1])),
        )

    def reset(self) -> None:
        super().reset()
        if self.switch_state is not None:
            for state_field in fields(self.switch_state):
                getattr(self.switch_state, state_field.name).zero_()
            self.switch_state_length.zero_()

    def crop(self, tokens_to_remove: int) -> None:
        # Like the K/V, the buffers stay as they are and only the length rewinds, in place for the static address;
        # the next update overwrites the stale positions.
        super().crop(tokens_to_remove)
        if self.switch_state is not None:
            self.switch_state_length.sub_(abs(tokens_to_remove))

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        super().reorder_cache(beam_idx)
        if self.switch_state is not None:
            self.switch_state = map_switch_state(
                self.switch_state, lambda field: field.index_select(0, beam_idx.to(field.device))
            )


def apply_adapters(
    output: torch.Tensor,
    hidden_states: torch.Tensor,
    adapters: nn.Module | None,
    adapter_routing: tuple[torch.Tensor, torch.Tensor] | None,
) -> torch.Tensor:
    """
    Add each token's adapter delta to a base projection's `output`, where `hidden_states` is the projection's input.
    Returns `output` unchanged when the projection carries no adapters or the call is not routed.
    """
    if adapters is None or adapter_routing is None:
        return output
    delta = adapters(hidden_states.reshape(-1, hidden_states.shape[-1]), *adapter_routing)
    return output + delta.view_as(output)


@use_experts_implementation(has_gate=False)
class GraniteSwitchAdapterExperts(nn.Module):
    r"""
    The embedded adapters of one projection, as a bank of top-1 experts routed by control token.

    `up_proj` holds each adapter's `lora_A` and `down_proj` its `lora_B`, which the checkpoint stores pre-scaled by
    `alpha / rank`, so there is no runtime scaling and no activation in between. Adapters whose rank is below the
    bank's are zero-padded on disk, so the padded rows contribute nothing. The bank has `config.num_lora_rows`
    experts, and [`build_lora_row_table`] maps an adapter index to its expert.

    Args:
        config ([`GraniteSwitchConfig`]):
            The model configuration.
        in_features (`int`):
            Input dimension of the projection the adapters sit beside.
        out_features (`int`):
            Output dimension of that projection.
        rank (`int`, *optional*):
            Rank every adapter is padded to. Defaults to `config.max_lora_rank`.
    """

    def __init__(self, config: GraniteSwitchConfig, in_features: int, out_features: int, rank: int | None = None):
        super().__init__()
        rank = config.max_lora_rank if rank is None else rank
        self.num_experts = config.num_lora_rows
        self.up_proj = nn.Parameter(torch.empty(config.num_lora_rows, rank, in_features))
        self.down_proj = nn.Parameter(torch.empty(config.num_lora_rows, out_features, rank))
        self.act_fn = nn.Identity()

    def forward(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        final_hidden_states = hidden_states.new_zeros(hidden_states.shape[0], self.down_proj.shape[1])
        with torch.no_grad():
            # A token on the base model carries weight 0, so it selects no adapter here.
            expert_mask = nn.functional.one_hot(top_k_index, num_classes=self.num_experts)
            expert_mask = expert_mask * (top_k_weights != 0).unsqueeze(-1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = nn.functional.linear(hidden_states[token_idx], self.up_proj[expert_idx])
            current_state = nn.functional.linear(current_state, self.down_proj[expert_idx])
            current_state = current_state * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_state.to(final_hidden_states.dtype))

        return final_hidden_states


def build_lora_row_table(config: GraniteSwitchConfig) -> torch.Tensor:
    """
    The adapter bank row of each adapter index plus one (`[num_adapters + 1]`), and `0` where nothing runs: the base
    model at index 0, and a probe slot on a checkpoint with `shadow_streams`, whose banks hold the LoRA slots only.
    """
    if config.shadow_streams is None:
        return torch.arange(config.num_adapters + 1)
    is_lora = torch.tensor([False] + [kind == "lora" for kind in config.adapter_kinds])
    return torch.where(is_lora, is_lora.long().cumsum(0), 0)


def probe_head_rows(config: GraniteSwitchConfig) -> list[int | None]:
    """
    The probe bank row of each slot, `None` on a LoRA slot: the probe entry's `head_row` with `shadow_streams`, and
    the slot itself without, where the bank has a row for every slot.
    """
    if config.shadow_streams is None:
        return [slot if kind == "probe" else None for slot, kind in enumerate(config.adapter_kinds)]
    return [entry.get("head_row") if entry.get("type") == "probe" else None for entry in config.shadow_streams]


def build_probe_tables(
    config: GraniteSwitchConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    The tables a probe checkpoint reads from its config, each but the last indexed by adapter index
    (`[num_adapters + 1]`, index 0 is the base model and never a probe): which adapter index is a probe slot, its row
    in the probe bank (`0` where there is none, which the caller discards), the decoder layer it reads (`-1` for the
    final normalized state), and the control tokens of the probe slots.
    """
    read_layers = config.probe_read_layers or [None] * config.num_adapters
    is_probe_slot = torch.tensor([False] + [kind == "probe" for kind in config.adapter_kinds])
    head_row = torch.tensor([0] + [0 if row is None else row for row in probe_head_rows(config)])
    read_layer = torch.tensor([-1] + [-1 if layer is None else layer for layer in read_layers])
    control_token_ids = torch.tensor(
        [token_id for token_id, kind in zip(config.adapter_token_ids, config.adapter_kinds) if kind == "probe"]
    )
    return is_probe_slot, head_row, read_layer, control_token_ids


class GraniteSwitchProbeHead(nn.Module):
    r"""
    The activation probe heads: one linear head over a hidden state per probe slot, stacked into a single bank.

    A probe slot reads the row [`probe_head_rows`] gives it. With `shadow_streams` the bank holds the probes alone,
    in `head_row` order; without, it is indexed like the adapter banks, with a row for every slot, and the rows of
    LoRA slots stay zero and are never selected. Every row is padded to the widest head's label count, and the verdict
    is cut back to each slot's own label count where it is written into the logits.
    """

    def __init__(self, config: GraniteSwitchConfig):
        super().__init__()
        self.num_labels = max(len(label_ids or []) for label_ids in config.probe_label_token_ids)
        if config.shadow_streams is None:
            num_rows = config.num_adapters
        else:
            num_rows = 1 + max(row for row in probe_head_rows(config) if row is not None)
        self.weight = nn.Parameter(torch.empty(num_rows, self.num_labels, config.hidden_size))
        self.bias = nn.Parameter(torch.empty(num_rows, self.num_labels))
        is_probe_slot, head_row, read_layer, control_token_ids = build_probe_tables(config)
        self.is_probe_slot = nn.Buffer(is_probe_slot, persistent=False)
        self.head_row = nn.Buffer(head_row, persistent=False)
        self.read_layer = nn.Buffer(read_layer, persistent=False)
        self.control_token_ids = nn.Buffer(control_token_ids, persistent=False)

    def split_indices(self, adapter_indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Split the switch's adapter indices into `(lora_indices, probe_indices)`. A token routed to a probe slot reads
        0 in `lora_indices`, so it runs the base model, and keeps its adapter index in `probe_indices`; every other
        token is the reverse.
        """
        is_probe = self.is_probe_slot.to(adapter_indices.device)[adapter_indices]
        zeros = torch.zeros_like(adapter_indices)
        return torch.where(is_probe, zeros, adapter_indices), torch.where(is_probe, adapter_indices, zeros)

    def forward(self, hidden_states: torch.Tensor, probe_indices: torch.Tensor) -> torch.Tensor:
        r"""
        Args:
            hidden_states (`torch.Tensor` of shape `(num_tokens, hidden_size)`):
                The hidden states to score, one per probe request.
            probe_indices (`torch.Tensor` of shape `(num_tokens,)`):
                The adapter index of the probe slot each one is scored by. A 0 is scored by the first row, and is
                for the caller to discard.

        Returns:
            `torch.Tensor` of shape `(num_tokens, num_labels)`: each token's per-label scores.
        """
        rows = self.head_row.to(probe_indices.device)[probe_indices]
        return torch.baddbmm(self.bias[rows].unsqueeze(-1), self.weight[rows], hidden_states.unsqueeze(-1)).squeeze(-1)


class GraniteSwitchMLP(GraniteMoeHybridMLP):
    """
    The dense MLP, with an adapter bank beside whichever of its two projections `lora_target_modules` names. The
    base `input_linear` stays fused, and gate and up each get a bank of their own: the adapters are trained per
    slice, so fusing them too would force the two to share one rank.
    """

    def __init__(self, config: GraniteSwitchConfig):
        super().__init__(config)

        # CODEPATH: both banks are built on an adapter-bearing checkpoint; a `num_adapters == 0` skin has an empty
        # `lora_target_modules` and keeps only the plain projections the parent built.
        if "shared_input_linear" in config.lora_target_modules:
            self.gate_adapters = GraniteSwitchAdapterExperts(config, self.input_size, self.hidden_size)
            self.up_adapters = GraniteSwitchAdapterExperts(config, self.input_size, self.hidden_size)
        else:
            self.gate_adapters = None
            self.up_adapters = None

        if "shared_output_linear" in config.lora_target_modules:
            self.output_adapters = GraniteSwitchAdapterExperts(config, self.hidden_size, self.input_size)
        else:
            self.output_adapters = None

    def forward(
        self, hidden_states: torch.Tensor, adapter_routing: tuple[torch.Tensor, torch.Tensor] | None = None
    ) -> torch.Tensor:
        gate, up = self.input_linear(hidden_states).chunk(2, dim=-1)
        gate = apply_adapters(gate, hidden_states, self.gate_adapters, adapter_routing)
        up = apply_adapters(up, hidden_states, self.up_adapters, adapter_routing)
        hidden_states = self.activation(gate) * up
        return apply_adapters(self.output_linear(hidden_states), hidden_states, self.output_adapters, adapter_routing)


class GraniteSwitchAttention(nn.Module):
    """
    Granite attention with an adapter bank beside each projection, selected per token.

    `forward` is the ordinary single-stream path, and `forward_dual_stream` is the Shadow Residual adapter stream,
    which computes only Q and attends against the base stream's K/V.
    """

    def __init__(self, config: GraniteSwitchConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.attention_dropout = config.attention_dropout
        self.scaling = config.attention_multiplier
        self.is_causal = True

        q_size = config.num_attention_heads * self.head_dim
        kv_size = config.num_key_value_heads * self.head_dim
        self.q_proj = nn.Linear(self.hidden_size, q_size, bias=config.attention_bias)
        self.k_proj = nn.Linear(self.hidden_size, kv_size, bias=config.attention_bias)
        self.v_proj = nn.Linear(self.hidden_size, kv_size, bias=config.attention_bias)
        self.o_proj = nn.Linear(q_size, self.hidden_size, bias=config.attention_bias)

        # CODEPATH: the banks are built on any adapter-bearing checkpoint; a `num_adapters == 0` skin has an empty
        # `lora_target_modules` and keeps only the plain projections.
        if "qkv_proj" in config.lora_target_modules:
            self.q_adapters = GraniteSwitchAdapterExperts(config, self.hidden_size, q_size)
            self.k_adapters = GraniteSwitchAdapterExperts(config, self.hidden_size, kv_size)
            self.v_adapters = GraniteSwitchAdapterExperts(config, self.hidden_size, kv_size)
        else:
            self.q_adapters = None
            self.k_adapters = None
            self.v_adapters = None

        if "o_proj" in config.lora_target_modules:
            self.o_adapters = GraniteSwitchAdapterExperts(config, q_size, self.hidden_size)
        else:
            self.o_adapters = None

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        adapter_routing: tuple[torch.Tensor, torch.Tensor] | None = None,
        cache: Cache | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_kv: bool = False,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, ...]:
        r"""
        adapter_routing (`tuple[torch.Tensor, torch.Tensor]`, *optional*):
            Per-token adapter selection built in [`GraniteSwitchModel.forward`]. `None` runs the base model.
        return_kv (`bool`, *optional*, defaults to `False`):
            Whether to also return the post-cache `(key_states, value_states)`, so a Shadow
            Residual adapter stream can attend against the base stream's keys and values.
        """
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = apply_adapters(self.q_proj(hidden_states), hidden_states, self.q_adapters, adapter_routing)
        key_states = apply_adapters(self.k_proj(hidden_states), hidden_states, self.k_adapters, adapter_routing)
        value_states = apply_adapters(self.v_proj(hidden_states), hidden_states, self.v_adapters, adapter_routing)
        query_states = query_states.view(hidden_shape).transpose(1, 2)
        key_states = key_states.view(hidden_shape).transpose(1, 2)
        value_states = value_states.view(hidden_shape).transpose(1, 2)

        # CODEPATH: `None` on a base that opts out of RoPE with `position_embedding_type=None`.
        if position_embeddings is not None:
            cos, sin = position_embeddings
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if cache is not None:
            key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = apply_adapters(self.o_proj(attn_output), attn_output, self.o_adapters, adapter_routing)

        if return_kv:
            return attn_output, attn_weights, (key_states, value_states)
        return attn_output, attn_weights

    def forward_dual_stream(
        self,
        hidden_states: torch.Tensor,
        base_kv: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        adapter_routing: tuple[torch.Tensor, torch.Tensor] | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        r"""
        The Shadow Residual adapter stream: project Q from the adapter stream's hidden states and
        attend against `base_kv`, the base stream's keys and values.

        Args:
            base_kv (`tuple[torch.Tensor, torch.Tensor]`):
                The base stream's post-cache `(key_states, value_states)`, each of shape
                `(batch_size, num_key_value_heads, kv_length, head_dim)`. Being post-cache, they
                already span the full sequence, which is what makes autoregressive decode work.
        """
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = apply_adapters(self.q_proj(hidden_states), hidden_states, self.q_adapters, adapter_routing)
        query_states = query_states.view(hidden_shape).transpose(1, 2)

        # Q only: the base stream already applied RoPE to the keys this stream is about to read.
        # CODEPATH: `None` on a base that opts out of RoPE with `position_embedding_type=None`.
        if position_embeddings is not None:
            cos, sin = position_embeddings
            query_states = apply_rotary_pos_emb_q_only(query_states, cos, sin)

        key_states, value_states = base_kv

        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )
        attn_output, _ = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        return apply_adapters(self.o_proj(attn_output), attn_output, self.o_adapters, adapter_routing)


def apply_rotary_pos_emb_q_only(
    q: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> torch.Tensor:
    """
    Rotary position embedding applied to the queries alone, for the Shadow Residual adapter stream:
    the keys it attends against come from the base stream, which has already rotated them.

    Args:
        q (`torch.Tensor`):
            The query tensor, of shape `(batch_size, num_heads, sequence_length, head_dim)`.
        cos (`torch.Tensor`):
            The cosine part of the rotary embedding.
        sin (`torch.Tensor`):
            The sine part of the rotary embedding.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The dimension along which to unsqueeze `cos` and `sin` so they broadcast over `q`'s
            head dimension.

    Returns:
        `torch.Tensor`: The rotated query tensor.
    """
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    return (q * cos) + (rotate_half(q) * sin)


# Inherited unchanged from the hybrid base model. Declared so that the generated single file owns
# them under its own name rather than importing them, which is what the modular converter expects.
class GraniteSwitchRMSNorm(GraniteMoeHybridRMSNorm):
    pass


class GraniteSwitchRotaryEmbedding(GraniteMoeHybridRotaryEmbedding):
    pass


class GraniteSwitchDecoderLayer(GradientCheckpointingLayer):
    """
    A single-stream decoder layer: attention and the dense shared MLP, both carrying the embedded
    LoRA adapters.

    This is the layer for plain LoRA and aLoRA checkpoints. A Shadow Residual checkpoint uses
    [`GraniteSwitchShadowResidualDecoderLayer`], which holds exactly the same parameters plus a
    `cross_stream` injection site. The two are siblings rather than parent and child so that each
    reads on its own in the generated modeling file.
    """

    def __init__(self, config: GraniteSwitchConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.residual_multiplier = config.residual_multiplier
        self.self_attn = GraniteSwitchAttention(config, layer_idx)

        self.shared_mlp = GraniteSwitchMLP(config)
        self.input_layernorm = GraniteSwitchRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = GraniteSwitchRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    @auto_docstring
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        cache: Cache | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        adapter_routing: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        r"""
        adapter_routing (`tuple[torch.Tensor, torch.Tensor]`, *optional*):
            Per-token adapter selection built in [`GraniteSwitchModel.forward`]. `None` runs the base model.
        """
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            adapter_routing=adapter_routing,
            cache=cache,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = residual + hidden_states * self.residual_multiplier

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.shared_mlp(hidden_states, adapter_routing)
        return residual + hidden_states * self.residual_multiplier


class GraniteSwitchShadowResidualDecoderLayer(GradientCheckpointingLayer):
    """
    A Shadow Residual decoder layer: a frozen base stream and a LoRA'd adapter stream, run through
    one set of weights.

    It holds exactly the parameters of [`GraniteSwitchDecoderLayer`] plus one `cross_stream`
    injection site, and the two layers are checkpoint-compatible everywhere else. Every module is
    shared between the two streams -- the base stream simply calls them with `adapter_routing=None`,
    which skips every adapter bank -- and K/V always come from
    the base stream, so the cache stays base-clean.
    """

    def __init__(self, config: GraniteSwitchConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.residual_multiplier = config.residual_multiplier
        self.self_attn = GraniteSwitchAttention(config, layer_idx)

        self.shared_mlp = GraniteSwitchMLP(config)
        self.input_layernorm = GraniteSwitchRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = GraniteSwitchRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # The one place the base stream feeds the adapter stream. It has no base projection, only the selected
        # adapter's delta, and `down_proj` is zero-initialized, so a freshly built layer injects exactly nothing.
        self.cross_stream = GraniteSwitchAdapterExperts(
            config, config.hidden_size, config.hidden_size, rank=config.cross_stream_rank
        )

    @auto_docstring
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        hidden_states: torch.Tensor,
        base_hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        cache: Cache | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        adapter_routing: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r"""
        hidden_states (`torch.Tensor` of shape `(batch_size, sequence_length, hidden_size)`):
            The adapter stream, which is the one that reaches the LM head. It comes first, and is
            returned first, so that the hidden-state recorder installed for the single-stream layer
            collects the right stream here too.
        base_hidden_states (`torch.Tensor` of shape `(batch_size, sequence_length, hidden_size)`):
            The frozen base stream. Positional, like `hidden_states`, so that gradients reach it
            under gradient checkpointing.
        adapter_routing (`tuple[torch.Tensor, torch.Tensor]`, *optional*):
            Per-token adapter selection built in [`GraniteSwitchModel.forward`]. `None` runs the base model.
        """
        residual, base_residual = hidden_states, base_hidden_states
        normed = self.input_layernorm(hidden_states)
        base_normed = self.input_layernorm(base_hidden_states)

        # The base stream owns the single cache write. Shadow Residual attends against the base
        # stream by construction, so the keys and values that land in the cache are base-clean.
        base_attn_output, _, base_kv = self.self_attn(
            hidden_states=base_normed,
            attention_mask=attention_mask,
            adapter_routing=None,
            cache=cache,
            position_embeddings=position_embeddings,
            return_kv=True,
            **kwargs,
        )
        # The adapter stream projects its own Q, with LoRA, and reads the keys and values above.
        attn_output = self.self_attn.forward_dual_stream(
            hidden_states=normed,
            base_kv=base_kv,
            attention_mask=attention_mask,
            adapter_routing=adapter_routing,
            position_embeddings=position_embeddings,
            **kwargs,
        )

        hidden_states = residual + attn_output * self.residual_multiplier
        base_hidden_states = base_residual + base_attn_output * self.residual_multiplier

        residual, base_residual = hidden_states, base_hidden_states
        normed = self.post_attention_layernorm(hidden_states)
        base_normed = self.post_attention_layernorm(base_hidden_states)

        base_mlp_output = self.shared_mlp(base_normed, None)
        mlp_output = self.shared_mlp(normed, adapter_routing)

        hidden_states = residual + mlp_output * self.residual_multiplier
        base_hidden_states = base_residual + base_mlp_output * self.residual_multiplier

        hidden_states = apply_adapters(hidden_states, base_hidden_states, self.cross_stream, adapter_routing)
        return hidden_states, base_hidden_states


@auto_docstring
@dataclass
class GraniteSwitchModelOutputWithPast(BaseModelOutputWithPast):
    r"""
    probe_logits (`torch.Tensor` of shape `(batch_size, sequence_length, max_num_labels)`, *optional*):
        Label scores of the probe heads at each probe's control token, zero elsewhere. Only returned when the input
        contains a probe's control token.
    probe_indices (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
        Adapter index of the probe scored at each position, 0 elsewhere. Returned with `probe_logits`.
    """

    probe_logits: torch.Tensor | None = None
    probe_indices: torch.LongTensor | None = None


@auto_docstring
class GraniteSwitchPreTrainedModel(PreTrainedModel):
    # Deliberately not a subclass of `GraniteMoeHybridPreTrainedModel`, even though every module
    # below comes from that model: the converter inlines a parent's `_init_weights` into the
    # generated file, and the hybrid's covers its Mamba layers, which would drag the whole Mamba
    # mixer and its kernels into a model that is attention-only.
    config: GraniteSwitchConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["GraniteSwitchDecoderLayer", "GraniteSwitchShadowResidualDecoderLayer"]
    _skip_keys_device_placement = ["cache"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True
    _can_compile_fullgraph = True
    _supports_attention_backend = True
    # Both decoder layers are listed because they are siblings, not parent and child: a recorder on
    # one does not match the other, and a Shadow Residual model would silently record no hidden
    # states. Only one of the two is ever built, so there is no double-install.
    _can_record_outputs = {
        "hidden_states": [GraniteSwitchDecoderLayer, GraniteSwitchShadowResidualDecoderLayer],
        "attentions": GraniteSwitchAttention,
    }
    # The published checkpoints carry the constructed tables of the reference implementation's router, which
    # routing here derives from the config instead, and a `cross_stream` base weight that is all zeros.
    _keys_to_ignore_on_load_unexpected = [
        r"switch\.(codebook|control_to_substitute_lut|adapter_kind_lut)",
        r"cross_stream\.base_layer\.weight",
    ]

    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, GraniteSwitchAdapterExperts):
            # A zero `down_proj` is what makes a fresh adapter the identity.
            init.kaiming_uniform_(module.up_proj, a=5**0.5)
            init.zeros_(module.down_proj)
        elif isinstance(module, GraniteSwitchCummaxInference):
            init.copy_(module.control_token_ids, torch.tensor(self.config.adapter_token_ids))
            init.copy_(module.substitute_token_ids, torch.tensor(self.config.adapter_substitute_token_ids))
            init.copy_(module.lora_row, build_lora_row_table(self.config))
        elif isinstance(module, GraniteSwitchProbeHead):
            # A head that was never trained scores every label 0, the same convention as a zeroed `down_proj`: the
            # slot exists and does nothing until a checkpoint fills it.
            init.zeros_(module.weight)
            init.zeros_(module.bias)
            is_probe_slot, head_row, read_layer, control_token_ids = build_probe_tables(self.config)
            init.copy_(module.is_probe_slot, is_probe_slot)
            init.copy_(module.head_row, head_row)
            init.copy_(module.read_layer, read_layer)
            init.copy_(module.control_token_ids, control_token_ids)


@auto_docstring
class GraniteSwitchModel(GraniteSwitchPreTrainedModel):
    def __init__(self, config: GraniteSwitchConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.embedding_multiplier = config.embedding_multiplier

        # CODEPATH: with `num_adapters == 0` there is nothing to route, and the model is plain Granite.
        self.switch = GraniteSwitchCummaxInference(config) if config.num_adapters > 0 else None
        # CODEPATH: built only on a checkpoint with at least one probe slot. Without one there is no probe stream,
        # and the model routes exactly as it does for LoRA alone.
        self.probe_head = GraniteSwitchProbeHead(config) if "probe" in config.adapter_kinds else None

        # One kind of layer for the whole checkpoint: Shadow Residual adapters and plain LoRA or
        # aLoRA adapters are never composed together.
        # CODEPATH: the dual-stream class on a Shadow Residual checkpoint, the single-stream one
        # otherwise.
        layer_class = GraniteSwitchShadowResidualDecoderLayer if config.dual_stream else GraniteSwitchDecoderLayer
        self.layers = nn.ModuleList([layer_class(config, layer_idx) for layer_idx in range(config.num_hidden_layers)])
        self.norm = GraniteSwitchRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # CODEPATH: `None` on a base that opts out of rotary embeddings entirely with
        # `position_embedding_type=None`.
        if config.position_embedding_type == "rope":
            self.rotary_emb = GraniteSwitchRotaryEmbedding(config=config)
        else:
            self.rotary_emb = None

        self.gradient_checkpointing = False
        self.post_init()

    def _locate_probe_markers(
        self, input_ids: torch.Tensor, probe_indices: torch.Tensor, attention_mask: torch.Tensor | dict | None
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """
        Find the positions a probe head is read at: the control tokens of the probe slots. `probe_indices` cannot say
        this on its own, since every token after a probe's control token is still routed to that slot, so
        `input_ids` must be the ids from before token exchange.

        Returns `probe_indices` with every other position zeroed, and the position of each row's last real token,
        which is the only position a probe can be read at. Raises if a probe's control token is anywhere else: the
        verdict replaces that position's logits, so it has to be the position generation continues from. Returns
        `None` when this call holds no probe control token, which is checked, like the misplacement, only outside
        `torch.compile`: the checks read the data, and a compiled step scores every row instead.
        """
        is_marker = torch.isin(input_ids, self.probe_head.control_token_ids.to(input_ids.device))
        if not is_torchdynamo_compiling() and not is_marker.any():
            return None

        seq_length = input_ids.shape[1]
        positions = torch.arange(seq_length, device=input_ids.device)
        # CODEPATH: a 2D padding mask locates each row's last real token; without one, and with the per-layer-type
        # masks `generate` builds, the rows are left-padded or unpadded and end at the last position.
        if isinstance(attention_mask, torch.Tensor) and attention_mask.dim() == 2:
            is_real = attention_mask[:, -seq_length:].to(input_ids.device) != 0
            last_position = (is_real * positions).max(dim=1).values
        else:
            last_position = torch.full_like(input_ids[:, 0], seq_length - 1)
        is_last = positions.unsqueeze(0) == last_position.unsqueeze(1)
        if not is_torchdynamo_compiling() and (is_marker & ~is_last).any():
            misplaced_rows = (is_marker & ~is_last).any(dim=1).nonzero().flatten().tolist()
            raise ValueError(
                f"The control token of a probe slot must be the last token of its sequence, but it is not in "
                f"batch row(s) {misplaced_rows}. A probe reports its verdict in place of that token's logits, "
                "so nothing may follow it: render the prompt without a generation prompt."
            )
        return torch.where(is_marker & is_last, probe_indices, torch.zeros_like(probe_indices)), last_position

    @auto_docstring
    @merge_with_config_defaults
    @capture_outputs
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> GraniteSwitchModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)

        if input_ids is not None:
            batch_size, seq_length = input_ids.shape
            device = input_ids.device
        else:
            batch_size, seq_length = inputs_embeds.shape[:2]
            device = inputs_embeds.device

        if position_ids is None:
            past_seen_tokens = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(past_seen_tokens, past_seen_tokens + seq_length, device=device).unsqueeze(0)

        # `generate` hands over the masks it built per layer type; every layer here is full causal
        # attention, so they are all the same mask.
        if isinstance(attention_mask, dict):
            causal_mask = next(iter(attention_mask.values()))
        else:
            # Mask creation reads the embedding tensor only for batch size, query length and dtype, and
            # nothing is embedded yet -- routing may rewrite `input_ids` -- so a stub stands in.
            mask_shape_proxy = (
                inputs_embeds
                if inputs_embeds is not None
                else torch.empty(batch_size, seq_length, 1, device=device, dtype=self.dtype)
            )
            causal_mask = create_causal_mask(
                config=self.config,
                inputs_embeds=mask_shape_proxy,
                attention_mask=attention_mask,
                cache=cache,
                position_ids=position_ids,
            )

        # A decode step's adapter is decided by the control tokens before it, which only the cache
        # still remembers: the first layer's cache keeps the switch state of every cached position,
        # and routing continues from it.
        # CODEPATH: `None` without a cache, where routing starts from the base model.
        switch_cache_layer = None
        if self.switch is not None and cache is not None:
            switch_cache_layer = cache.layers[0] if len(cache.layers) > 0 else None
            if not hasattr(switch_cache_layer, "update_switch_state"):
                raise ValueError(
                    "Granite Switch keeps its routing state in the cache, so the cache must be built from the "
                    "model config, e.g. `DynamicCache(config=model.config)` or `StaticCache(config=model.config, "
                    f"max_cache_len=...)`; got a {type(cache).__name__} whose first layer is a "
                    f"{type(switch_cache_layer).__name__}."
                )

        # Routing also returns `input_ids` with every control token rewritten to its substitute id,
        # so the decoder embeds once and needs no token-exchange awareness of its own.
        # CODEPATH: `None` means base for every token, which is what an `inputs_embeds` call gets: it
        # has no ids to route.
        adapter_routing = None
        probe_markers = None
        if self.switch is not None and input_ids is not None:
            state = switch_cache_layer.get_switch_state() if switch_cache_layer is not None else None
            control_input_ids = input_ids
            adapter_indices, input_ids, new_state = self.switch(input_ids, state)
            # A probe slot holds a linear head rather than adapter weights, so its tokens run the base model, and
            # the positions a head is read at are found from the ids as written, before token exchange. The cache
            # keeps the unsplit indices, so routing still continues from the probe slot.
            # CODEPATH: skipped on a checkpoint with no probe slot, and `probe_markers` stays `None` on an eager call
            # that holds no probe control token.
            if self.probe_head is not None:
                adapter_indices, probe_indices = self.probe_head.split_indices(adapter_indices)
                probe_markers = self._locate_probe_markers(control_input_ids, probe_indices, attention_mask)
            # Each adapter bank row is an expert, and a token takes the row of the adapter its control token picked.
            # A token on the base model takes expert 0 at weight 0, so it adds nothing.
            lora_rows = self.switch.lora_row.to(device)[adapter_indices]
            adapter_routing = (
                (lora_rows - 1).clamp(min=0).reshape(-1, 1),
                (lora_rows > 0).to(self.dtype).reshape(-1, 1),
            )
        elif switch_cache_layer is not None:
            # Unrouted positions ran on the base model, and are recorded as such so the state stays
            # aligned with the K/V.
            new_state = GraniteSwitchState(
                adapter_index=torch.zeros(batch_size, seq_length, dtype=torch.int32, device=device)
            )
        if switch_cache_layer is not None:
            switch_cache_layer.update_switch_state(new_state)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        hidden_states = inputs_embeds * self.embedding_multiplier

        position_embeddings = None
        if self.rotary_emb is not None:
            position_embeddings = self.rotary_emb(hidden_states, position_ids=position_ids)

        # Shadow Residual runs two streams from the same embeddings; only the adapter stream
        # reaches the LM head.
        # CODEPATH: `None` outside a Shadow Residual checkpoint, which has the one stream.
        base_hidden_states = hidden_states.clone() if self.config.dual_stream else None

        # Each probe slot reads one hidden state: the output of its configured decoder layer, or the final normalized
        # state, which `-1` stands for. A row holds at most one probe read, at its last real token, so each row is
        # scored there, as the decoder produces the state its slot reads, and rows with no read are discarded.
        probe_indices = None
        if probe_markers is not None:
            probe_indices, last_position = probe_markers
            rows = torch.arange(batch_size, device=device)
            row_slot = probe_indices[rows, last_position]
            row_read_layer = self.probe_head.read_layer.to(device)[row_slot]
            row_scores = hidden_states.new_zeros((batch_size, self.probe_head.num_labels))
            probe_read_layers = {layer for layer in self.config.probe_read_layers or [] if layer is not None}

        def score_probe_rows(row_scores, hidden_states, layer):
            scores = self.probe_head(hidden_states[rows, last_position], row_slot)
            return torch.where((row_read_layer == layer).unsqueeze(-1), scores, row_scores)

        for layer_idx, decoder_layer in enumerate(self.layers):
            if base_hidden_states is None:
                hidden_states = decoder_layer(
                    hidden_states,
                    attention_mask=causal_mask,
                    cache=cache,
                    position_embeddings=position_embeddings,
                    position_ids=position_ids,
                    adapter_routing=adapter_routing,
                    **kwargs,
                )
            else:
                hidden_states, base_hidden_states = decoder_layer(
                    hidden_states,
                    base_hidden_states,
                    attention_mask=causal_mask,
                    cache=cache,
                    position_embeddings=position_embeddings,
                    position_ids=position_ids,
                    adapter_routing=adapter_routing,
                    **kwargs,
                )

            # On a Shadow Residual checkpoint this is the adapter stream, the one the LM head reads.
            if probe_indices is not None and layer_idx in probe_read_layers:
                row_scores = score_probe_rows(row_scores, hidden_states, layer_idx)

        hidden_states = self.norm(hidden_states)

        probe_logits = None
        if probe_indices is not None:
            row_scores = score_probe_rows(row_scores, hidden_states, -1)
            probe_logits = hidden_states.new_zeros((batch_size, seq_length, self.probe_head.num_labels))
            probe_logits[rows, last_position] = torch.where((row_slot > 0).unsqueeze(-1), row_scores, 0.0)

        return GraniteSwitchModelOutputWithPast(
            last_hidden_state=hidden_states, cache=cache, probe_logits=probe_logits, probe_indices=probe_indices
        )


@auto_docstring
class GraniteSwitchForCausalLM(GraniteSwitchPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    # No TP plan, as the base model has none: sharding the tied head alone, over a replicated embedding, would gather
    # `tp x vocab` logits.
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}
    _fsdp_plan = {"lm_head": "keep_full_weight"}

    def __init__(self, config: GraniteSwitchConfig):
        super().__init__(config)
        self.model = GraniteSwitchModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.logits_scaling = config.logits_scaling
        self.post_init()

    def _apply_probe_verdict(
        self,
        logits: torch.Tensor,
        probe_logits: torch.Tensor,
        probe_indices: torch.Tensor,
        logits_to_keep: int | torch.Tensor,
    ) -> torch.Tensor:
        """
        Report each probe verdict as a label word, by rewriting the logits of its control token: the row is the dtype's
        floor everywhere except at the slot's `probe_label_token_ids`, which receive the head's per-label scores. The
        next token is then one of the label words, so a probe answers through ordinary generation.
        """
        all_probe_indices = probe_indices
        probe_logits = slice_logits_to_keep(probe_logits, logits_to_keep)
        probe_indices = slice_logits_to_keep(probe_indices.unsqueeze(-1), logits_to_keep).squeeze(-1)
        if not is_torchdynamo_compiling() and (probe_indices > 0).sum() != (all_probe_indices > 0).sum():
            raise ValueError(
                "`logits_to_keep` drops the control token of a probe slot, which is where its verdict is "
                "reported. Keep that position, which is the last one of its sequence."
            )

        for slot, label_token_ids in enumerate(self.config.probe_label_token_ids):
            # CODEPATH: a LoRA slot has no label words and reports no verdict.
            if not label_token_ids:
                continue
            # Adapter `slot + 1` reads row `slot`; only the slot's own label count is read, not the columns its head
            # was padded with.
            is_verdict = (probe_indices == slot + 1).unsqueeze(-1)
            scores = probe_logits[..., : len(label_token_ids)].to(logits.dtype)
            logits = logits.masked_fill(is_verdict, torch.finfo(logits.dtype).min)
            logits[..., label_token_ids] = torch.where(is_verdict, scores, logits[..., label_token_ids])
        return logits

    @auto_docstring
    @can_return_tuple
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | CausalLMOutputWithPast:
        r"""
        Example:

        ```python
        >>> from transformers import AutoTokenizer, GraniteSwitchForCausalLM

        >>> model = GraniteSwitchForCausalLM.from_pretrained("ibm-granite/granite-switch-4.1-3b-preview")
        >>> tokenizer = AutoTokenizer.from_pretrained("ibm-granite/granite-switch-4.1-3b-preview")

        >>> # The chat template places the adapter's control token; leave out `adapter_name` to run
        >>> # the base model.
        >>> messages = [{"role": "user", "content": "When was the Eiffel Tower completed?"}]
        >>> documents = [{"doc_id": "1", "text": "The Eiffel Tower was completed in 1889."}]
        >>> inputs = tokenizer.apply_chat_template(
        ...     messages,
        ...     documents=documents,
        ...     adapter_name="answerability",
        ...     add_generation_prompt=True,
        ...     return_tensors="pt",
        ...     return_dict=True,
        ... )

        >>> generate_ids = model.generate(**inputs, max_new_tokens=10)
        >>> tokenizer.decode(generate_ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        ```"""
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )

        hidden_states = slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep)
        logits = self.lm_head(hidden_states) / self.config.logits_scaling

        # CODEPATH: only on a call that holds the control token of a probe slot.
        if outputs.probe_indices is not None:
            logits = self._apply_probe_verdict(logits, outputs.probe_logits, outputs.probe_indices, logits_to_keep)

        loss = None
        if labels is not None:
            loss = self.loss_function(logits, labels, vocab_size=self.config.vocab_size, **kwargs)

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


__all__ = [
    "GraniteSwitchConfig",
    "GraniteSwitchForCausalLM",
    "GraniteSwitchModel",
    "GraniteSwitchPreTrainedModel",
]
