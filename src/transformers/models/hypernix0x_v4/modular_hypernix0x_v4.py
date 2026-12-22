# Copyright 2026 The HyperNix Authors and The HuggingFace Inc. team. All rights reserved.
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
"""HyperNix0xV4: Gated DeltaNet-2 as the main token mixer, sliding-window attention on the layers `layer_types` names,
an Engram hashed n-gram memory at two layers, and a SwiGLU or shared-plus-routed mixture-of-experts feed-forward."""

import math

import torch
import torch.nn.functional as F
from huggingface_hub.dataclasses import strict
from torch import nn

from ... import initialization as init
from ...configuration_utils import PreTrainedConfig
from ...generation import GenerationMixin
from ...modeling_layers import GradientCheckpointingLayer
from ...modeling_outputs import MoeCausalLMOutputWithPast, MoeModelOutputWithPast
from ...modeling_rope_utils import RopeParameters
from ...modeling_utils import PreTrainedModel, slice_logits_to_keep
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring, can_return_tuple
from ...utils.generic import merge_with_config_defaults
from ...utils.output_capturing import OutputRecorder, capture_outputs
from ..llama.modeling_llama import LlamaRMSNorm


@auto_docstring(checkpoint="ray0rf1re/hyperNix.4.1-hf")
@strict
class HyperNix0xV4Config(PreTrainedConfig):
    r"""
    linear_num_heads (`int`, *optional*, defaults to 4):
        Heads of each Gated DeltaNet-2 layer.
    linear_head_dim (`int`, *optional*):
        Key and value width of a Gated DeltaNet-2 head. Defaults to `hidden_size // linear_num_heads`.
    linear_conv_kernel (`int`, *optional*, defaults to 4):
        Width of the causal convolutions on Gated DeltaNet-2's queries, keys and values.
    linear_chunk_size (`int`, *optional*, defaults to 64):
        Tokens per chunk of Gated DeltaNet-2's chunkwise-parallel form.
    erase_range (`float`, *optional*, defaults to 1.0):
        The erase strength `b_t` lies in `[0, erase_range]`; `2.0` is the state-tracking variant.
    decay_floor (`float`, *optional*, defaults to -1.0):
        Floor of the per-token log-decay. `linear_chunk_size * |decay_floor|` must stay at most 80.
    layer_types (`list[str]`, *optional*):
        `"linear_attention"` (Gated DeltaNet-2) or `"sliding_attention"` for each layer, bottom up. Defaults to
        sliding-window attention every second layer, as HyperNix's `attn_every=2`.
    sliding_window (`int`, *optional*, defaults to 2048):
        Tokens each attention query sees, itself included.
    ngram_orders (`list[int]`, *optional*, defaults to `[2, 3]`):
        The n-gram orders the Engram memory looks up; an empty list turns it off.
    ngram_heads (`int`, *optional*, defaults to 4):
        Hash heads per n-gram order.
    ngram_dim (`int`, *optional*):
        Width of one order's lookup, split over its heads. Defaults to `hidden_size // 2`.
    ngram_table_size (`int`, *optional*, defaults to 4099):
        Rows of each hash table: each head's table has the next unused prime above `ngram_table_size - 1` rows.
    ngram_layers (`list[int]`, *optional*):
        Layers that carry the Engram memory. Defaults to an early layer and the middle one.
    ngram_conv (`int`, *optional*, defaults to 4):
        Width of the dilated causal convolution on the memory's output.
    ngram_seed (`int`, *optional*, defaults to 0):
        Seed of the per-layer hash multipliers.
    num_experts (`int`, *optional*, defaults to 0):
        Routed SwiGLU experts per layer; `0` gives every layer one dense SwiGLU feed-forward.
    num_experts_per_tok (`int`, *optional*, defaults to 2):
        Routed experts each token uses.
    num_shared_experts (`int`, *optional*, defaults to 1):
        Experts every token uses, beside the routed ones.
    moe_intermediate_size (`int`, *optional*):
        Width of an expert. Defaults to `max(64, intermediate_size // 2)`.
    router_aux_loss_coef (`float`, *optional*, defaults to 0.01):
        Weight of the load-balancing loss added to the language-modelling loss in training.
    hidden_dropout (`float`, *optional*, defaults to 0.0):
        Dropout on every residual update.

    Example:

    ```python
    >>> from transformers import HyperNix0xV4Config, HyperNix0xV4ForCausalLM

    >>> configuration = HyperNix0xV4Config()
    >>> model = HyperNix0xV4ForCausalLM(configuration)
    >>> configuration = model.config
    ```"""

    model_type = "hypernix0x_v4"
    default_theta = 10_000.0

    vocab_size: int = 47847
    hidden_size: int = 512
    intermediate_size: int | None = None
    num_hidden_layers: int = 8
    max_position_embeddings: int = 4096
    linear_num_heads: int = 4
    linear_head_dim: int | None = None
    linear_conv_kernel: int = 4
    linear_chunk_size: int = 64
    erase_range: float = 1.0
    decay_floor: float = -1.0
    layer_types: list[str] | None = None
    num_attention_heads: int = 8
    num_key_value_heads: int = 2
    head_dim: int | None = None
    sliding_window: int = 2048
    rope_parameters: RopeParameters | dict | None = None
    ngram_orders: list[int] | None = None
    ngram_heads: int = 4
    ngram_dim: int | None = None
    ngram_table_size: int = 4099
    ngram_layers: list[int] | None = None
    ngram_conv: int = 4
    ngram_seed: int = 0
    num_experts: int = 0
    num_experts_per_tok: int = 2
    num_shared_experts: int = 1
    moe_intermediate_size: int | None = None
    router_aux_loss_coef: float = 0.01
    rms_norm_eps: float = 1e-6
    hidden_dropout: float | int = 0.0
    initializer_range: float = 0.02
    pad_token_id: int | None = None
    bos_token_id: int | None = None
    eos_token_id: int | list[int] | None = None
    tie_word_embeddings: bool = True

    def __post_init__(self, **kwargs):
        if self.linear_head_dim is None:
            self.linear_head_dim = self.hidden_size // self.linear_num_heads
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.intermediate_size is None:
            self.intermediate_size = int(64 * math.ceil(8 * self.hidden_size / 3 / 64))
        if self.moe_intermediate_size is None:
            self.moe_intermediate_size = max(64, self.intermediate_size // 2)
        if self.ngram_orders is None:
            self.ngram_orders = [2, 3]
        self.ngram_orders = sorted({int(n) for n in self.ngram_orders})
        if self.ngram_dim is None:
            self.ngram_dim = self.hidden_size // 2
        if self.layer_types is None:
            self.layer_types = [
                "sliding_attention" if (i + 1) % 2 == 0 else "linear_attention" for i in range(self.num_hidden_layers)
            ]
        if self.ngram_layers is None and self.ngram_orders:
            self.ngram_layers = sorted({1 if self.num_hidden_layers >= 4 else 0, self.num_hidden_layers // 2})
        super().__post_init__(**kwargs)

    def validate_architecture(self):
        """Part of `@strict`-powered validation. Validates the architecture of the config."""
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if self.head_dim % 2:
            raise ValueError("head_dim must be even: rotary embeddings rotate pairs")
        if any(n < 2 for n in self.ngram_orders):
            raise ValueError("n-gram orders start at 2 (the token itself is the embedding)")
        if self.ngram_orders and self.ngram_dim % self.ngram_heads:
            raise ValueError("ngram_dim must be divisible by ngram_heads")
        if self.decay_floor >= 0 or self.linear_chunk_size * -self.decay_floor > 80:
            raise ValueError("decay_floor must be negative, with linear_chunk_size * |decay_floor| at most 80")
        if not 0 < self.erase_range <= 2:
            raise ValueError("erase_range must be in (0, 2]")
        if self.num_experts and not 1 <= self.num_experts_per_tok <= self.num_experts:
            raise ValueError("num_experts_per_tok must be between 1 and num_experts")
        if len(self.layer_types) != self.num_hidden_layers or any(
            kind not in ("linear_attention", "sliding_attention") for kind in self.layer_types
        ):
            raise ValueError('layer_types has one "linear_attention" or "sliding_attention" per layer')
        if any(not 0 <= i < self.num_hidden_layers for i in self.ngram_layers or []):
            raise ValueError("ngram_layers must be layer indices")


class HyperNix0xV4RMSNorm(LlamaRMSNorm):
    pass


def apply_rotary_pairs(x: torch.Tensor, positions: torch.Tensor, theta: float) -> torch.Tensor:
    """Rotary embeddings on adjacent channel pairs (as HyperNix rotates them); `x` is (batch, heads, seq, dim)."""
    dim = x.shape[-1]
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, device=x.device, dtype=torch.float32) / dim))
    angles = positions.float()[:, None] * inv[None, :]
    cos, sin = angles.cos()[None, None], angles.sin()[None, None]
    x1, x2 = x.float()[..., 0::2], x.float()[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2).to(x.dtype)


class HyperNix0xV4CausalConv(nn.Module):
    """A depthwise causal 1-D convolution over (batch, seq, channels)."""

    def __init__(self, channels: int, size: int, dilation: int = 1):
        super().__init__()
        self.span = (size - 1) * dilation
        self.conv = nn.Conv1d(channels, channels, size, groups=channels, dilation=dilation, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        padded = F.pad(x.transpose(1, 2), (self.span, 0))
        return self.conv(padded).transpose(1, 2)


def gated_delta_rule_2(query, key, value, decay, erase, write, chunk_size: int):
    """Gated DeltaNet-2's chunkwise-parallel form. `query`, `key`, `decay`, `erase`: (batch, heads, seq, key_dim);
    `value`, `write`: (batch, heads, seq, value_dim). A unit-triangular solve within each chunk, the float32 state
    across chunks."""
    batch, heads, seq_len, key_dim = key.shape
    value_dim = value.shape[-1]
    chunk = min(chunk_size, max(1, seq_len))
    pad = (-seq_len) % chunk
    if pad:
        # Padding has zero keys, queries and gates and no decay: the state passes through it untouched.
        query, key, erase, decay, value, write = (
            F.pad(x, (0, 0, 0, pad)) for x in (query, key, erase, decay, value, write)
        )
    n = (seq_len + pad) // chunk
    query, key, value, decay, erase, write = (
        x.float().reshape(batch, heads, n, chunk, x.shape[-1]) for x in (query, key, value, decay, erase, write)
    )
    cumulative = decay.cumsum(dim=3)
    erase_bar = torch.exp(cumulative) * erase * key
    key_bar = torch.exp(-cumulative) * key
    query_gated = torch.exp(cumulative) * query
    eye = torch.eye(chunk, dtype=torch.float32, device=key.device)
    lower = torch.tril(erase_bar @ key_bar.transpose(-1, -2), diagonal=-1)
    solve = torch.linalg.solve_triangular(eye + lower, eye.expand_as(lower), upper=False, unitriangular=True)
    erase_solved = solve @ erase_bar
    value_solved = solve @ (write * value)
    query_key = torch.tril(query_gated @ key_bar.transpose(-1, -2))
    last = cumulative[:, :, :, -1:, :]
    key_tail = torch.exp(last - cumulative) * key
    chunk_decay = torch.exp(last.squeeze(3))
    state = key.new_zeros(batch, heads, key_dim, value_dim, dtype=torch.float32)
    outputs = []
    for i in range(n):
        residual = value_solved[:, :, i] - erase_solved[:, :, i] @ state
        outputs.append(query_gated[:, :, i] @ state + query_key[:, :, i] @ residual)
        state = chunk_decay[:, :, i, :, None] * state + key_tail[:, :, i].transpose(-1, -2) @ residual
    return torch.stack(outputs, dim=2).reshape(batch, heads, n * chunk, value_dim)[:, :, :seq_len]


class HyperNix0xV4GatedDeltaNet(nn.Module):
    """Gated DeltaNet-2: a delta-rule state with separate key-side erase and value-side write gates."""

    def __init__(self, config: HyperNix0xV4Config, layer_idx: int = 0):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        hidden, heads, dim = config.hidden_size, config.linear_num_heads, config.linear_head_dim
        self.q_proj = nn.Linear(hidden, heads * dim, bias=False)
        self.k_proj = nn.Linear(hidden, heads * dim, bias=False)
        self.v_proj = nn.Linear(hidden, heads * dim, bias=False)
        self.erase_proj = nn.Linear(hidden, heads * dim, bias=False)
        self.write_proj = nn.Linear(hidden, heads * dim, bias=False)
        self.decay_proj = nn.Linear(hidden, heads * dim, bias=False)
        self.gate_proj = nn.Linear(hidden, heads * dim, bias=False)
        self.o_proj = nn.Linear(heads * dim, hidden, bias=False)
        self.q_conv = HyperNix0xV4CausalConv(heads * dim, config.linear_conv_kernel)
        self.k_conv = HyperNix0xV4CausalConv(heads * dim, config.linear_conv_kernel)
        self.v_conv = HyperNix0xV4CausalConv(heads * dim, config.linear_conv_kernel)
        self.A_log = nn.Parameter(torch.log(torch.linspace(1.0, 16.0, heads)))
        self.dt_bias = nn.Parameter(torch.zeros(heads * dim))
        self.o_norm = HyperNix0xV4RMSNorm(dim, eps=config.rms_norm_eps)

    def forward(self, hidden_states: torch.Tensor, **kwargs: Unpack[TransformersKwargs]) -> torch.Tensor:
        config = self.config
        batch, seq_len, _ = hidden_states.shape
        heads, dim = config.linear_num_heads, config.linear_head_dim

        def split(x):
            return x.view(batch, seq_len, heads, dim).transpose(1, 2)

        query = F.normalize(split(F.silu(self.q_conv(self.q_proj(hidden_states)))).float(), dim=-1) * dim**-0.5
        key = F.normalize(split(F.silu(self.k_conv(self.k_proj(hidden_states)))).float(), dim=-1)
        value = split(F.silu(self.v_conv(self.v_proj(hidden_states)))).float()
        erase = split(torch.sigmoid(self.erase_proj(hidden_states)).float()) * config.erase_range
        write = split(torch.sigmoid(self.write_proj(hidden_states)).float())
        rate = F.softplus(self.decay_proj(hidden_states).float() + self.dt_bias.float())
        decay = split((-torch.exp(self.A_log.float()).repeat_interleave(dim) * rate).clamp(min=config.decay_floor))
        output = gated_delta_rule_2(query, key, value, decay, erase, write, config.linear_chunk_size)
        output = self.o_norm(output.to(hidden_states.dtype)).transpose(1, 2).reshape(batch, seq_len, heads * dim)
        return self.o_proj(output * F.silu(self.gate_proj(hidden_states)))


class HyperNix0xV4SlidingWindowAttention(nn.Module):
    """Grouped-query attention over the last `sliding_window` tokens."""

    def __init__(self, config: HyperNix0xV4Config, layer_idx: int = 0):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        hidden, heads, kv_heads, dim = (
            config.hidden_size,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim,
        )
        self.q_proj = nn.Linear(hidden, heads * dim, bias=False)
        self.k_proj = nn.Linear(hidden, kv_heads * dim, bias=False)
        self.v_proj = nn.Linear(hidden, kv_heads * dim, bias=False)
        self.o_proj = nn.Linear(heads * dim, hidden, bias=False)

    def forward(
        self, hidden_states: torch.Tensor, position_ids: torch.Tensor, **kwargs: Unpack[TransformersKwargs]
    ) -> torch.Tensor:
        config = self.config
        batch, seq_len, _ = hidden_states.shape
        heads, kv_heads, dim = config.num_attention_heads, config.num_key_value_heads, config.head_dim
        theta = config.rope_parameters["rope_theta"]
        positions = position_ids[0]
        query = self.q_proj(hidden_states).view(batch, seq_len, heads, dim).transpose(1, 2)
        key = self.k_proj(hidden_states).view(batch, seq_len, kv_heads, dim).transpose(1, 2)
        value = self.v_proj(hidden_states).view(batch, seq_len, kv_heads, dim).transpose(1, 2)
        query, key = apply_rotary_pairs(query, positions, theta), apply_rotary_pairs(key, positions, theta)
        group = heads // kv_heads
        key, value = key.repeat_interleave(group, dim=1), value.repeat_interleave(group, dim=1)
        mask = (positions[None, :] <= positions[:, None]) & (
            positions[None, :] > positions[:, None] - config.sliding_window
        )
        output = F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
        return self.o_proj(output.transpose(1, 2).reshape(batch, seq_len, heads * dim))


class HyperNix0xV4MLP(nn.Module):
    def __init__(self, config: HyperNix0xV4Config, intermediate_size: int | None = None):
        super().__init__()
        intermediate_size = intermediate_size or config.intermediate_size
        self.gate_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, config.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class HyperNix0xV4SparseMoeBlock(nn.Module):
    """Shared experts every token uses plus top-k routed ones. The router's logits are recorded as
    `router_logits` for the balance loss."""

    def __init__(self, config: HyperNix0xV4Config):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.router = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.experts = nn.ModuleList(
            HyperNix0xV4MLP(config, config.moe_intermediate_size) for _ in range(config.num_experts)
        )
        self.shared = nn.ModuleList(
            HyperNix0xV4MLP(config, config.moe_intermediate_size) for _ in range(config.num_shared_experts)
        )

    def forward(self, hidden_states):
        batch, seq_len, hidden = hidden_states.shape
        flat = hidden_states.reshape(-1, hidden)
        probs = self.router(flat).float().softmax(-1)
        weights, chosen = probs.topk(self.top_k, dim=-1)
        weights = (weights / weights.sum(-1, keepdim=True)).to(hidden_states.dtype)
        out = torch.zeros_like(flat)
        for index, expert in enumerate(self.experts):
            # No branch on how many rows were routed here (it would stop torch.export): an empty selection adds nothing
            rows, slot = (chosen == index).nonzero(as_tuple=True)
            out[rows] += expert(flat[rows]) * weights[rows, slot, None]
        for expert in self.shared:
            out = out + expert(flat)
        return out.reshape(batch, seq_len, hidden)


def next_prime(n: int, taken: set[int]) -> int:
    """The smallest prime above `n` that is not in `taken`."""
    candidate = n + 1
    while candidate < 2 or any(candidate % f == 0 for f in range(2, math.isqrt(candidate) + 1)) or candidate in taken:
        candidate += 1
    return candidate


class HyperNix0xV4Engram(nn.Module):
    """Hashed 2..N-gram lookups over the (compressed) token ids, gated by the hidden state, convolved, and added to
    the residual stream."""

    def __init__(self, config: HyperNix0xV4Config, layer_idx: int, taken: set[int]):
        super().__init__()
        self.config = config
        self.orders = list(config.ngram_orders)
        heads, head_dim = config.ngram_heads, config.ngram_dim // config.ngram_heads
        sizes, previous = [], config.ngram_table_size - 1
        for _ in range(len(self.orders) * heads):
            previous = next_prime(previous, taken)
            taken.add(previous)
            sizes.append(previous)
        # Kept as Python values too, so `_init_weights` can refill the buffers of a model built on the meta device.
        self.layer_idx = layer_idx
        self.table_sizes = sizes
        self.register_buffer("sizes", torch.tensor(sizes, dtype=torch.long), persistent=True)
        self.register_buffer("offsets", self.table_offsets(), persistent=True)
        self.table = nn.Embedding(sum(sizes), head_dim)
        self.register_buffer("multipliers", self.hash_multipliers(), persistent=True)
        width = len(self.orders) * heads * head_dim
        hidden = config.hidden_size
        self.key_proj = nn.Linear(width, hidden, bias=False)
        self.value_proj = nn.Linear(width, hidden, bias=False)
        self.h_norm = HyperNix0xV4RMSNorm(hidden, eps=config.rms_norm_eps)
        self.k_norm = HyperNix0xV4RMSNorm(hidden, eps=config.rms_norm_eps)
        self.v_norm = HyperNix0xV4RMSNorm(hidden, eps=config.rms_norm_eps)
        self.conv = HyperNix0xV4CausalConv(hidden, config.ngram_conv, dilation=max(self.orders))

    def table_offsets(self) -> torch.Tensor:
        return torch.tensor([0, *self.table_sizes[:-1]], dtype=torch.long).cumsum(0)

    def hash_multipliers(self) -> torch.Tensor:
        """Odd multipliers, fixed per layer, small enough that token * multiplier stays inside int64."""
        bound = (2**63 - 1) // max(2, self.config.vocab_size)
        generator = torch.Generator().manual_seed(self.config.ngram_seed + 10007 * self.layer_idx)
        return torch.randint(0, max(2, bound // 2), (max(self.orders),), generator=generator, dtype=torch.long) * 2 + 1

    def row_ids(self, tokens: torch.Tensor, pad: int) -> torch.Tensor:
        """(batch, seq) compressed token ids -> (batch, seq, orders * heads) rows of the table."""
        batch, seq_len = tokens.shape
        longest = max(self.orders)
        full = torch.cat([tokens.new_full((batch, longest - 1), pad), tokens], dim=1)
        ids = []
        for i, order in enumerate(self.orders):
            mix = full[:, longest - 1 :] * self.multipliers[0]
            for j in range(1, order):
                mix = torch.bitwise_xor(
                    mix, full[:, longest - 1 - j : longest - 1 - j + seq_len] * self.multipliers[j]
                )
            for head in range(self.config.ngram_heads):
                slot = i * self.config.ngram_heads + head
                ids.append(torch.remainder(mix, self.sizes[slot]) + self.offsets[slot])
        return torch.stack(ids, dim=-1)

    def forward(self, hidden_states: torch.Tensor, tokens: torch.Tensor, pad: int) -> torch.Tensor:
        embedded = self.table(self.row_ids(tokens, pad)).flatten(-2).to(hidden_states.dtype)
        key, value = self.key_proj(embedded), self.value_proj(embedded)
        score = (self.h_norm(hidden_states).float() * self.k_norm(key).float()).sum(-1) / math.sqrt(
            hidden_states.shape[-1]
        )
        score = score.abs().clamp_min(1e-6).sqrt() * score.sign()  # Engram's signed square root
        gated = torch.sigmoid(score)[..., None].to(hidden_states.dtype) * value
        return F.silu(self.conv(self.v_norm(gated))) + gated


class HyperNix0xV4DecoderLayer(GradientCheckpointingLayer):
    """[Engram] → RMSNorm → Gated DeltaNet-2 or sliding-window attention → residual, RMSNorm → SwiGLU/MoE → residual."""

    def __init__(self, config: HyperNix0xV4Config, layer_idx: int = 0, taken: set[int] | None = None):
        super().__init__()
        self.layer_type = config.layer_types[layer_idx]
        has_engram = bool(config.ngram_orders) and layer_idx in (config.ngram_layers or [])
        self.engram = (
            HyperNix0xV4Engram(config, layer_idx, taken if taken is not None else set()) if has_engram else None
        )
        self.mix_norm = HyperNix0xV4RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        if self.layer_type == "linear_attention":
            self.mixer = HyperNix0xV4GatedDeltaNet(config, layer_idx)
        else:
            self.mixer = HyperNix0xV4SlidingWindowAttention(config, layer_idx)
        self.ffn_norm = HyperNix0xV4RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.ffn = HyperNix0xV4SparseMoeBlock(config) if config.num_experts else HyperNix0xV4MLP(config)
        self.dropout = nn.Dropout(config.hidden_dropout)

    def forward(
        self,
        hidden_states: torch.Tensor,
        tokens: torch.Tensor,
        pad: int,
        position_ids: torch.Tensor,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        if self.engram is not None:
            hidden_states = hidden_states + self.engram(hidden_states, tokens, pad)
        normed = self.mix_norm(hidden_states)
        if self.layer_type == "linear_attention":
            mixed = self.mixer(normed)
        else:
            mixed = self.mixer(normed, position_ids)
        hidden_states = hidden_states + self.dropout(mixed)
        return hidden_states + self.dropout(self.ffn(self.ffn_norm(hidden_states)))


@auto_docstring
class HyperNix0xV4PreTrainedModel(PreTrainedModel):
    config: HyperNix0xV4Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["HyperNix0xV4DecoderLayer"]
    _supports_flash_attn = False
    _supports_sdpa = False
    _supports_flex_attn = False
    _supports_attention_backend = False
    _can_record_outputs = {
        "hidden_states": HyperNix0xV4DecoderLayer,
        "router_logits": OutputRecorder(nn.Linear, layer_name="router"),
    }

    def _init_weights(self, module):
        super()._init_weights(module)
        std = self.config.initializer_range
        residual_std = std * (2 * self.config.num_hidden_layers) ** -0.5
        if isinstance(module, (HyperNix0xV4GatedDeltaNet, HyperNix0xV4SlidingWindowAttention)):
            init.normal_(module.o_proj.weight, mean=0.0, std=residual_std)
        if isinstance(module, HyperNix0xV4GatedDeltaNet):
            heads, dim = self.config.linear_num_heads, self.config.linear_head_dim
            init.copy_(module.A_log, torch.log(torch.linspace(1.0, 16.0, heads)))
            # Decay rates from 1e-3 to 1e-1, through an inverse softplus (as Mamba-2 starts them).
            dt = torch.exp(torch.empty(heads * dim).uniform_(math.log(1e-3), math.log(1e-1)))
            init.copy_(module.dt_bias, dt + torch.log(-torch.expm1(-dt)))
        elif isinstance(module, HyperNix0xV4MLP):
            init.normal_(module.down_proj.weight, mean=0.0, std=residual_std)
        elif isinstance(module, HyperNix0xV4Engram):
            init.zeros_(module.conv.conv.weight)
            init.copy_(module.sizes, torch.tensor(module.table_sizes, dtype=torch.long))
            init.copy_(module.offsets, module.table_offsets())
            init.copy_(module.multipliers, module.hash_multipliers())
        elif isinstance(module, HyperNix0xV4Model):
            init.copy_(module.compress, torch.arange(self.config.vocab_size, dtype=torch.long))


@auto_docstring
class HyperNix0xV4Model(HyperNix0xV4PreTrainedModel):
    def __init__(self, config: HyperNix0xV4Config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        taken: set[int] = set()
        self.layers = nn.ModuleList(
            [HyperNix0xV4DecoderLayer(config, layer_idx, taken) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = HyperNix0xV4RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        # Engram's token compression: token id -> the id of its case/accent/spacing-normalised form. HyperNix
        # computes it from the tokenizer and saves it with the weights; it is the identity until then.
        self.register_buffer("compress", torch.arange(config.vocab_size, dtype=torch.long), persistent=True)
        self.gradient_checkpointing = False
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> MoeModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if attention_mask is not None and attention_mask.dim() == 2 and not bool(attention_mask.all()):
            raise ValueError(
                "HyperNix0xV4 does not support padded batches: Gated DeltaNet-2's state would read the padding. "
                "Run sequences of different lengths separately."
            )
        if input_ids is None and any(layer.engram is not None for layer in self.layers):
            raise ValueError("HyperNix0xV4's Engram memory looks up token ids: pass input_ids, not inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if position_ids is None:
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)
        tokens = None
        if input_ids is not None:
            # Ids added after the compression map was made (resized embeddings) stand for themselves.
            known = input_ids < self.compress.shape[0]
            tokens = torch.where(known, self.compress[input_ids.clamp(max=self.compress.shape[0] - 1)], input_ids)
        pad = int(self.compress[0])  # HyperNix pads the n-gram history with token 0
        hidden_states = inputs_embeds
        for decoder_layer in self.layers:
            hidden_states = decoder_layer(hidden_states, tokens, pad, position_ids, **kwargs)
        return MoeModelOutputWithPast(last_hidden_state=self.norm(hidden_states))


def router_balance_loss(router_logits, top_k: int) -> torch.Tensor | None:
    """Switch-style load balance, per router call: `num_experts * sum(load * mean probability)`, averaged."""
    if not router_logits:
        return None
    losses = []
    for logits in router_logits:
        probs = logits.reshape(-1, logits.shape[-1]).float().softmax(-1)
        chosen = probs.topk(top_k, dim=-1).indices.reshape(-1)
        load = torch.bincount(chosen, minlength=probs.shape[-1]).to(probs.dtype) / chosen.numel()
        losses.append(probs.shape[-1] * (load * probs.mean(0)).sum())
    return torch.stack(losses).mean()


@auto_docstring
class HyperNix0xV4ForCausalLM(HyperNix0xV4PreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config: HyperNix0xV4Config):
        super().__init__(config)
        self.model = HyperNix0xV4Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    @classmethod
    def _supports_default_dynamic_cache(cls) -> bool:
        # The recurrent state, convolutions and n-gram history are not a per-token KV cache: every step recomputes
        # the sequence.
        return False

    def prepare_inputs_for_generation(self, input_ids, next_sequence_length=None, **kwargs):
        # Without a cache, every step runs on the whole sequence so far.
        kwargs.pop("use_cache", None)
        return super().prepare_inputs_for_generation(input_ids, next_sequence_length=None, **kwargs)

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> MoeCausalLMOutputWithPast:
        r"""
        Example:

        ```python
        >>> from transformers import AutoTokenizer, HyperNix0xV4ForCausalLM

        >>> model = HyperNix0xV4ForCausalLM.from_pretrained("ray0rf1re/hyperNix.4.1-hf")
        >>> tokenizer = AutoTokenizer.from_pretrained("ray0rf1re/hyperNix.4.1-hf")
        >>> inputs = tokenizer("The tide pool", return_tensors="pt")
        >>> generate_ids = model.generate(inputs.input_ids, max_new_tokens=20)
        ```"""
        balance = self.training and labels is not None and bool(self.config.num_experts)
        if balance:
            kwargs["output_router_logits"] = True
        outputs: MoeModelOutputWithPast = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
        hidden_states = slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep)
        logits = self.lm_head(hidden_states)
        loss = aux_loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)
            if balance:
                aux_loss = router_balance_loss(outputs.router_logits, self.config.num_experts_per_tok)
                if aux_loss is not None:
                    loss = loss + self.config.router_aux_loss_coef * aux_loss.to(loss.device)
        return MoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=aux_loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            router_logits=outputs.router_logits,
        )


__all__ = ["HyperNix0xV4Config", "HyperNix0xV4PreTrainedModel", "HyperNix0xV4Model", "HyperNix0xV4ForCausalLM"]
