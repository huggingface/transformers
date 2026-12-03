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
"""HyperNix0xV3: Tidepool attention (an exact local window plus salience-pooled chunk summaries in one softmax),
Keel state (a few latent slots rewritten once per chunk) and a SwiGLU or top-k mixture-of-experts feed-forward."""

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
from ..llama.modeling_llama import LlamaRMSNorm, LlamaRotaryEmbedding, rotate_half


@auto_docstring(checkpoint="ray0rf1re/hyperNix.4-nano-hf")
@strict
class HyperNix0xV3Config(PreTrainedConfig):
    r"""
    window_size (`int`, *optional*, defaults to 256):
        Every query attends exactly to the last `window_size` tokens, itself included.
    chunk_size (`int`, *optional*, defaults to 64):
        Tokens before the window are seen as one salience-pooled summary per chunk of `chunk_size` tokens.
    max_summaries (`int`, *optional*, defaults to 0):
        Keep only the most salient summaries, this many per head. `0` keeps every summary.
    num_slots (`int`, *optional*, defaults to 16):
        Latent slots of each layer's Keel state.
    slot_dim (`int`, *optional*):
        Width of a Keel slot. Defaults to `max(16, hidden_size // 2)`.
    num_experts (`int`, *optional*, defaults to 0):
        Routed SwiGLU experts per layer; `0` gives every layer one dense SwiGLU feed-forward.
    num_experts_per_tok (`int`, *optional*, defaults to 2):
        Experts each token is routed to.
    router_aux_loss_coef (`float`, *optional*, defaults to 0.01):
        Weight of the load-balancing loss added to the language-modelling loss in training.
    hidden_dropout (`float`, *optional*, defaults to 0.0):
        Dropout on attention weights and on every residual update.

    Example:

    ```python
    >>> from transformers import HyperNix0xV3Config, HyperNix0xV3ForCausalLM

    >>> configuration = HyperNix0xV3Config()
    >>> model = HyperNix0xV3ForCausalLM(configuration)
    >>> configuration = model.config
    ```"""

    model_type = "hypernix0x_v3"
    default_theta = 500_000.0

    vocab_size: int = 32000
    hidden_size: int = 512
    intermediate_size: int | None = None
    num_hidden_layers: int = 8
    num_attention_heads: int = 8
    num_key_value_heads: int = 2
    head_dim: int | None = None
    max_position_embeddings: int = 8192
    rope_parameters: RopeParameters | dict | None = None
    window_size: int = 256
    chunk_size: int = 64
    max_summaries: int = 0
    num_slots: int = 16
    slot_dim: int | None = None
    num_experts: int = 0
    num_experts_per_tok: int = 2
    router_aux_loss_coef: float = 0.01
    rms_norm_eps: float = 1e-5
    hidden_dropout: float | int = 0.0
    initializer_range: float = 0.02
    pad_token_id: int | None = None
    bos_token_id: int | None = None
    eos_token_id: int | list[int] | None = None
    tie_word_embeddings: bool = True

    def __post_init__(self, **kwargs):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.intermediate_size is None:
            self.intermediate_size = (int(self.hidden_size * 8 / 3) + 63) // 64 * 64
        if self.slot_dim is None:
            self.slot_dim = max(16, self.hidden_size // 2)
        super().__post_init__(**kwargs)

    def validate_architecture(self):
        """Part of `@strict`-powered validation. Validates the architecture of the config."""
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if self.head_dim % 2:
            raise ValueError("head_dim must be even: rotary embeddings rotate pairs")
        if self.window_size < 1 or self.chunk_size < 1:
            raise ValueError("window_size and chunk_size must be at least 1")
        if self.num_experts and not 1 <= self.num_experts_per_tok <= self.num_experts:
            raise ValueError("num_experts_per_tok must be between 1 and num_experts")


class HyperNix0xV3RMSNorm(LlamaRMSNorm):
    pass


class HyperNix0xV3RotaryEmbedding(LlamaRotaryEmbedding):
    pass


def apply_rotary(x, cos, sin):
    """Rotary embeddings on `x` (batch, heads, seq, head_dim); `cos`/`sin` are (batch, seq, head_dim)."""
    return x * cos.unsqueeze(1) + rotate_half(x) * sin.unsqueeze(1)


class HyperNix0xV3TidepoolAttention(nn.Module):
    """One softmax over the exact last `window_size` keys (rotated) and one content summary per earlier chunk."""

    def __init__(self, config: HyperNix0xV3Config, layer_idx: int = 0):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)
        self.salience = nn.Parameter(torch.zeros(self.num_kv_heads, self.head_dim))
        self.gamma = nn.Parameter(torch.full((self.num_heads,), 0.5))
        self.dropout = nn.Dropout(config.hidden_dropout)

    def summaries(self, key_states, value_states):
        """Salience-pooled key, value and log-mass of every complete chunk of `key_states` (batch, kv, seq, dim)."""
        chunk = self.config.chunk_size
        batch, kv_heads, seq_len, dim = key_states.shape
        n = seq_len // chunk
        if n == 0:
            empty = key_states.new_zeros(batch, kv_heads, 0, dim)
            return empty, empty, key_states.new_zeros(batch, kv_heads, 0)
        kc = key_states[:, :, : n * chunk].reshape(batch, kv_heads, n, chunk, dim)
        vc = value_states[:, :, : n * chunk].reshape(batch, kv_heads, n, chunk, dim)
        scores = torch.einsum("bkncd,kd->bknc", kc, self.salience.to(key_states.dtype))
        weights = scores.softmax(-1)
        lse = torch.logsumexp(scores.float(), -1).to(key_states.dtype) - math.log(chunk)
        return torch.einsum("bknc,bkncd->bknd", weights, kc), torch.einsum("bknc,bkncd->bknd", weights, vc), lse

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        config = self.config
        batch, seq_len, _ = hidden_states.shape
        heads, kv_heads, dim = self.num_heads, self.num_kv_heads, self.head_dim
        group = heads // kv_heads
        window, chunk = config.window_size, config.chunk_size
        query = self.q_proj(hidden_states).view(batch, seq_len, heads, dim).transpose(1, 2)
        key = self.k_proj(hidden_states).view(batch, seq_len, kv_heads, dim).transpose(1, 2)
        value = self.v_proj(hidden_states).view(batch, seq_len, kv_heads, dim).transpose(1, 2)
        key_sum, value_sum, lse = self.summaries(key, value)  # content keys: no rotation
        cos, sin = position_embeddings
        query_rot, key_rot = apply_rotary(query, cos, sin), apply_rotary(key, cos, sin)
        scale = 1.0 / math.sqrt(dim)

        pos = kwargs["position_ids"][0]
        local_mask = (pos[None, :] <= pos[:, None]) & (pos[None, :] > pos[:, None] - window)
        local = torch.einsum("bhtd,bhsd->bhts", query_rot, key_rot.repeat_interleave(group, dim=1)) * scale
        local = local.masked_fill(~local_mask, float("-inf"))
        value_rep = value.repeat_interleave(group, dim=1)

        n = key_sum.shape[2]
        if n:
            bias = lse.repeat_interleave(group, dim=1) * self.gamma.view(1, heads, 1).to(lse.dtype)
            far = torch.einsum("bhtd,bhnd->bhtn", query, key_sum.repeat_interleave(group, dim=1)) * scale
            far = far + bias[:, :, None, :]
            # A chunk is seen once it lies wholly before the query's window.
            chunk_end = (torch.arange(n, device=hidden_states.device) + 1) * chunk - 1
            visible = (chunk_end[None, :] <= (pos[:, None] - window))[None, None]
            if config.max_summaries and n > config.max_summaries:
                keep = torch.zeros(batch, heads, n, dtype=torch.bool, device=hidden_states.device)
                keep.scatter_(-1, bias.topk(config.max_summaries, dim=-1).indices, True)
                visible = visible & keep[:, :, None, :]
            far = far.masked_fill(~visible, float("-inf"))
            weights = self.dropout(torch.softmax(torch.cat([local, far], -1).float(), -1).to(hidden_states.dtype))
            attn_output = torch.einsum("bhts,bhsd->bhtd", weights[..., :seq_len], value_rep) + torch.einsum(
                "bhtn,bhnd->bhtd", weights[..., seq_len:], value_sum.repeat_interleave(group, dim=1)
            )
        else:
            weights = self.dropout(torch.softmax(local.float(), -1).to(hidden_states.dtype))
            attn_output = torch.einsum("bhts,bhsd->bhtd", weights, value_rep)
        return self.o_proj(attn_output.transpose(1, 2).reshape(batch, seq_len, heads * dim))


class HyperNix0xV3KeelState(nn.Module):
    """A few latent slots: every token reads them, every completed chunk rewrites them through a keep gate."""

    def __init__(self, config: HyperNix0xV3Config):
        super().__init__()
        self.config = config
        hidden, slot = config.hidden_size, config.slot_dim
        self.init_slots = nn.Parameter(torch.randn(config.num_slots, slot) / math.sqrt(slot))
        self.read_q = nn.Linear(hidden, slot, bias=False)
        self.read_k = nn.Linear(slot, slot, bias=False)
        self.read_v = nn.Linear(slot, slot, bias=False)
        self.read_o = nn.Linear(slot, hidden, bias=False)
        self.write_q = nn.Linear(slot, slot, bias=False)
        self.write_k = nn.Linear(hidden, slot, bias=False)
        self.write_v = nn.Linear(hidden, slot, bias=False)
        self.persist = nn.Linear(hidden, 1)
        self.gate = nn.Linear(2 * slot, slot)
        self.norm = HyperNix0xV3RMSNorm(slot, eps=config.rms_norm_eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch, seq_len, _ = hidden_states.shape
        slot, chunk = self.config.slot_dim, self.config.chunk_size
        state = self.init_slots.to(hidden_states.dtype).expand(batch, -1, -1)
        scale = 1.0 / math.sqrt(slot)
        queries = self.read_q(hidden_states)
        write_keys, write_values = self.write_k(hidden_states), self.write_v(hidden_states)
        log_persist = F.logsigmoid(self.persist(hidden_states)).squeeze(-1)
        outputs = []
        for start in range(0, seq_len, chunk):
            stop = min(seq_len, start + chunk)
            attn = torch.softmax((queries[:, start:stop] @ self.read_k(state).transpose(1, 2)) * scale, -1)
            outputs.append(attn @ self.read_v(state))
            if stop - start == chunk:
                logits = (self.write_q(state) @ write_keys[:, start:stop].transpose(1, 2)) * scale
                write = torch.softmax(logits + log_persist[:, None, start:stop], -1) @ write_values[:, start:stop]
                keep = torch.sigmoid(self.gate(torch.cat([state, write], -1)))
                state = self.norm(keep * state + (1 - keep) * write)
        return self.read_o(torch.cat(outputs, dim=1))


class HyperNix0xV3MLP(nn.Module):
    def __init__(self, config: HyperNix0xV3Config):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class HyperNix0xV3SparseMoeBlock(nn.Module):
    """Top-k routed SwiGLU experts. The router's logits are recorded as `router_logits` for the balance loss."""

    def __init__(self, config: HyperNix0xV3Config):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.router = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.experts = nn.ModuleList(HyperNix0xV3MLP(config) for _ in range(config.num_experts))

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
        return out.reshape(batch, seq_len, hidden)


class HyperNix0xV3DecoderLayer(GradientCheckpointingLayer):
    """RMSNorm → Tidepool → gated residual, RMSNorm → Keel → gated residual, RMSNorm → SwiGLU/MoE → residual."""

    def __init__(self, config: HyperNix0xV3Config, layer_idx: int = 0):
        super().__init__()
        hidden = config.hidden_size
        self.tidepool_norm = HyperNix0xV3RMSNorm(hidden, eps=config.rms_norm_eps)
        self.self_attn = HyperNix0xV3TidepoolAttention(config, layer_idx)
        self.tidepool_gate = nn.Parameter(torch.ones(hidden))
        self.keel_norm = HyperNix0xV3RMSNorm(hidden, eps=config.rms_norm_eps)
        self.keel = HyperNix0xV3KeelState(config)
        self.keel_gate = nn.Parameter(torch.full((hidden,), 0.1))
        self.mlp_norm = HyperNix0xV3RMSNorm(hidden, eps=config.rms_norm_eps)
        self.mlp = HyperNix0xV3SparseMoeBlock(config) if config.num_experts else HyperNix0xV3MLP(config)
        self.dropout = nn.Dropout(config.hidden_dropout)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        position_ids: torch.Tensor,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        attn = self.self_attn(self.tidepool_norm(hidden_states), position_embeddings, position_ids=position_ids)
        hidden_states = hidden_states + self.tidepool_gate * self.dropout(attn)
        hidden_states = hidden_states + self.keel_gate * self.dropout(self.keel(self.keel_norm(hidden_states)))
        return hidden_states + self.dropout(self.mlp(self.mlp_norm(hidden_states)))


@auto_docstring
class HyperNix0xV3PreTrainedModel(PreTrainedModel):
    config: HyperNix0xV3Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["HyperNix0xV3DecoderLayer"]
    _supports_flash_attn = False
    _supports_sdpa = False
    _supports_flex_attn = False
    _supports_attention_backend = False
    _can_record_outputs = {
        "hidden_states": HyperNix0xV3DecoderLayer,
        "router_logits": OutputRecorder(nn.Linear, layer_name="router"),
    }

    def _init_weights(self, module):
        super()._init_weights(module)
        std = self.config.initializer_range
        residual_std = std * (2 * self._depth()) ** -0.5
        if isinstance(module, HyperNix0xV3TidepoolAttention):
            init.normal_(module.o_proj.weight, mean=0.0, std=residual_std)
            init.zeros_(module.salience)
            init.constant_(module.gamma, 0.5)
        elif isinstance(module, HyperNix0xV3KeelState):
            init.normal_(module.init_slots, mean=0.0, std=module.init_slots.shape[-1] ** -0.5)
            init.normal_(module.read_o.weight, mean=0.0, std=residual_std)
            init.constant_(module.gate.bias, 2.0)  # start by remembering
        elif isinstance(module, HyperNix0xV3MLP):
            init.normal_(module.down_proj.weight, mean=0.0, std=residual_std)
        elif isinstance(module, HyperNix0xV3DecoderLayer):
            init.ones_(module.tidepool_gate)
            init.constant_(module.keel_gate, 0.1)

    def _depth(self) -> int:
        return self.config.num_hidden_layers


@auto_docstring
class HyperNix0xV3Model(HyperNix0xV3PreTrainedModel):
    def __init__(self, config: HyperNix0xV3Config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [HyperNix0xV3DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = HyperNix0xV3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = HyperNix0xV3RotaryEmbedding(config=config)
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
                "HyperNix0xV3 does not support padded batches: its chunk summaries would pool padding. "
                "Run sequences of different lengths separately."
            )
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if position_ids is None:
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)
        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        for decoder_layer in self.layers:
            hidden_states = decoder_layer(hidden_states, position_embeddings, position_ids, **kwargs)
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
class HyperNix0xV3ForCausalLM(HyperNix0xV3PreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config: HyperNix0xV3Config):
        super().__init__(config)
        self.model = HyperNix0xV3Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    @classmethod
    def _supports_default_dynamic_cache(cls) -> bool:
        # Tidepool keeps no per-token KV cache: every step recomputes the sequence.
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
        >>> from transformers import AutoTokenizer, HyperNix0xV3ForCausalLM

        >>> model = HyperNix0xV3ForCausalLM.from_pretrained("ray0rf1re/hyperNix.4-nano-hf")
        >>> tokenizer = AutoTokenizer.from_pretrained("ray0rf1re/hyperNix.4-nano-hf")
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


__all__ = ["HyperNix0xV3Config", "HyperNix0xV3PreTrainedModel", "HyperNix0xV3Model", "HyperNix0xV3ForCausalLM"]
