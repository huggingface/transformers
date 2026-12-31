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
"""HyperNix0xV4.2: HyperNix0xV4.1 with value residuals, gated attention and QK-norm on its sliding-window layers,
Canon layers, and LayerNorm scaling by depth."""

import torch
import torch.nn.functional as F
from huggingface_hub.dataclasses import strict
from torch import nn

from ... import initialization as init
from ...modeling_outputs import MoeCausalLMOutputWithPast, MoeModelOutputWithPast
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring, can_return_tuple
from ...utils.generic import merge_with_config_defaults
from ...utils.output_capturing import capture_outputs
from ..hypernix0x_v4.modeling_hypernix0x_v4 import apply_rotary_pairs
from ..hypernix0x_v4_1.configuration_hypernix0x_v4_1 import HyperNix0xV41Config
from ..hypernix0x_v4_1.modeling_hypernix0x_v4_1 import (
    HyperNix0xV41CausalConv,
    HyperNix0xV41DecoderLayer,
    HyperNix0xV41Engram,
    HyperNix0xV41ForCausalLM,
    HyperNix0xV41GatedDeltaNet,
    HyperNix0xV41KeelState,
    HyperNix0xV41MLP,
    HyperNix0xV41Model,
    HyperNix0xV41PreTrainedModel,
    HyperNix0xV41RMSNorm,
    HyperNix0xV41RotaryEmbedding,
    HyperNix0xV41SlidingWindowAttention,
    HyperNix0xV41SparseMoeBlock,
    HyperNix0xV41TidepoolAttention,
)


@auto_docstring(checkpoint="ray0rf1re/hyperNix.4.1-hf")
@strict
class HyperNix0xV42Config(HyperNix0xV41Config):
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
    layer_types (`list[str]`, *optional*):
        `"linear_attention"` (Gated DeltaNet-2) or `"sliding_attention"` for each layer, bottom up. Defaults to
        attention every second layer.
    tidepool_layers (`list[int]`, *optional*):
        The attention layers that are Tidepool attention (with a Keel state) rather than plain sliding-window
        attention. Defaults to every second attention layer, starting with the second.
    chunk_size (`int`, *optional*, defaults to 64):
        Tidepool's summary chunk, and the interval at which Keel rewrites its slots.
    max_summaries (`int`, *optional*, defaults to 0):
        Keep only the most salient Tidepool summaries, this many per head. `0` keeps every summary.
    num_slots (`int`, *optional*, defaults to 16):
        Latent slots of each Tidepool layer's Keel state.
    slot_dim (`int`, *optional*):
        Width of a Keel slot. Defaults to `hidden_size // 2`.
    num_prelude_layers (`int`, *optional*):
        Layers run once before the core. Defaults to `num_hidden_layers // 4`.
    num_coda_layers (`int`, *optional*):
        Layers run once after the core. Defaults to `num_hidden_layers // 4`.
    num_loops (`int`, *optional*, defaults to 2):
        Passes through the core, with shared weights.
    max_loops (`int`, *optional*):
        Most passes `forward(loops=...)` accepts (loop embeddings kept). Defaults to `2 * num_loops`.
    value_residual (`bool`, *optional*, defaults to `True`):
        Every sliding-window attention layer after the first mixes its values with the first one's,
        `v = a * v + (1 - a) * v_first`, with `a` a learned per-layer share (ResFormer).
    attn_gate (`bool`, *optional*, defaults to `True`):
        A sigmoid gate per attention head, computed from the layer's input, scales that head's output before the
        output projection (Gated Attention).
    qk_norm (`bool`, *optional*, defaults to `True`):
        RMS-normalise queries and keys per head, before the rotary embedding.
    canon_kernel (`int`, *optional*, defaults to 4):
        Width of the Canon layers: causal depthwise convolutions added after the norm in front of the token mixer and
        in front of the feed-forward block. `0` turns them off.
    ln_scaling (`bool`, *optional*, defaults to `True`):
        Scale each norm's output by `1 / sqrt(layer + 1)`.

    Example:

    ```python
    >>> from transformers import HyperNix0xV42Config, HyperNix0xV42ForCausalLM

    >>> configuration = HyperNix0xV42Config()
    >>> model = HyperNix0xV42ForCausalLM(configuration)
    >>> configuration = model.config
    ```"""

    model_type = "hypernix0x_v4_2"

    value_residual: bool = True
    attn_gate: bool = True
    qk_norm: bool = True
    canon_kernel: int = 4
    ln_scaling: bool = True

    def validate_architecture(self):
        """Part of `@strict`-powered validation. Validates the architecture of the config."""
        if self.canon_kernel < 0:
            raise ValueError("canon_kernel is 0 (off) or a width of at least 1 token")
        super().validate_architecture()


class HyperNix0xV42RMSNorm(HyperNix0xV41RMSNorm):
    pass


class HyperNix0xV42RotaryEmbedding(HyperNix0xV41RotaryEmbedding):
    pass


class HyperNix0xV42CausalConv(HyperNix0xV41CausalConv):
    pass


class HyperNix0xV42GatedDeltaNet(HyperNix0xV41GatedDeltaNet):
    pass


class HyperNix0xV42TidepoolAttention(HyperNix0xV41TidepoolAttention):
    pass


class HyperNix0xV42KeelState(HyperNix0xV41KeelState):
    pass


class HyperNix0xV42MLP(HyperNix0xV41MLP):
    pass


class HyperNix0xV42SparseMoeBlock(HyperNix0xV41SparseMoeBlock):
    pass


class HyperNix0xV42Engram(HyperNix0xV41Engram):
    pass


class HyperNix0xV42SlidingWindowAttention(HyperNix0xV41SlidingWindowAttention):
    """Sliding-window attention with QK-norm, a per-head output gate and a value residual. `shared` is the model's
    per-call scratch: the first sliding-window layer, on its first run, stores its values there (`stores=True`), and
    every later run of a sliding-window layer mixes them in. Which run stores is fixed by position, not by what is in
    `shared`, so recomputing a layer for gradient checkpointing does what its first run did."""

    def __init__(self, config: HyperNix0xV42Config, layer_idx: int = 0):
        super().__init__(config, layer_idx)
        dim = config.head_dim
        self.q_norm = HyperNix0xV42RMSNorm(dim, eps=config.rms_norm_eps) if config.qk_norm else None
        self.k_norm = HyperNix0xV42RMSNorm(dim, eps=config.rms_norm_eps) if config.qk_norm else None
        self.gate_proj = (
            nn.Linear(config.hidden_size, config.num_attention_heads, bias=True) if config.attn_gate else None
        )
        self.v_mix = nn.Parameter(torch.zeros(())) if config.value_residual else None

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        shared: dict | None = None,
        stores: bool = False,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        config = self.config
        batch, seq_len, _ = hidden_states.shape
        heads, kv_heads, dim = config.num_attention_heads, config.num_key_value_heads, config.head_dim
        theta = config.rope_parameters["rope_theta"]
        positions = position_ids[0]
        query = self.q_proj(hidden_states).view(batch, seq_len, heads, dim)
        key = self.k_proj(hidden_states).view(batch, seq_len, kv_heads, dim)
        if self.q_norm is not None and self.k_norm is not None:
            query, key = self.q_norm(query), self.k_norm(key)
        query = apply_rotary_pairs(query.transpose(1, 2), positions, theta)
        key = apply_rotary_pairs(key.transpose(1, 2), positions, theta)
        value = self.v_proj(hidden_states).view(batch, seq_len, kv_heads, dim).transpose(1, 2)
        if self.v_mix is not None and shared is not None:
            if stores:
                shared["first_values"] = value
            elif "first_values" in shared:
                share = torch.sigmoid(self.v_mix)
                value = share * value + (1 - share) * shared["first_values"]
        group = heads // kv_heads
        key, value = key.repeat_interleave(group, dim=1), value.repeat_interleave(group, dim=1)
        mask = (positions[None, :] <= positions[:, None]) & (
            positions[None, :] > positions[:, None] - config.sliding_window
        )
        output = F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
        if self.gate_proj is not None:
            output = output * torch.sigmoid(self.gate_proj(hidden_states)).transpose(1, 2).unsqueeze(-1)
        return self.o_proj(output.transpose(1, 2).reshape(batch, seq_len, heads * dim))


class HyperNix0xV42DecoderLayer(HyperNix0xV41DecoderLayer):
    """[Engram] → RMSNorm → [Canon] → token mixer → residual, [RMSNorm → Keel → gated residual], RMSNorm → [Canon]
    → SwiGLU/MoE → residual; every norm's output scaled by `1 / sqrt(layer + 1)` with `ln_scaling`."""

    def __init__(self, config: HyperNix0xV42Config, layer_idx: int = 0, taken: set[int] | None = None):
        nn.Module.__init__(self)
        self.gradient_checkpointing = False
        self.layer_type = config.layer_types[layer_idx]
        if layer_idx in config.tidepool_layers:
            self.layer_type = "tidepool_attention"
        self.scale = (layer_idx + 1) ** -0.5 if config.ln_scaling else 1.0
        has_engram = bool(config.ngram_orders) and layer_idx in (config.ngram_layers or [])
        self.engram = (
            HyperNix0xV42Engram(config, layer_idx, taken if taken is not None else set()) if has_engram else None
        )
        self.mix_norm = HyperNix0xV42RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.keel = None
        if self.layer_type == "linear_attention":
            self.mixer = HyperNix0xV42GatedDeltaNet(config, layer_idx)
        elif self.layer_type == "sliding_attention":
            self.mixer = HyperNix0xV42SlidingWindowAttention(config, layer_idx)
        else:
            self.mixer = HyperNix0xV42TidepoolAttention(config, layer_idx)
            self.mem_norm = HyperNix0xV42RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.keel = HyperNix0xV42KeelState(config)
            self.mem_gate = nn.Parameter(torch.full((config.hidden_size,), 0.1))
        self.ffn_norm = HyperNix0xV42RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.ffn = HyperNix0xV42SparseMoeBlock(config) if config.num_experts else HyperNix0xV42MLP(config)
        kernel = config.canon_kernel
        self.canon_a = HyperNix0xV42CausalConv(config.hidden_size, kernel) if kernel else None
        self.canon_c = HyperNix0xV42CausalConv(config.hidden_size, kernel) if kernel else None
        self.dropout = nn.Dropout(config.hidden_dropout)

    def forward(
        self,
        hidden_states: torch.Tensor,
        tokens: torch.Tensor,
        pad: int,
        position_ids: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        shared: dict | None = None,
        stores: bool = False,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        if self.engram is not None:
            hidden_states = hidden_states + self.engram(hidden_states, tokens, pad)
        normed = self.mix_norm(hidden_states) * self.scale
        if self.canon_a is not None:
            normed = normed + self.canon_a(normed)
        if self.layer_type == "linear_attention":
            mixed = self.mixer(normed)
        elif self.layer_type == "sliding_attention":
            mixed = self.mixer(normed, position_ids, shared, stores)
        else:
            mixed = self.mixer(normed, position_embeddings, position_ids=position_ids)
        hidden_states = hidden_states + self.dropout(mixed)
        if self.keel is not None:
            memory = self.keel(self.mem_norm(hidden_states) * self.scale)
            hidden_states = hidden_states + self.mem_gate * self.dropout(memory)
        normed = self.ffn_norm(hidden_states) * self.scale
        if self.canon_c is not None:
            normed = normed + self.canon_c(normed)
        return hidden_states + self.dropout(self.ffn(normed))


@auto_docstring
class HyperNix0xV42PreTrainedModel(HyperNix0xV41PreTrainedModel):
    _no_split_modules = ["HyperNix0xV42DecoderLayer"]

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, HyperNix0xV42SlidingWindowAttention):
            if module.gate_proj is not None:
                init.zeros_(module.gate_proj.bias)
            if module.v_mix is not None:
                init.zeros_(module.v_mix)
        elif isinstance(module, HyperNix0xV42DecoderLayer):
            # A new model starts as V4.1 would: the Canon convolutions add nothing yet.
            for canon in (module.canon_a, module.canon_c):
                if canon is not None:
                    init.zeros_(canon.conv.weight)


@auto_docstring
class HyperNix0xV42Model(HyperNix0xV41Model):
    def __init__(self, config: HyperNix0xV42Config):
        HyperNix0xV42PreTrainedModel.__init__(self, config)
        self.padding_idx = config.pad_token_id
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        taken: set[int] = set()
        self.layers = nn.ModuleList(
            [HyperNix0xV42DecoderLayer(config, layer_idx, taken) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = HyperNix0xV42RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.register_buffer("compress", torch.arange(config.vocab_size, dtype=torch.long), persistent=True)
        self.gradient_checkpointing = False
        self.inject_norm = HyperNix0xV42RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.inject_scale = nn.Parameter(torch.full((config.hidden_size,), 0.1))
        self.loop_embed = nn.Embedding(config.max_loops, config.hidden_size)
        self.rotary_emb = HyperNix0xV42RotaryEmbedding(config=config)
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
        loops: int | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> MoeModelOutputWithPast:
        r"""
        loops (`int`, *optional*):
            Passes through the core for this call, from 1 to `config.max_loops`. Defaults to `config.num_loops`.
        """
        config = self.config
        loops = loops or config.num_loops
        if not 1 <= loops <= config.max_loops:
            raise ValueError(f"loops must be between 1 and {config.max_loops}")
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if attention_mask is not None and attention_mask.dim() == 2 and not bool(attention_mask.all()):
            raise ValueError(
                "HyperNix0xV4.2 does not support padded batches: Gated DeltaNet-2's state and Tidepool's chunk "
                "summaries would read the padding. Run sequences of different lengths separately."
            )
        if input_ids is None and any(layer.engram is not None for layer in self.layers):
            raise ValueError("HyperNix0xV4.2's Engram memory looks up token ids: pass input_ids, not inputs_embeds")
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
        position_embeddings = self.rotary_emb(inputs_embeds, position_ids)
        shared: dict = {}  # the first sliding-window layer's values, for the value residual
        sliding = [i for i, layer in enumerate(self.layers) if layer.layer_type == "sliding_attention"]
        first_sliding = sliding[0] if sliding else -1

        def run(index, hidden, first_run=True):
            stores = index == first_sliding and first_run
            return self.layers[index](hidden, tokens, pad, position_ids, position_embeddings, shared, stores, **kwargs)

        prelude, coda = config.num_prelude_layers, config.num_coda_layers
        core = config.num_hidden_layers - prelude - coda
        hidden_states = inputs_embeds
        for index in range(prelude):
            hidden_states = run(index, hidden_states)
        injected = self.inject_norm(hidden_states) * self.inject_scale
        for loop in range(loops):
            hidden_states = hidden_states + injected + self.loop_embed.weight[loop]
            for index in range(prelude, prelude + core):
                hidden_states = run(index, hidden_states, first_run=loop == 0)
        for index in range(config.num_hidden_layers - coda, config.num_hidden_layers):
            hidden_states = run(index, hidden_states)
        return MoeModelOutputWithPast(last_hidden_state=self.norm(hidden_states))


@auto_docstring
class HyperNix0xV42ForCausalLM(HyperNix0xV41ForCausalLM):
    def __init__(self, config: HyperNix0xV42Config):
        HyperNix0xV42PreTrainedModel.__init__(self, config)
        self.model = HyperNix0xV42Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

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
        loops: int | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> MoeCausalLMOutputWithPast:
        r"""
        loops (`int`, *optional*):
            Passes through the core for this call, from 1 to `config.max_loops`. Defaults to `config.num_loops`.

        Example:

        ```python
        >>> from transformers import AutoTokenizer, HyperNix0xV42ForCausalLM

        >>> model = HyperNix0xV42ForCausalLM.from_pretrained("ray0rf1re/hyperNix.4.1-hf")
        >>> tokenizer = AutoTokenizer.from_pretrained("ray0rf1re/hyperNix.4.1-hf")
        >>> inputs = tokenizer("The tide pool", return_tensors="pt")
        >>> generate_ids = model.generate(inputs.input_ids, max_new_tokens=20)
        ```"""
        return super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            labels=labels,
            logits_to_keep=logits_to_keep,
            loops=loops,
            **kwargs,
        )


__all__ = ["HyperNix0xV42Config", "HyperNix0xV42PreTrainedModel", "HyperNix0xV42Model", "HyperNix0xV42ForCausalLM"]
