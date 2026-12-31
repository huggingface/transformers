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
"""HyperNix0xV4.1: HyperNix0xV4 with Tidepool attention and Keel memory on alternate attention layers, and a looped
core: a prelude, a core run `num_loops` times with shared weights, and a coda."""

import torch
from huggingface_hub.dataclasses import strict
from torch import nn

from ... import initialization as init
from ...modeling_outputs import MoeCausalLMOutputWithPast, MoeModelOutputWithPast
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring, can_return_tuple
from ...utils.generic import merge_with_config_defaults
from ...utils.output_capturing import capture_outputs
from ..hypernix0x_v3.modeling_hypernix0x_v3 import (
    HyperNix0xV3KeelState,
    HyperNix0xV3RotaryEmbedding,
    HyperNix0xV3TidepoolAttention,
)
from ..hypernix0x_v4.configuration_hypernix0x_v4 import HyperNix0xV4Config
from ..hypernix0x_v4.modeling_hypernix0x_v4 import (
    HyperNix0xV4CausalConv,
    HyperNix0xV4DecoderLayer,
    HyperNix0xV4Engram,
    HyperNix0xV4ForCausalLM,
    HyperNix0xV4GatedDeltaNet,
    HyperNix0xV4MLP,
    HyperNix0xV4Model,
    HyperNix0xV4PreTrainedModel,
    HyperNix0xV4RMSNorm,
    HyperNix0xV4SlidingWindowAttention,
    HyperNix0xV4SparseMoeBlock,
    router_balance_loss,
)


@auto_docstring(checkpoint="ray0rf1re/hyperNix.4.1-hf")
@strict
class HyperNix0xV41Config(HyperNix0xV4Config):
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

    Example:

    ```python
    >>> from transformers import HyperNix0xV41Config, HyperNix0xV41ForCausalLM

    >>> configuration = HyperNix0xV41Config()
    >>> model = HyperNix0xV41ForCausalLM(configuration)
    >>> configuration = model.config
    ```"""

    model_type = "hypernix0x_v4_1"

    tidepool_layers: list[int] | None = None
    chunk_size: int = 64
    max_summaries: int = 0
    num_slots: int = 16
    slot_dim: int | None = None
    num_prelude_layers: int | None = None
    num_coda_layers: int | None = None
    num_loops: int = 2
    max_loops: int | None = None

    def __post_init__(self, **kwargs):
        if self.layer_types is None:
            self.layer_types = [
                "sliding_attention" if (i + 1) % 2 == 0 else "linear_attention" for i in range(self.num_hidden_layers)
            ]
        if self.tidepool_layers is None:
            attention = [i for i, kind in enumerate(self.layer_types) if kind == "sliding_attention"]
            self.tidepool_layers = attention[1::2]
        if self.slot_dim is None:
            self.slot_dim = self.hidden_size // 2
        if self.num_prelude_layers is None:
            self.num_prelude_layers = self.num_hidden_layers // 4
        if self.num_coda_layers is None:
            self.num_coda_layers = self.num_hidden_layers // 4
        if self.max_loops is None:
            self.max_loops = 2 * self.num_loops
        super().__post_init__(**kwargs)

    def validate_architecture(self):
        """Part of `@strict`-powered validation. Validates the architecture of the config."""
        if any(
            self.layer_types[i] != "sliding_attention" for i in self.tidepool_layers if 0 <= i < len(self.layer_types)
        ):
            raise ValueError("tidepool_layers must name attention layers")
        if self.num_prelude_layers + self.num_coda_layers >= self.num_hidden_layers:
            raise ValueError("num_prelude_layers + num_coda_layers must leave at least one core layer")
        if self.num_loops < 1 or self.max_loops < self.num_loops:
            raise ValueError("num_loops must be at least 1, and max_loops at least num_loops")
        if self.chunk_size < 1 or self.num_slots < 1:
            raise ValueError("chunk_size and num_slots must be at least 1")
        super().validate_architecture()

    # Tidepool reads this name.
    @property
    def window_size(self) -> int:
        return self.sliding_window

    @property
    def num_core_layers(self) -> int:
        return self.num_hidden_layers - self.num_prelude_layers - self.num_coda_layers

    def effective_depth(self, loops: int | None = None) -> int:
        return self.num_prelude_layers + self.num_core_layers * (loops or self.num_loops) + self.num_coda_layers


class HyperNix0xV41RMSNorm(HyperNix0xV4RMSNorm):
    pass


class HyperNix0xV41RotaryEmbedding(HyperNix0xV3RotaryEmbedding):
    pass


class HyperNix0xV41CausalConv(HyperNix0xV4CausalConv):
    pass


class HyperNix0xV41GatedDeltaNet(HyperNix0xV4GatedDeltaNet):
    pass


class HyperNix0xV41SlidingWindowAttention(HyperNix0xV4SlidingWindowAttention):
    pass


class HyperNix0xV41TidepoolAttention(HyperNix0xV3TidepoolAttention):
    pass


class HyperNix0xV41KeelState(HyperNix0xV3KeelState):
    pass


class HyperNix0xV41MLP(HyperNix0xV4MLP):
    pass


class HyperNix0xV41SparseMoeBlock(HyperNix0xV4SparseMoeBlock):
    pass


class HyperNix0xV41Engram(HyperNix0xV4Engram):
    pass


class HyperNix0xV41DecoderLayer(HyperNix0xV4DecoderLayer):
    """[Engram] → RMSNorm → Gated DeltaNet-2, sliding-window or Tidepool attention → residual, [RMSNorm → Keel →
    gated residual, on Tidepool layers], RMSNorm → SwiGLU/MoE → residual."""

    def __init__(self, config: HyperNix0xV41Config, layer_idx: int = 0, taken: set[int] | None = None):
        nn.Module.__init__(self)
        self.gradient_checkpointing = False
        self.layer_type = config.layer_types[layer_idx]
        if layer_idx in config.tidepool_layers:
            self.layer_type = "tidepool_attention"
        has_engram = bool(config.ngram_orders) and layer_idx in (config.ngram_layers or [])
        self.engram = (
            HyperNix0xV41Engram(config, layer_idx, taken if taken is not None else set()) if has_engram else None
        )
        self.mix_norm = HyperNix0xV41RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.keel = None
        if self.layer_type == "linear_attention":
            self.mixer = HyperNix0xV41GatedDeltaNet(config, layer_idx)
        elif self.layer_type == "sliding_attention":
            self.mixer = HyperNix0xV41SlidingWindowAttention(config, layer_idx)
        else:
            self.mixer = HyperNix0xV41TidepoolAttention(config, layer_idx)
            self.mem_norm = HyperNix0xV41RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.keel = HyperNix0xV41KeelState(config)
            self.mem_gate = nn.Parameter(torch.full((config.hidden_size,), 0.1))
        self.ffn_norm = HyperNix0xV41RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.ffn = HyperNix0xV41SparseMoeBlock(config) if config.num_experts else HyperNix0xV41MLP(config)
        self.dropout = nn.Dropout(config.hidden_dropout)

    def forward(
        self,
        hidden_states: torch.Tensor,
        tokens: torch.Tensor,
        pad: int,
        position_ids: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        if self.engram is not None:
            hidden_states = hidden_states + self.engram(hidden_states, tokens, pad)
        normed = self.mix_norm(hidden_states)
        if self.layer_type == "linear_attention":
            mixed = self.mixer(normed)
        elif self.layer_type == "sliding_attention":
            mixed = self.mixer(normed, position_ids)
        else:
            mixed = self.mixer(normed, position_embeddings, position_ids=position_ids)
        hidden_states = hidden_states + self.dropout(mixed)
        if self.keel is not None:
            hidden_states = hidden_states + self.mem_gate * self.dropout(self.keel(self.mem_norm(hidden_states)))
        return hidden_states + self.dropout(self.ffn(self.ffn_norm(hidden_states)))


@auto_docstring
class HyperNix0xV41PreTrainedModel(HyperNix0xV4PreTrainedModel):
    _no_split_modules = ["HyperNix0xV41DecoderLayer"]

    def _init_weights(self, module):
        super()._init_weights(module)
        std = self.config.initializer_range
        residual_std = std * (2 * self.config.effective_depth()) ** -0.5
        if isinstance(module, (HyperNix0xV41GatedDeltaNet, HyperNix0xV41SlidingWindowAttention)):
            init.normal_(module.o_proj.weight, mean=0.0, std=residual_std)
        elif isinstance(module, HyperNix0xV41TidepoolAttention):
            init.normal_(module.o_proj.weight, mean=0.0, std=residual_std)
            init.zeros_(module.salience)
            init.constant_(module.gamma, 0.5)
        elif isinstance(module, HyperNix0xV41KeelState):
            init.normal_(module.init_slots, mean=0.0, std=module.init_slots.shape[-1] ** -0.5)
            init.normal_(module.read_o.weight, mean=0.0, std=residual_std)
            init.zeros_(module.persist.bias)
            init.constant_(module.gate.bias, 2.0)  # start by remembering
        elif isinstance(module, HyperNix0xV41MLP):
            init.normal_(module.down_proj.weight, mean=0.0, std=residual_std)
        elif isinstance(module, HyperNix0xV41DecoderLayer) and module.keel is not None:
            init.constant_(module.mem_gate, 0.1)
        elif isinstance(module, HyperNix0xV41Model):
            init.zeros_(module.loop_embed.weight)
            init.constant_(module.inject_scale, 0.1)


@auto_docstring
class HyperNix0xV41Model(HyperNix0xV4Model):
    def __init__(self, config: HyperNix0xV41Config):
        HyperNix0xV41PreTrainedModel.__init__(self, config)
        self.padding_idx = config.pad_token_id
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        taken: set[int] = set()
        self.layers = nn.ModuleList(
            [HyperNix0xV41DecoderLayer(config, layer_idx, taken) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = HyperNix0xV41RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.register_buffer("compress", torch.arange(config.vocab_size, dtype=torch.long), persistent=True)
        self.gradient_checkpointing = False
        self.inject_norm = HyperNix0xV41RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.inject_scale = nn.Parameter(torch.full((config.hidden_size,), 0.1))
        self.loop_embed = nn.Embedding(config.max_loops, config.hidden_size)
        self.rotary_emb = HyperNix0xV41RotaryEmbedding(config=config)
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
                "HyperNix0xV4.1 does not support padded batches: Gated DeltaNet-2's state and Tidepool's chunk "
                "summaries would read the padding. Run sequences of different lengths separately."
            )
        if input_ids is None and any(layer.engram is not None for layer in self.layers):
            raise ValueError("HyperNix0xV4.1's Engram memory looks up token ids: pass input_ids, not inputs_embeds")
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

        def run(index, hidden):
            return self.layers[index](hidden, tokens, pad, position_ids, position_embeddings, **kwargs)

        prelude, coda = config.num_prelude_layers, config.num_coda_layers
        core = config.num_hidden_layers - prelude - coda
        hidden_states = inputs_embeds
        for index in range(prelude):
            hidden_states = run(index, hidden_states)
        injected = self.inject_norm(hidden_states) * self.inject_scale
        for loop in range(loops):
            hidden_states = hidden_states + injected + self.loop_embed.weight[loop]
            for index in range(prelude, prelude + core):
                hidden_states = run(index, hidden_states)
        for index in range(config.num_hidden_layers - coda, config.num_hidden_layers):
            hidden_states = run(index, hidden_states)
        return MoeModelOutputWithPast(last_hidden_state=self.norm(hidden_states))


@auto_docstring
class HyperNix0xV41ForCausalLM(HyperNix0xV4ForCausalLM):
    def __init__(self, config: HyperNix0xV41Config):
        HyperNix0xV41PreTrainedModel.__init__(self, config)
        self.model = HyperNix0xV41Model(config)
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
        >>> from transformers import AutoTokenizer, HyperNix0xV41ForCausalLM

        >>> model = HyperNix0xV41ForCausalLM.from_pretrained("ray0rf1re/hyperNix.4.1-hf")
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
            loops=loops,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state
        if isinstance(logits_to_keep, int) and logits_to_keep:
            hidden_states = hidden_states[:, -logits_to_keep:]
        elif not isinstance(logits_to_keep, int):
            hidden_states = hidden_states[:, logits_to_keep]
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


__all__ = ["HyperNix0xV41Config", "HyperNix0xV41PreTrainedModel", "HyperNix0xV41Model", "HyperNix0xV41ForCausalLM"]
