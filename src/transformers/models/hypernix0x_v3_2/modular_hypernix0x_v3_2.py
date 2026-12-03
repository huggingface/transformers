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
"""HyperNix0xV3-2: HyperNix0xV3's layers as a prelude, a core looped with shared weights and a coda, three ways to
skip layers, and one gated tool-calling layer."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from huggingface_hub.dataclasses import strict
from torch import nn

from ... import initialization as init
from ...modeling_layers import GradientCheckpointingLayer
from ...modeling_outputs import MoeCausalLMOutputWithPast, MoeModelOutputWithPast
from ...modeling_utils import slice_logits_to_keep
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring, can_return_tuple
from ...utils.generic import merge_with_config_defaults
from ...utils.output_capturing import capture_outputs
from ..hypernix0x_v3.configuration_hypernix0x_v3 import HyperNix0xV3Config
from ..hypernix0x_v3.modeling_hypernix0x_v3 import (
    HyperNix0xV3DecoderLayer,
    HyperNix0xV3ForCausalLM,
    HyperNix0xV3PreTrainedModel,
    HyperNix0xV3RMSNorm,
    HyperNix0xV3RotaryEmbedding,
    HyperNix0xV3SparseMoeBlock,
    router_balance_loss,
)


@auto_docstring(checkpoint="ray0rf1re/hyperNix.4-nano-v3-2-hf")
@strict
class HyperNix0xV32Config(HyperNix0xV3Config):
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
    num_prelude_layers (`int`, *optional*, defaults to 2):
        Layers run once before the loop.
    num_core_layers (`int`, *optional*, defaults to 2):
        Layers run `num_loops` times with shared weights.
    num_loops (`int`, *optional*, defaults to 3):
        Passes through the core.
    num_coda_layers (`int`, *optional*, defaults to 2):
        Layers run once after the loop.
    max_loops (`int`, *optional*):
        Most passes `forward(loops=...)` accepts (loop embeddings kept). Defaults to `2 * num_loops`.
    loop_exit_threshold (`float`, *optional*, defaults to 0.0):
        At inference, a token stops looping once a pass changes its hidden state by less than this fraction.
        `0` always runs every pass.
    layer_drop (`float`, *optional*, defaults to 0.1):
        In training, the chance of dropping a core or coda layer's update, rising linearly with depth to this.
    early_exit_weight (`float`, *optional*, defaults to 0.1):
        Weight of the next-token loss on the hidden state after each pass but the last.
    skip_cost (`float`, *optional*, defaults to 0.001):
        Weight of the mean skip-gate value in the training loss: depth costs something.
    skip_threshold (`float`, *optional*, defaults to 0.0):
        At inference, a skip gate below this is 0, and a layer whose gates are all 0 is not run.
    tool_layer (`bool`, *optional*, defaults to `True`):
        Whether to add the gated tool-calling layer after the coda.
    tool_token_ids (`list[int]`, *optional*):
        `[start, end]` token ids of a tool call. With them the tool gate is taught to be 1 inside calls.
    tool_threshold (`float`, *optional*, defaults to 0.5):
        At inference, a tool gate below this is 0, and the tool layer is skipped when every gate is.
    tool_gate_weight (`float`, *optional*, defaults to 0.1):
        Weight of the tool gate's loss.

    Example:

    ```python
    >>> from transformers import HyperNix0xV32Config, HyperNix0xV32ForCausalLM

    >>> configuration = HyperNix0xV32Config()
    >>> model = HyperNix0xV32ForCausalLM(configuration)
    >>> configuration = model.config
    ```"""

    model_type = "hypernix0x_v3_2"

    num_prelude_layers: int = 2
    num_core_layers: int = 2
    num_loops: int = 3
    num_coda_layers: int = 2
    max_loops: int | None = None
    loop_exit_threshold: float = 0.0
    layer_drop: float = 0.1
    early_exit_weight: float = 0.1
    skip_cost: float = 1e-3
    skip_threshold: float = 0.0
    tool_layer: bool = True
    tool_token_ids: list[int] | None = None
    tool_threshold: float = 0.5
    tool_gate_weight: float = 0.1

    def __post_init__(self, **kwargs):
        if self.max_loops is None:
            self.max_loops = 2 * self.num_loops
        # The depth actually computed: what initialisation scales by.
        self.num_hidden_layers = self.effective_depth()
        super().__post_init__(**kwargs)

    def effective_depth(self, loops: int | None = None) -> int:
        return (
            self.num_prelude_layers
            + self.num_core_layers * (loops or self.num_loops)
            + self.num_coda_layers
            + (1 if self.tool_layer else 0)
        )

    def validate_architecture(self):
        """Part of `@strict`-powered validation. Validates the architecture of the config."""
        super().validate_architecture()
        if self.num_core_layers < 1 or self.num_loops < 1 or min(self.num_prelude_layers, self.num_coda_layers) < 0:
            raise ValueError("num_core_layers and num_loops must be at least 1; prelude and coda at least 0")
        if self.max_loops < self.num_loops:
            raise ValueError("max_loops must be at least num_loops")
        if not 0 <= self.layer_drop < 1:
            raise ValueError("layer_drop is a probability below 1")
        if self.tool_token_ids is not None and len(self.tool_token_ids) != 2:
            raise ValueError("tool_token_ids is [start, end]")


class HyperNix0xV32RMSNorm(HyperNix0xV3RMSNorm):
    pass


class HyperNix0xV32RotaryEmbedding(HyperNix0xV3RotaryEmbedding):
    pass


class HyperNix0xV32SparseMoeBlock(HyperNix0xV3SparseMoeBlock):
    pass


class HyperNix0xV32DecoderLayer(HyperNix0xV3DecoderLayer):
    pass


class HyperNix0xV32GatedLayer(GradientCheckpointingLayer):
    """A decoder layer whose update a causal, per-token skip gate scales: `x + g * (layer(x) - x)`."""

    def __init__(self, config: HyperNix0xV32Config, layer_idx: int = 0):
        super().__init__()
        self.layer = HyperNix0xV32DecoderLayer(config, layer_idx)
        self.skip_gate = nn.Linear(config.hidden_size, 1)

    def gate(self, hidden_states: torch.Tensor, running_sum: torch.Tensor | None = None, start: int = 0):
        """From the running mean of the tokens so far, so a token's gate never depends on later ones. With
        `running_sum` (the sum of the `start` tokens before these), the mean continues from them."""
        total = hidden_states.cumsum(1) if running_sum is None else running_sum + hidden_states.cumsum(1)
        count = torch.arange(start + 1, start + hidden_states.shape[1] + 1, device=hidden_states.device)
        return torch.sigmoid(self.skip_gate(total / count[None, :, None].to(hidden_states.dtype))), total[:, -1:]

    def forward(
        self,
        hidden_states: torch.Tensor,
        gate: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        position_ids: torch.Tensor,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        updated = self.layer(hidden_states, position_embeddings, position_ids, **kwargs)
        return hidden_states + gate * (updated - hidden_states)


def tool_mask(input_ids: torch.Tensor, start: int, end: int) -> torch.Tensor:
    """1.0 from each `start` token through its `end` token, 0.0 elsewhere."""
    is_start, is_end = (input_ids == start).long(), (input_ids == end).long()
    opened = is_start.cumsum(-1) - (is_end.cumsum(-1) - is_end)
    return (opened > 0).float()


@auto_docstring
@dataclass
class HyperNix0xV32ModelOutputWithPast(MoeModelOutputWithPast):
    r"""
    router_logits (`tuple(torch.FloatTensor)`, *optional*):
        The router logits of every mixture-of-experts layer call, when `output_router_logits=True`.
    exit_hidden_states (`tuple(torch.FloatTensor)`, *optional*):
        In training, the hidden state after every pass of the core but the last, for the early-exit losses.
    skip_gates (`tuple(torch.FloatTensor)`, *optional*):
        In training, every skip gate of the call, of shape `(batch_size, sequence_length, 1)`.
    tool_gate (`torch.FloatTensor` of shape `(batch_size, sequence_length, 1)`, *optional*):
        The tool layer's gate (in training, before thresholding).
    """

    exit_hidden_states: tuple[torch.FloatTensor, ...] | None = None
    skip_gates: tuple[torch.FloatTensor, ...] | None = None
    tool_gate: torch.FloatTensor | None = None


@auto_docstring
class HyperNix0xV32PreTrainedModel(HyperNix0xV3PreTrainedModel):
    _no_split_modules = ["HyperNix0xV32GatedLayer", "HyperNix0xV32DecoderLayer"]

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, HyperNix0xV32GatedLayer):
            init.zeros_(module.skip_gate.weight)
            init.constant_(module.skip_gate.bias, 3.0)  # on, until training says otherwise
        elif isinstance(module, HyperNix0xV32Model):
            init.zeros_(module.loop_embed.weight)
            init.constant_(module.inject_scale, 0.1)
            if module.tool_gate is not None:
                init.zeros_(module.tool_gate.weight)
                init.constant_(module.tool_gate.bias, -2.0)  # off until taught


@auto_docstring
class HyperNix0xV32Model(HyperNix0xV32PreTrainedModel):
    def __init__(self, config: HyperNix0xV32Config):
        super().__init__(config)
        hidden = config.hidden_size
        self.padding_idx = config.pad_token_id
        self.embed_tokens = nn.Embedding(config.vocab_size, hidden, self.padding_idx)
        self.prelude = nn.ModuleList(HyperNix0xV32GatedLayer(config, i) for i in range(config.num_prelude_layers))
        self.core = nn.ModuleList(HyperNix0xV32GatedLayer(config, i) for i in range(config.num_core_layers))
        self.coda = nn.ModuleList(HyperNix0xV32GatedLayer(config, i) for i in range(config.num_coda_layers))
        self.inject_norm = HyperNix0xV32RMSNorm(hidden, eps=config.rms_norm_eps)
        self.inject_scale = nn.Parameter(torch.full((hidden,), 0.1))
        self.loop_embed = nn.Embedding(config.max_loops, hidden)
        self.tool_layer = HyperNix0xV32DecoderLayer(config) if config.tool_layer else None
        self.tool_gate = nn.Linear(hidden, 1) if config.tool_layer else None
        self.norm = HyperNix0xV32RMSNorm(hidden, eps=config.rms_norm_eps)
        self.rotary_emb = HyperNix0xV32RotaryEmbedding(config=config)
        self.gradient_checkpointing = False
        self.post_init()

    def _gate(self, gated, hidden_states, drop_p, gates):
        """The skip gate of `gated` for this call: recorded and dropped in training, thresholded at inference."""
        gate, _ = gated.gate(hidden_states)
        if self.training:
            gates.append(gate)
            if drop_p > 0:
                keep = torch.rand(hidden_states.shape[0], 1, 1, device=hidden_states.device) >= drop_p
                gate = gate * keep.to(gate.dtype) / (1 - drop_p)
        elif self.config.skip_threshold > 0:
            gate = gate * (gate >= self.config.skip_threshold).to(gate.dtype)
        return gate

    def _run(self, gated, hidden_states, position_embeddings, position_ids, drop_p, gates, **kwargs):
        gate = self._gate(gated, hidden_states, drop_p, gates)
        if not self.training and self.config.skip_threshold > 0 and not bool(gate.any()):
            return hidden_states  # every gate is 0: the layer would change nothing
        return gated(hidden_states, gate, position_embeddings, position_ids, **kwargs)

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
    ) -> HyperNix0xV32ModelOutputWithPast:
        r"""
        loops (`int`, *optional*):
            Passes through the core for this call, from 1 to `config.max_loops`. Defaults to `config.num_loops`.
        """
        config = self.config
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if attention_mask is not None and attention_mask.dim() == 2 and not bool(attention_mask.all()):
            raise ValueError(
                "HyperNix0xV3-2 does not support padded batches: its chunk summaries would pool padding. "
                "Run sequences of different lengths separately."
            )
        loops = loops or config.num_loops
        if not 1 <= loops <= config.max_loops:
            raise ValueError(f"loops must be between 1 and {config.max_loops}")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if position_ids is None:
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)
        position_embeddings = self.rotary_emb(inputs_embeds, position_ids)
        depth = config.effective_depth(loops)
        gates, exits = [], []
        layer = 0

        def drop_for(index):
            return config.layer_drop * index / max(1, depth - 1) if self.training else 0.0

        hidden_states = inputs_embeds
        for gated in self.prelude:  # the prelude is never dropped
            hidden_states = self._run(gated, hidden_states, position_embeddings, position_ids, 0.0, gates, **kwargs)
            layer += 1
        injected = self.inject_norm(hidden_states) * self.inject_scale
        exiting = not self.training and config.loop_exit_threshold > 0
        running = None  # (batch, seq, 1): tokens still looping
        for i in range(loops):
            start = hidden_states
            looped = hidden_states + injected + self.loop_embed.weight[i]
            before = looped
            for gated in self.core:
                looped = self._run(gated, looped, position_embeddings, position_ids, drop_for(layer), gates, **kwargs)
                layer += 1
            hidden_states = looped if running is None else start + running * (looped - start)
            if self.training and i < loops - 1 and config.early_exit_weight > 0:
                exits.append(hidden_states)
            if exiting and i < loops - 1:
                # Per token, so no token's answer depends on later ones.
                change = (looped - before).norm(dim=-1, keepdim=True) / looped.norm(dim=-1, keepdim=True).clamp_min(
                    1e-6
                )
                go = (change >= config.loop_exit_threshold).to(hidden_states.dtype)
                running = go if running is None else running * go
                if not bool(running.any()):
                    break
        for gated in self.coda:
            hidden_states = self._run(
                gated, hidden_states, position_embeddings, position_ids, drop_for(layer), gates, **kwargs
            )
            layer += 1
        tool = None
        if self.tool_layer is not None:
            tool = torch.sigmoid(self.tool_gate(hidden_states))
            applied = tool if self.training else tool * (tool >= config.tool_threshold).to(tool.dtype)
            if self.training or bool(applied.any()):
                updated = self.tool_layer(hidden_states, position_embeddings, position_ids, **kwargs)
                hidden_states = hidden_states + applied * (updated - hidden_states)
        return HyperNix0xV32ModelOutputWithPast(
            last_hidden_state=self.norm(hidden_states),
            exit_hidden_states=tuple(exits) or None,
            skip_gates=tuple(gates) or None,
            tool_gate=tool,
        )


@auto_docstring
class HyperNix0xV32ForCausalLM(HyperNix0xV3ForCausalLM):
    def __init__(self, config: HyperNix0xV32Config):
        super().__init__(config)
        self.model = HyperNix0xV32Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def auxiliary_loss(self, outputs, labels: torch.Tensor, input_ids: torch.Tensor | None = None) -> torch.Tensor:
        """The training losses besides next-token prediction: early exits, skip gates, the tool gate, MoE balance."""
        config = self.config
        total = self.lm_head.weight.new_zeros(())
        if outputs.exit_hidden_states and config.early_exit_weight > 0:
            losses = [
                self.loss_function(
                    logits=self.lm_head(self.model.norm(h)), labels=labels, vocab_size=config.vocab_size
                )
                for h in outputs.exit_hidden_states
            ]
            total = total + config.early_exit_weight * torch.stack(losses).mean()
        if outputs.skip_gates and config.skip_cost > 0:
            total = total + config.skip_cost * torch.cat([g.flatten() for g in outputs.skip_gates]).mean()
        tool = outputs.tool_gate
        if tool is not None and config.tool_gate_weight > 0:
            if config.tool_token_ids and input_ids is not None:
                target = tool_mask(input_ids, *config.tool_token_ids)
                total = total + config.tool_gate_weight * F.binary_cross_entropy(
                    tool.squeeze(-1).float().clamp(1e-6, 1 - 1e-6), target
                )
            else:
                total = total + config.tool_gate_weight * 0.01 * tool.mean()
        balance = router_balance_loss(outputs.router_logits, config.num_experts_per_tok)
        if balance is not None:
            total = total + config.router_aux_loss_coef * balance
        return total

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
        >>> from transformers import AutoTokenizer, HyperNix0xV32ForCausalLM

        >>> model = HyperNix0xV32ForCausalLM.from_pretrained("ray0rf1re/hyperNix.4-nano-v3-2-hf")
        >>> tokenizer = AutoTokenizer.from_pretrained("ray0rf1re/hyperNix.4-nano-v3-2-hf")
        >>> inputs = tokenizer("The tide pool", return_tensors="pt")
        >>> generate_ids = model.generate(inputs.input_ids, max_new_tokens=20, loops=4)
        ```"""
        training_loss = self.training and labels is not None
        if training_loss and self.config.num_experts:
            kwargs["output_router_logits"] = True
        outputs: HyperNix0xV32ModelOutputWithPast = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            loops=loops,
            **kwargs,
        )
        hidden_states = slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep)
        logits = self.lm_head(hidden_states)
        loss = aux_loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)
            if training_loss:
                aux_loss = self.auxiliary_loss(outputs, labels, input_ids)
                loss = loss + aux_loss.to(loss.device)
        return MoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=aux_loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            router_logits=outputs.router_logits,
        )


__all__ = [
    "HyperNix0xV32Config",
    "HyperNix0xV32PreTrainedModel",
    "HyperNix0xV32Model",
    "HyperNix0xV32ForCausalLM",
]
