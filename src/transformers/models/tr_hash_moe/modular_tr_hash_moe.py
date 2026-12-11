# Copyright 2026 Boris Peyriguere.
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
"""TR-HASH MoE configuration and modeling."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ... import initialization as init
from ...cache_utils import Cache, DynamicCache
from ...configuration_utils import PreTrainedConfig
from ...generation import GenerationMixin
from ...masking_utils import create_causal_mask
from ...modeling_outputs import CausalLMOutputWithPast
from ...modeling_utils import PreTrainedModel
from ...utils import logging


logger = logging.get_logger(__name__)


class TRHashMoeConfig(PreTrainedConfig):
    """Configuration for the public TR-HASH MoE causal language model.

    Routing is selected by token identity using a persisted table in each layer.
    """

    model_type = "tr_hash_moe"
    keys_to_ignore_at_inference = ["cache"]

    def __init__(
        self,
        hidden_size: int = 896,
        num_hidden_layers: int = 16,
        num_attention_heads: int = 14,
        num_key_value_heads: int = 2,
        intermediate_size: int = 256,
        shared_intermediate_size: int = 3072,
        vocab_size: int = 32000,
        max_position_embeddings: int = 2048,
        attention_type: str = "gqa",
        mlp_type: str = "tr_hash_engine",
        num_experts: int = 4,
        num_experts_per_tok: int = 2,
        top_k_primary_weight: float | None = 0.5,
        routing_strategy: str = "token_id_multi_hash",
        route_hash_count: int = 2,
        shared_expert: bool = True,
        shared_output_scale: float = 1.0,
        routed_output_scale: float = 2.0,
        use_qk_norm: bool = True,
        norm_eps: float = 1e-6,
        rope_theta: float = 10000.0,
        attention_dropout: float = 0.0,
        use_cache: bool = True,
        tie_word_embeddings: bool = True,
        initializer_range: float = 0.02,
        **kwargs,
    ) -> None:
        # Accept native pre-adapter configs while keeping architectural top-k
        # separate from Transformers' generation ``top_k`` sampling option.
        legacy_top_k = kwargs.pop("top_k", None)
        if legacy_top_k is not None:
            num_experts_per_tok = int(legacy_top_k)
        if routing_strategy != "token_id_multi_hash":
            raise ValueError("TR-HASH MoE requires token_id_multi_hash routing")
        if not tie_word_embeddings:
            raise ValueError("TR-HASH MoE requires tied input and output embeddings")
        if attention_type != "gqa":
            raise ValueError("TR-HASH MoE requires grouped-query attention")
        if mlp_type not in {"tr_hash_engine", "tr_hash_moe"}:
            raise ValueError("TRHashMoeConfig requires mlp_type='tr_hash_engine'")
        if hidden_size % num_attention_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if num_attention_heads % num_key_value_heads:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if intermediate_size % num_experts:
            raise ValueError("intermediate_size must be divisible by num_experts")
        if not 1 <= num_experts_per_tok <= num_experts:
            raise ValueError("num_experts_per_tok must be between 1 and num_experts")

        self.hidden_size = int(hidden_size)
        self.num_hidden_layers = int(num_hidden_layers)
        self.num_attention_heads = int(num_attention_heads)
        self.num_key_value_heads = int(num_key_value_heads)
        self.intermediate_size = int(intermediate_size)
        self.shared_intermediate_size = int(shared_intermediate_size)
        self.vocab_size = int(vocab_size)
        self.max_position_embeddings = int(max_position_embeddings)
        self.attention_type = attention_type
        self.mlp_type = mlp_type
        self.num_experts = int(num_experts)
        self.num_experts_per_tok = int(num_experts_per_tok)
        self.top_k_primary_weight = top_k_primary_weight
        self.routing_strategy = routing_strategy
        self.route_hash_count = int(route_hash_count)
        self.shared_expert = bool(shared_expert)
        self.shared_output_scale = float(shared_output_scale)
        self.routed_output_scale = float(routed_output_scale)
        self.use_qk_norm = bool(use_qk_norm)
        self.norm_eps = float(norm_eps)
        self.rope_theta = float(rope_theta)
        self.attention_dropout = float(attention_dropout)
        self.initializer_range = float(initializer_range)
        self.use_cache = bool(use_cache)
        self.head_dim = self.hidden_size // self.num_attention_heads
        self.num_key_value_groups = self.num_attention_heads // self.num_key_value_heads
        self.expert_width = self.intermediate_size // self.num_experts

        kwargs.setdefault("architectures", ["TRHashMoeForCausalLM"])
        # These are emitted by save_pretrained/export and therefore come back
        # through **kwargs on reload. Consume them before passing the canonical
        # values below so repeated save/load cycles stay valid.
        kwargs.pop("is_decoder", None)
        kwargs.pop("is_encoder_decoder", None)
        super().__init__(
            vocab_size=self.vocab_size,
            max_position_embeddings=self.max_position_embeddings,
            use_cache=use_cache,
            tie_word_embeddings=tie_word_embeddings,
            is_decoder=True,
            is_encoder_decoder=False,
            **kwargs,
        )
        # Transformers 5 no longer materializes every model-specific keyword
        # passed to PreTrainedConfig, while Transformers 4 did. Keep the
        # decoder cache contract explicit across both release lines.
        self.use_cache = bool(use_cache)


class TRHashMoeRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        variance = hidden_states.pow(2).mean(dim=-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.eps)
        return self.weight * hidden_states


def _rotate_half(values: torch.Tensor) -> torch.Tensor:
    first, second = values.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


class TRHashMoeRotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_position_embeddings: int, theta: float) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq)
        self.max_position_embeddings = max_position_embeddings

    def forward(self, position_ids: torch.LongTensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        frequencies = torch.einsum("bi,j->bij", position_ids.float(), self.inv_freq.float())
        embeddings = torch.cat((frequencies, frequencies), dim=-1)
        return embeddings.cos().to(dtype=dtype), embeddings.sin().to(dtype=dtype)


class TRHashMoeAttention(nn.Module):
    def __init__(self, config: TRHashMoeConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = config.num_key_value_groups
        self.head_dim = config.head_dim
        self.dropout = config.attention_dropout
        self.config = config

        kv_size = self.num_key_value_heads * self.head_dim
        self.k_proj = nn.Linear(config.hidden_size, kv_size, bias=False)
        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, kv_size, bias=False)
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        if config.use_qk_norm:
            self.q_norm = TRHashMoeRMSNorm(self.head_dim, 1e-6)
            self.k_norm = TRHashMoeRMSNorm(self.head_dim, 1e-6)
        else:
            self.q_norm = None
            self.k_norm = None
        self.rotary_emb = TRHashMoeRotaryEmbedding(
            self.head_dim,
            config.max_position_embeddings,
            config.rope_theta,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        position_ids: torch.LongTensor,
        cache: Cache | None,
    ) -> torch.Tensor:
        batch_size, sequence_length, _ = hidden_states.shape
        # Match complexity-framework's fused K/Q/V projection order exactly.
        projection = F.linear(
            hidden_states,
            torch.cat(
                (self.k_proj.weight, self.q_proj.weight, self.v_proj.weight),
                dim=0,
            ),
        )
        kv_size = self.num_key_value_heads * self.head_dim
        key_states, query_states, value_states = projection.split(
            (kv_size, self.num_heads * self.head_dim, kv_size), dim=-1
        )
        query_states = query_states.view(batch_size, sequence_length, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(batch_size, sequence_length, self.num_key_value_heads, self.head_dim).transpose(
            1, 2
        )
        value_states = value_states.view(
            batch_size, sequence_length, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)

        if self.q_norm is not None:
            query_states = self.q_norm(query_states)
            key_states = self.k_norm(key_states)
        cos, sin = self.rotary_emb(position_ids, query_states.dtype)
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        query_states = query_states * cos + _rotate_half(query_states) * sin
        key_states = key_states * cos + _rotate_half(key_states) * sin

        if cache is not None:
            key_states, value_states = cache.update(key_states, value_states, self.layer_idx)

        key_states = key_states.repeat_interleave(self.num_key_value_groups, dim=1)
        value_states = value_states.repeat_interleave(self.num_key_value_groups, dim=1)
        scale = self.head_dim**-0.5
        dropout = self.dropout if self.training else 0.0
        if self.config._attn_implementation == "sdpa":
            attention_output = F.scaled_dot_product_attention(
                query_states,
                key_states,
                value_states,
                attn_mask=attention_mask,
                dropout_p=dropout,
                is_causal=attention_mask is None and query_states.shape[-2] == key_states.shape[-2],
                scale=scale,
            )
        else:
            scores = (query_states @ key_states.transpose(-2, -1)) * scale
            if attention_mask is not None:
                scores = scores + attention_mask
            weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(query_states.dtype)
            attention_output = F.dropout(weights, p=dropout, training=self.training) @ value_states
        attention_output = attention_output.transpose(1, 2).reshape(batch_size, sequence_length, -1)
        return self.o_proj(attention_output)


class TRHashMoeExpertEngine(nn.Module):
    """Shared SwiGLU plus fixed top-k experts with native tensor names."""

    def __init__(self, config: TRHashMoeConfig) -> None:
        super().__init__()
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.vocab_size = config.vocab_size
        self.shared_output_scale = config.shared_output_scale
        self.routed_output_scale = config.routed_output_scale
        if self.top_k == 1:
            route_weights = (1.0,)
        else:
            primary = 1.0 / self.top_k if config.top_k_primary_weight is None else float(config.top_k_primary_weight)
            route_weights = (
                primary,
                *((1.0 - primary) / (self.top_k - 1) for _ in range(self.top_k - 1)),
            )
        # Keep these as Python scalars. Transformers may construct the model
        # on the meta device while streaming a safetensors checkpoint; a
        # derived non-persistent tensor buffer can otherwise be materialized
        # as zeros because there is intentionally no checkpoint key for it.
        self.route_weights = tuple(float(value) for value in route_weights)
        # The checkpoint supplies these persisted routing artifacts. Zero
        # initialization prevents a second, subtly different hash builder from
        # ever being treated as authoritative.
        self.register_buffer(
            "route_table",
            torch.zeros(self.top_k, self.vocab_size, dtype=torch.long),
        )
        self.register_buffer(
            "fused_route_codes",
            torch.zeros(self.vocab_size, dtype=torch.uint8),
        )
        pair_count = self.num_experts * (self.num_experts - 1) // 2
        self.register_buffer(
            "fused_expert_pairs",
            torch.zeros(pair_count, 2, dtype=torch.int32),
        )
        self.expert_gate = nn.Parameter(torch.empty(config.num_experts, config.hidden_size, config.expert_width))
        self.expert_up = nn.Parameter(torch.empty(config.num_experts, config.hidden_size, config.expert_width))
        self.expert_down = nn.Parameter(torch.empty(config.num_experts, config.expert_width, config.hidden_size))
        if config.shared_expert:
            self.shared_gate = nn.Linear(config.hidden_size, config.shared_intermediate_size, bias=False)
            self.shared_up = nn.Linear(config.hidden_size, config.shared_intermediate_size, bias=False)
            self.shared_down = nn.Linear(config.shared_intermediate_size, config.hidden_size, bias=False)
        else:
            self.shared_gate = self.shared_up = self.shared_down = None

    @property
    def experts(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Expose the sparse expert block to serving/quantization adapters."""

        return self.expert_gate, self.expert_up, self.expert_down

    def forward(self, hidden_states: torch.Tensor, token_ids: torch.LongTensor) -> torch.Tensor:
        batch_size, sequence_length, hidden_size = hidden_states.shape
        flat_states = hidden_states.reshape(-1, hidden_size)
        if self.shared_gate is None:
            shared = torch.zeros_like(flat_states)
        else:
            shared = self.shared_down(F.silu(self.shared_gate(flat_states)) * self.shared_up(flat_states))
        routes = self.route_table[:, token_ids.clamp(0, self.vocab_size - 1)].reshape(self.top_k, -1)
        route_weights = flat_states.new_tensor(self.route_weights).view(-1, 1)
        routed = torch.zeros_like(flat_states)
        for expert_index in range(self.num_experts):
            token_weight = (routes.eq(expert_index).to(flat_states.dtype) * route_weights).sum(dim=0)
            active_states = flat_states * token_weight.ne(0).to(flat_states.dtype).unsqueeze(-1)
            intermediate = F.silu(active_states @ self.expert_gate[expert_index]) * (
                active_states @ self.expert_up[expert_index]
            )
            expert_output = intermediate @ self.expert_down[expert_index]
            routed.add_(expert_output * token_weight.unsqueeze(-1))
        output = self.shared_output_scale * shared + self.routed_output_scale * routed
        return output.view(batch_size, sequence_length, hidden_size)


class TRHashMoeMLP(nn.Module):
    def __init__(self, config: TRHashMoeConfig) -> None:
        super().__init__()
        self.engine = TRHashMoeExpertEngine(config)

    @property
    def experts(self):
        return self.engine.experts

    def forward(self, hidden_states: torch.Tensor, token_ids: torch.LongTensor):
        return self.engine(hidden_states, token_ids)


class TRHashMoeDecoderLayer(nn.Module):
    def __init__(self, config: TRHashMoeConfig, layer_idx: int) -> None:
        super().__init__()
        self.input_layernorm = TRHashMoeRMSNorm(config.hidden_size, config.norm_eps)
        self.self_attn = TRHashMoeAttention(config, layer_idx)
        self.post_attention_layernorm = TRHashMoeRMSNorm(config.hidden_size, config.norm_eps)
        self.mlp = TRHashMoeMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        token_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None,
        position_ids: torch.LongTensor,
        cache: Cache | None,
    ) -> torch.Tensor:
        residual = hidden_states
        attention_output = self.self_attn(
            self.input_layernorm(hidden_states),
            attention_mask,
            position_ids,
            cache,
        )
        hidden_states = residual + attention_output
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states), token_ids)


class TRHashMoeForCausalLM(PreTrainedModel, GenerationMixin):
    """TR-HASH MoE with a shared embedding and unmodified checkpoint tensor names."""

    config_class = TRHashMoeConfig
    base_model_prefix = ""
    _supports_sdpa = True
    _no_split_modules = ["TRHashMoeDecoderLayer"]
    _can_compile_fullgraph = False

    def __init__(self, config: TRHashMoeConfig):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(TRHashMoeDecoderLayer(config, index) for index in range(config.num_hidden_layers))
        self.norm = TRHashMoeRMSNorm(config.hidden_size, config.norm_eps)
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, TRHashMoeExpertEngine):
            for parameter in module.experts:
                init.normal_(parameter, mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, TRHashMoeRMSNorm):
            init.ones_(module.weight)

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def get_output_embeddings(self):
        return self.embed_tokens

    def set_output_embeddings(self, value):
        self.embed_tokens = value

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        routing_ids: torch.LongTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs,
    ) -> CausalLMOutputWithPast | tuple:
        """
        routing_ids (`torch.LongTensor`, *optional*):
            Token identities used for expert selection when supplying `inputs_embeds`.
        """
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids and inputs_embeds.")
        if inputs_embeds is None:
            hidden_states = self.embed_tokens(input_ids)
            routing_ids = input_ids if routing_ids is None else routing_ids
        else:
            hidden_states = inputs_embeds
        if routing_ids is None or routing_ids.shape != hidden_states.shape[:2]:
            raise ValueError("TR-HASH requires one routing ID per input position.")

        use_cache = self.config.use_cache if use_cache is None else use_cache
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            offset = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(hidden_states.shape[1], device=hidden_states.device)[None, :] + offset
        mask = create_causal_mask(
            config=self.config,
            inputs_embeds=hidden_states,
            attention_mask=attention_mask,
            cache=cache,
            position_ids=position_ids,
        )
        output_hidden_states = (
            self.config.output_hidden_states if output_hidden_states is None else output_hidden_states
        )
        intermediate_states = [] if output_hidden_states else None
        for layer in self.layers:
            if intermediate_states is not None:
                intermediate_states.append(hidden_states)
            hidden_states = layer(hidden_states, routing_ids, mask, position_ids, cache)
        hidden_states = self.norm(hidden_states)
        if intermediate_states is not None:
            intermediate_states.append(hidden_states)

        indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = F.linear(hidden_states[:, indices, :], self.embed_tokens.weight)
        loss = None if labels is None else self.loss_function(logits, labels, self.config.vocab_size, **kwargs)
        output = CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=cache if use_cache else None,
            hidden_states=tuple(intermediate_states) if intermediate_states is not None else None,
        )
        return_dict = self.config.return_dict if return_dict is None else return_dict
        return output if return_dict else output.to_tuple()


__all__ = ["TRHashMoeConfig", "TRHashMoeForCausalLM"]
