# Copyright 2026 HuggingFace Inc. team. All rights reserved.
#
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

from collections.abc import Callable

import torch
import torch.nn.functional as F
from huggingface_hub.dataclasses import strict
from torch import nn

from ... import initialization as init
from ...activations import ACT2CLS
from ...cache_utils import Cache, DynamicCache
from ...configuration_utils import PreTrainedConfig, SubConfigSpec
from ...integrations import use_kernelized_func
from ...masking_utils import build_attention_mask_from_topk, create_compression_mask, create_recurrent_attention_mask
from ...modeling_flash_attention_utils import FlashAttentionKwargs
from ...modeling_outputs import BaseModelOutputWithPooling, MoeModelOutputWithPast, MultimodalMoeCausalLMOutputWithPast
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel, slice_logits_to_keep
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring
from ...utils.generic import no_inherit_decorator
from ...utils.output_capturing import OutputRecorder
from ..auto import AutoConfig
from ..deepseek_v32.modeling_deepseek_v32 import DeepseekV32Indexer, prepare_indexer_keys
from ..hy_v4.modeling_hy_v4 import HYV4DecoderLayer, HYV4ForCausalLM, HYV4Model
from ..inkling2.modeling_inkling2 import Inkling2TopKRouter
from ..llama.modeling_llama import eager_attention_forward
from ..mamba.modeling_mamba import (
    apply_mask_to_padding_states,
    causal_conv1d_fn,
    causal_conv1d_forward,
    causal_conv1d_update,
)
from ..mistral3.configuration_mistral3 import Mistral3Config
from ..mistral3.modeling_mistral3 import (
    Mistral3ForConditionalGeneration,
    Mistral3Model,
    Mistral3PreTrainedModel,
)
from ..nemotron_h.modeling_nemotron_h import (
    NemotronHAttention,
    NemotronHExperts,
    NemotronHMLP,
    NemotronHMoE,
    NemotronHRMSNorm,
    NemotronHRMSNormGated,
)
from ..qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from ..qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet
from ..qwen3_next.modeling_qwen3_next import (
    torch_chunk_gated_delta_rule,
    torch_recurrent_gated_delta_rule,
)


@auto_docstring(checkpoint="AntonV/NemoChonk-Nano-95B-A7B-Preview-HF-testing")
@strict
class Mistral5NemochonkTextConfig(Qwen3_5TextConfig):
    r"""
    linear_conv_kernel_dim (`int`, *optional*, defaults to 4):
        Kernel size of the convolution used in linear attention layers.
    linear_key_head_dim (`int`, *optional*, defaults to 128):
        Dimension of each key head in linear attention layers.
    linear_value_head_dim (`int`, *optional*, defaults to 64):
        Dimension of each value head in linear attention layers.
    linear_num_key_heads (`int`, *optional*, defaults to 24):
        Number of key heads in linear attention layers.
    linear_num_value_heads (`int`, *optional*, defaults to 24):
        Number of value heads in linear attention layers.
    mlp_layer_types (`list[str]`, *optional*):
        Feed-forward type per decoder layer: `"dense"`, `"sparse"`, or `"none"`.
    index_n_heads (`int`, *optional*, defaults to 4):
        Number of attention heads used by the indexer.
    index_head_dim (`int`, *optional*, defaults to 128):
        Dimension of each attention head in the indexer.
    index_topk (`int`, *optional*, defaults to 2048):
        Maximum number of tokens selected by the indexer for sparse attention.
    indexer_norm_eps (`float`, *optional*, defaults to 1e-6):
        Epsilon used by the indexer's query and key layer normalization.
    linear_num_householder (`int`, *optional*, defaults to 3):
        Number of Householder updates per token.
    linear_decay_lower_bound (`float`, *optional*):
        Optional minimum logarithmic GDP decay.
    moe_latent_size (`int`, *optional*, defaults to 768):
        Latent dimension to which hidden states are projected before being processed by the routed experts.
    scoring_func (`str`, *optional*, defaults to `"sigmoid"`):
        Scoring function used by the MoE router to compute expert routing scores.
    router_bias_space (`str`, *optional*, defaults to `"score"`):
        Apply correction bias in sigmoid-score space (`"score"`) or in logit space (`"logit"`).
    mlp_softcap (`float`, *optional*, defaults to 16.0):
        Softcap applied before squared ReLU.
    hc_mult (`int`, *optional*, defaults to 3):
        Number of persistent residual streams.
    residual_in_fp32 (`bool`, *optional*, defaults to `False`):
        Whether to maintain residual connections in float32.
    """

    model_type = "mistral5_nemochonk_text"
    attribute_map = {
        "num_local_experts": "n_routed_experts",
        "num_experts": "n_routed_experts",
    }
    base_model_tp_plan = {
        "layers.*.mlp.up_proj": "colwise",
        "layers.*.mlp.down_proj": "rowwise",
        "layers.*.mlp.shared_experts.up_proj": "colwise",
        "layers.*.mlp.shared_experts.down_proj": "rowwise",
        "layers.*.mlp.fc1_latent_proj": "colwise_gather_output",
        "layers.*.mlp.fc2_latent_proj": "rowwise_split_input",
    }
    base_model_ep_plan = {
        "layers.*.mlp.experts.up_proj": "grouped_gemm",
        "layers.*.mlp.experts.down_proj": "grouped_gemm",
        "layers.*.mlp.experts": "ep_dispatch_experts",
    }

    vocab_size: int = 262144
    hidden_size: int = 3072
    num_hidden_layers: int = 40
    num_key_value_heads: int = 1
    max_position_embeddings: int = 1048576
    rms_norm_eps: float = 1e-5

    mlp_layer_types: list[str] | None = None
    index_n_heads: int = 4
    index_head_dim: int = 128
    index_topk: int = 2048
    indexer_norm_eps: float = 1e-6

    linear_num_key_heads: int = 24
    linear_num_value_heads: int = 24
    linear_value_head_dim: int = 64
    linear_num_householder: int = 3
    linear_decay_lower_bound: float | None = None

    n_routed_experts: int = 512
    n_shared_experts: int = 1
    num_experts_per_tok: int = 10
    moe_intermediate_size: int = 4096
    moe_latent_size: int = 768
    routed_scaling_factor: float = 3.16
    scoring_func: str = "sigmoid"
    router_bias_space: str = "score"
    output_router_logits: bool = False
    mlp_hidden_act: str = "relu2_softcap"
    mlp_softcap: float = 16.0
    mlp_bias: bool = False

    hc_mult: int = 3
    residual_in_fp32: bool = False

    rope_parameters = AttributeError()
    ignore_keys_at_rope_validation = AttributeError()
    attention_bias = AttributeError()

    @property
    def index_group_size(self) -> int:
        return 1

    @property
    def moe_shared_expert_intermediate_size(self) -> int:
        return self.n_shared_experts * self.moe_intermediate_size

    def __post_init__(self, **kwargs):
        if self.layer_types is None:
            # Every five layers, with shorter intervals at the beginning and end
            indexed_layers = {3, self.num_hidden_layers - 4, *range(7, self.num_hidden_layers - 5, 5)}
            self.layer_types = [
                "indexed_attention" if i in indexed_layers else "linear_attention"
                for i in range(self.num_hidden_layers)
            ]

        if self.mlp_layer_types is None:
            self.mlp_layer_types = []
            for i in range(self.num_hidden_layers):
                # Beginning and ending
                if i < 2 or i >= self.num_hidden_layers - 2:
                    mlp_type = "dense"
                # No mlp before DSAs
                elif self.layer_types[i + 1] == "indexed_attention":
                    mlp_type = "none"
                # Otherwise MoE
                else:
                    mlp_type = "sparse"
                self.mlp_layer_types.append(mlp_type)

        PreTrainedConfig.__post_init__(self, **kwargs)

    def validate_layer_type(self):
        """We allow `none` mlps"""
        for name, allowed in (
            ("layer_types", {"linear_attention", "indexed_attention"}),
            ("mlp_layer_types", {"dense", "sparse", "none"}),
        ):
            values = getattr(self, name)
            if len(values) != self.num_hidden_layers or not set(values) <= allowed:
                raise ValueError(f"Invalid {name}: expected {self.num_hidden_layers} entries from {allowed}")


@auto_docstring(checkpoint="AntonV/NemoChonk-Nano-95B-A7B-Preview-HF-testing")
@strict
class Mistral5NemochonkConfig(Mistral3Config):
    model_type = "mistral5_nemochonk"
    sub_configs_defaults = {
        "text_config": SubConfigSpec(config_class=AutoConfig, model_type="mistral5_nemochonk_text"),
        "vision_config": SubConfigSpec(
            config_class=AutoConfig,
            model_type="pixtral",
            init_kwargs={
                "hidden_size": 2048,
                "intermediate_size": 6144,
                "num_hidden_layers": 30,
                "num_attention_heads": 16,
                "image_size": 1540,
                "patch_size": 14,
                "hidden_act": "gelu",
                "num_channels": 3,
            },
        ),
    }
    projector_hidden_act: str = "gelu_pytorch_tanh"
    tie_word_embeddings: bool = False


class Mistral5NemochonkTextRMSNorm(NemotronHRMSNorm):
    pass


class Mistral5NemochonkTextRMSNormGated(NemotronHRMSNormGated):
    def forward(self, hidden_states, gate=None):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        if gate is not None:
            hidden_states = hidden_states * nn.functional.silu(gate.to(torch.float32))
        *prefix_dims, last_dim = hidden_states.shape
        group_count = last_dim // self.group_size
        hidden_states_group = hidden_states.view(*prefix_dims, group_count, self.group_size)
        variance = hidden_states_group.pow(2).mean(-1, keepdim=True)
        hidden_states_group = hidden_states_group * torch.rsqrt(variance + self.variance_epsilon)
        hidden_states = hidden_states_group.view(*prefix_dims, group_count * self.group_size)
        # TODO: check whether nemotron or vllm rounding is correct
        return (self.weight * hidden_states).to(input_dtype)


class Mistral5NemochonkTextHyperHead(nn.Module):
    """Final HC-stream collapse before the shared RMSNorm."""

    def __init__(self, config):
        super().__init__()
        self.hc_mult = config.hc_mult
        self.hc_pre = nn.Parameter(torch.empty(self.hc_mult, dtype=torch.float32))

    def forward(self, hidden_streams: torch.Tensor) -> torch.Tensor:
        pre = self.hc_pre.to(hidden_streams.dtype)
        return torch.matmul(pre, hidden_streams)


class Mistral5NemochonkTextHyperConnection(nn.Module):
    """Independent static hyper-connections with learned per-stream retention."""

    def __init__(self, config):
        super().__init__()
        self.hc_mult = config.hc_mult
        self.hc_pre = nn.Parameter(torch.empty(self.hc_mult, dtype=torch.float32))
        self.hc_post = nn.Parameter(torch.empty(self.hc_mult, dtype=torch.float32))
        self.hc_res = nn.Parameter(torch.empty(self.hc_mult, dtype=torch.float32))

    def forward(self, hidden_streams: torch.Tensor):
        pre = self.hc_pre
        post = self.hc_post.to(hidden_streams.dtype)
        comb = self.hc_res.to(hidden_streams.dtype)

        collapsed = torch.matmul(pre.to(hidden_streams.dtype), hidden_streams)
        return post, comb, collapsed


class Mistral5NemochonkTextMLP(NemotronHMLP):
    def __init__(self, config, intermediate_size=None, **kwargs):
        super().__init__(config, intermediate_size, **kwargs)
        self.act_fn = ACT2CLS[config.mlp_hidden_act](beta=config.mlp_softcap)

    def forward(self, x, **kwargs):
        return super().forward(x)


class Mistral5NemochonkTextExperts(NemotronHExperts):
    def __init__(self, config):
        super().__init__(config)
        self.act_fn = ACT2CLS[config.mlp_hidden_act](beta=config.mlp_softcap, round_before_square=True)


class Mistral5NemochonkTextTopKRouter(Inkling2TopKRouter):
    def __init__(self, config):
        super().__init__(config)
        self.router_bias_space = config.router_bias_space

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden_states = hidden_states.float()
        flat = hidden_states.reshape(-1, self.hidden_dim)
        logits = F.linear(flat.float(), self.weight.float())
        scores = self.score_fn(logits)
        # Key difference: the correction bias can operate on logits or sigmoid scores
        scores_for_choice = logits if self.router_bias_space == "logit" else scores
        indices = torch.topk(
            scores_for_choice + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False
        ).indices
        weights = scores.gather(1, indices)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        return logits, weights * self.routed_scaling_factor, indices


class Mistral5NemochonkTextMoE(NemotronHMoE):
    def __init__(self, config, layer_idx=None):
        super().__init__(config, layer_idx)
        self.gate = Mistral5NemochonkTextTopKRouter(config)
        self.hc = Mistral5NemochonkTextHyperHead(config)
        self.norm = Mistral5NemochonkTextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.latent_norm = Mistral5NemochonkTextRMSNorm(config.moe_latent_size, eps=config.rms_norm_eps)

    def forward(self, hidden_states, residual):
        orig_shape = hidden_states.shape

        # Key difference: (pre-attn) residuals act as main input for the moe (interleaved residuals)
        routed_states = self.norm(self.hc(residual).to(dtype=hidden_states.dtype))
        _, topk_weights, topk_indices = self.gate(routed_states)
        routed_states = routed_states.reshape(-1, routed_states.shape[-1])

        routed_states = self.fc1_latent_proj(routed_states)
        routed_states = self.experts(routed_states, topk_indices, topk_weights)
        routed_states = self.latent_norm(routed_states)
        routed_states = self.fc2_latent_proj(routed_states)

        routed_states = routed_states.view(*orig_shape)
        hidden_states = routed_states + self.shared_experts(hidden_states)
        return hidden_states


class Mistral5NemochonkTextIndexer(DeepseekV32Indexer):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        del self.q_lora_rank
        del self.qk_rope_head_dim

        self.wq_b = nn.Linear(config.hidden_size, self.n_heads * self.head_dim, bias=False)
        self.q_norm = nn.LayerNorm(config.hidden_size, eps=config.indexer_norm_eps)
        self.k_norm = nn.LayerNorm(self.head_dim, eps=config.indexer_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        cache: Cache | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        batch_size, seq_len, _ = hidden_states.shape

        # Key difference: NoPE + using simple layernorms
        q = self.wq_b(self.q_norm(hidden_states))
        q = q.view(batch_size, seq_len, self.n_heads, self.head_dim)

        k = self.k_norm(self.wk(hidden_states))
        k = prepare_indexer_keys(k, attention_mask, **kwargs)

        if cache is not None:
            k = cache.update_compressed_states(k, self.layer_idx, attention_mask, seq_len)

        return self.selector(q, k, hidden_states, attention_mask, **kwargs)


# Similar to `dsv32` but no MLA
@no_inherit_decorator
class Mistral5NemochonkTextAttention(NemotronHAttention):
    def __init__(self, config: Mistral5NemochonkTextConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        self.indexer = Mistral5NemochonkTextIndexer(config, layer_idx)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        cache: Cache | None = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        if cache is not None:
            key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

        topk_indices = self.indexer(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            cache=cache,
            **kwargs,
        )

        attention_mask = build_attention_mask_from_topk(
            self.config,
            topk_indices=topk_indices,
            query_states=query_states,
            kv_length=key_states.shape[2],
        )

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
            indices=topk_indices,
            **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


@use_kernelized_func(
    [
        torch_recurrent_gated_delta_rule,
        torch_chunk_gated_delta_rule,
        causal_conv1d_forward,
        causal_conv1d_fn,
        causal_conv1d_update,
    ]
)
class Mistral5NemochonkTextGatedDeltaProduct(Qwen3_5GatedDeltaNet):
    def __init__(self, config: Mistral5NemochonkTextConfig, layer_idx: int):
        self.num_householder = config.linear_num_householder
        super().__init__(config, layer_idx)
        self.decay_lower_bound = config.linear_decay_lower_bound

        self.conv_dim = self.key_dim + self.num_householder * (self.key_dim + self.value_dim)
        self.in_proj_qkv = nn.Linear(
            self.hidden_size, self.key_dim + self.num_householder * (self.key_dim + self.value_dim), bias=False
        )
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads * self.num_householder, bias=False)

        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads, dtype=torch.float32))
        A = torch.empty(self.num_v_heads, dtype=torch.float32).uniform_(0.01, 16)
        self.A_log = nn.Parameter(torch.log(A))

        self.norm = Mistral5NemochonkTextRMSNormGated(
            self.value_dim, group_size=self.head_v_dim, eps=config.rms_norm_eps
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache: Cache | None = None,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)

        # Set up dimensions for reshapes later
        batch_size, seq_len, _ = hidden_states.shape
        # Retrieve the recurrent state if there is a cache.
        if cache is not None:
            recurrent_state = cache.get_recurrent_state(self.layer_idx, state_idx=0)
        else:
            recurrent_state = None

        mixed_qkv = self.in_proj_qkv(hidden_states)
        mixed_qkv = mixed_qkv.transpose(1, 2)

        z = self.in_proj_z(hidden_states)
        z = z.reshape(batch_size, seq_len, -1, self.head_v_dim)

        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)

        mixed_qkv = causal_conv1d_forward(
            self.conv1d,
            mixed_qkv,
            cache,
            self.layer_idx,
            activation=self.activation,
            **kwargs,
        )

        mixed_qkv = mixed_qkv.transpose(1, 2)

        # Key difference: Householder expansion
        query, key, value = torch.split(
            mixed_qkv,
            [
                self.key_dim,
                self.num_householder * self.key_dim,
                self.num_householder * self.value_dim,
            ],
            dim=-1,
        )

        query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
        key = key.reshape(batch_size, seq_len, -1, self.num_householder, self.head_k_dim)
        value = value.reshape(batch_size, seq_len, -1, self.num_householder, self.head_v_dim)

        beta = b.float().sigmoid()
        beta = beta.reshape(batch_size, seq_len, -1, self.num_householder)
        g = -self.A_log.exp() * F.softplus(a.float() + self.dt_bias)

        # Key difference: Optional clamping
        if self.decay_lower_bound is not None:
            g = g.clamp_min(self.decay_lower_bound)

        # Key difference: multiple Householder updates per token with decay applied only once
        query = F.pad(query.unsqueeze(2), (0, 0, 0, 0, self.num_householder - 1, 0)).flatten(1, 2)
        key = key.transpose(2, 3).flatten(1, 2)
        value = value.transpose(2, 3).flatten(1, 2)
        beta = beta.transpose(2, 3).flatten(1, 2)
        g = F.pad(g.unsqueeze(2), (0, 0, 0, self.num_householder - 1)).flatten(1, 2)

        if recurrent_state is not None and seq_len == 1:
            core_attn_out, last_recurrent_state = torch_recurrent_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=recurrent_state,
                output_final_state=cache is not None,
                use_qk_l2norm_in_kernel=True,
                **kwargs,
            )
        else:
            num_intermediate_recurrent_states = (
                cache.get_recurrent_states_to_keep(self.layer_idx) if cache is not None else 0
            )
            num_intermediate_recurrent_states = min(num_intermediate_recurrent_states, seq_len)

            # Key difference: each logical token has multiple Householder updates
            effective_sequence_length = (seq_len - num_intermediate_recurrent_states) * self.num_householder

            all_outputs = []
            last_recurrent_state = recurrent_state

            # First, perform the fast chunked computation
            if effective_sequence_length > 0:
                chunked_attn_out, last_recurrent_state = torch_chunk_gated_delta_rule(
                    query[:, :effective_sequence_length],
                    key[:, :effective_sequence_length],
                    value[:, :effective_sequence_length],
                    g=g[:, :effective_sequence_length],
                    beta=beta[:, :effective_sequence_length],
                    initial_state=recurrent_state,
                    output_final_state=cache is not None,
                    use_qk_l2norm_in_kernel=True,
                    **kwargs,
                )
                all_outputs.append(chunked_attn_out)

            # If we need to return intermediate recurrent state, we now do it sequentially after the chunked part
            intermediate_recurrent_states = []
            for start in range(effective_sequence_length, seq_len * self.num_householder, self.num_householder):
                end = start + self.num_householder
                local_attn_out, last_recurrent_state = torch_recurrent_gated_delta_rule(
                    query[:, start:end],
                    key[:, start:end],
                    value[:, start:end],
                    g=g[:, start:end],
                    beta=beta[:, start:end],
                    initial_state=last_recurrent_state,
                    output_final_state=True,
                    use_qk_l2norm_in_kernel=True,
                    **kwargs,
                )
                all_outputs.append(local_attn_out)
                intermediate_recurrent_states.append(last_recurrent_state)

            core_attn_out = torch.cat(all_outputs, dim=1)
            last_recurrent_state = (
                intermediate_recurrent_states if len(intermediate_recurrent_states) > 0 else last_recurrent_state
            )

        # Update cache
        if cache is not None:
            cache.update_recurrent_state(last_recurrent_state, self.layer_idx)

        # Key difference: retain only the final update of each logical token
        core_attn_out = core_attn_out[:, self.num_householder - 1 :: self.num_householder]

        # Reshape input data into 2D tensor
        core_attn_out = core_attn_out.reshape(-1, self.value_dim)
        z = z.reshape(-1, self.value_dim)
        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)

        output = self.out_proj(core_attn_out)
        return output


class Mistral5NemochonkTextDecoderLayer(HYV4DecoderLayer):
    def __init__(self, config: Mistral5NemochonkTextConfig, layer_idx: int):
        self.layer_type = config.layer_types[layer_idx]
        mlp_type = config.mlp_layer_types[layer_idx]
        super().__init__(config, layer_idx)

        self.self_attn = (
            Mistral5NemochonkTextGatedDeltaProduct(config, layer_idx)
            if self.layer_type == "linear_attention"
            else Mistral5NemochonkTextAttention(config, layer_idx)
        )

        self.mlp = (
            Mistral5NemochonkTextMoE(config, layer_idx)
            if mlp_type == "sparse"
            else Mistral5NemochonkTextMLP(config)
            if mlp_type == "dense"
            else None
        )
        self.post_attention_layernorm = (
            Mistral5NemochonkTextRMSNorm(config.hidden_size, eps=config.rms_norm_eps) if mlp_type != "none" else None
        )
        self.ffn_hc = Mistral5NemochonkTextHyperConnection(config) if mlp_type != "none" else None

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        use_cache: bool | None = False,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        dtype = hidden_states.dtype

        # Self Attention
        residual = hidden_states
        post, comb, hidden_states = self.attn_hc(hidden_states)
        hidden_states = self.input_layernorm(hidden_states.to(dtype=self.input_layernorm.weight.dtype))

        if self.layer_type == "linear_attention":
            hidden_states = self.self_attn(
                hidden_states=hidden_states,
                cache=cache,
                attention_mask=attention_mask,
                **kwargs,
            )
        else:
            hidden_states, _ = self.self_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                use_cache=use_cache,
                **kwargs,
            )

        hidden_states = torch.addcmul(
            residual * comb.unsqueeze(-1), hidden_states.to(dtype).unsqueeze(-2), post.unsqueeze(-1)
        )

        # Key difference: optional MLPs
        if self.mlp is None:
            return hidden_states

        # Feed Forward
        ffn_residual = hidden_states
        post, comb, hidden_states = self.ffn_hc(hidden_states)
        hidden_states = self.post_attention_layernorm(
            hidden_states.to(dtype=self.post_attention_layernorm.weight.dtype)
        )
        hidden_states = self.mlp(hidden_states, residual=residual)
        hidden_states = torch.addcmul(
            ffn_residual * comb.unsqueeze(-1), hidden_states.to(dtype).unsqueeze(-2), post.unsqueeze(-1)
        )

        return hidden_states


class Mistral5NemochonkPreTrainedModel(Mistral3PreTrainedModel):
    config: Mistral5NemochonkConfig
    _no_split_modules = ["Mistral5NemochonkTextDecoderLayer"]
    _supports_flash_attn = False  # DSA
    _supports_flex_attn = False  # too expensive to create mask per layer
    _keys_to_ignore_on_load_unexpected = [r"(^|\.)mtp\..*"]
    _keep_in_fp32_modules_strict = [
        "A_log",
        "dt_bias",
        "hc_pre",
        "hc_post",
        "hc_res",
        "e_score_correction_bias",
        "gate.weight",
    ]

    def _init_weights(self, module):
        PreTrainedModel._init_weights(self, module)

        config = self.config.get_text_config()
        if isinstance(module, Mistral5NemochonkTextExperts):
            init.normal_(module.up_proj, mean=0.0, std=config.initializer_range)
            init.normal_(module.down_proj, mean=0.0, std=config.initializer_range)
        elif isinstance(module, Mistral5NemochonkTextTopKRouter):
            init.normal_(module.weight, mean=0.0, std=config.initializer_range)
            init.zeros_(module.e_score_correction_bias)
        elif isinstance(module, Mistral5NemochonkTextGatedDeltaProduct):
            init.ones_(module.dt_bias)
            init.copy_(
                module.A_log,
                torch.empty(module.num_v_heads, device=module.A_log.device).uniform_(0.01, 16).log_(),
            )
        # Hardcoded in mistral's `params.json`
        elif isinstance(module, Mistral5NemochonkTextHyperConnection):
            init.constant_(module.hc_pre, 0.5)
            init.constant_(module.hc_post, 0.01)
            init.constant_(module.hc_res, 0.999)
        elif isinstance(module, Mistral5NemochonkTextHyperHead):
            init.constant_(module.hc_pre, 0.5)


class Mistral5NemochonkTextModel(HYV4Model, Mistral5NemochonkPreTrainedModel):
    config: Mistral5NemochonkTextConfig
    input_modalities = "text"
    _can_record_outputs = {
        "hidden_states": Mistral5NemochonkTextDecoderLayer,
        "attentions": Mistral5NemochonkTextAttention,
        "router_logits": OutputRecorder(Mistral5NemochonkTextTopKRouter, index=0),
    }

    def __init__(self, config: Mistral5NemochonkTextConfig):
        super().__init__(config)
        del self.rotary_emb

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> MoeModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds: torch.Tensor = self.embed_tokens(input_ids)

        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)

        if position_ids is None:
            past_seen_tokens = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)

        # It may already have been prepared by e.g. `generate`.
        if not isinstance(causal_mask_mapping := attention_mask, dict):
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache": cache,
                "position_ids": position_ids,
            }
            causal_mask_mapping = {
                "indexed_attention": create_compression_mask(**mask_kwargs, **kwargs),
                "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
            }

        hidden_states = inputs_embeds.float() if self.config.residual_in_fp32 else inputs_embeds
        hidden_states = hidden_states.unsqueeze(2).expand(-1, -1, self.config.hc_mult, -1).contiguous()

        for layer_idx, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask_mapping[self.config.layer_types[layer_idx]],
                position_ids=position_ids,
                cache=cache,
                use_cache=use_cache,
                **kwargs,
            )

        hidden_states = self.norm(self.hc_head(hidden_states).to(dtype=inputs_embeds.dtype))

        return MoeModelOutputWithPast(last_hidden_state=hidden_states, cache=cache)


class Mistral5NemochonkModel(Mistral3Model):
    pass


class Mistral5NemochonkForCausalLM(HYV4ForCausalLM, Mistral5NemochonkPreTrainedModel):
    config: Mistral5NemochonkTextConfig
    input_modalities = "text"
    _keep_in_fp32_modules_strict = [
        "A_log",
        "dt_bias",
        "hc_pre",
        "hc_post",
        "hc_res",
        "e_score_correction_bias",
        "gate.weight",
        "lm_head",
    ]


class Mistral5NemochonkForConditionalGeneration(Mistral3ForConditionalGeneration):
    _keep_in_fp32_modules_strict = [
        "A_log",
        "dt_bias",
        "hc_pre",
        "hc_post",
        "hc_res",
        "e_score_correction_bias",
        "gate.weight",
        "lm_head",
    ]

    def __init__(self, config: Mistral5NemochonkConfig):
        super().__init__(config)
        self.lm_head = nn.Linear(
            config.text_config.hidden_size, config.text_config.vocab_size, bias=False, dtype=torch.float32
        )

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        image_sizes: torch.Tensor | None = None,
        mm_encoder_outputs: dict[str, BaseModelOutputWithPooling] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> MultimodalMoeCausalLMOutputWithPast:
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            image_sizes=image_sizes,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )
        hidden_states = slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep)
        # Key difference: lm head is in fp32
        logits = self.lm_head(hidden_states.to(dtype=self.lm_head.weight.dtype))

        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits, labels=labels, vocab_size=self.config.text_config.vocab_size, **kwargs
            )

        return MultimodalMoeCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
            image_outputs=outputs.image_outputs,
        )


__all__ = [
    "Mistral5NemochonkConfig",
    "Mistral5NemochonkTextConfig",
    "Mistral5NemochonkPreTrainedModel",
    "Mistral5NemochonkTextModel",
    "Mistral5NemochonkForCausalLM",
    "Mistral5NemochonkModel",
    "Mistral5NemochonkForConditionalGeneration",
]
