# Copyright 2026 KRAFTON and the HuggingFace Inc. team. All rights reserved.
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
"""PyTorch Raon-1 mini model."""

import math
from collections.abc import Callable

import torch
import torch.nn.functional as F
from huggingface_hub.dataclasses import strict
from torch import nn

from ... import initialization as init
from ...cache_utils import Cache, DynamicCache
from ...generation import GenerationConfig, GenerationMixin, LogitsProcessorList
from ...masking_utils import create_causal_mask, create_recurrent_attention_mask
from ...modeling_flash_attention_utils import FlashAttentionKwargs
from ...modeling_outputs import MoeCausalLMOutputWithPast, MoeModelOutputWithPast
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS, slice_logits_to_keep
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring
from ..deepseek_v3.modeling_deepseek_v3 import DeepseekV3MLP
from ..glm5_next.modeling_glm5_next import (
    Glm5NextTextForgetGate,
    Glm5NextTextLinearAttention,
    Glm5NextTextRMSNormGated,
    apply_mask_to_padding_states,
    causal_conv1d_forward,
    chunk_kimi_delta_attention,
    recurrent_kimi_delta_attention,
)
from ..inkling2.modeling_inkling2 import Inkling2Experts, Inkling2SoftcappedSwiGLU
from ..kimi_linear.configuration_kimi_linear import KimiLinearConfig
from ..kimi_linear.modeling_kimi_linear import (
    KimiLinearAttention,
    KimiLinearDecoderLayer,
    KimiLinearForCausalLM,
    KimiLinearModel,
    KimiLinearMoE,
    KimiLinearPreTrainedModel,
    KimiLinearTopkRouter,
)
from ..llama.modeling_llama import LlamaRMSNorm, eager_attention_forward
from .generation_raon1_mini import Raon1MiniPresencePenaltyLogitsProcessor


@auto_docstring(checkpoint="KRAFTON/Raon-1-mini")
@strict
class Raon1MiniConfig(KimiLinearConfig):
    r"""
    n_group (`int`, *optional*, defaults to 1):
        Number of groups for routed experts.
    mlp_layer_types (`list[str]`, *optional*):
        Whether each layer uses a `"dense"` MLP or a `"sparse"` mixture of experts.
    linear_head_dim (`int`, *optional*, defaults to 128):
        Dimension of each head in the linear attention layers.
    linear_num_heads (`int`, *optional*, defaults to 40):
        Number of heads in the linear attention layers.
    linear_conv_kernel_dim (`int`, *optional*, defaults to 4):
        Kernel size of the short convolution applied to queries, keys and values in the linear attention layers.
    linear_lower_bound (`float`, *optional*, defaults to -5.0):
        Lower bound of the log decay in the linear attention layers.
    activation_situ_beta (`float`, *optional*, defaults to 4.0):
        Softcap of the linear gate factor in the SiTU-GLU activation of the MLPs and experts.
    activation_situ_linear_beta (`float`, *optional*, defaults to 25.0):
        Softcap of the up projection in the SiTU-GLU activation of the MLPs and experts.
    raon_mhc_streams (`int`, *optional*, defaults to 4):
        Number of residual streams.
    raon_mhc_post_factor (`float`, *optional*, defaults to 2.0):
        Upper bound of the gates that write a block's output back to the streams.
    raon_mhc_selector_eps (`float`, *optional*, defaults to 1e-05):
        Epsilon of the RMS normalization of the flattened streams in the hyper-connections.
    reasoning_effort_steering (`dict`, *optional*):
        Steering applied to the output of the mixture of experts: `layers` lists the layers that hold a steering
        vector, `alpha` maps each reasoning effort to the strength it is added with and `default` names the effort
        used when `reasoning_effort` is not passed. An empty `layers` disables it.
    """

    model_type = "raon1_mini"
    attribute_map = {
        "norm_topk_prob": "moe_renormalize",
        "num_local_experts": "num_experts",
        "n_routed_experts": "num_experts",
        "num_experts_per_tok": "num_experts_per_token",
        "n_shared_experts": "num_shared_experts",
        "mlp_gate_softcap": "activation_situ_beta",
        "mlp_up_softcap": "activation_situ_linear_beta",
    }
    vocab_size: int = 259840
    hidden_size: int = 2560
    intermediate_size: int = 12032
    moe_intermediate_size: int = 1088
    num_hidden_layers: int = 25
    num_attention_heads: int = 40
    num_key_value_heads: int | None = None
    num_local_experts: int = 128
    num_experts_per_tok: int | None = 6
    routed_scaling_factor: float = 1.0
    q_lora_rank: int | None = 576
    linear_num_heads: int = 40
    linear_lower_bound: float | None = -5.0
    activation_situ_beta: float = 4.0
    activation_situ_linear_beta: float = 25.0
    raon_mhc_streams: int = 4
    raon_mhc_post_factor: float = 2.0
    raon_mhc_selector_eps: float = 1e-5
    reasoning_effort_steering: dict | None = None
    max_position_embeddings: int = 262144
    pad_token_id: int | None = 259200
    bos_token_id: int | None = None
    eos_token_id: int | list[int] | None = None

    pretraining_tp = AttributeError()

    def __post_init__(self, **kwargs):
        if self.eos_token_id is None:
            self.eos_token_id = [259202, 259200]
        if self.reasoning_effort_steering is None:
            self.reasoning_effort_steering = {
                "alpha": {"none": 0, "low": 0.3, "medium": 0.1, "high": 0.05, "xhigh": 0.02, "max": 0},
                "default": "high",
                "layers": [12, 14, 16, 18, 20],
            }
        # SiTU is SiLU with softcaps, which are separate attributes
        if self.hidden_act == "situ":
            self.hidden_act = "silu"

        # The released checkpoints store the linear attention attributes in a sub-dict
        rda_config = kwargs.pop("rda_config", None) or {}
        self.linear_head_dim = rda_config.get("head_dim", self.linear_head_dim)
        self.linear_num_heads = rda_config.get("num_heads", self.linear_num_heads)
        self.linear_conv_kernel_dim = rda_config.get("conv_kernel_size", self.linear_conv_kernel_dim)
        self.linear_lower_bound = rda_config.get("gate_lower_bound", self.linear_lower_bound)
        if self.layer_types is None:
            if "rda_layers" in rda_config:
                linear_layers = rda_config["rda_layers"]  # 1-indexed in the checkpoints
                self.layer_types = [
                    "linear_attention" if i + 1 in linear_layers else "full_attention"
                    for i in range(self.num_hidden_layers)
                ]
            else:
                # Every fourth layer and the last one
                self.layer_types = [
                    "full_attention" if (i + 1) % 4 == 0 or i + 1 == self.num_hidden_layers else "linear_attention"
                    for i in range(self.num_hidden_layers)
                ]
        super().__post_init__(**kwargs)

        # The skip-list of the released MXFP8 checkpoints is written for their original code, where every expert is a
        # module of its own and `mlp` only names the dense layers. Here it would also skip the stacked experts. The names
        # have to match with and without the `model.` prefix, which the base model does not have.
        quantization_config = getattr(self, "quantization_config", None)
        if (
            isinstance(quantization_config, dict)
            and quantization_config.get("quant_method") == "mxfp8"
            and "scale_fmt" not in quantization_config
        ):
            ignored_layers = [
                name.replace("model.layers", ".*layers")
                for name in quantization_config.get("ignored_layers", [])
                if not name.endswith((".experts$", ".mlp*"))
            ]
            ignored_layers += [
                rf".*layers\.{i}\.mlp" for i, layer_type in enumerate(self.mlp_layer_types) if layer_type == "dense"
            ]
            self.quantization_config = {
                **quantization_config,
                "scale_fmt": "ue8m0",
                "ignored_layers": ignored_layers,
            }


class Raon1MiniRMSNorm(LlamaRMSNorm):
    pass


class Raon1MiniRMSNormGated(Glm5NextTextRMSNormGated):
    pass


class Raon1MiniSoftcappedSwiGLU(Inkling2SoftcappedSwiGLU):
    def __init__(self, config: Raon1MiniConfig):
        super().__init__(config)


class Raon1MiniMLP(DeepseekV3MLP):
    def __init__(self, config: Raon1MiniConfig, intermediate_size: int | None = None):
        super().__init__(config, intermediate_size)
        self.act_fn = Raon1MiniSoftcappedSwiGLU(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x), self.up_proj(x)))


class Raon1MiniHyperConnection(nn.Module):
    r"""
    Raon's manifold-constrained hyper-connections. Like in DeepSeek-V4, the residual is made of several streams: they
    are collapsed into one input for each attention or MLP block (`pre`), the output of the block is written back to
    all of them (`post`) and the streams are mixed with each other (`comb`).

    `comb` is doubly stochastic by construction instead of through Sinkhorn-Knopp iterations. The projected weights `Z`
    are lifted to a matrix `E = Q Z Q^T` whose rows and columns sum to 0, as the columns of `Q` are an orthonormal basis
    of the vectors that sum to 0. `E` is added to the doubly stochastic `B = (I + 1/N) / 2`, after being scaled down
    just enough to keep every entry non-negative. `eta` interpolates between this matrix and the identity.
    """

    def __init__(self, config: Raon1MiniConfig):
        super().__init__()
        self.num_streams = config.raon_mhc_streams
        self.post_factor = config.raon_mhc_post_factor
        self.eps = config.raon_mhc_selector_eps
        streams_dim = self.num_streams * config.hidden_size
        comb_dim = (self.num_streams - 1) ** 2

        self.phi_pre = nn.Parameter(torch.empty(self.num_streams, streams_dim))
        self.phi_post = nn.Parameter(torch.empty(self.num_streams, streams_dim))
        self.phi_z = nn.Parameter(torch.empty(comb_dim, streams_dim))
        self.alpha_pre = nn.Parameter(torch.empty(()))
        self.alpha_post = nn.Parameter(torch.empty(()))
        self.alpha_z = nn.Parameter(torch.empty(()))
        self.b_pre = nn.Parameter(torch.empty(self.num_streams))
        self.b_post = nn.Parameter(torch.empty(self.num_streams))
        self.b_z = nn.Parameter(torch.empty(comb_dim))
        self.eta = nn.Parameter(torch.empty((), dtype=torch.float32))
        self.zero_sum_basis = nn.Buffer(self.compute_zero_sum_basis(self.num_streams), persistent=False)

    @staticmethod
    def compute_zero_sum_basis(num_streams: int) -> torch.Tensor:
        """Orthonormal basis (Helmert), of shape `(num_streams, num_streams - 1)`, of the vectors that sum to 0."""
        basis = torch.zeros(num_streams, num_streams - 1, dtype=torch.float32)
        for k in range(1, num_streams):
            basis[:k, k - 1] = 1.0
            basis[k, k - 1] = -k
            basis[:, k - 1] /= math.sqrt(k * (k + 1))
        return basis

    def forward(self, hidden_streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the post gates, the residual mixing weights and the collapsed input."""
        num_streams = self.num_streams
        flattened = hidden_streams.flatten(-2)
        # The projection runs in the model dtype and is normalized afterwards, as in the original
        inv_rms = torch.rsqrt(flattened.float().pow(2).mean(-1, keepdim=True) + self.eps)
        pre, post, comb = (
            F.linear(flattened, phi.to(flattened.dtype)).float() * inv_rms * alpha.float() + bias.float()
            for phi, alpha, bias in (
                (self.phi_pre, self.alpha_pre, self.b_pre),
                (self.phi_post, self.alpha_post, self.b_post),
                (self.phi_z, self.alpha_z, self.b_z),
            )
        )
        pre = torch.sigmoid(pre)
        post = self.post_factor * torch.sigmoid(post)

        identity = torch.eye(num_streams, dtype=torch.float32, device=comb.device)
        center = 0.5 * (identity + 1.0 / num_streams)
        basis = self.zero_sum_basis.float()
        direction = basis @ comb.unflatten(-1, (num_streams - 1, num_streams - 1)) @ basis.T
        excess = (-direction / center).amax(dim=(-2, -1), keepdim=True).clamp_min(0.0)
        comb = center + direction / (1.0 + excess)
        gamma = torch.sigmoid(self.eta.float())
        comb = (1.0 - gamma) * identity + gamma * comb

        collapsed = (pre.unsqueeze(-1) * hidden_streams.float()).sum(dim=-2).to(hidden_streams.dtype)
        return post, comb, collapsed


class Raon1MiniForgetGate(Glm5NextTextForgetGate):
    def __init__(self, config: Raon1MiniConfig):
        super().__init__(config)


class Raon1MiniDeltaAttention(Glm5NextTextLinearAttention):
    """
    Raon Delta Attention (RDA): Kimi Delta Attention with separate gates to erase and to write. Both share the
    recurrence of KDA, where `beta` scales the erased and the written part, so the ratio between the two gates is
    applied to the values.
    """

    def __init__(self, config: Raon1MiniConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        self.forget_gate = Raon1MiniForgetGate(config)
        self.o_norm = Raon1MiniRMSNormGated(self.head_dim, eps=self.layer_norm_epsilon)
        self.rda_w_proj = nn.Linear(self.hidden_size, self.num_heads, bias=False)
        self.g_proj = nn.Linear(self.hidden_size, self.qkv_dim, bias=False)
        del self.g_a_proj
        del self.g_b_proj

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache: Cache | None = None,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ):
        # Zero out padding
        hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)

        batch_size, seq_len = hidden_states.shape[:2]
        hidden_shape = (batch_size, seq_len, -1, self.head_dim)

        recurrent_state = cache.get_recurrent_state(self.layer_idx, state_idx=0) if cache is not None else None
        mixed_qkv = torch.cat(
            [self.q_proj(hidden_states), self.k_proj(hidden_states), self.v_proj(hidden_states)], dim=-1
        ).transpose(1, 2)
        mixed_qkv = causal_conv1d_forward(
            self.conv1d, mixed_qkv, cache, self.layer_idx, activation=self.activation, **kwargs
        )
        query, key, value = (
            states.reshape(hidden_shape) for states in mixed_qkv.transpose(1, 2).split(self.qkv_dim, dim=-1)
        )

        g = self.forget_gate(hidden_states)
        erase_logits = self.b_proj(hidden_states).float()
        write_logits = erase_logits + self.rda_w_proj(hidden_states).float()
        beta = torch.sigmoid(erase_logits)
        write_ratio = torch.exp(F.logsigmoid(write_logits) - F.logsigmoid(erase_logits))
        value = (value.float() * write_ratio.unsqueeze(-1)).to(value.dtype)

        # Only the sequential version can return the intermediate states that the cache may want to keep
        is_decoding = recurrent_state is not None and seq_len == 1
        num_states_to_keep = cache.get_recurrent_states_to_keep(self.layer_idx) if cache is not None else 0
        num_chunked = 0 if is_decoding else max(seq_len - num_states_to_keep, 0)

        outputs = []
        recurrent_states = []
        if num_chunked > 0:
            attn_output, recurrent_state = chunk_kimi_delta_attention(
                query[:, :num_chunked],
                key[:, :num_chunked],
                value[:, :num_chunked],
                g=g[:, :num_chunked],
                beta=beta[:, :num_chunked],
                initial_state=recurrent_state,
                output_final_state=cache is not None,
                use_qk_l2norm_in_kernel=True,
                **kwargs,
            )
            outputs.append(attn_output)
        for i in range(num_chunked, seq_len):
            attn_output, recurrent_state = recurrent_kimi_delta_attention(
                query[:, i : i + 1],
                key[:, i : i + 1],
                value[:, i : i + 1],
                g=g[:, i : i + 1],
                beta=beta[:, i : i + 1],
                initial_state=recurrent_state,
                output_final_state=cache is not None,
                use_qk_l2norm_in_kernel=True,
                **kwargs,
            )
            outputs.append(attn_output)
            recurrent_states.append(recurrent_state)
        attn_output = torch.cat(outputs, dim=1)

        if cache is not None:
            keep_all = len(recurrent_states) > 0 and not is_decoding
            cache.update_recurrent_state(recurrent_states if keep_all else recurrent_state, self.layer_idx)

        gate = self.g_proj(hidden_states).view(hidden_shape)
        attn_output = self.o_norm(attn_output, gate).reshape(batch_size, seq_len, -1)
        return self.o_proj(attn_output)


class Raon1MiniAttention(KimiLinearAttention):
    """Multi-headed Latent Attention (MLA) without positional encoding and with a sigmoid gate on its output."""

    def __init__(self, config: Raon1MiniConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        self.g_proj = nn.Linear(self.hidden_size, self.num_heads * self.v_head_dim, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        cache: Cache | None = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch_size, seq_length = hidden_states.shape[:-1]
        query_shape = (batch_size, seq_length, -1, self.qk_head_dim)

        query_states = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))
        query_states = query_states.view(query_shape).transpose(1, 2)

        compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        kv_nope, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        kv_nope = self.kv_a_layernorm(kv_nope)
        # Both latents are viewed as single-head, 4D tensors so all cache layers handle them correctly
        kv_nope = kv_nope.view(batch_size, 1, seq_length, self.kv_lora_rank)
        k_rot = k_rot.view(batch_size, 1, seq_length, self.qk_rope_head_dim)

        # Cache read / write is performed while latent KV is still compressed
        if cache is not None:
            kv_nope, k_rot = cache.update(kv_nope, k_rot, self.layer_idx, kwargs=kwargs)

        key_states, value_states = self.expand_kv(kv_nope, k_rot, query_length=seq_length, **kwargs)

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

        attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
        attn_output = attn_output * torch.sigmoid(self.g_proj(hidden_states))
        return self.o_proj(attn_output), attn_weights


class Raon1MiniExperts(Inkling2Experts):
    def __init__(self, config: Raon1MiniConfig):
        super().__init__(config)


class Raon1MiniTopkRouter(KimiLinearTopkRouter):
    pass


class Raon1MiniMoE(KimiLinearMoE):
    pass


class Raon1MiniDecoderLayer(KimiLinearDecoderLayer):
    def __init__(self, config: Raon1MiniConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        self.attn_hc = Raon1MiniHyperConnection(config)
        self.ffn_hc = Raon1MiniHyperConnection(config)

        steering = config.reasoning_effort_steering
        self.is_steered = layer_idx in steering["layers"]
        if self.is_steered:
            # The released checkpoints have 0 for "none", which stands for the strength used with thinking turned off
            self.steering_alphas = {**steering["alpha"], "none": steering["alpha"].get("none") or 0.1}
            self.default_effort = steering["default"]
            self.reasoning_effort_steering = nn.Buffer(torch.zeros(config.hidden_size, dtype=torch.float32))

    def steer(self, hidden_states: torch.Tensor, reasoning_effort: str | None) -> torch.Tensor:
        """Add the steering vector of the layer with the strength of the reasoning effort."""
        reasoning_effort = reasoning_effort if reasoning_effort is not None else self.default_effort
        if reasoning_effort not in self.steering_alphas:
            raise ValueError(
                f"`reasoning_effort` must be one of {list(self.steering_alphas)}, got {reasoning_effort!r}"
            )
        steering = self.steering_alphas[reasoning_effort] * self.reasoning_effort_steering.float()
        return (hidden_states.float() + steering).to(hidden_states.dtype)

    def update_streams(
        self, hidden_streams: torch.Tensor, output: torch.Tensor, post: torch.Tensor, comb: torch.Tensor
    ) -> torch.Tensor:
        """Mix the streams and write the output of a block back to them, rounding once to the model dtype."""
        mixed = comb @ hidden_streams.float() + post.unsqueeze(-1) * output.float().unsqueeze(-2)
        return mixed.to(hidden_streams.dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        reasoning_effort: str | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        post, comb, attn_output = self.attn_hc(hidden_states)
        attn_output = self.input_layernorm(attn_output)
        if self.block_type == "linear_attention":
            attn_output = self.self_attn(attn_output, cache=cache, attention_mask=attention_mask, **kwargs)
        else:
            attn_output, _ = self.self_attn(
                attn_output, attention_mask=attention_mask, position_ids=position_ids, cache=cache, **kwargs
            )
        hidden_states = self.update_streams(hidden_states, attn_output, post, comb)

        post, comb, mlp_output = self.ffn_hc(hidden_states)
        mlp_output = self.mlp(self.post_attention_layernorm(mlp_output))
        if self.is_steered:
            mlp_output = self.steer(mlp_output, reasoning_effort)
        return self.update_streams(hidden_states, mlp_output, post, comb)


class Raon1MiniPreTrainedModel(KimiLinearPreTrainedModel):
    _keep_in_fp32_modules_strict = [
        "e_score_correction_bias",
        "gate.weight",
        "dt_bias",
        "A_log",
        "eta",
        "conv1d",
        "reasoning_effort_steering",
    ]

    def _init_weights(self, module):
        super()._init_weights(module)
        std = self.config.initializer_range
        if isinstance(module, Raon1MiniForgetGate):
            init.zeros_(module.A_log)  # as in GLM-5 Next for the forget gates with a lower bound
        elif isinstance(module, Raon1MiniDecoderLayer):
            if module.is_steered:
                init.zeros_(module.reasoning_effort_steering)
        elif isinstance(module, Raon1MiniHyperConnection):
            for phi in (module.phi_pre, module.phi_post, module.phi_z):
                init.normal_(phi, mean=0.0, std=std)
            for alpha in (module.alpha_pre, module.alpha_post, module.alpha_z):
                init.ones_(alpha)
            for bias in (module.b_pre, module.b_post, module.b_z, module.eta):
                init.zeros_(bias)
            init.copy_(module.zero_sum_basis, module.compute_zero_sum_basis(module.num_streams))


class Raon1MiniModel(KimiLinearModel):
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
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)

        if position_ids is None:
            past_seen_tokens = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)

        if not isinstance(causal_mask_mapping := attention_mask, dict):
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache": cache,
                "position_ids": position_ids,
            }
            causal_mask_mapping = {
                "full_attention": create_causal_mask(**mask_kwargs),
                "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
            }

        hidden_states = inputs_embeds.unsqueeze(-2).expand(-1, -1, self.config.raon_mhc_streams, -1).contiguous()
        for i, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask_mapping[self.config.layer_types[i]],
                position_ids=position_ids,
                cache=cache,
                **kwargs,
            )

        hidden_states = self.norm(hidden_states.float().mean(dim=-2).to(inputs_embeds.dtype))
        return MoeModelOutputWithPast(last_hidden_state=hidden_states, cache=cache)


class Raon1MiniForCausalLM(KimiLinearForCausalLM):
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        reasoning_effort: str | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> MoeCausalLMOutputWithPast:
        r"""
        reasoning_effort (`str`, *optional*):
            How much the model thinks, one of the keys of `config.reasoning_effort_steering["alpha"]`. Defaults to
            `config.reasoning_effort_steering["default"]`. Use `"none"` for prompts that turn thinking off.

        Example:

        ```python
        >>> from transformers import AutoTokenizer, Raon1MiniForCausalLM

        >>> model = Raon1MiniForCausalLM.from_pretrained("KRAFTON/Raon-1-mini", device_map="auto")
        >>> tokenizer = AutoTokenizer.from_pretrained("KRAFTON/Raon-1-mini")

        >>> messages = [{"role": "user", "content": "What is 17 * 23?"}]
        >>> inputs = tokenizer.apply_chat_template(
        ...     messages, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        ... ).to(model.device)

        >>> generate_ids = model.generate(**inputs, reasoning_effort="low", max_new_tokens=256)
        >>> tokenizer.decode(generate_ids[0, inputs.input_ids.shape[1] :], skip_special_tokens=True)
        ```"""
        outputs: MoeModelOutputWithPast = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            reasoning_effort=reasoning_effort,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        # Only compute necessary logits, and do not upcast them to float if we are not computing the loss
        hidden_states = slice_logits_to_keep(hidden_states, logits_to_keep)
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)

        return MoeCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
        )

    def _prepare_generation_config(
        self, generation_config: GenerationConfig | None, presence_penalty: float | None = None, **kwargs
    ) -> tuple[GenerationConfig, dict]:
        generation_config, model_kwargs = GenerationMixin._prepare_generation_config(self, generation_config, **kwargs)
        if presence_penalty is not None:
            generation_config.presence_penalty = presence_penalty
        return generation_config, model_kwargs

    def _get_logits_processor(
        self, generation_config: GenerationConfig, input_ids_seq_length: int | None = None, **kwargs
    ) -> LogitsProcessorList:
        processors = GenerationMixin._get_logits_processor(self, generation_config, input_ids_seq_length, **kwargs)
        # The generation config of the released checkpoints has one, which is applied before the temperature
        if presence_penalty := getattr(generation_config, "presence_penalty", None):
            processors.insert(0, Raon1MiniPresencePenaltyLogitsProcessor(presence_penalty, input_ids_seq_length))
        return processors


__all__ = [
    "Raon1MiniConfig",
    "Raon1MiniPreTrainedModel",
    "Raon1MiniModel",
    "Raon1MiniForCausalLM",
]
