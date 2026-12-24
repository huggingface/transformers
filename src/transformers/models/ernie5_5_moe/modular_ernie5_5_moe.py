# Copyright 2026 Baidu Inc. and The HuggingFace Inc. team. All rights reserved.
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
"""ERNIE 5.5 MoE (e.g. ERNIE-5.5-Flash)."""

from collections.abc import Callable
from typing import ClassVar

import torch
import torch.nn.functional as F
from huggingface_hub.dataclasses import strict
from torch import nn

from ... import initialization as init
from ...activations import ACT2CLS
from ...cache_utils import Cache, DynamicCache
from ...configuration_utils import PreTrainedConfig
from ...integrations import use_experts_implementation
from ...masking_utils import build_selection_mask, create_compression_mask, create_sliding_window_causal_mask
from ...modeling_flash_attention_utils import FlashAttentionKwargs
from ...modeling_outputs import MoeCausalLMOutputWithPast, MoeModelOutputWithPast
from ...modeling_rope_utils import ROPE_INIT_FUNCTIONS
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel, slice_logits_to_keep
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring, can_return_tuple, logging
from ...utils.deprecation import deprecate_kwarg
from ...utils.generic import merge_with_config_defaults
from ...utils.output_capturing import OutputRecorder, capture_outputs
from ..axk1.modeling_axk1 import AXK1Attention
from ..deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config
from ..deepseek_v4.modeling_deepseek_v4 import (
    DeepseekV4Attention,
    DeepseekV4Compressor,
    DeepseekV4DecoderLayer,
    DeepseekV4GroupedLinear,
    DeepseekV4HyperConnection,
    DeepseekV4HyperHead,
    DeepseekV4Model,
    DeepseekV4PreTrainedModel,
    DeepseekV4RMSNorm,
    DeepseekV4RotaryEmbedding,
    DeepseekV4UnweightedRMSNorm,
    apply_rotary_pos_emb,
    compress_kv,
)
from ..deepseek_v32.modeling_deepseek_v32 import (
    DeepseekV32Indexer,
    DeepseekV32IndexerSelector,
    prepare_indexer_keys,
    select_topk_indices,
)
from ..gpt_oss.modeling_gpt_oss import eager_attention_forward
from ..inkling2.modeling_inkling2 import Inkling2Experts
from ..mixtral.modeling_mixtral import MixtralForCausalLM, load_balancing_loss_func
from ..qwen3_moe.modeling_qwen3_moe import Qwen3MoeMLP


logger = logging.get_logger(__name__)


@auto_docstring(checkpoint="baidu/ERNIE-5.5-Flash-Base")
@strict
class Ernie5_5_MoeConfig(DeepseekV4Config):
    r"""
    layer_types (`list[str]`):
        Per-layer attention type, `"heavily_compressed_attention"` or `"indexed_attention"`.
        By default, every seventh layer after layer zero uses MLA with a DSA indexer.
    compress_rates (`dict[str, int]`):
        Compression rate of the HCA layers.
    hc_mult (`int`):
        Manifold-Constrained Hyper-Connection (mHC) expansion factor.
    hc_sinkhorn_iters (`int`):
        Sinkhorn-Knopp iterations for the mHC residual mixing matrix.
    hc_eps (`float`):
        Numerical floor for the Sinkhorn-Knopp normalization.
    mlp_layer_types (`list[str]`):
        Per-layer MLP type, `"dense"` or `"sparse"`. Defaults to one dense layer followed by routed MoE layers.
    sliding_window (`int`):
        Local window size of every attention layer.
    o_groups (`int`):
        Number of head groups in the grouped output projection of the HCA layers.
    o_lora_rank (`int`):
        Per-group output rank of the grouped output projection of the HCA layers.
    index_n_heads (`int`):
        Number of DSA indexer heads.
    index_head_dim (`int`):
        DSA indexer head dimension.
    index_topk (`int`):
        Number of compressed-away tokens each query keeps through the DSA indexer (on top of the sliding window).
    num_nextn_predict_layers (`int`):
        MTP layer count in the original checkpoint (not instantiated here).
    rope_parameters (`dict`, *optional*):
        RoPE parameters keyed by attention layer type. Each entry can set its own `partial_rotary_factor`.
    moe_hidden_size (`int`, *optional*, defaults to 2048):
        Hidden size of the latent space the routed experts run in. The checkpoint name `moe_latent_size` is an alias.
    mlp_gate_softcap (`float`, *optional*, defaults to 4.0):
        Softcap of the gate branch of the SiTU activation. The checkpoint name `activation_situ_beta` is an alias.
    mlp_up_softcap (`float`, *optional*, defaults to 25.0):
        Softcap of the up branch of the SiTU activation. The checkpoint name `activation_situ_linear_beta` is an alias.

    ```python
    >>> from transformers import Ernie5_5_MoeConfig, Ernie5_5_MoeModel

    >>> configuration = Ernie5_5_MoeConfig()
    >>> model = Ernie5_5_MoeModel(configuration)
    >>> configuration = model.config
    ```"""

    model_type = "ernie5_5_moe"
    attribute_map = {
        "num_local_experts": "n_routed_experts",
        "moe_latent_size": "moe_hidden_size",
        "activation_situ_beta": "mlp_gate_softcap",
        "activation_situ_linear_beta": "mlp_up_softcap",
    }

    vocab_size: int = 201216
    intermediate_size: int = 14336
    num_experts_per_tok: int = 10
    n_routed_experts: int = 512
    scoring_func = AttributeError()
    norm_topk_prob = AttributeError()
    routed_scaling_factor = AttributeError()
    attention_bias = AttributeError()
    default_theta = {"heavily_compressed_attention": 160_000.0, "indexed_attention": 8_000_000.0}
    default_hca_rope_scaling = {
        "rope_type": "yarn",
        "factor": 16.0,
        "beta_fast": 32,
        "beta_slow": 1,
        "original_max_position_embeddings": 65536,
    }
    _rope_type_labels = ("heavily_compressed_attention", "indexed_attention")
    rope_theta: ClassVar[None] = None
    compress_rope_theta: ClassVar[None] = None
    default_partial_rotary_factor = AttributeError()
    partial_rotary_factor: ClassVar[None] = None
    default_compress_rates = {"heavily_compressed_attention": 128}
    default_num_hash_layers = AttributeError()
    swiglu_limit = AttributeError()
    mlp_bias = AttributeError()
    router_jitter_noise = AttributeError()
    index_topk: int = 2048
    num_nextn_predict_layers: int = 1
    hidden_act: str = "situ"
    pad_token_id: int | None = 0
    bos_token_id: int | None = 1
    eos_token_id: int | list[int] | None = 2
    moe_hidden_size: int = 2048
    mlp_gate_softcap: float | None = None
    mlp_up_softcap: float | None = None
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 448
    qk_rope_head_dim: int | None = 64
    v_head_dim: int = 512

    def validate_layer_type(self):
        if self.num_hidden_layers is None:
            return
        for name, types, allowed in (
            ("layer_types", self.layer_types, ("heavily_compressed_attention", "indexed_attention")),
            ("mlp_layer_types", self.mlp_layer_types, ("dense", "sparse")),
        ):
            if types is None:
                continue
            if len(types) != self.num_hidden_layers:
                raise ValueError(
                    f"`num_hidden_layers` ({self.num_hidden_layers}) must equal `len({name})` ({len(types)})."
                )
            bad = [t for t in types if t not in allowed]
            if bad:
                raise ValueError(f"`{name}` entries must be one of {allowed} for ERNIE 5.5; got {bad}.")

    def __post_init__(self, **kwargs):
        # Explicit canonical fields take precedence when both names are present.
        gate_softcap = kwargs.pop("activation_situ_beta", 4.0)
        up_softcap = kwargs.pop("activation_situ_linear_beta", 25.0)
        if self.mlp_gate_softcap is None:
            self.mlp_gate_softcap = gate_softcap
        if self.mlp_up_softcap is None:
            self.mlp_up_softcap = up_softcap

        compress_ratios = kwargs.pop("compress_ratios", None)
        first_k_dense_replace = kwargs.pop("first_k_dense_replace", 1)
        n = self.num_hidden_layers
        if self.layer_types is None:
            if compress_ratios is not None:
                ratios = compress_ratios[:n]
            else:
                ratios = [-1 if i and i % 7 == 0 else 128 for i in range(n)]
            self.layer_types = ["heavily_compressed_attention" if r > 0 else "indexed_attention" for r in ratios]
        if self.mlp_layer_types is None:
            n_dense = min(first_k_dense_replace, n)
            self.mlp_layer_types = ["dense"] * n_dense + ["sparse"] * (n - n_dense)

        # Released checkpoints use separate MLA dimensions for indexed attention layers.
        mla_overrides = {
            name: kwargs.pop(f"hybrid_mla_{name}", default)
            for name, default in {
                "num_attention_heads": 64,
                "q_lora_rank": 1024,
                "kv_lora_rank": 512,
                "qk_nope_head_dim": 192,
                "qk_rope_head_dim": 64,
                "v_head_dim": 256,
            }.items()
        }
        mla_overrides["num_key_value_heads"] = kwargs.pop(
            "hybrid_mla_num_key_value_heads", mla_overrides["num_attention_heads"]
        )
        mla_overrides["head_dim"] = mla_overrides["qk_nope_head_dim"] + mla_overrides["qk_rope_head_dim"]
        kwargs.setdefault(
            "per_layer_config",
            {i: mla_overrides for i, layer_type in enumerate(self.layer_types) if layer_type == "indexed_attention"},
        )
        PreTrainedConfig.__post_init__(self, **kwargs)

        # `FineGrainedFP8Config` calls the MXFP4 routed experts of the W4A8 checkpoints `fp4`
        quantization_config = getattr(self, "quantization_config", None)
        if isinstance(quantization_config, dict) and quantization_config.get("expert_dtype") == "mxfp4":
            self.quantization_config = {**quantization_config, "expert_dtype": "fp4"}

        if self.compress_rates is None:
            hca_ratios = [r for r in compress_ratios or [] if r > 0]
            self.compress_rates = (
                {"heavily_compressed_attention": hca_ratios[0]} if hca_ratios else dict(self.default_compress_rates)
            )

    def convert_rope_params_to_dict(self, **kwargs):
        """Translate the released checkpoints and the earlier `main` / `compress` layout."""
        indexed = "indexed_attention"
        hca = "heavily_compressed_attention"
        theta = {
            indexed: kwargs.pop("rope_theta", self.default_theta[indexed]),
            hca: kwargs.pop("compress_rope_theta", self.default_theta[hca]),
        }
        legacy_fraction = kwargs.pop("partial_rotary_factor", None)
        kwargs.pop("rope_type", None)  # The released configs label the indexed RoPE as "rope".
        kwargs.pop("hca_rope_type", None)
        rope_scaling = kwargs.pop("rope_scaling", None)
        params = self.rope_parameters or {}
        legacy_keys = {indexed: "main", hca: "compress"}
        nested_keys = (*legacy_keys, *legacy_keys.values())
        hca_scaling = rope_scaling or {key: value for key, value in params.items() if key not in nested_keys}
        if rope_scaling is None and not params:
            hca_scaling = dict(self.default_hca_rope_scaling)

        # The shared post-init applies per-layer overrides after calling this conversion hook.
        per_layer_config = {int(i): values for i, values in (kwargs.get("per_layer_config") or {}).items()}
        self.rope_parameters = {}
        for layer_type in self.default_theta:
            if layer_type not in self.layer_types:
                continue
            overrides = per_layer_config.get(self.layer_types.index(layer_type), {})
            head_dim = overrides.get("head_dim", self.head_dim)
            rotary_dim = overrides.get("qk_rope_head_dim", self.qk_rope_head_dim)
            fraction = rotary_dim / head_dim if rotary_dim is not None else 0.125
            if layer_type == hca and legacy_fraction is not None:
                fraction = legacy_fraction

            legacy_params = dict(params.get(legacy_keys[layer_type]) or {})
            if layer_type == indexed and "partial_rotary_factor" in legacy_params:
                # The old layout used the global HCA head size for both RoPE fractions.
                legacy_params["partial_rotary_factor"] *= self.head_dim / head_dim
            rope = {**(hca_scaling if layer_type == hca else {}), **legacy_params, **(params.get(layer_type) or {})}
            rope.setdefault("rope_theta", theta[layer_type])
            rope.setdefault("rope_type", rope.pop("type", "default"))
            rope.setdefault("partial_rotary_factor", fraction)
            if layer_type == hca and rope["rope_type"] == "yarn":
                # The checkpoint's YaRN applies no amplitude scaling to cos/sin.
                rope.setdefault("attention_factor", 1.0)
            self.rope_parameters[layer_type] = rope

        if self.rope_parameters:
            return PreTrainedConfig.convert_rope_params_to_dict(self, **kwargs)
        return kwargs

    def validate_rope(self):
        PreTrainedConfig.validate_rope(self)


def apply_indexer_rotary_pos_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 2
) -> torch.Tensor:
    """Use the MLA frequencies to apply half-split RoPE to the leading channels of an indexer head."""
    rotary_dim = cos.shape[-1]
    cos = cos[..., ::2].unsqueeze(unsqueeze_dim).float()
    sin = sin[..., ::2].unsqueeze(unsqueeze_dim).float()
    x_rot, x_pass = x.split([rotary_dim, x.shape[-1] - rotary_dim], dim=-1)
    first_half, second_half = x_rot.float().chunk(2, dim=-1)
    rotated = torch.cat([first_half * cos - second_half * sin, second_half * cos + first_half * sin], dim=-1)
    rotated = rotated.to(x.dtype)
    return torch.cat([rotated, x_pass], dim=-1)


class Ernie5_5_MoeRMSNorm(DeepseekV4RMSNorm):
    pass


class Ernie5_5_MoeUnweightedRMSNorm(DeepseekV4UnweightedRMSNorm):
    pass


class Ernie5_5_MoeHCNorm(DeepseekV4UnweightedRMSNorm):
    """Unweighted RMS norm for mHC inputs with epsilon added after taking the square root."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.float().square().mean(-1, keepdim=True).sqrt()
        return x / (rms + self.variance_epsilon).to(x.dtype)


class Ernie5_5_MoeRotaryEmbedding(DeepseekV4RotaryEmbedding):
    @classmethod
    def compute_default_rope_parameters(
        cls, config: Ernie5_5_MoeConfig, device=None, layer_type: str | None = None, **kwargs
    ) -> tuple[torch.Tensor, float]:
        config = config.per_layer_config[layer_type]
        return super().compute_default_rope_parameters(config, device, layer_type=layer_type, **kwargs)


class Ernie5_5_MoeGroupedLinear(DeepseekV4GroupedLinear):
    pass


class Ernie5_5_MoeHCACompressor(DeepseekV4Compressor):
    def __init__(self, config: Ernie5_5_MoeConfig, layer_idx: int):
        model_config = config
        config = config.per_layer_config[layer_idx]
        super().__init__(config, layer_idx)
        self.rotary_emb = Ernie5_5_MoeRotaryEmbedding(model_config)
        del self.indexer

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        cache: Cache | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        seq_length = hidden_states.shape[1]
        tail = cache.get_compression_tail(self.layer_idx, name="compressor") if cache is not None else None
        kv, positions, tail, groups = compress_kv(
            self.kv_proj(hidden_states), self.gate_proj(hidden_states), self.position_bias, attention_mask, tail=tail
        )
        kv = self.kv_norm(kv)
        cos, sin = self.rotary_emb(kv, position_ids=positions, layer_type="heavily_compressed_attention")
        kv = apply_rotary_pos_emb(kv.unsqueeze(1), cos, sin).squeeze(1)
        if cache is not None:
            kv = cache.update_compressed_states(
                kv,
                self.layer_idx,
                attention_mask,
                seq_length,
                group_size=self.compress_rate,
                name="compressor",
                tail=tail,
                groups=groups,
            )

        counts = attention_mask[:, -(seq_length + 1) :]
        query_counts = counts[:, 1:].masked_fill(counts.diff(dim=1) == 0, 0)
        group_indices = torch.arange(kv.shape[1], device=kv.device)
        block_mask = group_indices < query_counts.unsqueeze(-1) // self.compress_rate
        return kv.unsqueeze(1), block_mask


class Ernie5_5_MoeHyperConnection(DeepseekV4HyperConnection):
    def __init__(self, config: Ernie5_5_MoeConfig):
        super().__init__(config)
        self.input_norm = Ernie5_5_MoeHCNorm(eps=config.rms_norm_eps)


class Ernie5_5_MoeHyperHead(DeepseekV4HyperHead):
    def __init__(self, config: Ernie5_5_MoeConfig):
        super().__init__(config)
        self.input_norm = Ernie5_5_MoeHCNorm(eps=config.rms_norm_eps)


class Ernie5_5_MoeVHAPostMix(nn.Module):
    """Virtual Head Attention (VHA) post-mix: `o[h] <- sum_g m[h, g] * o[g]` with `m = I + V @ U^T`."""

    def __init__(self, num_heads: int, rank: int = 16):
        super().__init__()
        self.U = nn.Parameter(torch.empty(num_heads, rank))
        self.V = nn.Parameter(torch.empty(num_heads, rank))

    def forward(self, attn_output: torch.Tensor) -> torch.Tensor:
        mix = torch.addmm(
            torch.eye(self.U.shape[0], device=self.U.device, dtype=torch.float32), self.V.float(), self.U.float().T
        )
        return torch.matmul(mix, attn_output.float()).to(attn_output.dtype)


class Ernie5_5_MoeHCAAttention(DeepseekV4Attention):
    r"""
    DeepSeek-V4 Heavily Compressed Attention (single shared K=V head, sliding window + 128x compressed KV, attention
    sinks, grouped output projection), with two additions: the output heads are mixed by `vha` and the grouped
    output is gated by `sigmoid(o_gate(q_lora))` before `o_proj`.
    """

    def __init__(self, config: Ernie5_5_MoeConfig, layer_idx: int):
        model_config = config
        config = config.per_layer_config[layer_idx]
        super().__init__(config, layer_idx)
        self.config = model_config
        self.rope_layer_type = self.layer_type
        del self.q_a_proj
        del self.q_a_norm
        del self.q_b_proj
        del self.o_b_proj
        self.q_down_proj = nn.Linear(config.hidden_size, config.q_lora_rank, bias=False)
        self.q_norm = Ernie5_5_MoeRMSNorm(config.q_lora_rank, eps=config.rms_norm_eps).to(dtype=torch.float32)
        self.q_up_proj = nn.Linear(config.q_lora_rank, self.num_heads * self.head_dim, bias=False)
        self.vha = Ernie5_5_MoeVHAPostMix(self.num_heads)
        o_dim = config.o_groups * config.o_lora_rank
        self.o_gate = nn.Linear(config.q_lora_rank, o_dim, bias=False)
        self.o_proj = nn.Linear(o_dim, config.hidden_size, bias=False)
        self.o_groups = config.o_groups
        self.compressor = Ernie5_5_MoeHCACompressor(model_config, layer_idx)

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: dict[str, tuple[torch.Tensor, torch.Tensor]],
        attention_mask: dict[str, torch.Tensor],
        cache: Cache | None = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        cos, sin = position_embeddings[self.rope_layer_type]

        q_residual = self.q_norm(self.q_down_proj(hidden_states))
        q = self.q_b_norm(self.q_up_proj(q_residual).view(*hidden_shape).transpose(1, 2))
        q = apply_rotary_pos_emb(q, cos, sin)
        kv = self.kv_norm(self.kv_proj(hidden_states)).view(*hidden_shape).transpose(1, 2)
        kv = apply_rotary_pos_emb(kv, cos, sin)
        if cache is not None:  # sliding window, K == V
            kv = cache.update(kv, kv, self.layer_idx, kwargs=kwargs)[0]

        compressed_kv, block_mask = self.compressor(hidden_states, attention_mask["compression"], cache)
        kv = torch.cat([kv, compressed_kv], dim=2)
        sliding_mask = attention_mask["sliding_attention"]
        block_bias = torch.zeros_like(block_mask, dtype=sliding_mask.dtype).masked_fill(~block_mask, float("-inf"))
        sliding_mask = torch.cat([sliding_mask, block_bias.unsqueeze(1)], dim=-1)

        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )
        attn_output, attn_weights = attention_interface(
            self,
            q,
            kv,
            kv,
            sliding_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            s_aux=self.sinks,
            **kwargs,
        )

        # V picked up rope since K == V: undo it with the conjugate rotation at the query position. Head mixing acts on
        # the head axis and the inverse rope on the channel axis, so their order does not matter.
        attn_output = apply_rotary_pos_emb(attn_output.transpose(1, 2), cos, -sin).transpose(1, 2)
        attn_output = self.vha(attn_output)
        grouped = attn_output.reshape(*input_shape, self.o_groups, -1)
        grouped = self.o_a_proj(grouped).flatten(2)
        output = self.o_proj(grouped * torch.sigmoid(self.o_gate(q_residual)))
        return output, attn_weights


class Ernie5_5_MoeIndexerSelector(DeepseekV32IndexerSelector):
    """Scores the indexer keys against each query and selects the top-k older tokens outside MLA's local window."""

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        local_mask: torch.Tensor,
    ) -> torch.Tensor:
        # Score each token: [B, Sq, H, D] @ [B, 1, D, Sk] → [B, Sq, H, Sk]
        scores = torch.einsum("bqhd,bkd->bqhk", q.float(), k.float())
        scores = F.relu(scores * self.softmax_scale)

        weights = self.weights_proj(hidden_states.to(self.weights_proj.weight.dtype)).float()
        weights = weights * self.n_heads**-0.5
        scores = torch.matmul(weights.unsqueeze(-2), scores).squeeze(-2)  # [B, Sq, Sk]

        # The cache stores compacted keys, so subtract the number of visible local tokens from each query's
        # cumulative count to locate the window start in the compacted sequence.
        counts = attention_mask[:, -(hidden_states.shape[1] + 1) :]
        older_token_counts = counts[:, 1:] - local_mask.sum(dim=-1)
        older_token_counts = older_token_counts.masked_fill(counts.diff(dim=-1) == 0, 0)
        key_ranks = torch.arange(scores.shape[-1], device=scores.device)
        scores = scores.masked_fill(key_ranks >= older_token_counts.unsqueeze(-1), float("-inf"))
        # Stable ties keep the same keys when the score tensor grows between decoding steps.
        selected_ranks = select_topk_indices(scores, self.index_topk, deterministic=True)
        physical_indices = torch.searchsorted(attention_mask, selected_ranks.flatten(1), right=True, out_int32=True)
        physical_indices = physical_indices.reshape_as(selected_ranks) + attention_mask[0, 0] - 1
        return physical_indices.masked_fill(selected_ranks < 0, -1)


class Ernie5_5_MoeIndexer(DeepseekV32Indexer):
    """Select older causal tokens from outside MLA's local window."""

    @torch.no_grad()
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        hidden_states: torch.Tensor,
        q_resid: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor,
        local_mask: torch.Tensor,
        cache: Cache | None = None,
    ) -> torch.Tensor:
        batch_size, seq_len, _ = hidden_states.shape
        cos, sin = position_embeddings
        q = self.wq_b(q_resid).view(batch_size, seq_len, self.n_heads, self.head_dim)
        q = apply_indexer_rotary_pos_emb(q, cos, sin)
        k = self.k_norm(self.wk(hidden_states)).unsqueeze(2)
        k = apply_indexer_rotary_pos_emb(k, cos, sin).squeeze(2)
        k = prepare_indexer_keys(k, attention_mask)
        if cache is not None:
            k = cache.update_compressed_states(k, self.layer_idx, attention_mask, seq_len)

        return self.selector(q, k, hidden_states, attention_mask, local_mask)


class Ernie5_5_MoeDSAAttention(AXK1Attention):
    r"""
    MLA attention whose keys are the sliding window plus the `index_topk` older tokens picked by the DSA indexer. The
    output heads are mixed by `vha` and gated by `sigmoid(o_gate(q_lora))` before `o_proj`; attention sinks as in
    gpt-oss. The MLA projections use interleaved RoPE and the indexer uses half-split RoPE.
    """

    rope_layer_type = "indexed_attention"

    def __init__(self, config: Ernie5_5_MoeConfig, layer_idx: int):
        nn.Module.__init__(self)
        self.config = config
        config = config.per_layer_config[layer_idx]
        self.layer_idx = layer_idx
        self.attention_dropout = config.attention_dropout
        self.num_heads = config.num_attention_heads
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.v_head_dim = config.v_head_dim
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.num_key_value_groups = 1  # `expand_kv` already returns one key / value per head
        self.sliding_window = config.sliding_window
        self.is_causal = True
        self.scaling = self.qk_head_dim**-0.5

        self.q_a_proj = nn.Linear(config.hidden_size, self.q_lora_rank, bias=False)
        self.q_a_layernorm = Ernie5_5_MoeRMSNorm(self.q_lora_rank, eps=config.rms_norm_eps).to(dtype=torch.float32)
        self.q_b_proj = nn.Linear(self.q_lora_rank, self.num_heads * self.qk_head_dim, bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(config.hidden_size, self.kv_lora_rank + self.qk_rope_head_dim, bias=False)
        self.kv_a_layernorm = Ernie5_5_MoeRMSNorm(self.kv_lora_rank, eps=config.rms_norm_eps).to(dtype=torch.float32)
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank, self.num_heads * (self.qk_nope_head_dim + self.v_head_dim), bias=False
        )
        self.vha = Ernie5_5_MoeVHAPostMix(self.num_heads)
        self.o_gate = nn.Linear(self.q_lora_rank, self.num_heads * self.v_head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.v_head_dim, config.hidden_size, bias=False)
        self.sinks = nn.Parameter(torch.empty(self.num_heads, dtype=torch.float32))
        self.indexer = Ernie5_5_MoeIndexer(config, layer_idx)

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: dict[str, tuple[torch.Tensor, torch.Tensor]],
        attention_mask: dict[str, torch.Tensor],
        cache: Cache | None = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch_size, seq_length = hidden_states.shape[:-1]
        cos, sin = position_embeddings[self.rope_layer_type]

        q_resid = self.q_a_layernorm(self.q_a_proj(hidden_states))
        query_states = self.q_b_proj(q_resid).view(batch_size, seq_length, -1, self.qk_head_dim).transpose(1, 2)
        query_states = apply_rotary_pos_emb(query_states, cos, sin)  # rotates the trailing rope channels
        kv_pass, k_rot = torch.split(
            self.kv_a_proj_with_mqa(hidden_states), [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
        )
        k_pass = self.kv_a_layernorm(kv_pass).view(batch_size, 1, seq_length, self.kv_lora_rank)
        k_rot = apply_rotary_pos_emb(k_rot.view(batch_size, 1, seq_length, self.qk_rope_head_dim), cos, sin)
        # Cache read / write is performed while latent KV is still compressed
        if cache is not None:
            k_pass, k_rot = cache.update(k_pass, k_rot, self.layer_idx, kwargs=kwargs)
        key_states, value_states = self.expand_kv(k_pass, k_rot)

        local_mask = attention_mask["indexed_sliding_attention"][:, 0] == 0
        topk_indices = self.indexer(
            hidden_states, q_resid, (cos, sin), attention_mask["compression"], local_mask, cache
        )
        visible = local_mask | build_selection_mask(topk_indices, key_states.shape[2])
        attention_bias = torch.zeros_like(visible, dtype=query_states.dtype)
        attention_bias = attention_bias.masked_fill(~visible, torch.finfo(query_states.dtype).min).unsqueeze(1)

        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_bias,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            s_aux=self.sinks,
            **kwargs,
        )
        attn_output = self.vha(attn_output).reshape(batch_size, seq_length, -1)
        attn_output = self.o_proj(attn_output * torch.sigmoid(self.o_gate(q_resid)))
        return attn_output, attn_weights


class Ernie5_5_MoeMLP(Qwen3MoeMLP):
    def __init__(self, config: Ernie5_5_MoeConfig, intermediate_size: int | None = None):
        super().__init__(config, intermediate_size)
        self.intermediate_size = intermediate_size or config.intermediate_size
        self.act_fn = ACT2CLS["situ"](beta=config.mlp_gate_softcap)
        self.up_softcap = ACT2CLS["softcap"](beta=config.mlp_up_softcap)

    def forward(self, hidden_states: torch.Tensor, input_ids: torch.Tensor | None = None) -> torch.Tensor:
        # SiTU-GLU in FP32
        gate, up = self.gate_proj(hidden_states), self.up_proj(hidden_states)
        return self.down_proj((self.act_fn(gate.float()) * self.up_softcap(up.float())).to(gate.dtype))


@use_experts_implementation
class Ernie5_5_MoeExperts(Inkling2Experts):
    """Routed experts, running in the `moe_hidden_size` space."""

    def __init__(self, config: Ernie5_5_MoeConfig):
        super().__init__(config)
        self.hidden_dim = config.moe_hidden_size


class Ernie5_5_MoeTopKRouter(nn.Module):
    """
    Two routing heads share a projection. Their sigmoid scores are summed and experts are picked on the scores plus
    `e_score_correction_bias`; the normalized weights are scaled by a learnable per-expert factor.
    """

    def __init__(self, config: Ernie5_5_MoeConfig):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.n_routed_experts
        self.hidden_dim = config.hidden_size
        self.fused_weight = nn.Parameter(torch.empty(2 * self.num_experts, self.hidden_dim, dtype=torch.float32))
        self.routed_scaling_factor_param = nn.Parameter(torch.ones(self.num_experts, dtype=torch.float32))
        self.e_score_correction_bias = nn.Buffer(torch.zeros(self.num_experts, dtype=torch.float32))

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # routing runs in fp32, as in the original
        flat = hidden_states.reshape(-1, self.hidden_dim).float()
        first_logits, second_logits = F.linear(flat, self.fused_weight.float()).chunk(2, dim=-1)
        scores = first_logits.sigmoid() + second_logits.sigmoid()
        indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
        weights = scores.gather(1, indices)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-20)
        return scores, weights * self.routed_scaling_factor_param[indices], indices


class Ernie5_5_MoeSparseMoeBlock(nn.Module):
    """Routed experts run in the `moe_hidden_size` space between `pre_expert_proj` and `post_expert_proj`."""

    def __init__(self, config: Ernie5_5_MoeConfig):
        super().__init__()
        self.gate = Ernie5_5_MoeTopKRouter(config)
        self.experts = Ernie5_5_MoeExperts(config)
        self.pre_expert_proj = nn.Linear(config.hidden_size, config.moe_hidden_size, bias=False)
        self.latent_norm = Ernie5_5_MoeRMSNorm(config.moe_hidden_size, eps=config.rms_norm_eps).to(dtype=torch.float32)
        self.post_expert_proj = nn.Linear(config.moe_hidden_size, config.hidden_size, bias=False)
        self.shared_experts = Ernie5_5_MoeMLP(config, config.moe_intermediate_size * config.n_shared_experts)

    def forward(self, hidden_states: torch.Tensor, input_ids: torch.Tensor | None = None) -> torch.Tensor:
        batch, seq_len, hidden_dim = hidden_states.shape
        _, weights, indices = self.gate(hidden_states)
        latent = self.pre_expert_proj(hidden_states.view(-1, hidden_dim))
        routed = self.post_expert_proj(self.latent_norm(self.experts(latent, indices, weights)))
        return routed.view(batch, seq_len, hidden_dim) + self.shared_experts(hidden_states)


class Ernie5_5_MoeDecoderLayer(DeepseekV4DecoderLayer):
    """DeepSeek-V4 decoder block (mHC around attention and MLP) with HCA or DSA attention and a dense or MoE MLP."""

    def __init__(self, config: Ernie5_5_MoeConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        del self.self_attn
        del self.mlp
        if config.layer_types[layer_idx] == "indexed_attention":
            self.self_attn = Ernie5_5_MoeDSAAttention(config, layer_idx)
        else:
            self.self_attn = Ernie5_5_MoeHCAAttention(config, layer_idx)
        if config.mlp_layer_types[layer_idx] == "sparse":
            self.mlp = Ernie5_5_MoeSparseMoeBlock(config)
        else:
            self.mlp = Ernie5_5_MoeMLP(config)


class Ernie5_5_MoePreTrainedModel(DeepseekV4PreTrainedModel):
    _no_split_modules = ["Ernie5_5_MoeDecoderLayer"]
    _keep_in_fp32_modules_strict = [
        "attn_hc",
        "ffn_hc",
        "hc_head",
        "sinks",
        "position_bias",
        # The router, not the dense MLP `gate_proj`
        r"mlp\.gate(?!_)",
        "q_norm",
        "kv_norm",
        "q_a_layernorm",
        "kv_a_layernorm",
        "latent_norm",
        "input_layernorm",
        "post_attention_layernorm",
        r"(?<!\w)norm",  # the final norm, not the indexer `k_norm` (entries are regexes searched in the keys)
    ]
    # Shipped in BF16 without a `scale_inv` in the FP8 checkpoints, so the FP8 quantizer must not convert them
    _keep_in_fp32_modules = [
        "self_attn.compressor.kv_proj",
        "self_attn.compressor.gate_proj",
        "indexer.wk",
        "indexer.selector.weights_proj",
    ]
    # The MTP layer (`mtp.*`, or `model.layers.43.*` in the Base checkpoint) is not instantiated; the indexer gating
    # weights are unused at inference
    _keys_to_ignore_on_load_unexpected = [
        r"(^|\.)mtp\.",
        r"model\.layers\.43\.",
        r"indexer_moh_bias",
        r"indexer\.linear_gate",
    ]
    _can_record_outputs = {
        "router_logits": OutputRecorder(Ernie5_5_MoeTopKRouter, index=0),
        "hidden_states": Ernie5_5_MoeDecoderLayer,
        "attentions": [Ernie5_5_MoeHCAAttention, Ernie5_5_MoeDSAAttention],
    }

    def _init_weights(self, module):
        PreTrainedModel._init_weights(self, module)
        std = self.config.initializer_range
        if isinstance(module, Ernie5_5_MoeTopKRouter):
            init.normal_(module.fused_weight, mean=0.0, std=std)
            init.ones_(module.routed_scaling_factor_param)
            init.zeros_(module.e_score_correction_bias)
        elif isinstance(module, Ernie5_5_MoeExperts):
            init.normal_(module.gate_up_proj, mean=0.0, std=std)
            init.normal_(module.down_proj, mean=0.0, std=std)
        elif isinstance(module, (Ernie5_5_MoeHCAAttention, Ernie5_5_MoeDSAAttention)):
            init.zeros_(module.sinks)
        elif isinstance(module, Ernie5_5_MoeVHAPostMix):
            init.zeros_(module.U)
            init.zeros_(module.V)
        elif isinstance(module, Ernie5_5_MoeHyperConnection):
            init.normal_(module.fn, mean=0.0, std=std)
            init.zeros_(module.base)
            init.ones_(module.scale)
        elif isinstance(module, Ernie5_5_MoeHyperHead):
            init.normal_(module.hc_fn, mean=0.0, std=std)
            init.zeros_(module.hc_base)
            init.ones_(module.hc_scale)
        elif isinstance(module, Ernie5_5_MoeHCACompressor):
            init.zeros_(module.position_bias)
        elif isinstance(module, Ernie5_5_MoeMultimax):
            init.zeros_(module.multimax_ranges)
            init.zeros_(module.multimax_ts)
        elif isinstance(module, Ernie5_5_MoeRotaryEmbedding):
            for layer_type in module.layer_types:
                rope_init_fn = module.compute_default_rope_parameters
                if module.rope_type[layer_type] != "default":
                    rope_init_fn = ROPE_INIT_FUNCTIONS[module.rope_type[layer_type]]
                curr_inv_freq, _ = rope_init_fn(module.config, layer_type=layer_type)
                init.copy_(getattr(module, f"{layer_type}_inv_freq"), curr_inv_freq)
                init.copy_(getattr(module, f"{layer_type}_original_inv_freq"), curr_inv_freq)


def create_ernie5_5_moe_masks(
    config: Ernie5_5_MoeConfig,
    inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor | None,
    cache: Cache | None,
    position_ids: torch.LongTensor | None = None,
    block_sequence_ids: torch.LongTensor | None = None,
    **kwargs,
) -> dict[str, torch.Tensor]:
    mask_kwargs = {
        "config": config,
        "inputs_embeds": inputs_embeds,
        "attention_mask": attention_mask,
        "cache": cache,
        "position_ids": position_ids,
        "block_sequence_ids": block_sequence_ids,
    }
    masks = {"compression": create_compression_mask(**mask_kwargs)}
    # HCA keeps a sliding KV cache. DSA's local window is a mask over the full latent KV cache.
    for layer_type, mask_type in (
        ("heavily_compressed_attention", "sliding_attention"),
        ("indexed_attention", "indexed_sliding_attention"),
    ):
        if layer_type in config.layer_types:
            masks[mask_type] = create_sliding_window_causal_mask(
                **mask_kwargs, layer_idx=config.layer_types.index(layer_type), allow_is_causal_skip=False
            )
    return masks


@auto_docstring
class Ernie5_5_MoeModel(DeepseekV4Model):
    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | dict[str, torch.Tensor] | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> MoeModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        # It may already have been prepared by e.g. `generate`
        if not isinstance(causal_mask_mapping := attention_mask, dict):
            causal_mask_mapping = create_ernie5_5_moe_masks(
                self.config, inputs_embeds, attention_mask, cache, position_ids, kwargs.get("block_sequence_ids")
            )
        if position_ids is None:
            position_ids = (causal_mask_mapping["compression"][:, -inputs_embeds.shape[1] :] - 1).clamp_min(0)

        hidden_states = inputs_embeds.unsqueeze(2).expand(-1, -1, self.config.hc_mult, -1).contiguous()
        position_embeddings = {
            layer_type: self.rotary_emb(inputs_embeds, position_ids=position_ids, layer_type=layer_type)
            for layer_type in self.rotary_emb.layer_types
        }
        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                position_embeddings=position_embeddings,
                position_ids=position_ids,
                attention_mask=causal_mask_mapping,
                input_ids=input_ids,
                cache=cache,
                **kwargs,
            )

        hidden_states = self.norm(self.hc_head(hidden_states))
        return MoeModelOutputWithPast(last_hidden_state=hidden_states, cache=cache)


class Ernie5_5_MoeMultimax(nn.Module):
    """
    Learned "multimax" reshaping of the fp32 logits.
    With `y = x + t0 * relu(r0 - x) + t1 * relu(x - r1)`, the output is
    `y + t2 * relu(r2 - y)**2 + t3 * relu(y - r3)**2`.

    See the [ERNIE 5.5 Flash Base](https://ernie.baidu.com/release/ernie-5-5-flash-base/) and
    [ERNIE 5.5 Flash Preview](https://ernie.baidu.com/release/ernie-5-5-flash-preview/) technical reports.
    """

    def __init__(self):
        super().__init__()
        self.multimax_ranges = nn.Parameter(torch.zeros(4, dtype=torch.float32))
        self.multimax_ts = nn.Parameter(torch.zeros(4, dtype=torch.float32))

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        logits = logits.float()
        ranges = self.multimax_ranges
        coefficients = self.multimax_ts
        logits = logits + coefficients[0] * F.relu(ranges[0] - logits) + coefficients[1] * F.relu(logits - ranges[1])
        return (
            logits
            + coefficients[2] * F.relu(ranges[2] - logits).square()
            + coefficients[3] * F.relu(logits - ranges[3]).square()
        )


class Ernie5_5_MoeForCausalLM(MixtralForCausalLM):
    create_masks_for_generate = staticmethod(create_ernie5_5_moe_masks)
    _pp_plan = {
        "lm_head": (["hidden_states"], ["logits"]),
        "multimax": (["logits"], ["logits"]),
    }
    _keep_in_fp32_modules_strict = [
        "multimax.multimax_ranges",
        "multimax.multimax_ts",
    ]

    def __init__(self, config: Ernie5_5_MoeConfig):
        super().__init__(config)
        self.multimax = Ernie5_5_MoeMultimax()

    @can_return_tuple
    @auto_docstring
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        output_router_logits: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> MoeCausalLMOutputWithPast:
        r"""
        Example:

        ```python
        >>> from transformers import AutoTokenizer, Ernie5_5_MoeForCausalLM

        >>> model = Ernie5_5_MoeForCausalLM.from_pretrained("baidu/ERNIE-5.5-Flash-Base", device_map="auto")
        >>> tokenizer = AutoTokenizer.from_pretrained("baidu/ERNIE-5.5-Flash-Base")

        >>> inputs = tokenizer("The capital of France is", return_tensors="pt").to(model.device)
        >>> generate_ids = model.generate(**inputs, max_new_tokens=16)
        >>> tokenizer.batch_decode(generate_ids, skip_special_tokens=True)[0]
        ```"""
        output_router_logits = (
            output_router_logits if output_router_logits is not None else self.config.output_router_logits
        )
        outputs: MoeModelOutputWithPast = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_router_logits=output_router_logits,
            **kwargs,
        )
        hidden_states = slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep)
        logits = self.multimax(self.lm_head(hidden_states))

        loss = None
        if labels is not None:
            loss = self.loss_function(logits, labels, self.vocab_size, **kwargs)

        aux_loss = None
        if output_router_logits:
            aux_loss = load_balancing_loss_func(
                outputs.router_logits,
                self.num_experts,
                self.num_experts_per_tok,
                attention_mask,
            )
            if labels is not None:
                loss += self.router_aux_loss_coef * aux_loss.to(loss.device)

        return MoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=aux_loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
        )


__all__ = [
    "Ernie5_5_MoeConfig",
    "Ernie5_5_MoePreTrainedModel",
    "Ernie5_5_MoeModel",
    "Ernie5_5_MoeForCausalLM",
]
