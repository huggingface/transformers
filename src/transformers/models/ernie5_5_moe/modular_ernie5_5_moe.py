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
"""ERNIE 5.5 MoE (e.g. ERNIE-5.5-Flash).

The backbone follows DeepSeek-V4: manifold-constrained hyper-connections (mHC) around every block and Heavily
Compressed Attention (HCA, sliding window + 128x compressed KV) on most layers. The differences are:

* every 7th layer uses an MLA attention with a DSA lightning indexer (`indexed_attention`) instead of HCA,
* both attention types mix their output heads with a low-rank "VHA" matrix and gate the output with
  `sigmoid(o_gate(q_lora))`,
* the MoE runs its routed experts in a smaller latent space (`fc1_latent_proj` -> experts -> `fc2_latent_proj`),
  routes with two sigmoid heads and a learnable per-expert scaling factor,
* MLPs use the SiTU activation (a softcapped SwiGLU),
* the logits go through the "multimax" piecewise reshaping.
"""

from collections.abc import Callable

import torch
import torch.nn.functional as F
from huggingface_hub.dataclasses import strict
from torch import nn

from ... import initialization as init
from ...cache_utils import Cache, DynamicCache
from ...configuration_utils import PreTrainedConfig
from ...integrations import use_experts_implementation
from ...masking_utils import create_causal_mask, create_sliding_window_causal_mask
from ...modeling_flash_attention_utils import FlashAttentionKwargs
from ...modeling_layers import GradientCheckpointingLayer
from ...modeling_outputs import MoeModelOutputWithPast
from ...modeling_rope_utils import ROPE_INIT_FUNCTIONS
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring, logging
from ...utils.deprecation import deprecate_kwarg
from ...utils.generic import merge_with_config_defaults
from ...utils.output_capturing import OutputRecorder, capture_outputs
from ..axk1.modeling_axk1 import AXK1Attention
from ..deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config
from ..deepseek_v4.modeling_deepseek_v4 import (
    DeepseekV4GroupedLinear,
    DeepseekV4HCACache,
    DeepseekV4HCACompressor,
    DeepseekV4HyperConnection,
    DeepseekV4HyperHead,
    DeepseekV4Model,
    DeepseekV4PreTrainedModel,
    DeepseekV4RMSNorm,
    DeepseekV4RotaryEmbedding,
    DeepseekV4UnweightedRMSNorm,
    apply_rotary_pos_emb,
)
from ..deepseek_v32.modeling_deepseek_v32 import DeepseekV32Indexer
from ..gpt_oss.modeling_gpt_oss import eager_attention_forward
from ..inkling2.modeling_inkling2 import Inkling2Experts, Inkling2SoftcappedSwiGLU
from ..mixtral.modeling_mixtral import MixtralForCausalLM


logger = logging.get_logger(__name__)


ERNIE5_5_ATTENTION_LAYER_TYPES = ("heavily_compressed_attention", "indexed_attention")
ERNIE5_5_MLP_LAYER_TYPES = ("dense", "sparse")


@auto_docstring(checkpoint="baidu/ERNIE-5.5-Flash-Base")
@strict
class Ernie5_5_MoeConfig(DeepseekV4Config):
    r"""
    scoring_func (`str`):
        Router activation, applied to both routing heads.
    rope_theta (`float`):
        RoPE base of the MLA (`indexed_attention`) layers and of their indexer.
    layer_types (`list[str]`):
        Per-layer attention type, `"heavily_compressed_attention"` or `"indexed_attention"`. BC: the per-layer
        `compress_ratios` of the original configs (`128` for HCA, a non-positive value for MLA + DSA) are folded in at
        `__post_init__` time. Defaults to MLA + DSA on every 7th layer.
    compress_rates (`dict[str, int]`):
        Compression rate of the HCA layers.
    compress_rope_theta (`float`):
        RoPE base of the HCA layers and of their compressor (paired with `rope_scaling` for YaRN).
    hc_mult (`int`):
        Manifold-Constrained Hyper-Connection (mHC) expansion factor.
    hc_sinkhorn_iters (`int`):
        Sinkhorn-Knopp iterations for the mHC residual mixing matrix.
    hc_eps (`float`):
        Numerical floor for the Sinkhorn-Knopp normalization.
    mlp_layer_types (`list[str]`):
        Per-layer MLP type, `"dense"` or `"sparse"`. Defaults to `first_k_dense_replace` dense layers, then MoE.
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
    partial_rotary_factor (`float`, *optional*):
        Fraction of `head_dim` that gets RoPE. Defaults to `qk_rope_head_dim / head_dim`.
    first_k_dense_replace (`int`):
        Number of leading layers with a dense MLP.
    moe_latent_size (`int`):
        Hidden size of the latent space the routed experts run in.
    activation_situ_beta (`float`):
        Softcap of the gate branch of the SiTU activation.
    activation_situ_linear_beta (`float`):
        Softcap of the up branch of the SiTU activation.
    hybrid_mla_num_attention_heads (`int`):
        Number of attention heads of the MLA layers.
    hybrid_mla_q_lora_rank (`int`):
        Query LoRA rank of the MLA layers.
    hybrid_mla_kv_lora_rank (`int`):
        Key-value LoRA rank of the MLA layers.
    hybrid_mla_qk_nope_head_dim (`int`):
        Non-rotary query/key head dimension of the MLA layers.
    hybrid_mla_qk_rope_head_dim (`int`):
        Rotary query/key head dimension of the MLA layers.
    hybrid_mla_v_head_dim (`int`):
        Value head dimension of the MLA layers.

    ```python
    >>> from transformers import Ernie5_5_MoeConfig, Ernie5_5_MoeModel

    >>> configuration = Ernie5_5_MoeConfig()
    >>> model = Ernie5_5_MoeModel(configuration)
    >>> configuration = model.config
    ```"""

    model_type = "ernie5_5_moe"
    attribute_map = {
        "num_local_experts": "n_routed_experts",
        "mlp_gate_softcap": "activation_situ_beta",
        "mlp_up_softcap": "activation_situ_linear_beta",
    }

    vocab_size: int = 201216
    intermediate_size: int = 14336
    num_experts_per_tok: int = 10
    n_routed_experts: int = 512
    scoring_func: str = "sigmoid"
    routed_scaling_factor: float = 1.0
    rope_theta: float | int = 8000000
    default_compress_rates = {"heavily_compressed_attention": 128}
    default_num_hash_layers = AttributeError()
    swiglu_limit = AttributeError()
    mlp_bias = AttributeError()
    router_jitter_noise = AttributeError()
    index_topk: int = 2048
    num_nextn_predict_layers: int = 0
    hidden_act: str = "situ"
    pad_token_id: int | None = 0
    bos_token_id: int | None = 1
    eos_token_id: int | list[int] | None = 2
    first_k_dense_replace: int = 1
    moe_latent_size: int = 2048
    activation_situ_beta: float = 4.0
    activation_situ_linear_beta: float = 25.0
    hybrid_mla_num_attention_heads: int = 64
    hybrid_mla_q_lora_rank: int = 1024
    hybrid_mla_kv_lora_rank: int = 512
    hybrid_mla_qk_nope_head_dim: int = 192
    hybrid_mla_qk_rope_head_dim: int = 64
    hybrid_mla_v_head_dim: int = 256

    def validate_layer_type(self):
        if self.num_hidden_layers is None:
            return
        for name, types, allowed in (
            ("layer_types", self.layer_types, ERNIE5_5_ATTENTION_LAYER_TYPES),
            ("mlp_layer_types", self.mlp_layer_types, ERNIE5_5_MLP_LAYER_TYPES),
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
        # Original configs ship per-layer `compress_ratios`, the rope dim and a top-level `rope_type` label
        compress_ratios = kwargs.pop("compress_ratios", None)
        qk_rope_head_dim = kwargs.pop("qk_rope_head_dim", None)
        kwargs.pop("rope_type", None)
        n = self.num_hidden_layers
        if self.layer_types is None:
            if compress_ratios is not None:
                ratios = compress_ratios[:n]
            else:
                ratios = [-1 if i and i % 7 == 0 else 128 for i in range(n)]
            self.layer_types = ["heavily_compressed_attention" if r > 0 else "indexed_attention" for r in ratios]
        if self.mlp_layer_types is None:
            n_dense = min(self.first_k_dense_replace, n)
            self.mlp_layer_types = ["dense"] * n_dense + ["sparse"] * (n - n_dense)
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
        if self.partial_rotary_factor is None:
            self.partial_rotary_factor = (
                qk_rope_head_dim / self.head_dim
                if qk_rope_head_dim is not None
                else self.default_partial_rotary_factor
            )
        self.qk_rope_head_dim = int(self.head_dim * self.partial_rotary_factor)

        # Two rope types: `main` (plain RoPE at `rope_theta`, MLA + indexer) and `compress` (YaRN at
        # `compress_rope_theta`, HCA). As in DeepSeek-V4, YaRN does not rescale cos/sin (`attention_factor=1`).
        rp = self.rope_parameters or {}
        if isinstance(rp.get("main"), dict) and isinstance(rp.get("compress"), dict):
            self.rope_parameters = {"main": rp["main"], "compress": rp["compress"]}
        else:
            yarn = {k: v for k, v in rp.items() if k not in ("main", "compress")}
            main = {
                "rope_type": "default",
                "rope_theta": self.rope_theta,
                "partial_rotary_factor": self.partial_rotary_factor,
            }
            compress = {
                **yarn,
                "rope_theta": self.compress_rope_theta,
                "partial_rotary_factor": self.partial_rotary_factor,
            }
            compress.setdefault("rope_type", "default")
            if compress["rope_type"] == "yarn":
                compress.setdefault("attention_factor", 1.0)
            self.rope_parameters = {"main": main, "compress": compress}


def apply_neox_rotary_pos_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 2
) -> torch.Tensor:
    """Half-split (NeoX) RoPE on the *leading* `2 * cos.shape[-1]` channels of `x`, as used by the DSA indexer.

    `cos` / `sin` are half-sized (one entry per rotated pair), like the ones the interleaved `apply_rotary_pos_emb`
    consumes, so both helpers share the same rotary embedding.
    """
    cos = cos.unsqueeze(unsqueeze_dim).float()
    sin = sin.unsqueeze(unsqueeze_dim).float()
    half = cos.shape[-1]
    x1, x2, x_pass = x[..., :half].float(), x[..., half : 2 * half].float(), x[..., 2 * half :]
    rotated = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)
    return torch.cat([rotated, x_pass], dim=-1)


class Ernie5_5_MoeRMSNorm(DeepseekV4RMSNorm):
    pass


class Ernie5_5_MoeUnweightedRMSNorm(DeepseekV4UnweightedRMSNorm):
    pass


class Ernie5_5_MoeHyperConnectionNorm(nn.Module):
    """Unweighted RMS norm of the mHC inputs. Unlike `Ernie5_5_MoeUnweightedRMSNorm`, `eps` is added to the RMS."""

    def __init__(self, eps: float = 1.0e-6):
        super().__init__()
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.float().square().mean(-1, keepdim=True).sqrt()
        return x / (rms + self.variance_epsilon).to(x.dtype)


class Ernie5_5_MoeRotaryEmbedding(DeepseekV4RotaryEmbedding):
    pass


class Ernie5_5_MoeHCACache(DeepseekV4HCACache):
    pass


class Ernie5_5_MoeGroupedLinear(DeepseekV4GroupedLinear):
    pass


class Ernie5_5_MoeHCACompressor(DeepseekV4HCACompressor):
    pass


class Ernie5_5_MoeHyperConnection(DeepseekV4HyperConnection):
    def __init__(self, config: Ernie5_5_MoeConfig):
        super().__init__(config)
        self.input_norm = Ernie5_5_MoeHyperConnectionNorm(eps=config.rms_norm_eps)


class Ernie5_5_MoeHyperHead(DeepseekV4HyperHead):
    def __init__(self, config: Ernie5_5_MoeConfig):
        super().__init__(config)
        self.input_norm = Ernie5_5_MoeHyperConnectionNorm(eps=config.rms_norm_eps)


class Ernie5_5_MoeVHAPostMix(nn.Module):
    """Low-rank head mixing of the attention output: `o[h] <- sum_g m[h, g] * o[g]` with `m = I + V @ U^T`."""

    def __init__(self, num_heads: int, rank: int = 16):
        super().__init__()
        self.U = nn.Parameter(torch.empty(num_heads, rank))
        self.V = nn.Parameter(torch.empty(num_heads, rank))

    def forward(self, attn_output: torch.Tensor) -> torch.Tensor:
        # attn_output: [B, S, H, D]
        mix = torch.addmm(
            torch.eye(self.U.shape[0], device=self.U.device, dtype=torch.float32), self.V.float(), self.U.float().T
        )
        return torch.matmul(mix, attn_output.float()).to(attn_output.dtype)


class Ernie5_5_MoeHCAAttention(nn.Module):
    r"""
    DeepSeek-V4 Heavily Compressed Attention (single shared K=V head, sliding window + 128x compressed KV, attention
    sinks, grouped output projection), with two additions: the output heads are mixed by `vha` and the grouped
    output is gated by `sigmoid(o_gate(q_lora))` before `o_proj`.
    """

    rope_layer_type = "compress"

    def __init__(self, config: Ernie5_5_MoeConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.num_heads = config.num_attention_heads
        self.num_key_value_groups = config.num_attention_heads  # single KV head, broadcast to all
        self.head_dim = config.head_dim
        self.sliding_window = config.sliding_window
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        self.scaling = self.head_dim**-0.5
        o_dim = config.o_groups * config.o_lora_rank

        self.q_down_proj = nn.Linear(config.hidden_size, config.q_lora_rank, bias=False)
        self.q_norm = Ernie5_5_MoeRMSNorm(config.q_lora_rank, eps=config.rms_norm_eps).to(dtype=torch.float32)
        self.q_up_proj = nn.Linear(config.q_lora_rank, self.num_heads * self.head_dim, bias=False)
        self.q_b_norm = Ernie5_5_MoeUnweightedRMSNorm(eps=config.rms_norm_eps)
        self.kv_proj = nn.Linear(config.hidden_size, self.head_dim, bias=False)
        self.kv_norm = Ernie5_5_MoeRMSNorm(self.head_dim, eps=config.rms_norm_eps).to(dtype=torch.float32)
        self.vha = Ernie5_5_MoeVHAPostMix(self.num_heads)
        self.o_a_proj = Ernie5_5_MoeGroupedLinear(
            self.num_heads * self.head_dim // config.o_groups, o_dim, config.o_groups
        )
        self.o_gate = nn.Linear(config.q_lora_rank, o_dim, bias=False)
        self.o_proj = nn.Linear(o_dim, config.hidden_size, bias=False)
        self.sinks = nn.Parameter(torch.empty(self.num_heads, dtype=torch.float32))
        self.compressor = Ernie5_5_MoeHCACompressor(config)

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: dict[str, tuple[torch.Tensor, torch.Tensor]],
        attention_mask: torch.Tensor | None,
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

        compressed_kv, block_bias = self.compressor(
            hidden_states, q_residual, kwargs["position_ids"], cache, self.layer_idx
        )
        kv = torch.cat([kv, compressed_kv], dim=2)
        # The mask covers the sliding-window keys; extend it with the per-query causality of the compressed entries
        if isinstance(attention_mask, torch.Tensor) and kv.shape[2] > attention_mask.shape[-1]:
            if block_bias is not None:
                attention_mask = torch.cat([attention_mask, block_bias.to(attention_mask.dtype)], dim=-1)
            else:
                attention_mask = F.pad(attention_mask, (0, kv.shape[2] - attention_mask.shape[-1]), value=0.0)

        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )
        attn_output, attn_weights = attention_interface(
            self,
            q,
            kv,
            kv,
            attention_mask,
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
        grouped = attn_output.reshape(*input_shape, self.config.o_groups, -1)
        grouped = self.o_a_proj(grouped).flatten(2)
        output = self.o_proj(grouped * torch.sigmoid(self.o_gate(q_residual)))
        return output, attn_weights


class Ernie5_5_MoeIndexer(DeepseekV32Indexer):
    """DeepSeek-V3.2 lightning indexer, fed by the MLA query LoRA and the half-sized `main` cos / sin."""

    def __init__(self, config: Ernie5_5_MoeConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        self.qk_rope_head_dim = config.hybrid_mla_qk_rope_head_dim
        self.q_lora_rank = config.hybrid_mla_q_lora_rank
        self.wq_b = nn.Linear(self.q_lora_rank, self.n_heads * self.head_dim, bias=False)

    @torch.no_grad()
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        hidden_states: torch.Tensor,
        q_resid: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor,
        cache: Cache | None = None,
    ) -> torch.Tensor:
        """
        Returns the `int32` indices `[B, S, topk]` of the keys with the highest
        `sum_h w[h] * relu(q[h] . k) * softmax_scale` among those allowed by the boolean `attention_mask` `[B, S, T]`.
        The reference Hadamard rotation of `q` / `k` is orthogonal (dot products are preserved), so it is skipped.
        """
        batch_size, seq_len, _ = hidden_states.shape
        cos, sin = position_embeddings
        q = self.wq_b(q_resid).view(batch_size, seq_len, self.n_heads, self.head_dim)
        q = apply_neox_rotary_pos_emb(q, cos, sin)
        k = self.k_norm(self.wk(hidden_states)).unsqueeze(2)
        k = apply_neox_rotary_pos_emb(k, cos, sin).squeeze(2)
        if cache is not None:
            k = cache.update_indexer(k, self.layer_idx)

        scores = F.relu(torch.matmul(q.float(), k.transpose(-1, -2).float().unsqueeze(1))) * self.softmax_scale
        weights = self.weights_proj(hidden_states.to(self.weights_proj.weight.dtype)).float() * (self.n_heads**-0.5)
        index_scores = torch.matmul(weights.unsqueeze(-2), scores).squeeze(-2)  # [B, S, T]
        index_scores = index_scores.masked_fill(~attention_mask, float("-inf"))
        topk = min(self.index_topk, index_scores.shape[-1])
        return index_scores.topk(topk, dim=-1).indices.to(torch.int32)


class Ernie5_5_MoeDSAAttention(AXK1Attention):
    r"""
    MLA attention whose keys are the sliding window plus the `index_topk` older tokens picked by the DSA indexer. The
    output heads are mixed by `vha` and gated by `sigmoid(o_gate(q_lora))` before `o_proj`; attention sinks as in
    gpt-oss. RoPE is interleaved, at the `main` (plain) rope type.
    """

    rope_layer_type = "main"

    def __init__(self, config: Ernie5_5_MoeConfig, layer_idx: int):
        nn.Module.__init__(self)
        self.config = config
        self.layer_idx = layer_idx
        self.attention_dropout = config.attention_dropout
        self.num_heads = config.hybrid_mla_num_attention_heads
        self.q_lora_rank = config.hybrid_mla_q_lora_rank
        self.kv_lora_rank = config.hybrid_mla_kv_lora_rank
        self.qk_nope_head_dim = config.hybrid_mla_qk_nope_head_dim
        self.qk_rope_head_dim = config.hybrid_mla_qk_rope_head_dim
        self.v_head_dim = config.hybrid_mla_v_head_dim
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
        self.softmax_offset = nn.Parameter(torch.empty(self.num_heads, dtype=torch.float32))
        self.indexer = Ernie5_5_MoeIndexer(config, layer_idx)

    @property
    def sinks(self) -> torch.Tensor:
        # The checkpoint names the DSA sinks `softmax_offset` (`attn_sink` for HCA); keeping both names makes the
        # weight renaming invertible for `save_pretrained`, and the attention kernels read `module.sinks`
        return self.softmax_offset

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: dict[str, tuple[torch.Tensor, torch.Tensor]],
        attention_mask: torch.Tensor | None,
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

        # Keys inside the sliding window are always kept; older ones only if the indexer selects them
        kv_length = key_states.shape[2]
        key_idx = torch.arange(kv_length, device=hidden_states.device)
        query_idx = key_idx[kv_length - seq_length :, None]
        in_window = key_idx[None, :] > query_idx - self.sliding_window  # [S, T]
        if attention_mask is None:
            allowed = (key_idx[None, :] <= query_idx).expand(batch_size, -1, -1)
        elif attention_mask.dtype == torch.bool:
            allowed = attention_mask[:, 0]
        else:
            allowed = attention_mask[:, 0] == 0
        candidates = allowed & ~in_window
        topk_indices = self.indexer(hidden_states, q_resid, (cos, sin), candidates, cache=cache)
        selected = torch.zeros_like(candidates).scatter(-1, topk_indices.long(), True)
        keep = (selected & candidates) | (allowed & in_window)
        attention_mask = torch.zeros(keep.shape, dtype=query_states.dtype, device=keep.device)
        attention_mask = attention_mask.masked_fill(~keep, torch.finfo(query_states.dtype).min).unsqueeze(1)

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
            s_aux=self.sinks,
            **kwargs,
        )
        attn_output = self.vha(attn_output).reshape(batch_size, seq_length, -1)
        attn_output = self.o_proj(attn_output * torch.sigmoid(self.o_gate(q_resid)))
        return attn_output, attn_weights


class Ernie5_5_MoeSoftcappedSwiGLU(Inkling2SoftcappedSwiGLU):
    """SiTU: `tanh(g / beta) * beta * sigmoid(g) * tanh(u / linear_beta) * linear_beta`."""

    def __init__(self, config: Ernie5_5_MoeConfig):
        super().__init__(config)


class Ernie5_5_MoeMLP(nn.Module):
    def __init__(self, config: Ernie5_5_MoeConfig, intermediate_size: int | None = None):
        super().__init__()
        intermediate_size = intermediate_size or config.intermediate_size
        self.gate_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, config.hidden_size, bias=False)
        self.act_fn = Ernie5_5_MoeSoftcappedSwiGLU(config)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(hidden_states), self.up_proj(hidden_states)))


@use_experts_implementation
class Ernie5_5_MoeExperts(Inkling2Experts):
    """Routed experts, running in the `moe_latent_size` space."""

    def __init__(self, config: Ernie5_5_MoeConfig):
        nn.Module.__init__(self)
        self.num_experts = config.n_routed_experts
        self.hidden_dim = config.moe_latent_size
        self.intermediate_dim = config.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim))
        self.act_fn = Ernie5_5_MoeSoftcappedSwiGLU(config)


class Ernie5_5_MoeTopKRouter(nn.Module):
    """
    Two sigmoid routing heads (`weight`, `weight_1`) whose scores are summed. Experts are picked on the scores plus
    `e_score_correction_bias`; the normalized weights are scaled by a learnable per-expert factor.
    """

    def __init__(self, config: Ernie5_5_MoeConfig):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.n_routed_experts
        self.hidden_dim = config.hidden_size
        self.weight = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, dtype=torch.float32))
        self.weight_1 = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, dtype=torch.float32))
        self.routed_scaling_factor_param = nn.Parameter(torch.ones(self.num_experts, dtype=torch.float32))
        self.e_score_correction_bias = nn.Buffer(torch.zeros(self.num_experts, dtype=torch.float32))

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # routing runs in fp32, as in the original
        flat = hidden_states.reshape(-1, self.hidden_dim).float()
        scores = torch.sigmoid(F.linear(flat, self.weight.float())) + torch.sigmoid(
            F.linear(flat, self.weight_1.float())
        )
        indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
        weights = scores.gather(1, indices)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-20)
        return scores, weights * self.routed_scaling_factor_param[indices], indices


class Ernie5_5_MoeSparseMoeBlock(nn.Module):
    """Routed experts run in the `moe_latent_size` space between `fc1_latent_proj` and `fc2_latent_proj`."""

    def __init__(self, config: Ernie5_5_MoeConfig):
        super().__init__()
        self.gate = Ernie5_5_MoeTopKRouter(config)
        self.experts = Ernie5_5_MoeExperts(config)
        self.fc1_latent_proj = nn.Linear(config.hidden_size, config.moe_latent_size, bias=False)
        self.latent_norm = Ernie5_5_MoeRMSNorm(config.moe_latent_size, eps=config.rms_norm_eps).to(dtype=torch.float32)
        self.fc2_latent_proj = nn.Linear(config.moe_latent_size, config.hidden_size, bias=False)
        self.shared_experts = Ernie5_5_MoeMLP(config, config.moe_intermediate_size * config.n_shared_experts)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch, seq_len, hidden_dim = hidden_states.shape
        _, weights, indices = self.gate(hidden_states)
        latent = self.fc1_latent_proj(hidden_states.view(-1, hidden_dim))
        routed = self.fc2_latent_proj(self.latent_norm(self.experts(latent, indices, weights)))
        return routed.view(batch, seq_len, hidden_dim) + self.shared_experts(hidden_states)


class Ernie5_5_MoeDecoderLayer(GradientCheckpointingLayer):
    """DeepSeek-V4 decoder block (mHC around attention and MLP) with HCA or DSA attention and a dense or MoE MLP."""

    def __init__(self, config: Ernie5_5_MoeConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.attention_type = config.layer_types[layer_idx]
        if self.attention_type == "indexed_attention":
            self.self_attn = Ernie5_5_MoeDSAAttention(config, layer_idx)
        else:
            self.self_attn = Ernie5_5_MoeHCAAttention(config, layer_idx)
        if config.mlp_layer_types[layer_idx] == "sparse":
            self.mlp = Ernie5_5_MoeSparseMoeBlock(config)
        else:
            self.mlp = Ernie5_5_MoeMLP(config)
        self.input_layernorm = Ernie5_5_MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(dtype=torch.float32)
        self.post_attention_layernorm = Ernie5_5_MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(
            dtype=torch.float32
        )
        self.attn_hc = Ernie5_5_MoeHyperConnection(config).to(dtype=torch.float32)
        self.ffn_hc = Ernie5_5_MoeHyperConnection(config).to(dtype=torch.float32)

    def forward(self, hidden_states: torch.Tensor, **kwargs: Unpack[TransformersKwargs]) -> torch.Tensor:
        # hidden_states: [B, S, hc_mult, hidden]; `comb` mixes the residual streams along its first hc axis
        dtype = hidden_states.dtype
        post, comb, collapsed = self.attn_hc(hidden_states)
        attn_output, _ = self.self_attn(self.input_layernorm(collapsed), **kwargs)
        hidden_states = post.to(dtype).unsqueeze(-1) * attn_output.unsqueeze(-2) + torch.matmul(
            comb.to(dtype).transpose(-1, -2), hidden_states
        )

        post, comb, collapsed = self.ffn_hc(hidden_states)
        mlp_output = self.mlp(self.post_attention_layernorm(collapsed))
        return post.to(dtype).unsqueeze(-1) * mlp_output.unsqueeze(-2) + torch.matmul(
            comb.to(dtype).transpose(-1, -2), hidden_states
        )


class Ernie5_5_MoePreTrainedModel(DeepseekV4PreTrainedModel):
    _no_split_modules = ["Ernie5_5_MoeDecoderLayer"]
    _keep_in_fp32_modules_strict = [
        "attn_hc",
        "ffn_hc",
        "hc_head",
        "sinks",
        "softmax_offset",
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
        "indexer.weights_proj",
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
            init.normal_(module.weight, mean=0.0, std=std)
            init.normal_(module.weight_1, mean=0.0, std=std)
            init.ones_(module.routed_scaling_factor_param)
            init.zeros_(module.e_score_correction_bias)
        elif isinstance(module, Ernie5_5_MoeExperts):
            init.normal_(module.gate_up_proj, mean=0.0, std=std)
            init.normal_(module.down_proj, mean=0.0, std=std)
        elif isinstance(module, Ernie5_5_MoeHCAAttention):
            init.zeros_(module.sinks)
        elif isinstance(module, Ernie5_5_MoeDSAAttention):
            init.zeros_(module.softmax_offset)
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
        elif isinstance(module, Ernie5_5_MoeMultimaxLMHead):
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


@auto_docstring
class Ernie5_5_MoeModel(DeepseekV4Model):
    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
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
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if position_ids is None:
            past_seen = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen
            position_ids = position_ids.unsqueeze(0)

        # It may already have been prepared by e.g. `generate`
        if not isinstance(causal_mask_mapping := attention_mask, dict):
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache": cache,
                "position_ids": position_ids,
            }
            causal_mask_mapping = {
                "heavily_compressed_attention": create_sliding_window_causal_mask(**mask_kwargs),
                # Always materialized: the indexer needs it to stay causal
                "indexed_attention": create_causal_mask(**mask_kwargs, allow_is_causal_skip=False),
            }

        hidden_states = inputs_embeds.unsqueeze(2).expand(-1, -1, self.config.hc_mult, -1).contiguous()
        position_embeddings = {
            "main": self.rotary_emb(inputs_embeds, position_ids=position_ids, layer_type="main"),
            "compress": self.rotary_emb(inputs_embeds, position_ids=position_ids, layer_type="compress"),
        }
        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                position_embeddings=position_embeddings,
                position_ids=position_ids,
                attention_mask=causal_mask_mapping[layer.attention_type],
                cache=cache,
                **kwargs,
            )

        hidden_states = self.norm(self.hc_head(hidden_states))
        return MoeModelOutputWithPast(last_hidden_state=hidden_states, cache=cache)


class Ernie5_5_MoeMultimaxLMHead(nn.Linear):
    """
    LM head followed by the learned "multimax" reshaping of the fp32 logits:
    `x + t0 * relu(r0 - x) + t1 * relu(x - r1) + t2 * relu(r2 - x)**2 + t3 * relu(x - r3)**2`.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__(in_features, out_features, bias=False)
        self.multimax_ranges = nn.Parameter(torch.zeros(4, dtype=torch.float32))
        self.multimax_ts = nn.Parameter(torch.zeros(4, dtype=torch.float32))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = F.linear(hidden_states, self.weight).float()
        r, t = self.multimax_ranges, self.multimax_ts
        logits = logits + t[0] * F.relu(r[0] - logits) + t[1] * F.relu(logits - r[1])
        return logits + t[2] * F.relu(r[2] - logits).square() + t[3] * F.relu(logits - r[3]).square()


class Ernie5_5_MoeForCausalLM(MixtralForCausalLM):
    _keep_in_fp32_modules_strict = [
        *Ernie5_5_MoePreTrainedModel._keep_in_fp32_modules_strict,
        "multimax_ranges",
        "multimax_ts",
    ]

    def __init__(self, config: Ernie5_5_MoeConfig):
        super().__init__(config)
        self.lm_head = Ernie5_5_MoeMultimaxLMHead(config.hidden_size, config.vocab_size)

    def forward(**super_kwargs):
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
        return super().forward(**super_kwargs)


__all__ = [
    "Ernie5_5_MoeConfig",
    "Ernie5_5_MoePreTrainedModel",
    "Ernie5_5_MoeModel",
    "Ernie5_5_MoeForCausalLM",
]
