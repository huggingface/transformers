# Copyright 2026 The HuggingFace Team. All rights reserved.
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

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub.dataclasses import strict

from ... import initialization as init
from ...cache_utils import Cache, DynamicCache, DynamicCompressedLayer, StaticCache, StaticCompressedLayer
from ...configuration_utils import PreTrainedConfig
from ...masking_utils import create_causal_mask, create_compression_mask, create_sliding_window_causal_mask
from ...modeling_outputs import BaseModelOutputWithPooling, MoeModelOutputWithPast, MultimodalMoeCausalLMOutputWithPast
from ...modeling_rope_utils import dynamic_rope_update
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel, slice_logits_to_keep
from ...processing_utils import Unpack
from ...utils import auto_docstring, can_return_tuple
from ...utils.deprecation import deprecate_kwarg
from ...utils.generic import TransformersKwargs, merge_with_config_defaults
from ...utils.output_capturing import OutputRecorder, capture_outputs
from ..deepseek_v3.modeling_deepseek_v3 import (
    apply_rotary_pos_emb_interleave,
    eager_attention_forward,
)
from ..glm4v_moe.modeling_glm4v_moe import Glm4vMoeModel
from ..glm46v.configuration_glm46v import Glm46VConfig
from ..glm46v.modeling_glm46v import Glm46VForConditionalGeneration
from ..glm_moe_dsa.configuration_glm_moe_dsa import GlmMoeDsaConfig
from ..glm_moe_dsa.modeling_glm_moe_dsa import (
    GlmMoeDsaAttention,
    GlmMoeDsaDecoderLayer,
    GlmMoeDsaExperts,
    GlmMoeDsaForCausalLM,
    GlmMoeDsaIndexer,
    GlmMoeDsaMLP,
    GlmMoeDsaModel,
    GlmMoeDsaMoE,
    GlmMoeDsaPreTrainedModel,
    GlmMoeDsaTopkRouter,
)
from ..glm_ocr.configuration_glm_ocr import GlmOcrVisionConfig
from ..glm_ocr.modeling_glm_ocr import (
    GlmOcrRMSNorm,
    GlmOcrVisionBlock,
    GlmOcrVisionMlp,
    GlmOcrVisionModel,
    GlmOcrVisionPatchMerger,
)
from ..qwen3_moe.modeling_qwen3_moe import load_balancing_loss_func
from ..qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRotaryEmbedding


_GLM_5_4_CHECKPOINT_DOC = "[zai-org/GLM-5.4](https://huggingface.co/zai-org/GLM-5.4)"


@auto_docstring(
    custom_intro=f"Configuration for the GLM-5.4 text backbone in {_GLM_5_4_CHECKPOINT_DOC}.",
    checkpoint="zai-org/GLM-5.4",
)
@strict
class GlmLoopTextConfig(GlmMoeDsaConfig):
    r"""
    n_group (`int`, *optional*, defaults to 1):
        Number of routed expert groups.
    mlp_layer_types (`list[str]`, *optional*):
        One dense or sparse MLP entry per physical decoder layer.
    index_topk (`int`, *optional*, defaults to 2048):
        Number of tokens selected by the DSA indexer.
    index_head_dim (`int`, *optional*, defaults to 128):
        DSA indexer head dimension.
    index_n_heads (`int`, *optional*, defaults to 32):
        Number of DSA indexer heads.
    first_k_dense_replace (`int`, *optional*, defaults to 3):
        Number of dense layers preceding the MoE suffix.
    indexer_types (`list[str]`, *optional*):
        One full or shared DSA indexer entry per physical decoder layer. By default the first three layers
        compute their own indices, followed by three shared layers for each full indexer.
    loop_prelude_layers (`int`, *optional*, defaults to 26):
        Number of physical decoder layers preceding the shared region.
    loop_layers (`int`, *optional*, defaults to 28):
        Number of physical decoder layers shared across loop cycles.
    loop_cycles (`int`, *optional*, defaults to 2):
        Number of executions of the shared region, at least 2.
    loop_coda_layers (`int`, *optional*, defaults to 24):
        Number of physical decoder layers following the shared region.
    loop_swa_window (`int`, *optional*, defaults to 128):
        Causal window width for subsequent loop cycles.
    num_nextn_predict_layers (`int`, *optional*, defaults to 1):
        Number of MTP layers following the physical decoder layers.
    index_share_for_mtp_iteration (`bool`, *optional*, defaults to `True`):
        Whether the checkpoint shares indices across multi-token prediction iterations. The base decoder does not run MTP.
    position_embedding_type (`str`, *optional*, defaults to `"mrope-interleave"`):
        Position embedding layout used by the GLM-5.4 text backbone.
    rope_interleave (`bool`, *optional*, defaults to `True`):
        Whether attention rotary embeddings use adjacent pairs.
    indexer_rope_interleave (`bool`, *optional*, defaults to `True`):
        Whether indexer rotary embeddings use adjacent pairs.
    moe_router_dtype (`str`, *optional*, defaults to `"float32"`):
        Router projection precision. `"float32"` preserves FP32 logits; other values use the model dtype.
    scoring_func (`str`, *optional*, defaults to `"sigmoid"`):
        Scoring function for the expert router. GLM-5.4 uses sigmoid scores.
    topk_method (`str`, *optional*, defaults to `"noaux_tc"`):
        Expert selection method. GLM-5.4 adds a learned correction bias before selecting experts.
    """

    model_type = "glm_loop_text"
    base_config_key = "text_config"
    default_theta = 8_000_000.0
    attribute_map = {"num_local_experts": "n_routed_experts", "sliding_window": "loop_swa_window"}
    max_position_embeddings: int = 1_048_576
    pad_token_id: int | None = 154820
    bos_token_id: int | None = None
    eos_token_id: int | list[int] | tuple[int, ...] | None = (154820, 154827, 154829)
    loop_prelude_layers: int = 26
    loop_layers: int = 28
    loop_cycles: int = 2
    loop_coda_layers: int = 24
    loop_swa_window: int = 128
    num_nextn_predict_layers: int = 1
    index_share_for_mtp_iteration: bool = True
    position_embedding_type: str = "mrope-interleave"
    rope_interleave: bool = True
    indexer_rope_interleave: bool = True
    moe_router_dtype: str | None = "float32"
    router_aux_loss_coef: float = 0.001
    scoring_func: str = "sigmoid"
    topk_method: str = "noaux_tc"
    ignore_keys_at_rope_validation = {"mrope_section"}
    mlp_bias = AttributeError()

    def __post_init__(self, **kwargs):
        kwargs.pop("swiglu_limit", None)
        if isinstance(self.eos_token_id, tuple):
            self.eos_token_id = list(self.eos_token_id)
        if self.indexer_types is None and {
            "index_topk_pattern",
            "index_topk_freq",
            "index_skip_topk_offset",
        }.isdisjoint(kwargs):
            self.indexer_types = ["full" if i < 3 or i % 4 == 2 else "shared" for i in range(self.num_hidden_layers)]
        self.layer_types = ["indexed_attention"] * self.num_hidden_layers
        super().__post_init__(**kwargs)

    def convert_rope_params_to_dict(self, **kwargs):
        kwargs.setdefault("partial_rotary_factor", 1.0)
        kwargs = super().convert_rope_params_to_dict(**kwargs)
        self.rope_parameters.setdefault("mrope_section", [8, 12, 12])
        return kwargs

    @property
    def effective_num_hidden_layers(self):
        return self.loop_prelude_layers + self.loop_cycles * self.loop_layers + self.loop_coda_layers

    def validate_architecture(self):
        if self.index_head_dim < self.qk_rope_head_dim or self.index_head_dim & (self.index_head_dim - 1):
            raise ValueError("GLM-5.4 index_head_dim must be a power of two covering qk_rope_head_dim.")
        if self.loop_prelude_layers + self.loop_layers + self.loop_coda_layers != self.num_hidden_layers:
            raise ValueError("The loop regions must add up to num_hidden_layers (physical layers).")
        if self.position_embedding_type != "mrope-interleave" or not (
            self.rope_interleave and self.indexer_rope_interleave
        ):
            raise ValueError("GLM-5.4 requires interleaved MRoPE for attention and indexers.")
        if (
            self.rope_parameters["rope_type"] != "default"
            or self.rope_parameters.get("partial_rotary_factor", 1.0) != 1.0
        ):
            raise ValueError("GLM-5.4 requires default RoPE over the full qk_rope_head_dim.")
        sections = self.rope_parameters.get("mrope_section")
        if (
            sections is None
            or len(sections) != 3
            or any(section <= 0 for section in sections)
            or sum(sections) * 2 != self.qk_rope_head_dim
        ):
            raise ValueError("mrope_section must contain three positive sections totaling qk_rope_head_dim / 2.")


@auto_docstring(
    custom_intro=f"Configuration for the GLM-5.4 vision encoder in {_GLM_5_4_CHECKPOINT_DOC}.",
    checkpoint="zai-org/GLM-5.4",
)
@strict
class GlmLoopVisionConfig(GlmOcrVisionConfig):
    r"""
    out_hidden_size (`int`, *optional*, defaults to 6144):
        Output width of the vision model, matching the text hidden size.
    projection_intermediate_size (`int`, *optional*, defaults to 10240):
        Intermediate width of the vision patch merger.
    swiglu_limit (`float`, *optional*):
        Clamp limit for vision SwiGLU projections. Missing, zero or negative values disable clamping.
    """

    model_type = "glm_loop_vision"
    image_size: int | list[int] | tuple[int, int] = 448
    out_hidden_size: int = 6144
    projection_intermediate_size: int = 10240
    swiglu_limit: float | None = None

    def __post_init__(self, **kwargs):
        kwargs.pop("model_type", None)
        PreTrainedConfig.__post_init__(self, **kwargs)


@auto_docstring(
    custom_intro=f"Configuration for the GLM-5.4 multimodal checkpoint {_GLM_5_4_CHECKPOINT_DOC}.",
    checkpoint="zai-org/GLM-5.4",
)
@strict
class GlmLoopConfig(Glm46VConfig):
    r"""
    image_token_id (`int`, *optional*, defaults to 154854):
        Image patch placeholder token, also used for video frames inside video spans.
    video_token_id (`int`, *optional*, defaults to 154855):
        Video token ID stored in the checkpoint configuration.
    image_start_token_id (`int`, *optional*, defaults to 154830):
        Token marking the start of an image.
    image_end_token_id (`int`, *optional*, defaults to 154831):
        Token marking the end of an image.
    video_start_token_id (`int`, *optional*, defaults to 154832):
        Token marking the start of a video.
    video_end_token_id (`int`, *optional*, defaults to 154833):
        Token marking the end of a video.

    ```python
    >>> from transformers import GlmLoopConfig

    >>> configuration = GlmLoopConfig.from_pretrained("zai-org/GLM-5.4")
    ```
    """

    model_type = "glm_loop"
    eos_token_id: int | list[int] | None = None
    image_token_id: int = 154854
    video_token_id: int = 154855
    image_start_token_id: int = 154830
    image_end_token_id: int = 154831
    video_start_token_id: int = 154832
    video_end_token_id: int = 154833
    sub_configs_defaults = {
        "text_config": GlmLoopTextConfig,
        "vision_config": GlmLoopVisionConfig,
    }

    def __post_init__(self, **kwargs):
        if isinstance(self.vision_config, PreTrainedConfig):
            self.vision_config = self.vision_config.to_dict()
        PreTrainedConfig.__post_init__(self, **kwargs)
        if self.eos_token_id is None:
            self.eos_token_id = self.text_config.eos_token_id
        if self.dtype is None:
            self.dtype = self.text_config.dtype

    def to_dict(self):
        output = super().to_dict()
        if output.get("dtype") == output["text_config"].get("dtype"):
            output.pop("dtype", None)
        return output


class GlmLoopRotaryEmbedding(Qwen3VLTextRotaryEmbedding):
    def __init__(self, config: GlmLoopTextConfig):
        super().__init__(config)
        self.mrope_axes = nn.Buffer(self.compute_mrope_axes(self.mrope_section), persistent=False)

    @torch.no_grad()
    @dynamic_rope_update
    def forward(self, x, position_ids):
        # GLM-5.4 uses separate temporal, height, and width positions for vision grids.
        # Broadcast position_ids to (3, batch_size, sequence_length) before computing frequencies.
        position_ids = position_ids.expand(3, -1, -1)
        freqs = position_ids[..., None].float() * self.inv_freq.to(device=x.device, dtype=torch.float)
        cos = freqs.cos() * self.attention_scaling
        sin = freqs.sin() * self.attention_scaling

        sin = self.recomposition_frequencies(sin)
        cos = self.recomposition_frequencies(cos)
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

    @staticmethod
    def compute_mrope_axes(mrope_section):
        remaining = list(mrope_section)
        axes = []
        for pair in range(sum(remaining)):
            axis = pair % 3
            while remaining[axis] == 0:
                axis = (axis + 1) % 3
            axes.append(axis)
            remaining[axis] -= 1
        return torch.tensor(axes)

    def recomposition_frequencies(self, freq):
        axes = self.mrope_axes.view(1, 1, 1, -1).expand(1, *freq.shape[1:])
        freqs_thw = freq.gather(0, axes).squeeze(0)
        return torch.cat((freqs_thw, freqs_thw), dim=-1)


def normalized_hadamard(hidden_states: torch.Tensor) -> torch.Tensor:
    """Apply an orthonormal Hadamard with FP32 butterflies before restoring the input dtype."""
    width = hidden_states.shape[-1]
    values = hidden_states.float()
    stride = 1
    while stride < width:
        pairs = values.reshape(*hidden_states.shape[:-1], -1, 2, stride)
        left, right = pairs.unbind(-2)
        values = torch.stack((left + right, left - right), dim=-2).reshape_as(hidden_states)
        stride *= 2
    return (values * width**-0.5).to(hidden_states.dtype)


class GlmLoopIndexerWeightsProjection(nn.Linear):
    def forward(self, hidden_states):
        return F.linear(hidden_states.float(), self.weight.float())


class GlmLoopIndexerLayerNorm(nn.LayerNorm):
    def forward(self, hidden_states):
        # GLM-5.4 computes this norm in FP32, then restores the projection dtype.
        hidden_states_fp32 = F.layer_norm(
            hidden_states.float(), self.normalized_shape, self.weight.float(), self.bias.float(), self.eps
        )
        return hidden_states_fp32.to(hidden_states.dtype)


class GlmLoopIndexer(GlmMoeDsaIndexer):
    def __init__(self, config: GlmLoopTextConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        del self.selector
        self.softmax_scale = self.head_dim**-0.5
        self.weights_proj = GlmLoopIndexerWeightsProjection(self.hidden_size, self.n_heads, bias=False)
        self.k_norm = GlmLoopIndexerLayerNorm(self.head_dim, eps=1e-6, dtype=torch.float32)

    @torch.no_grad()
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        hidden_states: torch.Tensor,
        q_resid: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor,
        compression_mask: torch.Tensor | None = None,
        cache: Cache | None = None,
    ) -> torch.Tensor:
        """Select physical KV positions using Hadamard-rotated keys and queries and FP32 head weights."""
        batch_size, seq_len, _ = hidden_states.shape
        cos, sin = position_embeddings
        q = self.wq_b(q_resid).view(batch_size, seq_len, self.n_heads, self.head_dim)
        q_rot, q_pass = torch.split(q, [self.qk_rope_head_dim, self.head_dim - self.qk_rope_head_dim], dim=-1)
        k = self.k_norm(self.wk(hidden_states)).unsqueeze(2)
        k_rot, k_pass = torch.split(k, [self.qk_rope_head_dim, self.head_dim - self.qk_rope_head_dim], dim=-1)
        q_rot, k_rot = apply_rotary_pos_emb_interleave(q_rot, k_rot, cos, sin, unsqueeze_dim=2)
        q = normalized_hadamard(torch.cat([q_rot, q_pass], dim=-1))
        k = normalized_hadamard(torch.cat([k_rot, k_pass], dim=-1).squeeze(2))
        if cache is not None:
            k = cache.update_compressed_states(k, self.layer_idx, compression_mask, seq_len)
        scores = F.relu(torch.matmul(q.float(), k.transpose(-1, -2).float().unsqueeze(1)) * self.softmax_scale)
        weights = self.weights_proj(hidden_states) * (self.n_heads**-0.5)
        index_scores = torch.matmul(weights.unsqueeze(-2), scores).squeeze(-2)
        index_scores = index_scores + attention_mask
        return index_scores.topk(min(self.index_topk, index_scores.shape[-1]), dim=-1).indices.to(torch.int32)


class GlmLoopAttention(GlmMoeDsaAttention):
    def __init__(self, config: GlmLoopTextConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        self.q_a_layernorm = GlmLoopRMSNorm(config.q_lora_rank, eps=config.rms_norm_eps)
        self.kv_a_layernorm = GlmLoopRMSNorm(config.kv_lora_rank, eps=config.rms_norm_eps)
        if self.indexer is not None and layer_idx >= config.loop_prelude_layers + config.loop_layers:
            self.indexer.layer_idx += (config.loop_cycles - 1) * config.loop_layers

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor,
        cache: Cache | None = None,
        prev_topk_indices: torch.Tensor | None = None,
        compression_mask: torch.Tensor | None = None,
        loop_cache_idx: int | None = None,
        loop_prefix_key_values: tuple[torch.Tensor, torch.Tensor] | None = None,
        loop_window_mask: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        batch_size, seq_length = hidden_states.shape[:-1]
        q_resid = self.q_a_layernorm(self.q_a_proj(hidden_states))
        q_states = self.q_b_proj(q_resid).view(batch_size, seq_length, -1, self.qk_head_dim).transpose(1, 2)
        q_pass, q_rot = torch.split(q_states, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        kv_pass, k_rot = torch.split(
            self.kv_a_proj_with_mqa(hidden_states), [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
        )
        k_pass = self.kv_a_layernorm(kv_pass).view(batch_size, 1, seq_length, self.kv_lora_rank)
        k_rot = k_rot.view(batch_size, 1, seq_length, self.qk_rope_head_dim)
        q_rot, k_rot = apply_rotary_pos_emb_interleave(q_rot, k_rot, *position_embeddings)
        if cache is not None:
            cache_idx = self.layer_idx if loop_cache_idx is None else loop_cache_idx
            k_pass, k_rot = cache.update(k_pass, k_rot, cache_idx, kwargs=kwargs)
        key_values = (k_pass, k_rot)
        query_states = torch.cat((q_pass, q_rot), dim=-1)
        key_states, value_states = self.expand_kv(k_pass, k_rot)

        # Later cycles read cycle 0's Top-K and KV, even for physical anchor layers.
        if loop_prefix_key_values is None and self.indexer is not None:
            topk_indices = self.indexer(
                hidden_states,
                q_resid,
                position_embeddings,
                attention_mask[:, 0],
                compression_mask=compression_mask,
                cache=cache,
            )
        else:
            if prev_topk_indices is None:
                raise ValueError("Shared DSA attention requires Top-K indices from the first cycle.")
            topk_indices = prev_topk_indices
        index_mask = torch.ones(
            batch_size, 1, seq_length, key_states.shape[-2], dtype=torch.bool, device=hidden_states.device
        ).scatter(-1, topk_indices.long().unsqueeze(1), False)
        min_value = torch.finfo(hidden_states.dtype).min
        prefix_mask = attention_mask.masked_fill(index_mask, min_value)
        if loop_prefix_key_values is not None:
            prefix_keys, prefix_values = self.expand_kv(*loop_prefix_key_values)
            # Concatenation gives a single softmax over both banks. Overlapping tokens occur twice.
            key_states = torch.cat((prefix_keys, key_states), dim=-2)
            value_states = torch.cat((prefix_values, value_states), dim=-2)
            prefix_mask = torch.cat((prefix_mask, loop_window_mask), dim=-1)
        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            prefix_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )
        attn_output = self.o_proj(attn_output.reshape(batch_size, seq_length, -1).contiguous())
        return attn_output, attn_weights, topk_indices, key_values


class GlmLoopMLP(GlmMoeDsaMLP):
    pass


class GlmLoopExperts(GlmMoeDsaExperts):
    pass


class GlmLoopTopkRouter(GlmMoeDsaTopkRouter):
    def __init__(self, config: GlmLoopTextConfig):
        if config.scoring_func != "sigmoid" or config.topk_method != "noaux_tc":
            raise ValueError("GLM-5.4 routing requires scoring_func='sigmoid' and topk_method='noaux_tc'.")
        super().__init__(config)
        self.weight = nn.Parameter(torch.zeros(self.num_experts, self.hidden_dim))
        self.router_dtype = config.moe_router_dtype

    def forward(self, hidden_states):
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        if self.router_dtype == "float32":
            router_logits = F.linear(hidden_states.float(), self.weight.float())
        else:
            router_logits = F.linear(hidden_states, self.weight)
        scores = router_logits.float().sigmoid()
        topk_indices = (scores + self.e_score_correction_bias).topk(self.top_k, dim=-1, sorted=False).indices
        topk_weights = scores.gather(1, topk_indices)
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
        return router_logits, (topk_weights * self.routed_scaling_factor).float(), topk_indices


class GlmLoopMoE(GlmMoeDsaMoE):
    pass


class GlmLoopDecoderLayer(GlmMoeDsaDecoderLayer):
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        use_cache: bool | None = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        prev_topk_indices: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        residual = hidden_states
        hidden_states, _, topk_indices, key_values = self.self_attn(
            self.input_layernorm(hidden_states),
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            position_embeddings=position_embeddings,
            prev_topk_indices=prev_topk_indices,
            **kwargs,
        )
        hidden_states = residual + hidden_states
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states, topk_indices, key_values


class GlmLoopDampGate(nn.Linear):
    def __init__(self, config: GlmLoopTextConfig):
        super().__init__(config.hidden_size, 1, bias=True)
        self.loop_cycles = config.loop_cycles


@auto_docstring
class GlmLoopPreTrainedModel(GlmMoeDsaPreTrainedModel):
    config: GlmLoopConfig
    _keys_to_ignore_on_load_unexpected = [r"layers\.78\."]
    _no_split_modules = ["GlmLoopDecoderLayer", "GlmLoopVisionBlock", "GlmLoopVisionPatchMerger"]
    _can_compile_fullgraph = False
    _keep_in_fp32_modules = []
    _keep_in_fp32_modules_strict = ["e_score_correction_bias", "indexer.k_norm"]
    _can_record_outputs = {
        "hidden_states": OutputRecorder(GlmLoopDecoderLayer, num_hidden_layers_key="effective_num_hidden_layers"),
        "attentions": GlmLoopAttention,
        "router_logits": OutputRecorder(GlmLoopTopkRouter, index=0),
    }

    @staticmethod
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def create_masks_for_generate(config, inputs_embeds, attention_mask, cache, **kwargs):
        # The GLM-5.4 text model builds the causal mask with continuous token positions.
        return attention_mask

    def _init_weights(self, module):
        PreTrainedModel._init_weights(self, module)
        if isinstance(module, GlmLoopTopkRouter):
            init.normal_(module.weight, mean=0.0, std=self.config.get_text_config().initializer_range)
            init.zeros_(module.e_score_correction_bias)
        if isinstance(module, GlmLoopDampGate):
            init.zeros_(module.weight)
            init.constant_(module.bias, -math.log(module.loop_cycles - 1))
        elif isinstance(module, GlmLoopExperts):
            init.normal_(module.gate_up_proj, mean=0.0, std=self.config.get_text_config().initializer_range)
            init.normal_(module.down_proj, mean=0.0, std=self.config.get_text_config().initializer_range)
        elif isinstance(module, GlmLoopRotaryEmbedding):
            init.copy_(module.mrope_axes, module.compute_mrope_axes(module.mrope_section))


@auto_docstring(custom_intro="The GLM-5.4 text backbone returns hidden states after the final loop and coda.")
class GlmLoopTextModel(GlmMoeDsaModel, GlmLoopPreTrainedModel):
    config: GlmLoopTextConfig

    def __init__(self, config: GlmLoopTextConfig):
        super().__init__(config)
        self.effective_num_hidden_layers = config.effective_num_hidden_layers
        self.loop_damp_gates = nn.ModuleList(GlmLoopDampGate(config) for _ in range(config.loop_cycles))
        self.post_init()

    def _prepare_loop_cache(self, cache):
        if cache is None:
            cache = DynamicCache(config=self.config)
        # Generation and user-created caches are sized from the physical config. Expand
        # their empty layer table before the first write, retaining the cache object.
        if len(cache.layers) != self.effective_num_hidden_layers:
            if any(layer.is_initialized for layer in cache.layers):
                raise ValueError("A populated GLM-5.4 cache must have one KV bank per effective layer.")
            if isinstance(cache, StaticCache):
                max_cache_len = cache.layers[0].max_cache_len
                cache.layers = [
                    StaticCompressedLayer(max_cache_len=max_cache_len) for _ in range(self.effective_num_hidden_layers)
                ]
            elif isinstance(cache, DynamicCache):
                cache.layers = [DynamicCompressedLayer() for _ in range(self.effective_num_hidden_layers)]
            else:
                raise ValueError("GLM-5.4 requires a DynamicCache or StaticCache with indexed attention layers.")
        return cache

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
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if use_cache or cache is not None:
            cache = self._prepare_loop_cache(cache)
            # Indexer keys use the same physical positions as the KV cache, including padding.
            # The additive causal mask excludes padded tokens when selecting the top-k.
            kwargs["compression_mask"] = create_compression_mask(
                self.config, inputs_embeds, attention_mask=None, cache=cache
            )
        past_seen_tokens = cache.get_seq_length() if cache is not None else 0
        sequence_positions = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
        if position_ids is None:
            position_ids = sequence_positions.unsqueeze(0)
        # Multimodal generation passes [text, T, H, W]; only T/H/W rotate Q/K.
        mask_positions = position_ids
        if position_ids.ndim == 3:
            mask_positions = position_ids[0] if position_ids.shape[0] == 4 else sequence_positions.unsqueeze(0)
            position_ids = position_ids[-3:]
        if not isinstance(attention_mask, dict):
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache": cache,
                "position_ids": mask_positions,
                "allow_is_causal_skip": False,
            }
            attention_mask = {
                "indexed_attention": create_causal_mask(**mask_kwargs),
                "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
            }
        min_value = torch.finfo(inputs_embeds.dtype).min
        causal_mask_mapping = {
            name: torch.zeros_like(mask, dtype=inputs_embeds.dtype).masked_fill_(~mask, min_value)
            if mask.dtype == torch.bool
            else mask
            for name, mask in attention_mask.items()
        }
        attention_mask = causal_mask_mapping["indexed_attention"]
        window_mask = causal_mask_mapping["sliding_attention"]
        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        prelude_end = self.config.loop_prelude_layers
        loop_end = prelude_end + self.config.loop_layers
        topk_indices = None
        for layer_idx in range(prelude_end):
            hidden_states, topk_indices, _ = self.layers[layer_idx](
                hidden_states,
                attention_mask=attention_mask,
                position_embeddings=position_embeddings,
                position_ids=position_ids,
                cache=cache,
                prev_topk_indices=topk_indices,
                loop_cache_idx=layer_idx,
                **kwargs,
            )
        first_cycle_topk = []
        first_cycle_kv = []
        for cycle in range(self.config.loop_cycles):
            cycle_input = hidden_states
            gate_input = F.rms_norm(cycle_input, (cycle_input.shape[-1],))
            beta = torch.sigmoid(self.loop_damp_gates[cycle](gate_input))
            for offset, layer_idx in enumerate(range(prelude_end, loop_end)):
                hidden_states, current_topk, key_values = self.layers[layer_idx](
                    hidden_states,
                    attention_mask=attention_mask,
                    position_embeddings=position_embeddings,
                    position_ids=position_ids,
                    cache=cache,
                    prev_topk_indices=topk_indices if cycle == 0 else first_cycle_topk[offset],
                    loop_cache_idx=layer_idx + cycle * self.config.loop_layers,
                    loop_prefix_key_values=None if cycle == 0 else first_cycle_kv[offset],
                    loop_window_mask=window_mask,
                    **kwargs,
                )
                if cycle == 0:
                    topk_indices = current_topk
                    first_cycle_topk.append(current_topk)
                    first_cycle_kv.append(key_values)
            cycle_input = cycle_input.to(hidden_states.device)
            hidden_states = cycle_input + beta.to(hidden_states.device) * (hidden_states - cycle_input)
        # The coda resumes the first cycle's index-share chain.
        for layer_idx in range(loop_end, self.config.num_hidden_layers):
            hidden_states, topk_indices, _ = self.layers[layer_idx](
                hidden_states,
                attention_mask=attention_mask,
                position_embeddings=position_embeddings,
                position_ids=position_ids,
                cache=cache,
                prev_topk_indices=topk_indices,
                loop_cache_idx=layer_idx + (self.config.loop_cycles - 1) * self.config.loop_layers,
                **kwargs,
            )
        return MoeModelOutputWithPast(last_hidden_state=self.norm(hidden_states), cache=cache)


@auto_docstring(custom_intro="The GLM-5.4 text decoder with a language modeling head.")
class GlmLoopForCausalLM(GlmMoeDsaForCausalLM, GlmLoopPreTrainedModel):
    config: GlmLoopTextConfig

    def __init__(self, config: GlmLoopTextConfig):
        GlmLoopPreTrainedModel.__init__(self, config)
        self.model = GlmLoopTextModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def forward(self, **super_kwargs):
        r"""
        Example:

        For a text prompt with the pretrained multimodal checkpoint, load [`GlmLoopForConditionalGeneration`]:

        ```python
        >>> from transformers import AutoTokenizer, GlmLoopForConditionalGeneration

        >>> checkpoint = "zai-org/GLM-5.4"
        >>> tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        >>> model = GlmLoopForConditionalGeneration.from_pretrained(checkpoint, device_map="auto")
        >>> inputs = tokenizer("The capital of France is", return_tensors="pt").to(model.device)
        >>> generated_ids = model.generate(**inputs, max_new_tokens=8, do_sample=False)
        >>> tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        ```
        """
        return super().forward(**super_kwargs)


class GlmLoopRMSNorm(GlmOcrRMSNorm):
    pass


class GlmLoopVisionMLP(GlmOcrVisionMlp):
    def __init__(self, config: GlmLoopVisionConfig, bias: bool = True):
        super().__init__(config, bias=bias)
        self.swiglu_limit = config.swiglu_limit

    def forward(self, hidden_state):
        gate = self.gate_proj(hidden_state)
        up = self.up_proj(hidden_state)
        if self.swiglu_limit is not None and self.swiglu_limit > 0:
            gate = gate.clamp(max=self.swiglu_limit)
            up = up.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
        return self.down_proj(self.act_fn(gate) * up)


class GlmLoopVisionBlock(GlmOcrVisionBlock):
    def __init__(self, config: GlmLoopVisionConfig) -> None:
        super().__init__(config)
        self.mlp = GlmLoopVisionMLP(config, bias=config.attention_bias)


class GlmLoopVisionPatchMerger(GlmOcrVisionPatchMerger):
    def __init__(
        self,
        dim: int,
        context_dim: int,
        hidden_act: str,
        swiglu_limit: float | None,
        norm_eps: float,
        bias: bool = False,
    ) -> None:
        super().__init__(dim=dim, context_dim=context_dim, hidden_act=hidden_act, bias=bias)
        self.swiglu_limit = swiglu_limit
        self.post_projection_norm.eps = norm_eps

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        hidden_state = self.act1(self.post_projection_norm(self.proj(hidden_state)))
        gate = self.gate_proj(hidden_state)
        up = self.up_proj(hidden_state)
        if self.swiglu_limit is not None and self.swiglu_limit > 0:
            gate = gate.clamp(max=self.swiglu_limit)
            up = up.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
        return self.down_proj(self.act_fn(gate) * up)


@auto_docstring
class GlmLoopVisionPreTrainedModel(PreTrainedModel):
    config: GlmLoopVisionConfig
    base_model_prefix = "visual"
    supports_gradient_checkpointing = True
    _supports_sdpa = True
    _supports_attention_backend = True


@auto_docstring(custom_intro="The GLM-5.4 vision encoder extracts features from images and videos.")
class GlmLoopVisionModel(GlmOcrVisionModel, GlmLoopVisionPreTrainedModel):
    config: GlmLoopVisionConfig

    def __init__(self, config: GlmLoopVisionConfig) -> None:
        super().__init__(config)
        self.merger = GlmLoopVisionPatchMerger(
            dim=config.out_hidden_size,
            context_dim=config.projection_intermediate_size,
            hidden_act=config.hidden_act,
            swiglu_limit=config.swiglu_limit,
            norm_eps=config.rms_norm_eps,
        )
        self.post_init()


@auto_docstring
@dataclass
class GlmLoopModelOutputWithPast(MoeModelOutputWithPast):
    r"""
    rope_deltas (`torch.LongTensor` of shape `(batch_size, )`, *optional*):
        The difference between sequence length and multimodal rotary positions.
    """

    rope_deltas: torch.LongTensor | None = None


@auto_docstring(custom_intro="The GLM-5.4 multimodal backbone returns hidden states without a language modeling head.")
class GlmLoopModel(Glm4vMoeModel, GlmLoopPreTrainedModel):
    config: GlmLoopConfig
    input_modalities = ("image", "video", "text")
    _no_split_modules = ["GlmLoopDecoderLayer", "GlmLoopVisionBlock", "GlmLoopVisionPatchMerger"]

    def __init__(self, config: GlmLoopConfig):
        GlmLoopPreTrainedModel.__init__(self, config)
        self.visual = GlmLoopVisionModel._from_config(config.vision_config)
        self.language_model = GlmLoopTextModel._from_config(config.text_config)
        self.rope_deltas = None
        self.post_init()

    def get_rope_index(self, **super_kwargs):
        """
        Compute multimodal RoPE positions. GLM-5.4 separates video frames with timestamps, so each
        frame is treated as a separate grid.

        Args:
            input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
                Input token IDs. Padding is ignored when an attention mask is provided.
            mm_token_type_ids (`torch.IntTensor` of shape `(batch_size, sequence_length)`):
                Modality of each token: text (0), image (1), or video (2).
            image_grid_thw (`torch.LongTensor` of shape `(num_images, 3)`, *optional*):
                Temporal, height, and width dimensions of each image's feature grid.
            video_grid_thw (`torch.LongTensor` of shape `(num_videos, 3)`, *optional*):
                Temporal, height, and width dimensions of each video's feature grid.
            attention_mask (`torch.Tensor` of shape `(batch_size, sequence_length)`, *optional*):
                Mask with 1 for valid tokens and 0 for padding.

        Returns:
            position_ids (`torch.LongTensor` of shape `(3, batch_size, sequence_length)`)
            mrope_position_deltas (`torch.Tensor` of shape `(batch_size,)`)
        """
        return super().get_rope_index(**super_kwargs)


@auto_docstring
@dataclass
class GlmLoopCausalLMOutputWithPast(MultimodalMoeCausalLMOutputWithPast):
    r"""
    rope_deltas (`torch.LongTensor` of shape `(batch_size, )`, *optional*):
        The difference between sequence length and multimodal rotary positions.
    """

    rope_deltas: torch.LongTensor | None = None


@auto_docstring(custom_intro="GLM-5.4 with a language modeling head for generation from text, images, and videos.")
class GlmLoopForConditionalGeneration(Glm46VForConditionalGeneration, GlmLoopPreTrainedModel):
    config: GlmLoopConfig
    input_modalities = ("image", "video", "text")
    _no_split_modules = ["GlmLoopDecoderLayer", "GlmLoopVisionBlock", "GlmLoopVisionPatchMerger"]

    def __init__(self, config: GlmLoopConfig):
        GlmLoopPreTrainedModel.__init__(self, config)
        self.model = GlmLoopModel(config)
        text_config = config.text_config
        self.lm_head = nn.Linear(text_config.hidden_size, text_config.vocab_size, bias=False)
        self.router_aux_loss_coef = text_config.router_aux_loss_coef
        self.num_experts = text_config.n_routed_experts
        self.num_experts_per_tok = text_config.num_experts_per_tok
        self.post_init()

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
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        mm_token_type_ids: torch.IntTensor | None = None,
        output_router_logits: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        mm_encoder_outputs: dict[str, BaseModelOutputWithPooling] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> GlmLoopCausalLMOutputWithPast:
        r"""
        Example:

        ```python
        >>> from transformers import AutoModelForImageTextToText, AutoTokenizer

        >>> checkpoint = "zai-org/GLM-5.4"
        >>> model = AutoModelForImageTextToText.from_pretrained(checkpoint, device_map="auto")
        >>> tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        >>> inputs = tokenizer("The capital of France is", return_tensors="pt").to(model.device)
        >>> generated_ids = model.generate(**inputs, max_new_tokens=8, do_sample=False)
        >>> tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        ```
        """
        output_router_logits = (
            output_router_logits if output_router_logits is not None else self.config.text_config.output_router_logits
        )
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            output_router_logits=output_router_logits,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )
        hidden_states = slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep)
        logits = self.lm_head(hidden_states)
        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits, labels=labels, vocab_size=self.config.text_config.vocab_size, **kwargs
            )
        aux_loss = None
        if output_router_logits:
            aux_loss = load_balancing_loss_func(
                outputs.router_logits, self.num_experts, self.num_experts_per_tok, attention_mask
            )
            if labels is not None:
                loss += self.router_aux_loss_coef * aux_loss.to(loss.device)
        return GlmLoopCausalLMOutputWithPast(
            loss=loss,
            aux_loss=aux_loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
            image_outputs=outputs.image_outputs,
            video_outputs=outputs.video_outputs,
            rope_deltas=self.model.rope_deltas,
        )

    def _expand_multimodal_outputs(self, input_ids, mm_encoder_output, expand_size=1, inputs_embeds=None):
        if input_ids is not None and input_ids.numel() == 0:
            input_ids = None
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
        image_mask, video_mask = self.model.get_placeholder_mask(input_ids, inputs_embeds)
        for modality, mask in (("image", image_mask), ("video", video_mask)):
            outputs = mm_encoder_output.get(modality)
            if outputs is None or outputs.pooler_output is None:
                continue
            features = outputs.pooler_output
            expanded = []
            offset = 0
            for count in mask.squeeze(-1).sum(-1).tolist():
                start = offset
                feature_count = 0
                while feature_count < count and offset < len(features):
                    feature_count += len(features[offset])
                    offset += 1
                if feature_count != count:
                    raise ValueError(f"{modality} features and placeholder tokens do not match.")
                expanded.extend(list(features[start:offset]) * expand_size)
            if offset != len(features):
                raise ValueError(f"{modality} features and placeholder tokens do not match.")
            outputs.pooler_output = torch.stack(expanded) if isinstance(features, torch.Tensor) else expanded
        return mm_encoder_output


__all__ = [
    "GlmLoopConfig",
    "GlmLoopTextConfig",
    "GlmLoopVisionConfig",
    "GlmLoopVisionPreTrainedModel",
    "GlmLoopVisionModel",
    "GlmLoopPreTrainedModel",
    "GlmLoopTextModel",
    "GlmLoopForCausalLM",
    "GlmLoopModel",
    "GlmLoopForConditionalGeneration",
]
