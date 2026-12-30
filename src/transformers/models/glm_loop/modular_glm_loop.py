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

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub.dataclasses import strict

from ... import initialization as init
from ...cache_utils import Cache, DynamicCache
from ...masking_utils import build_attention_mask_from_topk, create_compression_mask, create_sliding_window_causal_mask
from ...modeling_flash_attention_utils import prepare_fa_kwargs_from_position_ids
from ...modeling_outputs import MoeModelOutputWithPast
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from ...processing_utils import Unpack
from ...utils import auto_docstring
from ...utils.deprecation import deprecate_kwarg
from ...utils.generic import TransformersKwargs, merge_with_config_defaults
from ...utils.output_capturing import OutputRecorder, capture_outputs
from ..deepseek_v3.modeling_deepseek_v3 import (
    apply_rotary_pos_emb_interleave,
    eager_attention_forward,
)
from ..glm4v.modeling_glm4v import Glm4vPreTrainedModel
from ..glm4v_moe.modeling_glm4v_moe import Glm4vMoeForConditionalGeneration, Glm4vMoeModel
from ..glm46v.configuration_glm46v import Glm46VConfig
from ..glm_moe_dsa.configuration_glm_moe_dsa import GlmMoeDsaConfig
from ..glm_moe_dsa.modeling_glm_moe_dsa import (
    GlmMoeDsaAttention,
    GlmMoeDsaDecoderLayer,
    GlmMoeDsaExperts,
    GlmMoeDsaForCausalLM,
    GlmMoeDsaIndexer,
    GlmMoeDsaIndexerSelector,
    GlmMoeDsaMLP,
    GlmMoeDsaModel,
    GlmMoeDsaMoE,
    GlmMoeDsaPreTrainedModel,
    GlmMoeDsaTopkRouter,
)
from ..glm_ocr.configuration_glm_ocr import GlmOcrVisionConfig
from ..glm_ocr.modeling_glm_ocr import (
    GlmOcrRMSNorm,
    GlmOcrVisionAttention,
    GlmOcrVisionBlock,
    GlmOcrVisionMlp,
    GlmOcrVisionModel,
    GlmOcrVisionPatchMerger,
)
from ..qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRotaryEmbedding


@auto_docstring(checkpoint="zai-org/GLM-5.4")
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
    router_aux_loss_coef: float = 0.001
    ignore_keys_at_rope_validation = {"mrope_section"}
    mlp_bias = AttributeError()

    def __post_init__(self, **kwargs):
        if isinstance(self.eos_token_id, tuple):
            self.eos_token_id = list(self.eos_token_id)
        if self.indexer_types is None and {
            "index_topk_pattern",
            "index_topk_freq",
            "index_skip_topk_offset",
        }.isdisjoint(kwargs):
            self.indexer_types = ["full" if i < 3 or i % 4 == 2 else "shared" for i in range(self.num_hidden_layers)]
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
        if self.index_head_dim < self.qk_rope_head_dim:
            raise ValueError("index_head_dim must be at least qk_rope_head_dim.")
        if self.loop_prelude_layers + self.loop_layers + self.loop_coda_layers != self.num_hidden_layers:
            raise ValueError("The loop regions must add up to num_hidden_layers (physical layers).")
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


@auto_docstring(checkpoint="zai-org/GLM-5.4")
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


@auto_docstring(checkpoint="zai-org/GLM-5.4")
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


class GlmLoopRotaryEmbedding(Qwen3VLTextRotaryEmbedding):
    def recomposition_frequencies(self, freq):
        # Interleave T/H/W, advancing to the next available axis when one section runs out.
        remaining = list(self.mrope_section)
        freqs_thw = freq[0].clone()
        for i in range(sum(remaining)):
            axis = i % 3
            while remaining[axis] == 0:
                axis = (axis + 1) % 3
            remaining[axis] -= 1
            freqs_thw[..., i] = freq[axis, ..., i]
        return torch.cat((freqs_thw, freqs_thw), dim=-1)


class GlmLoopIndexerLayerNorm(nn.LayerNorm):
    def forward(self, hidden_states):
        # Explicit casts also cover model.to(dtype), which bypasses the FP32 loading policy.
        hidden_states_fp32 = F.layer_norm(
            hidden_states.float(), self.normalized_shape, self.weight.float(), self.bias.float(), self.eps
        )
        return hidden_states_fp32.to(hidden_states.dtype)


class GlmLoopIndexerSelector(GlmMoeDsaIndexerSelector):
    def __init__(self, config: GlmLoopTextConfig):
        super().__init__(config)
        self.weights_proj = nn.Linear(config.hidden_size, self.n_heads, bias=False, dtype=torch.float32)


class GlmLoopIndexer(GlmMoeDsaIndexer):
    def __init__(self, config: GlmLoopTextConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        self.k_norm = GlmLoopIndexerLayerNorm(self.head_dim, eps=1e-6, dtype=torch.float32)


class GlmLoopAttention(GlmMoeDsaAttention):
    def __init__(self, config: GlmLoopTextConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        self.q_a_layernorm = GlmLoopRMSNorm(config.q_lora_rank, eps=config.rms_norm_eps)
        self.kv_a_layernorm = GlmLoopRMSNorm(config.kv_lora_rank, eps=config.rms_norm_eps)

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor,
        cache: Cache | None = None,
        prev_topk_indices: torch.Tensor | None = None,
        cache_offset: int = 0,
        loop_prefix_key_values: tuple[torch.Tensor, torch.Tensor] | None = None,
        loop_window_mask: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        batch_size, seq_length = hidden_states.shape[:-1]
        query_shape = (batch_size, seq_length, -1, self.qk_head_dim)

        q_resid = self.q_a_layernorm(self.q_a_proj(hidden_states))
        q_states = self.q_b_proj(q_resid).view(query_shape).transpose(1, 2)
        q_pass, q_rot = torch.split(q_states, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        kv_pass, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        k_pass = self.kv_a_layernorm(kv_pass).view(batch_size, 1, seq_length, self.kv_lora_rank)
        k_rot = k_rot.view(batch_size, 1, seq_length, self.qk_rope_head_dim)
        q_rot, k_rot = apply_rotary_pos_emb_interleave(q_rot, k_rot, *position_embeddings)

        if cache is not None:
            k_pass, k_rot = cache.update(k_pass, k_rot, self.layer_idx + cache_offset, kwargs=kwargs)

        query_states = torch.cat((q_pass, q_rot), dim=-1)
        key_states, value_states = self.expand_kv(k_pass, k_rot, query_length=seq_length, **kwargs)

        # Later passes reuse the first pass's selection, including on full indexer layers.
        if self.indexer is not None and loop_prefix_key_values is None:
            topk_indices = self.indexer(
                hidden_states=hidden_states,
                q_resid=q_resid,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                cache=cache,
                **kwargs,
            )
        else:
            if prev_topk_indices is None:
                raise ValueError("Shared DSA layers require top-k indices from a previous full indexer layer.")
            topk_indices = prev_topk_indices

        attention_mask = build_attention_mask_from_topk(
            self.config,
            topk_indices=topk_indices,
            query_states=query_states,
            kv_length=key_states.shape[2],
        )
        if loop_prefix_key_values is not None:
            # Use one softmax over the first pass's indexed keys and this pass's sliding window.
            prefix_keys, prefix_values = self.expand_kv(*loop_prefix_key_values)
            key_states = torch.cat((prefix_keys, key_states), dim=-2)
            value_states = torch.cat((prefix_values, value_states), dim=-2)
            # Maskless backends use the indices for the prefix and apply the sliding window themselves.
            if attention_mask is not None:
                attention_mask = torch.cat((attention_mask, loop_window_mask), dim=-1)

        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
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
        attn_output = self.o_proj(attn_output.reshape(batch_size, seq_length, -1).contiguous())
        return attn_output, attn_weights, topk_indices, (k_pass, k_rot)


class GlmLoopMLP(GlmMoeDsaMLP):
    pass


class GlmLoopExperts(GlmMoeDsaExperts):
    pass


class GlmLoopTopkRouter(GlmMoeDsaTopkRouter):
    pass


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
    _keep_in_fp32_modules = AttributeError()
    _keep_in_fp32_modules_strict = [
        "e_score_correction_bias",
        "gate.weight",
        "indexer.k_norm",
        "indexer.selector.weights_proj",
    ]
    _can_record_outputs = {
        "hidden_states": OutputRecorder(GlmLoopDecoderLayer, num_hidden_layers_key="effective_num_hidden_layers"),
        "attentions": GlmLoopAttention,
        "router_logits": OutputRecorder(GlmLoopTopkRouter, index=0),
    }

    @staticmethod
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def create_masks_for_generate(config, inputs_embeds, attention_mask, cache, **kwargs):
        # The text model also builds a sliding mask for repeated passes over the indexed layers.
        return attention_mask

    def _init_weights(self, module):
        PreTrainedModel._init_weights(self, module)
        if isinstance(module, GlmLoopTopkRouter):
            init.normal_(module.weight, mean=0.0, std=self.config.get_text_config().initializer_range)
            init.zeros_(module.e_score_correction_bias)
        elif isinstance(module, GlmLoopDampGate):
            init.zeros_(module.weight)
            init.constant_(module.bias, -math.log(module.loop_cycles - 1))
        elif isinstance(module, GlmLoopExperts):
            init.normal_(module.gate_up_proj, mean=0.0, std=self.config.get_text_config().initializer_range)
            init.normal_(module.down_proj, mean=0.0, std=self.config.get_text_config().initializer_range)


@auto_docstring(custom_intro="The GLM-5.4 text backbone returns hidden states after the final loop and coda.")
class GlmLoopTextModel(GlmMoeDsaModel, GlmLoopPreTrainedModel):
    config: GlmLoopTextConfig

    def __init__(self, config: GlmLoopTextConfig):
        super().__init__(config)
        self.effective_num_hidden_layers = config.effective_num_hidden_layers
        self.loop_damp_gates = nn.ModuleList(GlmLoopDampGate(config) for _ in range(config.loop_cycles))
        self.post_init()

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

        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)

        loop_start = self.config.loop_prelude_layers
        loop_end = loop_start + self.config.loop_layers
        num_loop_layers = loop_end - loop_start
        if cache is not None and len(cache.layers) == self.config.num_hidden_layers:
            # Keep physical layer indices for the first pass and append independent caches for later passes.
            loop_cache_layers = cache.layers[loop_start:loop_end]
            cache.layers += [copy.deepcopy(layer) for layer in loop_cache_layers * (self.config.loop_cycles - 1)]

        if position_ids is None:
            past_seen_tokens = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.view(1, 1, -1).expand(4, inputs_embeds.shape[0], -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(4, -1, -1)

        # Only the text row in [text, T, H, W] describes packed sequence boundaries.
        if position_ids.shape[0] == 4:
            text_position_ids = position_ids[0]
            position_ids = position_ids[1:]
        else:
            text_position_ids = None

        if not isinstance(causal_mask_mapping := attention_mask, dict):
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache": cache,
            }
            cu_seq_lens_q = kwargs.get("cu_seq_lens_q")
            if (
                cu_seq_lens_q is None
                and cache is None
                and attention_mask is None
                and text_position_ids is not None
                and inputs_embeds.shape[0] == 1
            ):
                # The indexer encodes packed boundaries as jumps in cumulative token counts.
                cu_seq_lens_q = prepare_fa_kwargs_from_position_ids(text_position_ids)[0][0]

            causal_mask_mapping = {
                "indexed_attention": create_compression_mask(**mask_kwargs, cu_seq_lens_q=cu_seq_lens_q),
                "sliding_attention": create_sliding_window_causal_mask(
                    **mask_kwargs, position_ids=text_position_ids, allow_is_causal_skip=False
                ),
            }

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        topk_indices = None
        for decoder_layer in self.layers[:loop_start]:
            hidden_states, topk_indices, _ = decoder_layer(
                hidden_states,
                attention_mask=causal_mask_mapping["indexed_attention"],
                position_embeddings=position_embeddings,
                position_ids=text_position_ids,
                cache=cache,
                prev_topk_indices=topk_indices,
                **kwargs,
            )

        # Keep the first pass's indices and compressed KV even when training without a cache.
        first_loop_topk = []
        first_loop_kv = []
        for loop_idx in range(self.config.loop_cycles):
            previous_hidden_states = hidden_states
            gate_input = F.rms_norm(previous_hidden_states, (previous_hidden_states.shape[-1],))
            beta = torch.sigmoid(self.loop_damp_gates[loop_idx](gate_input))

            cache_offset = 0
            if loop_idx > 0:
                cache_offset = self.config.num_hidden_layers + (loop_idx - 1) * num_loop_layers - loop_start

            for loop_layer_idx, decoder_layer in enumerate(self.layers[loop_start:loop_end]):
                hidden_states, current_topk, key_values = decoder_layer(
                    hidden_states,
                    attention_mask=causal_mask_mapping["indexed_attention"],
                    position_embeddings=position_embeddings,
                    position_ids=text_position_ids,
                    cache=cache,
                    prev_topk_indices=topk_indices if loop_idx == 0 else first_loop_topk[loop_layer_idx],
                    cache_offset=cache_offset,
                    loop_prefix_key_values=None if loop_idx == 0 else first_loop_kv[loop_layer_idx],
                    loop_window_mask=causal_mask_mapping["sliding_attention"],
                    **kwargs,
                )
                if loop_idx == 0:
                    topk_indices = current_topk
                    first_loop_topk.append(current_topk)
                    first_loop_kv.append(key_values)

            previous_hidden_states = previous_hidden_states.to(hidden_states.device)
            hidden_states = previous_hidden_states + beta.to(hidden_states.device) * (
                hidden_states - previous_hidden_states
            )

        # The coda resumes the first pass's index-sharing chain.
        for decoder_layer in self.layers[loop_end:]:
            hidden_states, topk_indices, _ = decoder_layer(
                hidden_states,
                attention_mask=causal_mask_mapping["indexed_attention"],
                position_embeddings=position_embeddings,
                position_ids=text_position_ids,
                cache=cache,
                prev_topk_indices=topk_indices,
                **kwargs,
            )

        hidden_states = self.norm(hidden_states)
        return MoeModelOutputWithPast(last_hidden_state=hidden_states, cache=cache)


@auto_docstring(custom_intro="The GLM-5.4 text decoder with a language modeling head.")
class GlmLoopForCausalLM(GlmMoeDsaForCausalLM, GlmLoopPreTrainedModel):
    config: GlmLoopTextConfig

    def __init__(self, config: GlmLoopTextConfig):
        super().__init__(config)
        self.model = GlmLoopTextModel(config)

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


class GlmLoopVisionMlp(GlmOcrVisionMlp):
    def __init__(self, config: GlmLoopVisionConfig, bias: bool = True):
        super().__init__(config, bias=bias)
        self.swiglu_limit = config.swiglu_limit

    def forward(self, hidden_state):
        gate = self.gate_proj(hidden_state)
        up = self.up_proj(hidden_state)
        # The GLM-5.4 vision checkpoint omits swiglu_limit and leaves these projections unclipped.
        if self.swiglu_limit is not None and self.swiglu_limit > 0:
            gate = gate.clamp(max=self.swiglu_limit)
            up = up.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
        return self.down_proj(self.act_fn(gate) * up)


class GlmLoopVisionAttention(GlmOcrVisionAttention):
    pass


class GlmLoopVisionBlock(GlmOcrVisionBlock):
    pass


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
        self.post_projection_norm = nn.LayerNorm(dim, eps=norm_eps)

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        hidden_state = self.act1(self.post_projection_norm(self.proj(hidden_state)))
        gate = self.gate_proj(hidden_state)
        up = self.up_proj(hidden_state)
        if self.swiglu_limit is not None and self.swiglu_limit > 0:
            gate = gate.clamp(max=self.swiglu_limit)
            up = up.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
        return self.down_proj(self.act_fn(gate) * up)


@auto_docstring
class GlmLoopVisionPreTrainedModel(Glm4vPreTrainedModel):
    config: GlmLoopVisionConfig
    base_model_prefix = "visual"
    input_modalities = ("image", "video")
    _no_split_modules = ["GlmLoopVisionBlock", "GlmLoopVisionPatchMerger"]
    _can_record_outputs = {
        "hidden_states": GlmLoopVisionBlock,
        "attentions": GlmLoopVisionAttention,
    }


@auto_docstring(custom_intro="The GLM-5.4 vision encoder extracts features from images and videos.")
class GlmLoopVisionModel(GlmOcrVisionModel, GlmLoopVisionPreTrainedModel):
    input_modalities = AttributeError()
    _no_split_modules = AttributeError()
    _can_record_outputs = AttributeError()

    def __init__(self, config: GlmLoopVisionConfig) -> None:
        super().__init__(config)
        self.merger = GlmLoopVisionPatchMerger(
            dim=config.out_hidden_size,
            context_dim=config.projection_intermediate_size,
            hidden_act=config.hidden_act,
            swiglu_limit=config.swiglu_limit,
            norm_eps=config.rms_norm_eps,
        )


@auto_docstring(custom_intro="The GLM-5.4 multimodal backbone returns hidden states without a language modeling head.")
class GlmLoopModel(Glm4vMoeModel, GlmLoopPreTrainedModel):
    input_modalities = ("image", "video", "text")
    _no_split_modules = AttributeError()


@auto_docstring(custom_intro="GLM-5.4 with a language modeling head for generation from text, images, and videos.")
class GlmLoopForConditionalGeneration(Glm4vMoeForConditionalGeneration, GlmLoopPreTrainedModel):
    input_modalities = ("image", "video", "text")

    def __init__(self, config: GlmLoopConfig):
        super().__init__(config)
        self.num_experts = config.text_config.n_routed_experts

    def forward(self, **super_kwargs):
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
        return super().forward(**super_kwargs)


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
