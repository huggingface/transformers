# Copyright 2026 The XHToken team and The HuggingFace Inc. team. All rights reserved.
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
"""PyTorch Spark2_5 model."""

from collections.abc import Callable

import torch
from huggingface_hub.dataclasses import strict
from torch import nn

from ... import initialization as init
from ...cache_utils import Cache, DynamicCache
from ...configuration_utils import PreTrainedConfig
from ...masking_utils import create_causal_mask, create_sliding_window_causal_mask
from ...modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from ...modeling_rope_utils import ROPE_INIT_FUNCTIONS
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring
from ...utils.deprecation import deprecate_kwarg
from ...utils.generic import merge_with_config_defaults
from ...utils.output_capturing import capture_outputs
from ..lfm3.modeling_lfm3 import Lfm3RotaryEmbedding
from ..qwen3.modeling_qwen3 import (
    Qwen3DecoderLayer,
    Qwen3ForCausalLM,
    Qwen3MLP,
    Qwen3Model,
    Qwen3PreTrainedModel,
    Qwen3RMSNorm,
    eager_attention_forward,
    rotate_half,
)


@auto_docstring(checkpoint="XHToken/Spark-X2.6-1.7B")
@strict
class Spark2_5Config(PreTrainedConfig):
    r"""
    headwise_attn_output_gate (`bool`, *optional*, defaults to `True`):
        Whether each attention head's output is scaled by a gate computed from the layer input.
    gate_attn_act_mode (`str`, *optional*, defaults to `"sigmoid"`):
        Activation of the attention output gate, `"sigmoid"` or `"silu"`.
    """

    model_type = "spark2_5"
    _rope_type_labels = ("full_attention", "sliding_attention")
    base_model_tp_plan = {
        "embedding": "embedding_rowwise",
        # fused q/k/v projection: replicate output due to slicing (same as phi3 qkv_proj)
        "layers.*.self_attn.q_k_v_proj": "colwise_gather_output",
        "layers.*.self_attn.g_proj": "colwise",
        "layers.*.self_attn.out_proj": "rowwise",
        "layers.*.mlp.gate_proj": "colwise",
        "layers.*.mlp.up_proj": "colwise",
        "layers.*.mlp.down_proj": "rowwise",
    }
    base_model_pp_plan = {
        "embedding": (["input_ids"], ["inputs_embeds"]),
        "layers": (["hidden_states", "attention_mask"], ["hidden_states"]),
        "norm": (["hidden_states"], ["hidden_states"]),
    }

    vocab_size: int = 131072
    hidden_size: int = 2048
    intermediate_size: int = 6656
    num_hidden_layers: int = 28
    num_attention_heads: int = 8
    num_key_value_heads: int | None = 2
    head_dim: int = 256
    hidden_act: str = "gelu"
    max_position_embeddings: int = 1048576
    initializer_range: float = 0.0221
    rms_norm_eps: float = 1e-6
    use_cache: bool = True
    tie_word_embeddings: bool = True
    rope_parameters: dict | None = None
    attention_bias: bool = False
    attention_dropout: float | int = 0.0
    sliding_window: int | None = 512
    layer_types: list[str] | None = None
    headwise_attn_output_gate: bool = True
    gate_attn_act_mode: str = "sigmoid"
    pad_token_id: int | None = 2
    bos_token_id: int | None = 0
    eos_token_id: int | list[int] | None = 1

    def __post_init__(self, **kwargs):
        if self.rope_parameters is None:
            self.rope_parameters = {
                "sliding_attention": {"rope_type": "default", "rope_theta": 10_000.0, "partial_rotary_factor": 1.0},
                "full_attention": {
                    "rope_type": "default",
                    "rope_theta": 5_000_000.0,
                    "partial_rotary_factor": 0.25,
                },
            }
        if self.layer_types is None:
            self.layer_types = [
                "full_attention" if (i + 1) % 4 == 0 else "sliding_attention" for i in range(self.num_hidden_layers)
            ]
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.gate_attn_act_mode not in ("sigmoid", "silu"):
            raise ValueError(f"Unsupported gate_attn_act_mode: {self.gate_attn_act_mode}")
        super().__post_init__(**kwargs)


class Spark2_5RMSNorm(Qwen3RMSNorm):
    pass


class Spark2_5MLP(Qwen3MLP):
    pass


class Spark2_5RotaryEmbedding(Lfm3RotaryEmbedding):
    @staticmethod
    def compute_default_rope_parameters(config, layer_type=None, **kwargs):
        # diff with lfm3/olmo3: frequency denominator is the rotary dim, honoring partial_rotary_factor
        rope_parameters = config.rope_parameters[layer_type]
        base = rope_parameters["rope_theta"]
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        dim = int(head_dim * rope_parameters.get("partial_rotary_factor", 1.0))
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(dtype=torch.float) / dim))
        return inv_freq, 1.0


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    """Rotates the first rotary_dim dims in fp32; remaining dims pass through unchanged."""
    rotary_dim = cos.shape[-1]
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_rot, q_pass = q[..., :rotary_dim].float(), q[..., rotary_dim:].float()
    k_rot, k_pass = k[..., :rotary_dim].float(), k[..., rotary_dim:].float()
    q_rot = q_rot * cos + rotate_half(q_rot) * sin
    k_rot = k_rot * cos + rotate_half(k_rot) * sin
    q_embed = torch.cat([q_rot, q_pass], dim=-1).to(q.dtype)
    k_embed = torch.cat([k_rot, k_pass], dim=-1).to(k.dtype)
    return q_embed, k_embed


class Spark2_5Attention(nn.Module):
    """GQA attention with fused q/k/v projection and a per-head fp32 output gate."""

    def __init__(self, config: Spark2_5Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        self.head_dim = config.head_dim
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        self.sliding_window = config.sliding_window if self.layer_type == "sliding_attention" else None
        self.q_dim = config.num_attention_heads * self.head_dim
        self.kv_dim = config.num_key_value_heads * self.head_dim
        self.q_k_v_proj = nn.Linear(config.hidden_size, self.q_dim + 2 * self.kv_dim, bias=config.attention_bias)
        self.g_proj = (
            nn.Linear(config.hidden_size, config.num_attention_heads, bias=config.attention_bias)
            if config.headwise_attn_output_gate
            else None
        )
        self.out_proj = nn.Linear(self.q_dim, config.hidden_size, bias=config.attention_bias)
        self.gate_attn_act_mode = config.gate_attn_act_mode

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        cache: Cache | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        qkv = self.q_k_v_proj(hidden_states)
        q, k, v = qkv.split([self.q_dim, self.kv_dim, self.kv_dim], dim=-1)
        query_states = q.view(hidden_shape).transpose(1, 2)
        key_states = k.view(hidden_shape).transpose(1, 2)
        value_states = v.view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if cache is not None:
            key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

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
            sliding_window=self.sliding_window,
            **kwargs,
        )

        if self.g_proj is not None:
            gate = self.g_proj(hidden_states).unsqueeze(-1).float()
            gate = torch.sigmoid(gate) if self.gate_attn_act_mode == "sigmoid" else nn.functional.silu(gate)
            attn_output = attn_output * gate.to(attn_output.dtype)

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.out_proj(attn_output)
        return attn_output, attn_weights


class Spark2_5DecoderLayer(Qwen3DecoderLayer):
    pass


class Spark2_5PreTrainedModel(Qwen3PreTrainedModel):
    def _init_weights(self, module):
        PreTrainedModel._init_weights(self, module)
        if isinstance(module, Spark2_5RotaryEmbedding):
            for layer_type in module.layer_types:
                rope_init_fn = module.compute_default_rope_parameters
                if module.rope_type[layer_type] != "default":
                    rope_init_fn = ROPE_INIT_FUNCTIONS[module.rope_type[layer_type]]
                curr_inv_freq, _ = rope_init_fn(module.config, layer_type=layer_type)
                init.copy_(getattr(module, f"{layer_type}_inv_freq"), curr_inv_freq)
                init.copy_(getattr(module, f"{layer_type}_original_inv_freq"), curr_inv_freq)


class Spark2_5Model(Qwen3Model):
    """Spark2_5 model: per-layer-type RoPE and masks, embedding named `embedding`."""

    def __init__(self, config: Spark2_5Config):
        super().__init__(config)
        del self.embed_tokens
        self.embedding = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.post_init()

    def get_input_embeddings(self):
        return self.embedding

    def set_input_embeddings(self, value):
        self.embedding = value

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
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embedding(input_ids)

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
            causal_mask_mapping = {"full_attention": create_causal_mask(**mask_kwargs)}
            if self.has_sliding_layers:
                causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)

        hidden_states = inputs_embeds
        position_embeddings = {
            layer_type: self.rotary_emb(hidden_states, position_ids=position_ids, layer_type=layer_type)
            for layer_type in self.rotary_emb.layer_types
        }

        for i, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
            layer_type = self.config.layer_types[i]
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask_mapping[layer_type],
                position_embeddings=position_embeddings[layer_type],
                position_ids=position_ids,
                cache=cache,
                use_cache=use_cache,
                **kwargs,
            )

        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            cache=cache if use_cache else None,
        )


class Spark2_5ForCausalLM(Qwen3ForCausalLM):
    _tied_weights_keys = {"lm_head.weight": "model.embedding.weight"}

    def forward(self, **super_kwargs: Unpack[TransformersKwargs]) -> CausalLMOutputWithPast:
        r"""
        Example:

        ```python
        >>> from transformers import AutoTokenizer, Spark2_5ForCausalLM

        >>> model = Spark2_5ForCausalLM.from_pretrained("XHToken/Spark-X2.6-1.7B")
        >>> tokenizer = AutoTokenizer.from_pretrained("XHToken/Spark-X2.6-1.7B")

        >>> inputs = tokenizer("Hello, my name is", return_tensors="pt")
        >>> generate_ids = model.generate(**inputs, max_new_tokens=30)
        >>> tokenizer.batch_decode(generate_ids, skip_special_tokens=True)[0]
        ```"""
        return super().forward(**super_kwargs)


__all__ = ["Spark2_5Config", "Spark2_5ForCausalLM", "Spark2_5Model", "Spark2_5PreTrainedModel"]
