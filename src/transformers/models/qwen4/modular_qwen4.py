# Copyright 2026 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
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
"""PyTorch Qwen4 model."""

import torch
from huggingface_hub.dataclasses import strict

from ... import initialization as init
from ...cache_utils import Cache, DynamicCache
from ...modeling_layers import GradientCheckpointingLayer
from ...modeling_outputs import BaseModelOutputWithPast
from ...modeling_utils import PreTrainedModel
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring
from ..qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5ForConditionalGeneration, Qwen3_5Model
from ..qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig, Qwen4ExpTextConfig, Qwen4ExpVisionConfig
from ..qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpPreTrainedModel,
    Qwen4ExpTextAttention,
    Qwen4ExpTextDecoderLayer,
    Qwen4ExpTextGatedDeltaNet,
    Qwen4ExpTextGatedResidual,
    Qwen4ExpTextMLP,
    Qwen4ExpTextModel,
    Qwen4ExpTextRMSNorm,
    Qwen4ExpVisionModel,
)


@auto_docstring(checkpoint="Qwen/Qwen4")
@strict
class Qwen4TextConfig(Qwen4ExpTextConfig):
    r"""
    linear_conv_kernel_dim (`int`, *optional*, defaults to 4):
        Kernel size of the convolution used in linear attention layers.
    linear_key_head_dim (`int`, *optional*, defaults to 128):
        Dimension of each key head in linear attention.
    linear_value_head_dim (`int`, *optional*, defaults to 128):
        Dimension of each value head in linear attention.
    linear_num_key_heads (`int`, *optional*, defaults to 16):
        Number of key heads used in linear attention layers.
    linear_num_value_heads (`int`, *optional*, defaults to 32):
        Number of value heads used in linear attention layers.
    hc_count (`int`, *optional*, defaults to 4):
        Number of residual streams used by the hyper-connections.
    hc_lowrank (`int`, *optional*, defaults to 320):
        Rank of the learned hyper-connection input mixer.
    indexer_n_heads (`int`, *optional*, defaults to 16):
        Number of query heads used by the QSA token indexer.
    indexer_kv_heads (`int`, *optional*, defaults to 1):
        Number of indexer key heads.
    indexer_head_dim (`int`, *optional*, defaults to 256):
        Dimension of each QSA indexer query and key head.
    indexer_budget (`int`, *optional*, defaults to 2048):
        Maximum number of tokens selected from complete compressed blocks for each query.
    indexer_compress_ratio (`int`, *optional*, defaults to 4):
        Number of consecutive token keys averaged into one QSA index block.
    output_gate_type (`str`, *optional*):
        Activation used by the output gate of linear attention. If unset, `hidden_act` is used.
    """

    model_type = "qwen4_text"
    base_model_tp_plan = {
        "layers.*.mlp.gate_proj": "colwise",
        "layers.*.mlp.up_proj": "colwise",
        "layers.*.mlp.down_proj": "rowwise",
        "layers.*.linear_attn.in_proj_qkv": "colwise_gather_output",
        "layers.*.linear_attn.in_proj_z": "colwise_gather_output",
        "layers.*.linear_attn.in_proj_b": "colwise_gather_output",
        "layers.*.linear_attn.in_proj_a": "colwise_gather_output",
        "layers.*.linear_attn.out_proj": "colwise_gather_output",
        "layers.*.self_attn.indexer.index_qk_proj": "colwise_gather_output",
        "layers.*.attn_hyper_connection.input_mix_weight_down": "rowwise_split_input",
        "layers.*.mlp_hyper_connection.input_mix_weight_down": "rowwise_split_input",
        "hyper_connection_mixer.input_mix_weight_down": "rowwise_split_input",
    }
    base_model_ep_plan = None

    intermediate_size: int = 12288
    indexer_n_heads: int = 16
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 256
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4

    moe_intermediate_size = AttributeError()
    shared_expert_intermediate_size = AttributeError()
    num_experts_per_tok = AttributeError()
    num_experts = AttributeError()
    norm_topk_prob = AttributeError()
    output_router_logits = AttributeError()
    router_aux_loss_coef = AttributeError()
    ple_layer_ids = AttributeError()
    ple_embed_dim = AttributeError()
    ple_conv_kernel_size = AttributeError()
    ngram_size = AttributeError()
    heads_per_ngram = AttributeError()
    ngram_vocab_size_base = AttributeError()
    make_ngram_vocab_size_divisible_by = AttributeError()
    seed = AttributeError()
    split_ngram_parts = AttributeError()

    def __post_init__(self, **kwargs):
        if self.layer_types is not None:
            kwargs.pop("full_attention_interval", None)
        super().__post_init__(**kwargs)
        del self.ple_layer_ids
        del self.ple_embed_dim
        del self.number_of_conv_states

    def validate_architecture(self) -> None:
        self._validate_layer_types_and_residual_config()
        self._validate_qsa_config()
        if self.intermediate_size <= 0:
            raise ValueError(f"intermediate_size must be > 0, got {self.intermediate_size}.")


@auto_docstring(checkpoint="Qwen/Qwen4")
@strict
class Qwen4VisionConfig(Qwen4ExpVisionConfig):
    model_type = "qwen4_vision"
    out_hidden_size: int = 2048


@auto_docstring(checkpoint="Qwen/Qwen4")
@strict
class Qwen4Config(Qwen4ExpConfig):
    model_type = "qwen4"


class Qwen4TextMLP(Qwen4ExpTextMLP):
    pass


class Qwen4TextAttention(Qwen4ExpTextAttention):
    pass


class Qwen4TextGatedDeltaNet(Qwen4ExpTextGatedDeltaNet):
    pass


class Qwen4TextGatedResidual(Qwen4ExpTextGatedResidual):
    pass


class Qwen4TextRMSNorm(Qwen4ExpTextRMSNorm):
    pass


class Qwen4TextDecoderLayer(Qwen4ExpTextDecoderLayer):
    def __init__(self, config: Qwen4TextConfig, layer_idx: int):
        GradientCheckpointingLayer.__init__(self)
        self.layer_type = config.layer_types[layer_idx]
        if self.layer_type == "linear_attention":
            self.linear_attn = Qwen4TextGatedDeltaNet(config, layer_idx)
        else:
            self.self_attn = Qwen4TextAttention(config, layer_idx)
        self.mlp = Qwen4TextMLP(config, config.intermediate_size)
        self.attn_hyper_connection = Qwen4TextGatedResidual(config)
        self.mlp_hyper_connection = Qwen4TextGatedResidual(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        conv_mask: torch.Tensor | None = None,
        cache: Cache | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        return self._forward_attention_and_mlp(
            hidden_states, position_embeddings, attention_mask, conv_mask, cache, **kwargs
        )


class Qwen4PreTrainedModel(Qwen4ExpPreTrainedModel):
    config: Qwen4Config
    _no_placement_params = AttributeError()

    def _init_weights(self, module):
        PreTrainedModel._init_weights(self, module)
        if isinstance(module, Qwen4TextGatedDeltaNet):
            init.ones_(module.dt_bias)
            init.copy_(
                module.A_log,
                torch.empty(module.num_v_heads, device=module.A_log.device).uniform_(0.01, 16).log_(),
            )
        elif isinstance(module, Qwen4TextRMSNorm):
            init.zeros_(module.weight)


class Qwen4TextModel(Qwen4ExpTextModel):
    config: Qwen4TextConfig
    _can_record_outputs = {"attentions": Qwen4TextAttention, "hidden_states": Qwen4TextDecoderLayer}

    def reverse_embedding(self, inputs_embeds):
        raise AttributeError("Qwen4 does not reverse token embeddings.")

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
        """Run the text decoder with token IDs or input embeddings."""
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)

        position_ids, causal_mask_mapping = self._prepare_position_ids_and_masks(
            inputs_embeds, position_ids, attention_mask, cache
        )
        position_embeddings = self.rotary_emb(inputs_embeds, position_ids)
        hidden_states = self._decode(inputs_embeds, position_embeddings, causal_mask_mapping, cache, **kwargs)
        return BaseModelOutputWithPast(last_hidden_state=hidden_states, cache=cache)


class Qwen4VisionModel(Qwen4ExpVisionModel):
    config: Qwen4VisionConfig


class Qwen4Model(Qwen3_5Model):
    config: Qwen4Config
    _no_split_modules = ["Qwen4TextDecoderLayer", "Qwen4VisionBlock"]


class Qwen4ForCausalLM(Qwen3_5ForCausalLM):
    config: Qwen4TextConfig

    def forward(self, **super_kwargs):
        r"""
        Example:

        ```python
        >>> from transformers import AutoTokenizer, Qwen4ForCausalLM

        >>> checkpoint = "Qwen/Qwen4"
        >>> tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        >>> model = Qwen4ForCausalLM.from_pretrained(checkpoint, device_map="auto")
        >>> inputs = tokenizer("Hello", return_tensors="pt").to(model.device)
        >>> logits = model(**inputs).logits
        ```
        """
        return super().forward(**super_kwargs)


@auto_docstring
class Qwen4ForConditionalGeneration(Qwen3_5ForConditionalGeneration):
    config: Qwen4Config

    def forward(self, **super_kwargs):
        r"""
        Example:

        ```python
        >>> from PIL import Image
        >>> from transformers import AutoProcessor, Qwen4ForConditionalGeneration

        >>> checkpoint = "Qwen/Qwen4"
        >>> processor = AutoProcessor.from_pretrained(checkpoint)
        >>> model = Qwen4ForConditionalGeneration.from_pretrained(checkpoint, device_map="auto")
        >>> image = Image.new("RGB", (224, 224), "red")
        >>> content = [{"type": "image", "image": image}, {"type": "text", "text": "What color is the image?"}]
        >>> inputs = processor.apply_chat_template(
        ...     [{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True,
        ...     return_dict=True, return_tensors="pt",
        ... ).to(model.device)
        >>> logits = model(**inputs).logits
        ```
        """
        return super().forward(**super_kwargs)


__all__ = [
    "Qwen4Config",
    "Qwen4TextConfig",
    "Qwen4VisionConfig",
    "Qwen4VisionModel",
    "Qwen4TextModel",
    "Qwen4Model",
    "Qwen4ForCausalLM",
    "Qwen4ForConditionalGeneration",
    "Qwen4PreTrainedModel",
]
