# Copyright 2026 Microsoft and the HuggingFace Inc. team. All rights reserved.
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
"""PyTorch AionInstruct model."""

import torch
from huggingface_hub.dataclasses import strict

from ...cache_utils import Cache, DynamicCache
from ...configuration_utils import PreTrainedConfig
from ...masking_utils import create_causal_mask, create_sliding_window_causal_mask
from ...modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring, logging
from ..gemma3.modeling_gemma3 import Gemma3RotaryEmbedding
from ..olmo3.modeling_olmo3 import Olmo3PreTrainedModel
from ..qwen3.configuration_qwen3 import Qwen3Config
from ..qwen3.modeling_qwen3 import (
    Qwen3Attention,
    Qwen3DecoderLayer,
    Qwen3ForCausalLM,
    Qwen3MLP,
    Qwen3Model,
    Qwen3RMSNorm,
)


logger = logging.get_logger(__name__)

ATTENTION_LAYER_TYPES = ("full_attention", "sliding_attention")


@auto_docstring(checkpoint="microsoft/Aion-1.0-Instruct-2.3B")
@strict
class AionInstructConfig(Qwen3Config):
    r"""
    rope_parameters (`RopeParameters` or `dict`, *optional*):
        Rotary position embedding parameters for each attention type: a dictionary whose keys are the layer types in
        `layer_types` and whose values are [`~modeling_rope_utils.RopeParameters`] dictionaries. A single, un-nested
        dictionary applies to every layer type, and a layer type without parameters uses un-scaled RoPE. Defaults to
        YaRN (factor 16 over an original context of 2048 positions) for full-attention layers and un-scaled RoPE for
        sliding-window layers, both with `rope_theta=32000`.
    layer_types (`list[str]`, *optional*):
        Attention type of each layer, `"full_attention"` or `"sliding_attention"`. Defaults to the layout of
        [microsoft/Aion-1.0-Instruct-2.3B](https://huggingface.co/microsoft/Aion-1.0-Instruct-2.3B) (full attention
        in layers 2, 3, 4, 9, 13, 15 and 16, sliding-window attention in the others) when `num_hidden_layers` is 28 and
        `sliding_window` is set, and to full attention in every layer otherwise.

    ```python
    >>> from transformers import AionInstructConfig, AionInstructModel

    >>> # Initializing an AionInstruct configuration
    >>> configuration = AionInstructConfig()

    >>> # Initializing a model (with random weights) from the configuration
    >>> model = AionInstructModel(configuration)

    >>> # Accessing the model configuration
    >>> configuration = model.config
    ```"""

    model_type = "aion_instruct"
    default_theta = 32_000.0

    vocab_size: int = 200029
    hidden_size: int = 2048
    intermediate_size: int = 8192
    num_hidden_layers: int = 28
    num_attention_heads: int = 24
    num_key_value_heads: int | None = 8
    tie_word_embeddings: bool = True
    sliding_window: int | None = 2048
    pad_token_id: int | None = 199999
    bos_token_id: int | None = 199999
    eos_token_id: int | list[int] | None = 200020

    use_sliding_window = AttributeError()
    max_window_layers = AttributeError()

    def __post_init__(self, **kwargs):
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.layer_types is None:
            if self.num_hidden_layers == 28 and self.sliding_window is not None:
                # The full-attention layers of the released checkpoint follow no pattern that extends to other depths
                self.layer_types = [
                    "full_attention" if layer_idx in (2, 3, 4, 9, 13, 15, 16) else "sliding_attention"
                    for layer_idx in range(self.num_hidden_layers)
                ]
            else:
                self.layer_types = ["full_attention"] * self.num_hidden_layers
        PreTrainedConfig.__post_init__(self, **kwargs)

    def convert_rope_params_to_dict(self, **kwargs):
        rope_scaling = kwargs.pop("rope_scaling", None)
        rope_theta = kwargs.pop("rope_theta", self.default_theta)
        rope_parameters = rope_scaling or self.rope_parameters
        if rope_parameters is None:
            rope_parameters = {
                "full_attention": {
                    "rope_type": "yarn",
                    "factor": 16.0,
                    "original_max_position_embeddings": 2048,
                    "beta_fast": 32.0,
                    "beta_slow": 1.0,
                },
                "sliding_attention": {"rope_type": "default"},
            }
        elif set(rope_parameters).isdisjoint(ATTENTION_LAYER_TYPES):
            rope_parameters = dict.fromkeys(ATTENTION_LAYER_TYPES, rope_parameters)

        # Per-layer-type parameters are recognized by their keys, so exactly the layer types in use are kept
        self.rope_parameters = {}
        for layer_type in sorted(set(self.layer_types)):
            layer_rope_parameters = dict(rope_parameters.get(layer_type) or {"rope_type": "default"})
            layer_rope_parameters.setdefault("rope_theta", rope_theta)
            self.rope_parameters[layer_type] = layer_rope_parameters
        self.standardize_rope_params()
        return kwargs

    def validate_architecture(self):
        """Part of `@strict`-powered validation. Validates the architecture of the config."""
        PreTrainedConfig.validate_architecture(self)
        if "sliding_attention" in self.layer_types and self.sliding_window is None:
            raise ValueError("`sliding_window` must be set when `layer_types` contains sliding-attention layers.")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"`num_attention_heads` ({self.num_attention_heads}) must be a multiple of `num_key_value_heads` "
                f"({self.num_key_value_heads})."
            )

    def validate_layer_type(self):
        """Part of `@strict`-powered validation. Restricts `layer_types` to `ATTENTION_LAYER_TYPES`."""
        PreTrainedConfig.validate_layer_type(self)
        if unsupported := set(self.layer_types) - set(ATTENTION_LAYER_TYPES):
            raise ValueError(f"`layer_types` entries must be in {ATTENTION_LAYER_TYPES}, got {sorted(unsupported)}.")


class AionInstructRMSNorm(Qwen3RMSNorm):
    pass


class AionInstructMLP(Qwen3MLP):
    pass


class AionInstructRotaryEmbedding(Gemma3RotaryEmbedding):
    def __init__(self, config: AionInstructConfig):
        super().__init__(config)

    @staticmethod
    def compute_default_rope_parameters(
        config: AionInstructConfig, layer_type: str | None = None, **kwargs
    ) -> tuple[torch.Tensor, float]:
        return super().compute_default_rope_parameters(config, layer_type)


class AionInstructAttention(Qwen3Attention):
    pass


class AionInstructDecoderLayer(Qwen3DecoderLayer):
    pass


class AionInstructPreTrainedModel(Olmo3PreTrainedModel):
    pass


class AionInstructModel(Qwen3Model):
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
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)

        if position_ids is None:
            past_seen_tokens = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)

        # It may already have been prepared by e.g. `generate`
        if not isinstance(causal_mask_mapping := attention_mask, dict):
            # Prepare mask arguments
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache": cache,
                "position_ids": position_ids,
            }
            # Create the masks
            causal_mask_mapping = {
                "full_attention": create_causal_mask(**mask_kwargs),
            }
            if self.has_sliding_layers:
                causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)

        hidden_states = inputs_embeds
        # Each attention type has its own RoPE parameters
        position_embeddings = {
            layer_type: self.rotary_emb(hidden_states, position_ids, layer_type)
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


class AionInstructForCausalLM(Qwen3ForCausalLM):
    def forward(
        self,
        **super_kwargs: Unpack[TransformersKwargs],
    ) -> CausalLMOutputWithPast:
        r"""
        Example:

        ```python
        >>> from transformers import AutoTokenizer, AionInstructForCausalLM

        >>> model = AionInstructForCausalLM.from_pretrained("microsoft/Aion-1.0-Instruct-2.3B")
        >>> tokenizer = AutoTokenizer.from_pretrained("microsoft/Aion-1.0-Instruct-2.3B")

        >>> messages = [{"role": "user", "content": "What is the largest planet in the solar system? Answer in one word."}]
        >>> inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")

        >>> # Generate
        >>> outputs = model.generate(**inputs, max_new_tokens=16)
        >>> tokenizer.decode(outputs[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        "Jupiter"
        ```"""
        return super().forward(**super_kwargs)


__all__ = [
    "AionInstructConfig",
    "AionInstructForCausalLM",
    "AionInstructModel",
    "AionInstructPreTrainedModel",
]
