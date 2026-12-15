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

import torch
import torch.nn.functional as F
from torch import nn

from ...cache_utils import Cache, DynamicCache
from ...masking_utils import create_masks_for_generate
from ...modeling_layers import GradientCheckpointingLayer
from ...modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from ...processing_utils import Unpack
from ...utils import TransformersKwargs
from ..llama.modeling_llama import LlamaForCausalLM, LlamaModel, LlamaPreTrainedModel, LlamaRMSNorm
from ..mistral.modeling_mistral import MistralAttention, MistralMLP
from .configuration_based import BasedConfig


class BasedRMSNorm(LlamaRMSNorm):
    pass


class BasedMLP(MistralMLP):
    pass


class BasedAttention(MistralAttention):
    pass


class BasedConv(nn.Module):
    def __init__(self, config: BasedConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.kernel_size = config.conv_kernel_size
        channels = config.conv_hidden_size
        self.in_proj = nn.Linear(config.hidden_size, 2 * channels)
        self.conv = nn.Conv1d(channels, channels, self.kernel_size, groups=channels, bias=False)
        self.out_proj = nn.Linear(channels, config.hidden_size)

    def forward(self, hidden_states, attention_mask=None, cache=None):
        x, gate = self.in_proj(hidden_states).chunk(2, dim=-1)
        if attention_mask is not None:
            x = x * attention_mask.unsqueeze(-1).to(x.dtype)
        x = x.transpose(1, 2)
        if cache is not None:
            x = cache.update_conv_state(x, self.layer_idx, conv_kernel_size=self.kernel_size)
        # Include the cached left context, or pad the first chunk with zeros.
        x = F.pad(x, (gate.shape[1] + self.kernel_size - 1 - x.shape[-1], 0))
        return self.out_proj(F.silu(self.conv(x).transpose(1, 2)) * gate)


class BasedLinearAttention(nn.Module):
    """Causal linear attention with a second-order Taylor feature map."""

    def __init__(self, config: BasedConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = config.num_attention_heads
        self.feature_dim = config.feature_dim
        self.head_dim = config.hidden_size // self.num_heads
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.feature_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_heads * self.feature_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)

    def feature_map(self, x):
        # The dot product of two expanded vectors is 1 + s + s²/2, where s = q @ k.T / sqrt(d).
        x = x.float() * self.feature_dim**-0.25
        quadratic = (x.unsqueeze(-1) * x.unsqueeze(-2)).flatten(-2)
        return torch.cat((torch.ones_like(x[..., :1]), x, quadratic * (0.5**0.5)), dim=-1)

    def forward(self, hidden_states, attention_mask=None, cache=None):
        batch_size, seq_len, _ = hidden_states.shape
        shape = (batch_size, seq_len, self.num_heads, -1)
        query = self.feature_map(self.q_proj(hidden_states).view(shape).transpose(1, 2))
        key = self.feature_map(self.k_proj(hidden_states).view(shape).transpose(1, 2))
        value = self.v_proj(hidden_states).view(shape).transpose(1, 2).float()
        if attention_mask is not None:
            key = key * attention_mask[:, None, :, None]

        # The two sufficient statistics are the running key sum and the sum of key/value outer products.
        key_sum = key.cumsum(dim=-2)
        state = None
        if cache is not None:
            state = cache.get_recurrent_state(self.layer_idx)
            previous_sum = cache.get_conv_state(self.layer_idx)
            if previous_sum is not None:
                key_sum = key_sum + previous_sum[..., -1:].transpose(-1, -2)
            # Use the one-token history for the normalizer, keeping the cache length in sync.
            cache.update_conv_state(key_sum.transpose(-1, -2), self.layer_idx, conv_kernel_size=1)

        # Compute local products in parallel and carry only a fixed-size state across chunks.
        # Assisted decoding may roll back the final draft tokens, so retain their prefix states.
        keep = cache.get_recurrent_states_to_keep(self.layer_idx) if cache is not None else 0
        outputs = []
        for start in range(0, seq_len, 128):
            end = start + 128
            q, k, v = query[:, :, start:end], key[:, :, start:end], value[:, :, start:end]
            numerator = (q @ k.transpose(-1, -2)).tril() @ v
            if state is not None:
                numerator = numerator + q @ state
            outputs.append(numerator)
            if cache is not None or end < seq_len:
                update = k.transpose(-1, -2) @ v
                state = update if state is None else state + update

        if cache is not None:
            history = [state]
            for idx in range(1, min(keep + 1, seq_len)):
                delta = key[:, :, -idx, :, None] * value[:, :, -idx, None, :]
                history.append(history[-1] - delta)
            cache.update_recurrent_state(history[::-1], self.layer_idx)
        denominator = (query * key_sum).sum(dim=-1, keepdim=True)
        output = torch.cat(outputs, dim=2) / denominator.clamp_min(1e-12)
        output = output.transpose(1, 2).reshape(batch_size, seq_len, -1)
        return self.o_proj(output.to(hidden_states.dtype))


class BasedDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: BasedConfig, layer_idx: int):
        super().__init__()
        self.layer_type = config.layer_types[layer_idx]
        if self.layer_type == "sliding_attention":
            self.self_attn = BasedAttention(config, layer_idx)
        elif self.layer_type == "linear_attention":
            self.linear_attn = BasedLinearAttention(config, layer_idx)
        else:
            self.conv = BasedConv(config, layer_idx)
        self.mlp = BasedMLP(config)
        self.input_layernorm = BasedRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = BasedRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        cache: Cache | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        if self.layer_type == "sliding_attention":
            hidden_states, _ = self.self_attn(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                cache=cache,
                **kwargs,
            )
        elif self.layer_type == "linear_attention":
            hidden_states = self.linear_attn(hidden_states, attention_mask=attention_mask, cache=cache)
        else:
            hidden_states = self.conv(hidden_states, attention_mask=attention_mask, cache=cache)
        hidden_states = residual + hidden_states
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))


class BasedPreTrainedModel(LlamaPreTrainedModel):
    pass


class BasedModel(LlamaModel):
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
        if not isinstance(attention_mask, dict):
            attention_mask = create_masks_for_generate(
                config=self.config,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                cache=cache,
                position_ids=position_ids,
            )

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids=position_ids)
        for decoder_layer in self.layers:
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=attention_mask[decoder_layer.layer_type],
                position_embeddings=position_embeddings,
                position_ids=position_ids,
                cache=cache,
                **kwargs,
            )
        return BaseModelOutputWithPast(last_hidden_state=self.norm(hidden_states), cache=cache)


class BasedForCausalLM(LlamaForCausalLM):
    _tp_plan = AttributeError()

    def forward(self, **super_kwargs: Unpack[TransformersKwargs]) -> CausalLMOutputWithPast:
        r"""
        Example:

        ```python
        >>> from transformers import AutoTokenizer, BasedForCausalLM

        >>> # Convert the original weights first, as described in the BASED guide.
        >>> model = BasedForCausalLM.from_pretrained("./based-360m")
        >>> tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")
        >>> inputs = tokenizer("If I take one more step", return_tensors="pt")
        >>> output = model.generate(**inputs, max_new_tokens=12)
        >>> print(tokenizer.decode(output[0]))
        ```
        """
        return super().forward(**super_kwargs)


__all__ = ["BasedForCausalLM", "BasedModel", "BasedPreTrainedModel"]
