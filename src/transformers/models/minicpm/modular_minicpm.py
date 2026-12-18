# Copyright 2026 The OpenBMB Team and the HuggingFace Inc. team. All rights reserved.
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

from huggingface_hub.dataclasses import strict

from ...utils import auto_docstring
from ...utils.generic import no_inherit_decorator
from ..llama.configuration_llama import LlamaConfig
from ..llama.modeling_llama import LlamaAttention
from ..minicpm3.modeling_minicpm3 import (
    MiniCPM3DecoderLayer,
    MiniCPM3ForCausalLM,
    MiniCPM3ForSequenceClassification,
    MiniCPM3Model,
    MiniCPM3PreTrainedModel,
)
from ..olmo.modeling_olmo import OlmoRotaryEmbedding, apply_rotary_pos_emb  # noqa: F401


@auto_docstring(checkpoint="openbmb/MiniCPM4-8B")
@strict
class MiniCPMConfig(LlamaConfig):
    r"""
    scale_emb (`int` or `float`, *optional*, defaults to 12):
        Multiplier applied to input embeddings.
    scale_depth (`int` or `float`, *optional*, defaults to 1.4):
        Multiplier for residual connections; the effective scaling is `scale_depth / sqrt(num_hidden_layers)`.
        If `None`, defaults to `sqrt(num_hidden_layers)` (no-op scaling).
    dim_model_base (`int`, *optional*, defaults to 256):
        Base model dimension used to scale logits before the language model head. If `None`,
        defaults to `hidden_size` (no-op scaling).

    Example:

    ```python
    >>> from transformers import MiniCPMConfig, MiniCPMModel

    >>> configuration = MiniCPMConfig()
    >>> model = MiniCPMModel(configuration)
    >>> configuration = model.config
    ```
    """

    model_type = "minicpm"

    vocab_size: int = 73448
    intermediate_size: int = 16384
    num_key_value_heads: int | None = 2
    max_position_embeddings: int = 32768
    initializer_range: float = 0.1
    # config-defaults-check: skip(backward-compat) The 0.5B checkpoint relies on the tied embeddings default.
    tie_word_embeddings: bool = True
    scale_emb: int | float = 12
    scale_depth: int | float | None = 1.4
    dim_model_base: int | None = 256

    def __post_init__(self, **kwargs):
        if kwargs.get("adapt_mean_pooling"):
            raise ValueError("MiniCPM embedding checkpoints use custom pooling and require `trust_remote_code=True`.")
        if self.scale_depth is None:
            self.scale_depth = math.sqrt(self.num_hidden_layers)
        if self.dim_model_base is None:
            self.dim_model_base = self.hidden_size
        super().__post_init__(**kwargs)
        # Recompute after the parent restores saved attributes so a serialized logits_scaling cannot override this ratio.
        self.logits_scaling = self.hidden_size / self.dim_model_base


class MiniCPMRotaryEmbedding(OlmoRotaryEmbedding):
    pass


@no_inherit_decorator
class MiniCPMAttention(LlamaAttention):
    pass


class MiniCPMDecoderLayer(MiniCPM3DecoderLayer):
    pass


class MiniCPMPreTrainedModel(MiniCPM3PreTrainedModel):
    pass


class MiniCPMModel(MiniCPM3Model):
    pass


class MiniCPMForCausalLM(MiniCPM3ForCausalLM):
    def forward(self, **super_kwargs):
        r"""
        Example:

        ```python
        >>> from transformers import AutoTokenizer, MiniCPMForCausalLM

        >>> model = MiniCPMForCausalLM.from_pretrained("openbmb/MiniCPM4-0.5B")
        >>> tokenizer = AutoTokenizer.from_pretrained("openbmb/MiniCPM4-0.5B")

        >>> prompt = "The capital of France is"
        >>> inputs = tokenizer(prompt, return_tensors="pt")
        >>> generate_ids = model.generate(**inputs, max_new_tokens=10)
        >>> tokenizer.batch_decode(generate_ids, skip_special_tokens=True)[0]
        ```"""
        return super().forward(**super_kwargs)


class MiniCPMForSequenceClassification(MiniCPM3ForSequenceClassification):
    pass


__all__ = [
    "MiniCPMConfig",
    "MiniCPMPreTrainedModel",
    "MiniCPMModel",
    "MiniCPMForCausalLM",
    "MiniCPMForSequenceClassification",
]
