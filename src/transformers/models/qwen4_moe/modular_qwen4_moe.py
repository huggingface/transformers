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
"""PyTorch Qwen4 MoE model."""

from huggingface_hub.dataclasses import strict

from ...utils import auto_docstring
from ..qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig, Qwen4ExpTextConfig, Qwen4ExpVisionConfig
from ..qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpForCausalLM,
    Qwen4ExpForConditionalGeneration,
    Qwen4ExpModel,
    Qwen4ExpPreTrainedModel,
    Qwen4ExpTextModel,
    Qwen4ExpVisionModel,
)


@auto_docstring(checkpoint="Qwen/Qwen4")
@strict
class Qwen4MoeTextConfig(Qwen4ExpTextConfig):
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
    ple_layer_ids (`list[int]`, *optional*):
        One-indexed decoder layer ids that use Per-Layer Embedding (PLE).
    ple_embed_dim (`int`, *optional*):
        Total dimension of the embeddings concatenated from all n-gram heads in each PLE module. Defaults to
        `hidden_size`.
    ple_conv_kernel_size (`int`, *optional*, defaults to 4):
        Kernel size of the dilated depthwise convolution in each PLE module.
    ngram_size (`int`, *optional*, defaults to 3):
        Largest token n-gram represented by PLE.
    heads_per_ngram (`int`, *optional*, defaults to 8):
        Number of independently hashed embedding heads for every n-gram order.
    ngram_vocab_size_base (`int`, *optional*, defaults to 20000000):
        Lower bound used to derive a distinct prime vocabulary size for each hashed n-gram head.
    make_ngram_vocab_size_divisible_by (`int`, *optional*, defaults to 128):
        Divisor used to pad the combined n-gram embedding vocabulary.
    seed (`int`, *optional*, defaults to 1234):
        Seed used to deterministically derive the per-layer n-gram hash multipliers.
    split_ngram_parts (`int`, *optional*, defaults to 512):
        Number of checkpoint shards used for each PLE n-gram embedding table. Loading concatenates the shards into a
        single runtime embedding, while `save_pretrained` restores the configured sharded layout.
    indexer_n_heads (`int`, *optional*):
        Number of query heads used by the QSA token indexer. Setting this enables QSA on full-attention layers.
    indexer_kv_heads (`int`, *optional*):
        Number of indexer key heads. Qwen4-Exp QSA requires one key head.
    indexer_head_dim (`int`, *optional*):
        Dimension of every QSA indexer query and key head.
    indexer_budget (`int`, *optional*):
        Maximum number of tokens selected from complete compressed blocks for each query.
    indexer_chunk_size (`int`, *optional*):
        Number of queries the indexer scores and selects at a time, so its memory grows linearly with the
        sequence. Defaults to all the queries at once.
    indexer_compress_ratio (`int`, *optional*):
        Number of consecutive token keys averaged into one QSA index block.
    output_gate_type (`str`, *optional*):
        Activation used by the output gate of linear attention. If unset, `hidden_act` is used.
    num_mtp_layers (`int`, *optional*):
        Number of multi-token prediction (MTP) layers.
    mtp_layer_types (`list[str]`, *optional*):
        Attention type of each MTP layer. Defaults to `"indexed_attention"`.
    """

    model_type = "qwen4_moe_text"

    indexer_n_heads: int = 4
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 256
    indexer_budget: int = 2048
    indexer_chunk_size: int | None = None
    indexer_compress_ratio: int = 4

    num_mtp_layers: int | None = None
    mtp_layer_types: list[str] | None = None

    def __post_init__(self, **kwargs):
        # BC with the original MTP configuration
        if self.num_mtp_layers is None:
            self.num_mtp_layers = kwargs.get("mtp_num_hidden_layers")

        if self.num_mtp_layers and self.mtp_layer_types is None:
            self.mtp_layer_types = (kwargs.get("mtp") or {}).get(
                "layer_types", ["indexed_attention"] * self.num_mtp_layers
            )

        if self.mtp_layer_types is not None:
            self.mtp_layer_types = [
                "indexed_attention" if layer == "full_attention" else layer for layer in self.mtp_layer_types
            ]

        super().__post_init__(**kwargs)


@auto_docstring(checkpoint="Qwen/Qwen4")
@strict
class Qwen4MoeVisionConfig(Qwen4ExpVisionConfig):
    model_type = "qwen4_moe_vision"
    out_hidden_size: int = 2048


@auto_docstring(checkpoint="Qwen/Qwen4")
@strict
class Qwen4MoeConfig(Qwen4ExpConfig):
    # config-defaults-check: skip(gated) Checkpoint not public

    model_type = "qwen4_moe"


class Qwen4MoePreTrainedModel(Qwen4ExpPreTrainedModel):
    _keys_to_ignore_on_load_unexpected = [r"^mtp\."]


class Qwen4MoeTextModel(Qwen4ExpTextModel):
    pass


class Qwen4MoeVisionModel(Qwen4ExpVisionModel):
    pass


class Qwen4MoeModel(Qwen4ExpModel):
    pass


class Qwen4MoeForCausalLM(Qwen4ExpForCausalLM):
    def forward(self, **super_kwargs):
        r"""
        Example:

        ```python
        >>> from transformers import AutoTokenizer, Qwen4MoeForCausalLM

        >>> checkpoint = "Qwen/Qwen4"
        >>> tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        >>> model = Qwen4MoeForCausalLM.from_pretrained(checkpoint, device_map="auto")
        >>> inputs = tokenizer("Hello", return_tensors="pt").to(model.device)
        >>> logits = model(**inputs).logits
        ```
        """
        return super().forward(**super_kwargs)


class Qwen4MoeForConditionalGeneration(Qwen4ExpForConditionalGeneration):
    def forward(self, **super_kwargs):
        r"""
        Example:

        ```python
        >>> from PIL import Image
        >>> from transformers import AutoProcessor, Qwen4MoeForConditionalGeneration

        >>> checkpoint = "Qwen/Qwen4"
        >>> processor = AutoProcessor.from_pretrained(checkpoint)
        >>> model = Qwen4MoeForConditionalGeneration.from_pretrained(checkpoint, device_map="auto")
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
    "Qwen4MoeConfig",
    "Qwen4MoeTextConfig",
    "Qwen4MoeVisionConfig",
    "Qwen4MoeVisionModel",
    "Qwen4MoeTextModel",
    "Qwen4MoeModel",
    "Qwen4MoeForCausalLM",
    "Qwen4MoeForConditionalGeneration",
    "Qwen4MoePreTrainedModel",
]
