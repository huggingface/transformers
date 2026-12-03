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
    model_type = "qwen4_moe_text"

    indexer_n_heads: int = 4
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 256
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4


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
    pass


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
