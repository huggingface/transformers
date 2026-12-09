# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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
"""Dory model configuration"""

from typing import Literal

from huggingface_hub.dataclasses import strict

from ...configuration_utils import PreTrainedConfig
from ...utils import auto_docstring


@auto_docstring(checkpoint="nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16")
@strict
class DoryConfig(PreTrainedConfig):
    r"""
    ngpt_alpha_init (`float`, *optional*, defaults to 0.05):
        Initial value of the nGPT residual interpolation rates `lambda_1`/`lambda_2`.
    n_input_layers (`int`, *optional*, defaults to 8):
        Number of decoder layers run once before the recurrent section.
    n_recurrent_layers (`int`, *optional*):
        Number of decoder layers in the recurrent section. Defaults to the remaining layers.
    n_output_layers (`int`, *optional*, defaults to 8):
        Number of decoder layers run once after the recurrent section.
    n_recurrent_loops (`int`, *optional*, defaults to 2):
        Number of passes through the recurrent section. More loops trade compute for accuracy.
    recurrent_kv_cache_mode (`str`, *optional*, defaults to `"per_loop"`):
        `"per_loop"` keeps one KV cache per recurrent loop. `"last_loop"` keeps a single KV cache per recurrent layer,
        written only by the last loop (earlier loops read it), so cache memory does not grow with the loop count.

    ```python
    >>> from transformers import DoryConfig, DoryForCausalLM

    >>> configuration = DoryConfig()
    >>> model = DoryForCausalLM(configuration)
    >>> configuration = model.config
    ```
    """

    model_type = "dory"
    base_model_tp_plan = {"embed_tokens": "embedding_rowwise"}
    keys_to_ignore_at_inference = ["cache"]

    vocab_size: int = 131072
    hidden_size: int = 2560
    intermediate_size: int = 7168
    num_hidden_layers: int = 36
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 256
    hidden_act: str = "silu"
    max_position_embeddings: int = 8192
    # nGPT scaled parameters (paper §2.6) are stored as `s` and used as `s * s_init / initializer_range`
    initializer_range: float = 0.0177
    use_cache: bool = True
    pad_token_id: int | None = None
    bos_token_id: int | None = None
    eos_token_id: int | list[int] | None = None
    tie_word_embeddings: bool = False
    rope_parameters: dict | None = None
    attention_bias: bool = False
    attention_dropout: float = 0.0
    mlp_bias: bool = False
    sliding_window: int = 1024
    layer_types: list[str] | None = None
    ngpt_alpha_init: float = 0.05
    n_input_layers: int = 8
    n_recurrent_layers: int | None = None
    n_output_layers: int = 8
    n_recurrent_loops: int = 2
    recurrent_kv_cache_mode: Literal["per_loop", "last_loop"] = "per_loop"

    def __post_init__(self, **kwargs):
        if self.layer_types is not None and "mlp" in self.layer_types:
            # Released `config.json`s list attention and mlp as separate blocks: each (attention, mlp) pair is one layer
            self.layer_types = self.layer_types[::2]
            self.num_hidden_layers //= 2
            self.n_input_layers //= 2
            self.n_output_layers //= 2
            if self.n_recurrent_layers is not None:
                self.n_recurrent_layers //= 2
        if self.layer_types is None:
            self.layer_types = [
                "full_attention" if (i + 1) % 4 == 0 else "sliding_attention" for i in range(self.num_hidden_layers)
            ]
        if self.n_recurrent_layers is None:
            self.n_recurrent_layers = self.num_hidden_layers - self.n_input_layers - self.n_output_layers
        if self.rope_parameters is None:
            rope_thetas = {"sliding_attention": 10_000.0, "full_attention": 10_000_000.0}
            self.rope_parameters = {
                layer_type: {"rope_type": "default", "rope_theta": rope_thetas[layer_type]}
                for layer_type in set(self.layer_types)
            }
        super().__post_init__(**kwargs)

    @property
    def total_num_hidden_layers(self) -> int:
        """Number of decoder layer calls in each forward pass, counting every loop. In `last_loop` mode, this can
        exceed the number of cache layers."""
        return self.num_hidden_layers + (self.n_recurrent_loops - 1) * self.n_recurrent_layers

    @property
    def cache_layer_owners(self) -> list[int]:
        """For each cache layer, the `layer_idx` of the decoder layer it belongs to. Loops after the first add cache
        layers for the recurrent layers after the model's own: one set per loop in `per_loop` mode, one shared
        read-only set in `last_loop` mode.

        For example, with 1 input, 2 recurrent and 1 output layers and 3 loops, `per_loop` gives
        `[0, 1, 2, 3, 1, 2, 1, 2]` and `last_loop` gives `[0, 1, 2, 3, 1, 2]`."""
        recurrent = list(range(self.n_input_layers, self.n_input_layers + self.n_recurrent_layers))
        num_extra = self.n_recurrent_loops - 1
        if self.recurrent_kv_cache_mode == "last_loop":
            num_extra = min(num_extra, 1)
        return [*range(self.num_hidden_layers), *recurrent * num_extra]

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        # Validate the loop override during construction, before the base loader applies remaining kwargs.
        if "n_recurrent_loops" in kwargs:
            config_dict = {**config_dict, "n_recurrent_loops": kwargs.pop("n_recurrent_loops")}
        return super().from_dict(config_dict, **kwargs)

    def to_dict(self):
        output = super().to_dict()
        # Serialize the layout `__post_init__` converted from, as released checkpoints (and vLLM / llama.cpp) store it:
        # each decoder layer is an attention block followed by an mlp block
        output["layer_types"] = [block for layer_type in self.layer_types for block in (layer_type, "mlp")]
        for key in ("num_hidden_layers", "n_input_layers", "n_recurrent_layers", "n_output_layers"):
            output[key] = 2 * getattr(self, key)
        return output

    def validate_architecture(self):
        if self.n_input_layers + self.n_recurrent_layers + self.n_output_layers != self.num_hidden_layers:
            raise ValueError("n_input_layers + n_recurrent_layers + n_output_layers must equal num_hidden_layers")
        if self.n_recurrent_loops < 1:
            raise ValueError(f"n_recurrent_loops must be at least 1, got {self.n_recurrent_loops}")


__all__ = ["DoryConfig"]
