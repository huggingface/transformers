# Copyright 2026 the HuggingFace Team. All rights reserved.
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

from ..dory.configuration_dory import DoryConfig
from ..dory.modeling_dory import (
    DoryAttention,
    DoryDecoderLayer,
    DoryForCausalLM,
    DoryL2Norm,
    DoryLMHead,
    DoryMLP,
    DoryModel,
    DoryPastReader,
    DoryPreTrainedModel,
    DoryRotaryEmbedding,
)


class Dory2Config(DoryConfig):
    pass


class Dory2L2Norm(DoryL2Norm):
    pass


class Dory2RotaryEmbedding(DoryRotaryEmbedding):
    pass


class Dory2PastReader(DoryPastReader):
    pass


class Dory2Attention(DoryAttention):
    pass


class Dory2MLP(DoryMLP):
    pass


class Dory2DecoderLayer(DoryDecoderLayer):
    pass


class Dory2LMHead(DoryLMHead):
    pass


class Dory2PreTrainedModel(DoryPreTrainedModel):
    pass


class Dory2Model(DoryModel):
    pass


class Dory2ForCausalLM(DoryForCausalLM):
    pass


__all__ = [
    "Dory2Config",
    "Dory2PreTrainedModel",
    "Dory2Model",
    "Dory2ForCausalLM",
]
