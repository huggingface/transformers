from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2ForCausalLM,
    Qwen2Model,
    Qwen2PreTrainedModel,
)

from .configuration_zenithaivn import ZenithAIVNConfig


class ZenithAIVNPreTrainedModel(Qwen2PreTrainedModel):
    config_class = ZenithAIVNConfig


class ZenithAIVNModel(Qwen2Model):
    config_class = ZenithAIVNConfig


class ZenithAIVNForCausalLM(Qwen2ForCausalLM):
    config_class = ZenithAIVNConfig


__all__ = [
    "ZenithAIVNConfig",
    "ZenithAIVNPreTrainedModel",
    "ZenithAIVNModel",
    "ZenithAIVNForCausalLM",
]
