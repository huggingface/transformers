from transformers.models.qwen2.configuration_qwen2 import Qwen2Config


class ZenithAIVNConfig(Qwen2Config):
    model_type = "zenithaivn"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.model_type = "zenithaivn"


__all__ = ["ZenithAIVNConfig"]
