# Copyright 2026 The HuggingFace Inc. team.
# SPDX-License-Identifier: Apache-2.0

from huggingface_hub.dataclasses import strict

from ...configuration_utils import PreTrainedConfig
from ...utils import auto_docstring


@auto_docstring(checkpoint="amazon/chronos-2")
@strict
class Chronos2Config(PreTrainedConfig):
    r"""
    d_model (`int`, *optional*, defaults to 512):
        Hidden size of the encoder.
    d_kv (`int`, *optional*, defaults to 64):
        Size of each attention head.
    d_ff (`int`, *optional*, defaults to 2048):
        Intermediate size of feed-forward and patch embedding layers.
    num_layers (`int`, *optional*, defaults to 6):
        Number of encoder blocks.
    num_heads (`int`, *optional*, defaults to 8):
        Number of heads in both temporal and group attention.
    dropout_rate (`float`, *optional*, defaults to 0.1):
        Dropout probability.
    layer_norm_epsilon (`float`, *optional*, defaults to 1e-6):
        Epsilon for RMS normalization.
    initializer_factor (`float`, *optional*, defaults to 0.05):
        Factor used to initialize model weights.
    feed_forward_proj (`str`, *optional*, defaults to `"relu"`):
        Activation used in the feed-forward layers.
    rope_theta (`float`, *optional*, defaults to 10000.0):
        Base period of the rotary embeddings in temporal attention.
    context_length (`int`, *optional*, defaults to 8192):
        Maximum history length. Longer inputs are truncated from the left.
    input_patch_size (`int`, *optional*, defaults to 16):
        Number of input values in each patch.
    input_patch_stride (`int`, *optional*, defaults to 16):
        Step between consecutive input patches.
    output_patch_size (`int`, *optional*, defaults to 16):
        Number of forecast values per output patch.
    quantiles (`list[float]`, *optional*):
        Quantile levels predicted by the model. Defaults to 0.01, 0.05 through 0.95 in increments of 0.05, and 0.99.
    use_reg_token (`bool`, *optional*, defaults to `False`):
        Insert a learned register token between history and future patches.
    reg_token_id (`int`, *optional*, defaults to 1):
        Index of the register token in the special token embedding.
    use_arcsinh (`bool`, *optional*, defaults to `False`):
        Apply an inverse hyperbolic sine transform after instance normalization.
    max_output_patches (`int`, *optional*, defaults to 64):
        Maximum number of patches in a single forecast.
    time_encoding_scale (`int`, *optional*):
        Divisor for the per-value time encodings. Defaults to `context_length`.
    """

    model_type = "chronos2"
    attribute_map = {
        "hidden_size": "d_model",
        "num_attention_heads": "num_heads",
        "num_hidden_layers": "num_layers",
        "head_dim": "d_kv",
        "intermediate_size": "d_ff",
    }

    d_model: int = 512
    d_kv: int = 64
    d_ff: int = 2048
    num_layers: int = 6
    num_heads: int = 8
    dropout_rate: float = 0.1
    layer_norm_epsilon: float = 1e-6
    initializer_factor: float = 0.05
    feed_forward_proj: str = "relu"
    vocab_size: int = 2
    pad_token_id: int = 0
    rope_theta: float = 10000.0
    context_length: int = 8192
    input_patch_size: int = 16
    input_patch_stride: int = 16
    output_patch_size: int = 16
    quantiles: list[float] | None = None
    use_reg_token: bool = False
    reg_token_id: int = 1
    use_arcsinh: bool = False
    max_output_patches: int = 64
    time_encoding_scale: int | None = None

    def __post_init__(self, **kwargs):
        if self.quantiles is None:
            self.quantiles = [0.01, *(i / 20 for i in range(1, 20)), 0.99]
        if self.time_encoding_scale is None:
            self.time_encoding_scale = self.context_length
        super().__post_init__(**kwargs)

    def validate_architecture(self):
        if not 0 < self.input_patch_stride <= self.input_patch_size or self.output_patch_size != self.input_patch_size:
            raise ValueError(
                "Patch sizes must match and the input stride must be positive and at most the patch size."
            )
        if min(self.context_length, self.max_output_patches, self.time_encoding_scale) <= 0:
            raise ValueError("Context length, time encoding scale, and max_output_patches must be positive.")
        if self.d_kv <= 0 or self.d_kv % 2:
            raise ValueError("d_kv must be positive and even for rotary embeddings.")
        if (
            not self.quantiles
            or self.quantiles != sorted(set(self.quantiles))
            or not all(0 < q < 1 for q in self.quantiles)
        ):
            raise ValueError("quantiles must be distinct, increasing, and between zero and one.")
        if self.use_reg_token and not 0 <= self.reg_token_id < self.vocab_size:
            raise ValueError("reg_token_id must be within the special token vocabulary.")
        if self.feed_forward_proj.startswith("gated-"):
            raise ValueError("Chronos-2 does not support gated feed-forward layers.")

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        # Amazon's original checkpoint stores forecasting parameters under chronos_config.
        if "chronos_config" in config_dict:
            config_dict = dict(config_dict)
            config_dict = {**config_dict.pop("chronos_config"), **config_dict}
            for name in ("chronos_pipeline_class", "dense_act_fn", "is_gated_act", "use_cache"):
                config_dict.pop(name, None)
        return super().from_dict(config_dict, **kwargs)


__all__ = ["Chronos2Config"]
