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

import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from itertools import chain, groupby

import torch
from huggingface_hub.dataclasses import strict
from torch import nn
from torch.nn import functional as F

from ... import initialization as init
from ...activations import ACT2FN
from ...backbone_utils import filter_output_hidden_states
from ...cache_utils import Cache, DynamicCache
from ...configuration_utils import PreTrainedConfig
from ...generation import GenerationMixin
from ...image_processing_utils import BatchFeature
from ...image_transforms import group_images_by_shape, reorder_images
from ...image_utils import (
    ImageInput,
    PILImageResampling,
    SizeDict,
)
from ...masking_utils import create_bidirectional_mask, create_causal_mask, create_masks_for_generate
from ...modeling_outputs import (
    BaseModelOutput,
    BaseModelOutputWithPast,
    BaseModelOutputWithPooling,
    MultimodalBaseModelOutputWithPast,
    MultimodalCausalLMOutputWithPast,
)
from ...modeling_rope_utils import RopeParameters
from ...modeling_utils import slice_logits_to_keep
from ...processing_utils import MultiModalData, ProcessingKwargs, ProcessorMixin, Unpack
from ...tokenization_utils_base import PreTokenizedInput, TextInput
from ...utils import (
    ModelOutput,
    TensorType,
    TransformersKwargs,
    auto_docstring,
    can_return_tuple,
    logging,
    torch_compilable_check,
    torch_int,
)
from ...utils.deprecation import deprecate_kwarg
from ...utils.generic import no_inherit_decorator
from ...video_utils import VideoInput, VideoMetadata
from ..llama.modeling_llama import LlamaDecoderLayer
from ..molmo2.configuration_molmo2 import (
    Molmo2AdapterConfig,
    Molmo2Config,
    Molmo2TextConfig,
    Molmo2VisionConfig,
)
from ..molmo2.image_processing_molmo2 import Molmo2ImageProcessor
from ..molmo2.modeling_molmo2 import (
    Molmo2Adapter,
    Molmo2Attention,
    Molmo2ForConditionalGeneration,
    Molmo2ImageProjectorMLP,
    Molmo2MLP,
    Molmo2Model,
    Molmo2PreTrainedModel,
    Molmo2RMSNorm,
    Molmo2TextModel,
    Molmo2VisionAttention,
    Molmo2VisionModel,
)
from ..molmo2.video_processing_molmo2 import Molmo2VideoProcessor, Molmo2VideoProcessorKwargs

# The generated attention applies the rotary embedding with Olmo2's function, which casts back from float32
from ..olmo2.modeling_olmo2 import (
    Olmo2RotaryEmbedding,
    apply_rotary_pos_emb,  # noqa: F401
    rotate_half,
)
from ..swin2sr.modeling_swin2sr import UpsampleOneStep
from .generation_molmo3 import (
    Molmo3GenerationMixin,
    Molmo3GroundingImageEncoderOutput,
    Molmo3GroundingState,
    is_patch_token,
)


logger = logging.get_logger(__name__)


@auto_docstring(checkpoint="allenai/Molmo3-4B")
@strict
class Molmo3VisionConfig(Molmo2VisionConfig):
    model_type = "molmo3_vision"
    base_config_key = "vision_config"


@auto_docstring(checkpoint="allenai/Molmo3-4B")
@strict
class Molmo3AdapterConfig(Molmo2AdapterConfig):
    r"""
    vision_feature_layer (`list[int]`, *optional*):
        Indices of the ViT layers whose outputs are concatenated and pooled, `[24, 18]` when not provided. Negative
        indices count from the last layer.
    text_hidden_size (`int`, *optional*, defaults to 2560):
        Hidden size of the text model (used for projection).
    num_pooling_positions (`int`, *optional*, defaults to 9):
        Number of learned position embeddings over the slots of a pooling window (3x3 for videos).
    """

    model_type = "molmo3_adapter"
    base_config_key = "adapter_config"

    intermediate_size: int = 9728
    text_hidden_size: int = 2560

    num_pooling_positions: int = 9


@auto_docstring(checkpoint="allenai/Molmo3-4B")
@strict
class Molmo3TextConfig(Molmo2TextConfig):
    r"""
    qk_norm_type (`str`, *optional*, defaults to `"qwen3"`):
        Query/key normalization layout used by the checkpoint. `"qwen3"` normalizes per head; `"olmo"` normalizes the
        full projected query/key tensors.
    """

    model_type = "molmo3_text"
    base_config_key = "text_config"

    default_theta = 5_000_000.0

    hidden_size: int = 2560
    vocab_size: int = 152064
    intermediate_size: int = 9728
    max_position_embeddings: int = 16384

    additional_vocab_size = AttributeError()
    rope_scaling_layers = AttributeError()
    norm_after = AttributeError()

    def __post_init__(self, **kwargs):
        raise AttributeError("Not needed for Molmo3")

    def validate_architecture(self):
        raise AttributeError("Not needed for Molmo3")


@auto_docstring(checkpoint="allenai/Molmo3-4B")
@strict
class Molmo3Config(Molmo2Config):
    r"""
    vision_config (`Molmo3VisionConfig`, *optional*):
        Configuration for the vision transformer backbone.
    adapter_config (`Molmo3AdapterConfig`, *optional*):
        Configuration for the vision-to-language adapter.
    image_start_token_id (`int`, *optional*, defaults to 151936):
        Token ID marking the start of the high-resolution crops of an image.
    low_res_image_start_token_id (`int`, *optional*, defaults to 151940):
        Token ID marking the start of the low-resolution view of an image.
    image_end_token_id (`int`, *optional*, defaults to 151937):
        Token ID marking the end of an image region.
    image_patch_id (`int`, *optional*, defaults to 151938):
        Token ID of the high-resolution image and video tokens.
    frame_start_token_id (`int`, *optional*, defaults to 151943):
        Token ID marking the start of a video.
    frame_end_token_id (`int`, *optional*, defaults to 151944):
        Token ID marking the end of a video.
    tie_word_embeddings (`bool`, *optional*, defaults to `False`):
        Whether the model's input and output word embeddings should be tied.
    image_low_res_id (`int`, *optional*, defaults to 151942):
        Token ID of the low-resolution image tokens.
    image_col_id (`int`, *optional*, defaults to 151939):
        Token ID ending each row of high-resolution image tokens.
    point_patch_id (`int`, *optional*, defaults to 151950):
        Token ID after which the grounding head selects a pooled patch to point at (or ends the list of points).
    point_subpatch_id (`int`, *optional*, defaults to 151951):
        Token ID after which the grounding head selects a subpatch of the selected pooled patch.
    point_loc_id (`int`, *optional*, defaults to 151952):
        Token ID after which the grounding head selects a location within the selected ViT patch.
    seg_mask_id (`int`, *optional*, defaults to 151953):
        Token ID after which the grounding head predicts a segmentation mask around the selected pooled patch.
    center_patch_id (`int`, *optional*, defaults to 151954):
        Token ID like `point_patch_id`, for a point that can never end a list of points.
    corresponding_patch_id (`int`, *optional*, defaults to 151955):
        Token ID like `point_patch_id`, for a point corresponding to an earlier one.
    point_query_dims (`list[int]`, *optional*, defaults to `[512, 512, 32]`):
        Dimensions of the grounding head's queries and keys for the pooled patches, the subpatches and the locations.
    subpatch_location_size (`int`, *optional*, defaults to 4):
        Side length of the square grid of grounding locations within each subpatch (one ViT patch).
    subpatch_hidden_size (`int`, *optional*, defaults to 512):
        Hidden size of the ViT patch features of the grounding head.
    subpatch_conv_kernel (`int`, *optional*, defaults to 3):
        Kernel size of the convolution mixing each ViT patch with its neighbours.
    mask_diffusion_steps (`int`, *optional*, defaults to 2):
        Number of diffusion steps that smooth the segmentation mask logits.
    grounding_rope_parameters (`RopeParameters` or `dict`, *optional*):
        Parameters of the rotary embedding over the pooled patch positions of the grounding head,
        `{"rope_type": "default", "rope_theta": 50000.0}` when not provided.
    patch_position_embedding_size (`int`, *optional*, defaults to 512):
        Size of the sinusoidal embedding of each of the (time, row, column) coordinates of a ViT patch.
    patch_position_rope_parameters (`RopeParameters` or `dict`, *optional*):
        Parameters of the sinusoidal embedding of the (time, row, column) coordinates of a ViT patch,
        `{"rope_type": "default", "rope_theta": 10000.0}` when not provided.
    """

    model_type = "molmo3"
    attribute_map = {
        "image_token_id": "image_patch_id",
        "video_token_id": "image_patch_id",
        "patch_location": "subpatch_location_size",
    }
    sub_configs_defaults = {
        "text_config": Molmo3TextConfig,
        "vision_config": Molmo3VisionConfig,
        "adapter_config": Molmo3AdapterConfig,
    }

    image_low_res_id: int = 151942
    image_col_id: int = 151939
    point_patch_id: int = 151950
    point_subpatch_id: int = 151951
    point_loc_id: int = 151952
    seg_mask_id: int = 151953
    center_patch_id: int = 151954
    corresponding_patch_id: int = 151955
    point_query_dims: list[int] | None = None
    subpatch_location_size: int = 4
    subpatch_hidden_size: int = 512
    subpatch_conv_kernel: int = 3
    mask_diffusion_steps: int = 2
    grounding_rope_parameters: RopeParameters | dict | None = None
    patch_position_embedding_size: int = 512
    patch_position_rope_parameters: RopeParameters | dict | None = None

    def __post_init__(self, **kwargs):
        if self.point_query_dims is None:
            self.point_query_dims = [512, 512, 32]
        if self.grounding_rope_parameters is None:
            self.grounding_rope_parameters = {"rope_type": "default", "rope_theta": 50000.0}
        if self.patch_position_rope_parameters is None:
            self.patch_position_rope_parameters = {"rope_type": "default", "rope_theta": 10000.0}
        super().__post_init__(**kwargs)


@dataclass
class Molmo3GroundingModelOutput(ModelOutput):
    r"""
    queries (`tuple[torch.Tensor, ...]`):
        Pooled patch query, subpatch query, location logits and mask query for the last input position.
    last_input_ids (`torch.LongTensor` of shape `(batch_size,)`, *optional*):
        The final token ID in each input sequence, for which the grounding head computed the queries.
    image_encoder_output (`Molmo3GroundingImageEncoderOutput`, *optional*):
        Image features for grounding, computed during multimodal prefill.
    """

    queries: tuple[torch.Tensor, ...]
    last_input_ids: torch.LongTensor | None = None
    image_encoder_output: Molmo3GroundingImageEncoderOutput | None = None


@auto_docstring(custom_intro="Base class for Molmo3 outputs, with hidden states and attentions.")
@dataclass
class Molmo3ModelOutputWithPast(MultimodalBaseModelOutputWithPast):
    r"""
    grounding_outputs (`Molmo3GroundingModelOutput`, *optional*):
        Outputs of the grounding module when a `grounding_state` is passed.
    """

    grounding_outputs: Molmo3GroundingModelOutput | None = None


@auto_docstring(custom_intro="Outputs of the Molmo3 language modeling and grounding heads.")
@dataclass
class Molmo3CausalLMOutputWithPast(MultimodalCausalLMOutputWithPast):
    r"""
    grounding_outputs (`Molmo3GroundingModelOutput`, *optional*):
        Outputs of the grounding module when a `grounding_state` is passed.
    """

    grounding_outputs: Molmo3GroundingModelOutput | None = None


@auto_docstring(
    custom_intro="""
    Outputs of the Molmo3 text model.
    """
)
@dataclass
class Molmo3TextModelOutputWithPast(BaseModelOutputWithPast):
    r"""
    pre_norm_last_hidden_state (`torch.FloatTensor` of shape `(batch_size, sequence_length, hidden_size)`, *optional*):
        Output of the last decoder layer, before the final normalization.
    """

    pre_norm_last_hidden_state: torch.FloatTensor | None = None


@auto_docstring(
    custom_intro="""
    Image (or video) features of Molmo3: the outputs of the vision tower, the pooled patches, and what the grounding
    head reads.
    """
)
@dataclass
class Molmo3ImageFeaturesOutput(BaseModelOutputWithPooling):
    r"""
    pooler_output (`tuple[torch.FloatTensor]`):
        One `(num_image_tokens, hidden_size)` tensor per image (or video): the adapter output of its pooled patches.
    patch_features (`torch.FloatTensor` of shape `(num_crops, num_patches, hidden_size * len(vision_feature_layer))`):
        The concatenated ViT features of `vision_feature_layer` of every crop, with their patch position embeddings.
    token_pooling (`torch.LongTensor` of shape `(num_image_tokens, num_subpatches)`):
        Index into the flattened patches of `patch_features` of the subpatches of each pooled patch, `-1` for
        padding.
    """

    patch_features: torch.FloatTensor | None = None
    token_pooling: torch.LongTensor | None = None


class Molmo3RMSNorm(Molmo2RMSNorm):
    pass


def apply_grounding_rotary_pos_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Applies the grounding rotary embedding to a pooled patch key or query, in float32 like `apply_rotary_pos_emb`."""
    dtype = x.dtype
    x = x.float()
    return (x * cos + rotate_half(x) * sin).to(dtype)


class Molmo3RotaryEmbedding(Olmo2RotaryEmbedding):
    pass


class Molmo3GroundingRotaryEmbedding(Olmo2RotaryEmbedding):
    def __init__(self, config: Molmo3Config):
        super().__init__(config)
        self.rope_type = self.config.grounding_rope_parameters["rope_type"]
        del self.max_seq_len_cached
        del self.original_max_seq_len

    @staticmethod
    def compute_default_rope_parameters(config: Molmo3Config, **kwargs) -> tuple[torch.Tensor, float]:
        """
        Computes the inverse frequencies according to the original RoPE implementation
        Args:
            config ([`~transformers.PreTrainedConfig`]):
                The model configuration.
        Returns:
            Tuple of (`torch.Tensor`, `float`), containing the inverse frequencies for the RoPE embeddings and the
            post-processing scaling factor applied to the computed cos/sin (unused in this type of RoPE).
        """
        base = config.grounding_rope_parameters["rope_theta"]
        dim = config.point_query_dims[0]

        attention_factor = 1.0  # Unused in this type of RoPE
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        return inv_freq, attention_factor


class Molmo3VisionPatchPositionRotaryEmbedding(Olmo2RotaryEmbedding):
    def __init__(self, config: Molmo3Config):
        super().__init__(config)
        self.rope_type = self.config.patch_position_rope_parameters["rope_type"]
        del self.max_seq_len_cached
        del self.original_max_seq_len

    @staticmethod
    def compute_default_rope_parameters(config: Molmo3Config, **kwargs) -> tuple[torch.Tensor, float]:
        """
        Computes the inverse frequencies according to the original RoPE implementation
        Args:
            config ([`~transformers.PreTrainedConfig`]):
                The model configuration.
        Returns:
            Tuple of (`torch.Tensor`, `float`), containing the inverse frequencies for the RoPE embeddings and the
            post-processing scaling factor applied to the computed cos/sin (unused in this type of RoPE).
        """
        base = config.patch_position_rope_parameters["rope_theta"]
        dim = config.patch_position_embedding_size

        attention_factor = 1.0  # Unused in this type of RoPE
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        return inv_freq, attention_factor


@no_inherit_decorator
class Molmo3Attention(Molmo2Attention):
    """Attention with the per-head (`qwen3`) q/k norm. The rotary embedding is applied in float32 and cast back,
    as in Olmo2 (see `apply_rotary_pos_emb`), since `Molmo3RotaryEmbedding` returns float32 tables."""


# The decoder layer inherited from Llama uses it. Without it, the converter would copy the Llama MLP.
class Molmo3MLP(Molmo2MLP):
    pass


class Molmo3DecoderLayer(LlamaDecoderLayer):
    pass


class Molmo3PreTrainedModel(Molmo2PreTrainedModel):
    _no_split_modules = ["Molmo3DecoderLayer", "Molmo3VisionEncoderLayer"]

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Molmo3PoolingPositionEmbedding):
            init.zeros_(module.bias)


class Molmo3VisionAttention(Molmo2VisionAttention):
    def __init__(
        self,
        config: Molmo3VisionConfig | Molmo3AdapterConfig,
        hidden_size: int | None = None,
        use_output_projection: bool = True,
    ):
        super().__init__(config, hidden_size=hidden_size)
        self.o_proj = (
            nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias)
            if use_output_projection
            else nn.Identity()
        )


@auto_docstring
class Molmo3VisionModel(Molmo2VisionModel):
    pass


class Molmo3PoolingPositionEmbedding(nn.Module):
    """A learned embedding of each slot of a pooling window, added to the features pooled there."""

    def __init__(self, config: Molmo3AdapterConfig):
        super().__init__()
        self.bias = nn.Parameter(
            torch.zeros(config.num_pooling_positions, config.hidden_size * len(config.vision_feature_layer))
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return features + self.bias[None, : features.shape[-2]].to(features.dtype)


class Molmo3ImageProjectorMLP(Molmo2ImageProjectorMLP):
    pass


@auto_docstring(
    custom_intro="""
    Pools ViT patch features with a single-query attention layer and projects them into the language model's embedding space.
    """
)
class Molmo3Adapter(Molmo2Adapter):
    def __init__(self, config: Molmo3AdapterConfig):
        super().__init__(config)
        pooling_input_dim = config.hidden_size * len(config.vision_feature_layer)
        self.image_pooling_2d = Molmo3VisionAttention(
            config, hidden_size=pooling_input_dim, use_output_projection=False
        )

        self.positional_embeddings = Molmo3PoolingPositionEmbedding(config)

    def forward(
        self,
        image_features: torch.Tensor,
        pooled_patches_idx: torch.Tensor,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutput:
        r"""
        image_features (`torch.Tensor` of shape `(num_crops, num_patches, hidden_size * len(vision_feature_layer))`):
            Concatenated intermediate ViT features of every crop, with their patch position embeddings.
        pooled_patches_idx (`torch.Tensor` of shape `(num_tokens, pool_h * pool_w)`):
            Indices into the flattened patch sequence pooled by each output token; `-1` marks padding slots.
        """
        flat_features = image_features.reshape(-1, image_features.shape[-1])

        valid_mask = pooled_patches_idx >= 0
        valid_token_mask = torch.any(valid_mask, -1)

        patches_to_pool = flat_features[torch.clip(pooled_patches_idx, 0)]
        patches_to_pool = patches_to_pool * valid_mask.to(patches_to_pool.dtype)[..., None]
        # Difference from Molmo2: a learned embedding of each pooling slot. It is added after masking, so it also
        # enters the mean over padding slots
        patches_to_pool = self.positional_embeddings(patches_to_pool)

        num_valid_patches = valid_mask.float().sum(-1).clamp(min=1)
        query = patches_to_pool.sum(-2, keepdim=True) / num_valid_patches[:, None, None].to(patches_to_pool.dtype)

        attention_mask = create_bidirectional_mask(
            config=self.config, inputs_embeds=query, attention_mask=valid_mask, encoder_hidden_states=patches_to_pool
        )
        pooled_patch_features, _ = self.image_pooling_2d(
            query, patches_to_pool, attention_mask=attention_mask, **kwargs
        )
        pooled_patch_features = pooled_patch_features.squeeze(1)
        pooled_patch_features = self.image_projector(pooled_patch_features)
        return BaseModelOutput(last_hidden_state=pooled_patch_features[valid_token_mask])


class Molmo3PatchPositionEmbedding(nn.Module):
    """Sinusoidal embedding of the (time, row, column) position of each ViT patch, projected to the ViT feature size
    and added to the ViT features before pooling."""

    def __init__(self, config: Molmo3Config):
        super().__init__()
        self.rotary_emb = Molmo3VisionPatchPositionRotaryEmbedding(config)
        self.proj = nn.Linear(
            3 * config.patch_position_embedding_size,
            config.vision_config.hidden_size * len(config.adapter_config.vision_feature_layer),
        )

    def forward(self, position_ids: torch.Tensor) -> torch.Tensor:
        cos, sin = self.rotary_emb(self.proj.weight, position_ids)
        # The tables repeat each frequency twice, keep one copy and interleave sin and cos
        half = cos.shape[-1] // 2
        embedding = torch.stack([sin[..., :half], cos[..., :half]], -1).flatten(-2)
        return self.proj(embedding.flatten(-2).to(self.proj.weight.dtype))


class Molmo3TextModel(Molmo2TextModel):
    def __init__(self, config: Molmo3TextConfig):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        del self.rotary_emb_unscaled
        del self.rope_types

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> Molmo3TextModelOutputWithPast:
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

        causal_mask = create_causal_mask(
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
                attention_mask=causal_mask,
                position_embeddings=position_embeddings,
                position_ids=position_ids,
                cache=cache,
                use_cache=use_cache,
                **kwargs,
            )

        return Molmo3TextModelOutputWithPast(
            last_hidden_state=self.norm(hidden_states),
            cache=cache,
            pre_norm_last_hidden_state=hidden_states,
        )


class Molmo3GroundingKeyMLP(nn.Module):
    """Gated MLP over the hidden state of each pooled patch and the features of its subpatches, which outputs the keys
    of the subpatches and of the locations within them."""

    def __init__(self, config: Molmo3Config):
        super().__init__()
        self.pooled_patch_gate_up_proj = nn.Linear(
            config.text_config.hidden_size, 4 * config.subpatch_hidden_size, bias=False
        )
        self.subpatch_gate_up_proj = nn.Linear(
            config.subpatch_hidden_size, 4 * config.subpatch_hidden_size, bias=False
        )
        self.act_fn = ACT2FN["silu"]
        # The keys of the subpatches, then those of the locations within them
        self.down_proj = nn.Linear(
            2 * config.subpatch_hidden_size,
            config.point_query_dims[1] + config.point_query_dims[2] * config.subpatch_location_size**2,
        )

    def forward(self, pooled_patch_hidden_states: torch.Tensor, subpatch_features: torch.Tensor) -> torch.Tensor:
        gate_up = self.pooled_patch_gate_up_proj(pooled_patch_hidden_states) + self.subpatch_gate_up_proj(
            subpatch_features
        )
        up, gate = gate_up.chunk(2, dim=-1)
        return self.down_proj(self.act_fn(gate) * up)


class Molmo3SubpatchConv(nn.Module):
    """Mixes each ViT patch with its neighbours before the ViT patch keys are read off it."""

    def __init__(self, config: Molmo3Config):
        super().__init__()
        self.proj = nn.Conv2d(
            config.vision_config.hidden_size * len(config.adapter_config.vision_feature_layer),
            config.subpatch_hidden_size,
            1,
        )
        self.conv = nn.Conv2d(
            config.subpatch_hidden_size,
            config.subpatch_hidden_size,
            config.subpatch_conv_kernel,
            padding=config.subpatch_conv_kernel // 2,
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """`(num_patch_grids, grid * grid, input_size)` -> `(num_patch_grids, grid * grid, output_size)`."""
        num_patch_grids, num_patches, hidden_size = features.shape
        grid = torch_int(num_patches**0.5)
        x = features.reshape(num_patch_grids, grid, grid, hidden_size).permute(0, 3, 1, 2)
        x = self.conv(F.gelu(self.proj(x)))
        return x.permute(0, 2, 3, 1).reshape(num_patch_grids, num_patches, -1)


class Molmo3MaskAffinity(UpsampleOneStep):
    """Per-location edge weights used to diffuse the mask logits, predicted from the image alone."""

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """`(num_patch_grids, grid * grid, input_size)` -> `(num_patch_grids, 8, grid * upscale, grid * upscale)`."""
        num_patch_grids, num_patches, hidden_size = features.shape
        grid = torch_int(num_patches**0.5)
        x = features.reshape(num_patch_grids, grid, grid, hidden_size).permute(0, 3, 1, 2)
        return super().forward(x)


class Molmo3GroundingSubpatchProjector(nn.Module):
    def __init__(self, config: Molmo3Config):
        super().__init__()
        vision_feature_size = config.vision_config.hidden_size * len(config.adapter_config.vision_feature_layer)
        self.proj = nn.Linear(vision_feature_size, config.subpatch_hidden_size)

    def forward(
        self, patch_features: torch.Tensor, token_pooling: torch.Tensor, is_image_token: torch.BoolTensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The pooled patches of each sequence, padded to the same number: their `token_pooling` of shape
        `(batch_size, num_pooled_patches, num_subpatches)`, the features of their subpatches, and the index in the image
        features of the first pooled patch of each sequence."""
        pooled_patch_counts = is_image_token.sum(-1)
        is_pooled_patch = (
            torch.arange(int(pooled_patch_counts.max()), device=pooled_patch_counts.device)
            < pooled_patch_counts[:, None]
        )
        token_pooling = token_pooling.new_full((*is_pooled_patch.shape, token_pooling.shape[-1]), -1).masked_scatter(
            is_pooled_patch[..., None], token_pooling
        )
        subpatch_features = patch_features.reshape(-1, patch_features.shape[-1])[token_pooling.clamp(min=0)]
        subpatch_features = subpatch_features * (token_pooling >= 0)[..., None].to(patch_features.dtype)
        subpatch_features = self.proj(subpatch_features)
        pooled_patch_offsets = F.pad(pooled_patch_counts.cumsum(0)[:-1], [1, 0])
        return token_pooling, subpatch_features, pooled_patch_offsets


class Molmo3GroundingEmbedding(nn.Module):
    """Feeds the selection of each grounding token back into the embedding of the token that follows it."""

    def __init__(self, config: Molmo3Config):
        super().__init__()
        self.config = config
        self.subpatch_embedding = nn.Linear(config.subpatch_hidden_size, config.text_config.hidden_size)
        self.location_embedding = nn.Embedding(config.subpatch_location_size**2, config.text_config.hidden_size)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        input_ids: torch.Tensor,
        grounding_indices: torch.Tensor,
        image_features: torch.Tensor,
        subpatch_features: torch.Tensor,
        pooled_patch_offsets: torch.Tensor,
        is_prefill: bool,
    ) -> torch.Tensor:
        """Adds the selection of each grounding token to the embedding of the token that follows it.

        A point is a patch token (`<|POINT_PATCH|>`, `<|CENTER_PATCH|>` or `<|CORRESPONDING_PATCH|>`) followed by
        `<|POINT_SUBPATCH|><|POINT_LOC|>`, which select a pooled patch `k`, a subpatch `s` in it and a location `c` in
        that subpatch. A mask is a patch token followed by `<|SEG_MASK|>`, anchored on the pooled patch it selects. A
        patch token followed by neither ends a list of points or masks and selects nothing. At each grounding token,
        `grounding_indices` holds what is selected up to that token, and -1 elsewhere. The token after each grounding
        token gets the pooled patch features, the subpatch embedding or the location embedding of its selection:

        ```
        input_ids            <|POINT_PATCH|>   <|POINT_SUBPATCH|>        <|POINT_LOC|>            1
        grounding_indices    (k, -1, -1)       (k, s, -1)                (k, s, c)                (-1, -1, -1)
        added                                  + pooled patch features   + subpatch embedding     + location embedding

        input_ids            <|POINT_PATCH|>   <|SEG_MASK|>
        grounding_indices    (k, -1, -1)       (-1, -1, -1)
        added                                  + pooled patch features
        ```

        Args:
            inputs_embeds (`torch.Tensor` of shape `(batch_size, sequence_length, hidden_size)`):
                Input embeddings, with the image features already scattered into the image tokens.
            input_ids (`torch.Tensor` of shape `(batch_size, sequence_length)`):
                The prompt tokens at prefill or the last processed token of each sequence at a decoding step.
            grounding_indices (`torch.Tensor` of shape `(batch_size, sequence_length, 3)`):
                The selections at the corresponding positions of `input_ids`.
            image_features (`torch.Tensor` of shape `(num_image_tokens, hidden_size)`):
                Features of the pooled patches of all sequences, concatenated.
            subpatch_features (`torch.Tensor` of shape `(batch_size, num_pooled_patches, num_subpatches, subpatch_hidden_size)`):
                Features of the subpatches of each pooled patch.
            pooled_patch_offsets (`torch.Tensor` of shape `(batch_size,)`):
                Index in `image_features` of the first pooled patch of each sequence.
            is_prefill (`bool`):
                At prefill each selection contributes to the next prompt position. During decoding the previous
                token's selection contributes to the current position.
        """
        if is_prefill:
            input_ids = F.pad(input_ids[:, :-1], (1, 0), value=-1)
            grounding_indices = F.pad(grounding_indices[:, :-1], (0, 0, 1, 0), value=-1)

        pooled_patch_mask, subpatch_mask, location_mask = self.get_grounding_masks(input_ids, grounding_indices)
        pooled_patch_index, subpatch_index, location = grounding_indices.unbind(-1)
        inputs_embeds = inputs_embeds.clone()

        batch_idx, seq_idx = pooled_patch_mask.nonzero(as_tuple=True)
        features = image_features[pooled_patch_offsets[batch_idx] + pooled_patch_index[batch_idx, seq_idx]]
        inputs_embeds[batch_idx, seq_idx] += features.to(inputs_embeds.dtype)

        batch_idx, seq_idx = subpatch_mask.nonzero(as_tuple=True)
        features = subpatch_features[
            batch_idx, pooled_patch_index[batch_idx, seq_idx], subpatch_index[batch_idx, seq_idx]
        ]
        inputs_embeds[batch_idx, seq_idx] += self.subpatch_embedding(features).to(inputs_embeds.dtype)

        batch_idx, seq_idx = location_mask.nonzero(as_tuple=True)
        features = self.location_embedding(location[batch_idx, seq_idx])
        inputs_embeds[batch_idx, seq_idx] += features.to(inputs_embeds.dtype)
        return inputs_embeds

    def get_grounding_masks(
        self, input_ids: torch.Tensor, grounding_indices: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pooled_patch_index, _, location = grounding_indices.unbind(-1)
        is_selected = pooled_patch_index >= 0
        pooled_patch_mask = is_patch_token(input_ids, self.config) & is_selected
        subpatch_mask = (input_ids == self.config.point_subpatch_id) & is_selected
        location_mask = (input_ids == self.config.point_loc_id) & (location >= 0)
        return pooled_patch_mask, subpatch_mask, location_mask


class Molmo3GroundingImageEncoder(nn.Module):
    """Prepares features and tensors for grounding in decoding steps."""

    def __init__(self, config: Molmo3Config):
        super().__init__()
        self.config = config
        self.num_subpatch_locations = config.subpatch_location_size**2
        self.pooled_patch_k_proj = nn.Linear(config.text_config.hidden_size, config.point_query_dims[0])
        self.rotary_emb = Molmo3GroundingRotaryEmbedding(config)
        self.subpatch_conv = Molmo3SubpatchConv(config)
        self.subpatch_location_k_mlp = Molmo3GroundingKeyMLP(config)
        self.mask_affinity = Molmo3MaskAffinity(
            scale=config.subpatch_location_size,
            in_channels=config.vision_config.hidden_size * len(config.adapter_config.vision_feature_layer),
            out_channels=8,  # number of mask edges
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        image_features: torch.Tensor,
        patch_features: torch.Tensor,
        token_pooling: torch.Tensor,
        subpatch_features: torch.Tensor,
        pooled_patch_offsets: torch.Tensor,
    ) -> Molmo3GroundingImageEncoderOutput:
        config = self.config
        batch_size, num_pooled_patches, num_subpatches = token_pooling.shape
        _, subpatch_dim, location_dim = config.point_query_dims
        is_high_res = input_ids == config.image_patch_id
        is_image = is_high_res | (input_ids == config.image_low_res_id)
        is_pooled_patch = (token_pooling >= 0).any(-1)

        # Pooled patch rotary positions based on the index of the high-res image tokens in the sequence
        # as each image token results in one pooled patch token.
        # E.g. image tokens [low, low, high, high, low, high] -> positions [0, 0, 0, 1, 1, 2]
        pooled_patch_positions = torch.zeros_like(is_pooled_patch, dtype=torch.long)
        pooled_patch_positions[is_pooled_patch] = (is_high_res.cumsum(-1) - 1).clamp(min=0)[is_image]

        pooled_patch_hidden_states = hidden_states.new_zeros(batch_size, num_pooled_patches, hidden_states.shape[-1])
        pooled_patch_hidden_states[is_pooled_patch] = hidden_states[is_image]

        pooled_patch_keys = self.pooled_patch_k_proj(pooled_patch_hidden_states)
        cos, sin = self.rotary_emb(pooled_patch_keys, pooled_patch_positions)
        pooled_patch_keys = apply_grounding_rotary_pos_emb(pooled_patch_keys, cos, sin)
        pooled_patch_keys = pooled_patch_keys * is_pooled_patch[..., None].to(pooled_patch_keys.dtype)

        is_high_res_pooled_patch = torch.zeros_like(is_pooled_patch)
        is_high_res_pooled_patch[is_pooled_patch] = is_high_res[is_image]
        # Only the high-resolution tokens can be pointed at
        pointable_mask = (token_pooling >= 0) & is_high_res_pooled_patch[..., None]

        # Convolve each 2D grid of ViT patches, then gather the subpatch features for each pooled patch.
        valid = (token_pooling >= 0)[..., None]
        conv_features = self.subpatch_conv(patch_features)
        conv_features = conv_features.reshape(-1, conv_features.shape[-1])[token_pooling.clamp(min=0)]
        conv_features = conv_features * valid.to(conv_features.dtype)

        keys = self.subpatch_location_k_mlp(
            pooled_patch_hidden_states[:, :, None],
            subpatch_features + conv_features.to(subpatch_features.dtype),
        )
        subpatch_keys, location_keys = keys.split([subpatch_dim, location_dim * self.num_subpatch_locations], dim=-1)
        diffusion_weights = self.mask_affinity(patch_features)

        return Molmo3GroundingImageEncoderOutput(
            pooled_patch_keys=pooled_patch_keys,
            pointable_mask=pointable_mask,
            subpatch_keys=subpatch_keys,
            location_keys=location_keys.reshape(
                batch_size, num_pooled_patches, num_subpatches, self.num_subpatch_locations, location_dim
            ),
            subpatch_features=subpatch_features,
            pooled_patch_features=image_features,
            pooled_patch_offsets=pooled_patch_offsets,
            pooled_patch_position_embeddings=(cos, sin),
            token_pooling=token_pooling,
            diffusion_weights=diffusion_weights,
        )


class Molmo3GroundingHead(nn.Module):
    """Projects the hidden state of a grounding token to the queries that select a pooled patch, a
    subpatch (a ViT patch in it) and a location in that subpatch, or a segmentation mask."""

    def __init__(self, config: Molmo3Config):
        super().__init__()
        self.config = config
        hidden_size = config.text_config.hidden_size
        pooled_patch_dim, subpatch_dim, location_dim = config.point_query_dims
        self.pooled_patch_q_proj = nn.Linear(hidden_size, pooled_patch_dim)
        self.subpatch_q_proj = nn.Linear(hidden_size, subpatch_dim)
        self.location_classifier = nn.Linear(hidden_size, config.subpatch_location_size**2)
        self.mask_q_proj = nn.Linear(hidden_size, pooled_patch_dim + subpatch_dim + location_dim)

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """The pooled patch query, subpatch query, location logits and mask query of `hidden_states`."""
        return (
            self.pooled_patch_q_proj(hidden_states),
            self.subpatch_q_proj(hidden_states),
            self.location_classifier(hidden_states),
            self.mask_q_proj(hidden_states),
        )


class Molmo3Grounding(nn.Module):
    """Selects image regions at grounding tokens. The image encoder runs once after prefill. During generation,
    the head's queries and cached image features determine the current selection, which
    [`Molmo3GroundingLogitsProcessor`] uses to constrain the next token."""

    def __init__(self, config: Molmo3Config):
        super().__init__()
        self.norm = Molmo3RMSNorm(config.text_config.hidden_size, eps=config.text_config.rms_norm_eps)
        self.image_encoder = Molmo3GroundingImageEncoder(config)
        self.head = Molmo3GroundingHead(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.LongTensor | None,
        image_features: torch.Tensor | None,
        patch_features: torch.Tensor | None,
        token_pooling: torch.Tensor | None,
        subpatch_features: torch.Tensor | None,
        pooled_patch_offsets: torch.Tensor | None,
    ) -> Molmo3GroundingModelOutput:
        hidden_states = self.norm(hidden_states)

        image_encoder_output = None
        if patch_features is not None and input_ids is not None:
            image_encoder_output = self.image_encoder(
                input_ids,
                hidden_states,
                image_features,
                patch_features,
                token_pooling,
                subpatch_features,
                pooled_patch_offsets,
            )
        queries = self.head(hidden_states[:, -1])

        return Molmo3GroundingModelOutput(
            queries=queries,
            last_input_ids=input_ids[:, -1] if input_ids is not None else None,
            image_encoder_output=image_encoder_output,
        )


class Molmo3GroundingDecoder(nn.Module):
    """Resolves grounding queries against the cached image features at each generation step."""

    def __init__(self, config: Molmo3Config):
        super().__init__()
        self.config = config
        # Logit of the choices that are ruled out. Finite, so that a center can still choose a patch when all are masked.
        self.masked_logit_value = -1e6
        # The 8 neighbours each mask location diffuses with
        self.mask_edges = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))

    def forward(
        self,
        last_input_ids: torch.Tensor,
        grounding_queries: tuple[torch.Tensor, ...],
        state: Molmo3GroundingState,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[int, torch.Tensor]]:
        grounding_indices, end_of_list_probs = self.compute_grounding_indices(last_input_ids, grounding_queries, state)
        mask_queries = grounding_queries[-1]
        mask_batch_indices = (last_input_ids == self.config.seg_mask_id).nonzero(as_tuple=True)[0]
        mask_scores = {
            batch_idx: self.mask_scores(mask_queries[batch_idx], batch_idx, state).cpu()
            for batch_idx in mask_batch_indices.tolist()
        }
        return grounding_indices, end_of_list_probs, mask_scores

    def mask_scores(
        self,
        query: torch.Tensor,
        batch_idx: int,
        grounding_state: Molmo3GroundingState,
    ) -> torch.Tensor:
        """`(num_pooled_patches, num_subpatches, num_locations)` mask probabilities for sequence `batch_idx`, -1 where nothing can be
        selected."""
        config = self.config
        image_encoder_output = grounding_state.image_encoder_output
        pooled_patch_query, subpatch_query, location_query = query.float().split(config.point_query_dims, dim=-1)
        cos, sin = image_encoder_output.pooled_patch_position_embeddings
        index = (batch_idx, grounding_state.pooled_patch_index[batch_idx])
        pooled_patch_query = apply_grounding_rotary_pos_emb(pooled_patch_query, cos[index], sin[index])
        pooled_patch_keys = image_encoder_output.pooled_patch_keys[batch_idx]
        subpatch_keys = image_encoder_output.subpatch_keys[batch_idx]
        location_keys = image_encoder_output.location_keys[batch_idx]
        pooled_patch_logits = (pooled_patch_keys.float() @ pooled_patch_query) / math.sqrt(pooled_patch_keys.size(-1))
        subpatch_logits = (subpatch_keys.float() @ subpatch_query) / math.sqrt(subpatch_keys.size(-1))
        location_logits = (location_keys.float() @ location_query) / math.sqrt(location_keys.size(-1))
        mask_logits = pooled_patch_logits[:, None, None] + subpatch_logits[..., None] + location_logits
        mask_logits = self.diffuse_pooled_mask_logits(mask_logits, batch_idx, image_encoder_output)
        return torch.where(image_encoder_output.pointable_mask[batch_idx][..., None], mask_logits.sigmoid(), -1.0)

    def diffuse_pooled_mask_logits(
        self, mask_logits: torch.Tensor, batch_idx: int, image_encoder_output: Molmo3GroundingImageEncoderOutput
    ) -> torch.Tensor:
        """Diffuse one sequence's mask logits on each grid of mask locations, then return them in pooling order."""
        num_locations = mask_logits.shape[-1]
        locations_per_side = torch_int(num_locations**0.5)
        patches_per_side = image_encoder_output.diffusion_weights.shape[-1] // locations_per_side
        patches_per_grid = patches_per_side**2

        token_pooling = image_encoder_output.token_pooling[batch_idx]
        valid_subpatches = token_pooling >= 0
        patch_indices = token_pooling[valid_subpatches]
        grid_indices, local_grid_indices = torch.unique(patch_indices // patches_per_grid, return_inverse=True)
        local_patch_indices = local_grid_indices * patches_per_grid + patch_indices % patches_per_grid
        num_patch_grids = grid_indices.numel()

        # Pixel shuffle arranges the locations within each ViT patch into a 2D grid of mask locations.
        patch_logits = mask_logits.new_zeros(num_patch_grids * patches_per_grid, num_locations)
        patch_logits[local_patch_indices] = mask_logits[valid_subpatches]
        patch_logits = patch_logits.reshape(num_patch_grids, patches_per_side, patches_per_side, num_locations)
        mask_grid_logits = F.pixel_shuffle(patch_logits.permute(0, 3, 1, 2), locations_per_side)
        mask_grid_logits = self.diffuse_mask_logits_on_grid(
            mask_grid_logits, image_encoder_output.diffusion_weights[grid_indices]
        )

        patch_logits = F.pixel_unshuffle(mask_grid_logits, locations_per_side)
        patch_logits = patch_logits.permute(0, 2, 3, 1).reshape(-1, num_locations)
        diffused_logits = mask_logits.clone()
        diffused_logits[valid_subpatches] = patch_logits[local_patch_indices]
        return diffused_logits

    def diffuse_mask_logits_on_grid(
        self, mask_grid_logits: torch.Tensor, diffusion_weights: torch.Tensor
    ) -> torch.Tensor:
        """Update the logit at each mask location using the weighted differences from its eight neighbors on the same grid."""
        height, width = mask_grid_logits.shape[-2:]
        neighbor_weights = diffusion_weights.to(mask_grid_logits.dtype).tanh() / len(self.mask_edges)
        for _ in range(self.config.mask_diffusion_steps):
            padded_logits = F.pad(mask_grid_logits, (1, 1, 1, 1), mode="replicate")
            logit_update = torch.zeros_like(mask_grid_logits)
            for edge_index, (row_offset, col_offset) in enumerate(self.mask_edges):
                row_start, col_start = 1 + row_offset, 1 + col_offset
                neighbor_logits = padded_logits[..., row_start : row_start + height, col_start : col_start + width]
                edge_weight = neighbor_weights[:, edge_index : edge_index + 1]
                logit_update = logit_update + edge_weight * (neighbor_logits - mask_grid_logits)
            mask_grid_logits = mask_grid_logits + logit_update
        return mask_grid_logits

    def compute_grounding_indices(
        self,
        last_input_ids: torch.Tensor,
        grounding_queries: tuple[torch.Tensor, ...],
        state: Molmo3GroundingState,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the (patch, subpatch, location) choices and the end-of-list probability for each sequence.

        The probability is the softmax score of the end-of-list choice before applying selection rules, or -1 for
        tokens that cannot end a list. Missing indices are -1.
        """
        config = self.config
        patch_queries, subpatch_queries, location_logits, _ = grounding_queries
        grounding_indices = last_input_ids.new_full((last_input_ids.shape[0], 3), -1, dtype=torch.long)
        end_of_list_probs = torch.full(last_input_ids.shape, -1.0, device=last_input_ids.device, dtype=torch.float32)

        patch_batch_indices = is_patch_token(last_input_ids, config).nonzero(as_tuple=True)[0]
        if patch_batch_indices.numel():
            patch_ids = last_input_ids[patch_batch_indices]
            patch_logits = self.pooled_patch_logits(patch_queries[patch_batch_indices], patch_batch_indices, state)
            end_of_list_index = patch_logits.shape[-1] - 1
            patch_end_probs = patch_logits.softmax(-1, dtype=torch.float32)[:, end_of_list_index]
            is_point_patch = patch_ids == config.point_patch_id
            is_center_patch = patch_ids == config.center_patch_id
            end_of_list_probs[patch_batch_indices] = torch.where(is_center_patch, -1.0, patch_end_probs)

            # A new list can end only if the end token holds at least half the probability mass.
            continuing = is_point_patch & state.point_list_started[patch_batch_indices]
            patch_logits[:, end_of_list_index].masked_fill_(
                ~continuing & (patch_end_probs < 0.5), self.masked_logit_value
            )

            # A center must choose a patch, even if every patch is masked out.
            patch_logits[:, end_of_list_index].masked_fill_(is_center_patch, -torch.inf)
            patch_indices = patch_logits.argmax(-1)
            grounding_indices[patch_batch_indices, 0] = torch.where(
                patch_indices == end_of_list_index, -1, patch_indices
            )

        is_subpatch = last_input_ids == config.point_subpatch_id
        subpatch_batch_indices = is_subpatch.nonzero(as_tuple=True)[0]
        if subpatch_batch_indices.numel():
            subpatch_logits = self.subpatch_logits(
                subpatch_queries[subpatch_batch_indices], subpatch_batch_indices, state
            )
            subpatch_indices = subpatch_logits.argmax(-1)
            patch_indices = state.pooled_patch_index[subpatch_batch_indices]
            grounding_indices[subpatch_batch_indices, 0] = torch.where(
                state.pooled_patch_resolved[subpatch_batch_indices], patch_indices, -1
            )
            grounding_indices[subpatch_batch_indices, 1] = subpatch_indices

        is_location = last_input_ids == config.point_loc_id
        grounding_indices[is_location, 0] = state.pooled_patch_index[is_location]
        grounding_indices[is_location, 1] = state.subpatch_index[is_location]
        grounding_indices[is_location, 2] = location_logits[is_location].float().argmax(-1)
        return grounding_indices, end_of_list_probs

    def pooled_patch_logits(
        self, queries: torch.Tensor, batch_indices: torch.Tensor, state: Molmo3GroundingState
    ) -> torch.Tensor:
        """One logit per pooled patch and a final end-of-list logit for each sequence of `batch_indices`, whose
        current token is a patch token."""
        image_encoder_output = state.image_encoder_output
        cos, sin = image_encoder_output.pooled_patch_position_embeddings
        index = (batch_indices, state.rotate_by[batch_indices])
        queries = apply_grounding_rotary_pos_emb(queries, cos[index], sin[index])
        keys = image_encoder_output.pooled_patch_keys[batch_indices]
        logits = (keys.float() @ queries.float().unsqueeze(-1)).squeeze(-1)
        logits = logits / math.sqrt(keys.shape[-1])
        logits = torch.where(
            image_encoder_output.pointable_mask[batch_indices].any(-1), logits, self.masked_logit_value
        )
        return F.pad(logits, [0, 1])

    def subpatch_logits(
        self, queries: torch.Tensor, batch_indices: torch.Tensor, state: Molmo3GroundingState
    ) -> torch.Tensor:
        """One logit per subpatch of the selected pooled patch for each sequence of `batch_indices`, whose current
        token is `<|POINT_SUBPATCH|>`."""
        keys = state.image_encoder_output.subpatch_keys[batch_indices, state.pooled_patch_index[batch_indices]]
        logits = (keys.float() @ queries.float().unsqueeze(-1)).squeeze(-1)
        return logits / math.sqrt(keys.shape[-1])


def get_block_sequence_ids_for_mask(mm_token_type_ids: torch.Tensor, device: torch.device) -> torch.LongTensor:
    """Contiguous runs of image (1) or video (2) tokens attend to each other bidirectionally, and a video starts a new
    run even right after an image. Returns the run of each vision token, and -1 for the other tokens."""
    mm_token_type_ids = mm_token_type_ids.to(device)
    is_vision = mm_token_type_ids != 0
    is_video = mm_token_type_ids == 2
    previous = F.pad(mm_token_type_ids, (1, 0))[..., :-1]
    is_run_start = is_vision & ((previous == 0) | (is_video & (previous != 2)))
    return torch.where(is_vision, torch.cumsum(is_run_start, -1), -1)


@auto_docstring(
    custom_intro="""
    The Molmo3 model which consists of a vision backbone, a pooling adapter, a language model and a grounding head,
    without a language modeling head.
    """
)
class Molmo3Model(Molmo2Model):
    def __init__(self, config: Molmo3Config):
        Molmo3PreTrainedModel.__init__(self, config)
        self.vision_tower = Molmo3VisionModel(config.vision_config)
        self.patch_position_embedding = Molmo3PatchPositionEmbedding(config)
        self.multi_modal_projector = Molmo3Adapter(config.adapter_config)
        self.language_model = Molmo3TextModel(config.text_config)
        self.grounding_subpatch_proj = Molmo3GroundingSubpatchProjector(config)
        self.grounding_embed = Molmo3GroundingEmbedding(config)
        self.grounding = Molmo3Grounding(config)
        self.grounding_decoder = Molmo3GroundingDecoder(config)
        self.post_init()

    @can_return_tuple
    @filter_output_hidden_states
    @auto_docstring(
        custom_intro="Obtains pooled image features from the vision tower and the adapter: the `pooler_output` is a "
        "tuple with one `(num_image_tokens, hidden_size)` tensor per image."
    )
    def get_image_features(
        self,
        pixel_values: torch.Tensor,
        image_token_pooling: torch.Tensor,
        image_grids: torch.Tensor,
        image_position_ids: torch.Tensor,
        image_num_crops: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | Molmo3ImageFeaturesOutput:
        r"""
        image_position_ids (`torch.Tensor` of shape `(num_crops, num_patches, 3)`):
            The (time, row, column) position of each ViT patch.
        """
        image_outputs: BaseModelOutputWithPooling = self.vision_tower(pixel_values, **kwargs)
        patch_features = torch.cat(
            [
                image_outputs.hidden_states[layer + 1 if layer >= 0 else layer]
                for layer in self.config.adapter_config.vision_feature_layer
            ],
            dim=-1,
        )

        # Difference from Molmo2: position embeddings are added before pooling
        position_embeddings = self.patch_position_embedding(image_position_ids.clamp(min=0))
        patch_features = patch_features + position_embeddings.to(patch_features.dtype)
        split_sizes = image_grids[:, 0] * image_grids[:, 1] + image_grids[:, 2] * image_grids[:, 3]
        # As in Molmo2, the pooling indices of each image index its own patches
        if image_grids.shape[0] > 1:
            if image_num_crops is None:
                raise ValueError(
                    "`image_num_crops` is required for more than one image, because each image's `image_token_pooling` "
                    "indexes only that image's patches."
                )
            patches_per_image = image_num_crops * pixel_values.shape[-2]
            offsets = (patches_per_image.cumsum(0) - patches_per_image).repeat_interleave(
                split_sizes, output_size=image_token_pooling.shape[0]
            )
            image_token_pooling = torch.where(
                image_token_pooling >= 0, image_token_pooling + offsets[:, None], image_token_pooling
            )
        pooled_features = self.multi_modal_projector(patch_features, image_token_pooling).last_hidden_state
        return Molmo3ImageFeaturesOutput(
            last_hidden_state=image_outputs.last_hidden_state,
            pooler_output=torch.split(pooled_features, split_sizes.tolist()),
            hidden_states=image_outputs.hidden_states,
            attentions=image_outputs.attentions,
            patch_features=patch_features,
            token_pooling=image_token_pooling,
        )

    @can_return_tuple
    @auto_docstring(
        custom_intro="Obtains pooled video features from the vision tower and the adapter: the `pooler_output` is a "
        "tuple with one `(num_video_tokens, hidden_size)` tensor per video."
    )
    def get_video_features(
        self,
        pixel_values_videos: torch.Tensor,
        video_token_pooling: torch.Tensor,
        video_grids: torch.Tensor,
        video_position_ids: torch.Tensor,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | Molmo3ImageFeaturesOutput:
        r"""
        video_position_ids (`torch.Tensor` of shape `(num_frames, num_patches, 3)`):
            The (time, row, column) position of each ViT patch.
        """
        # Video frames only go through the low-res path: `num_frames` frames of `rows x cols` tokens, no high-res crops.
        num_frames, rows, cols = video_grids.unbind(-1)
        image_grids = torch.stack([num_frames * rows, cols, torch.zeros_like(cols), torch.zeros_like(cols)], dim=-1)
        return self.get_image_features(
            pixel_values_videos, video_token_pooling, image_grids, video_position_ids, num_frames, **kwargs
        )

    def get_placeholder_mask(
        self, input_ids: torch.LongTensor, inputs_embeds: torch.Tensor, image_features: torch.Tensor
    ):
        """
        Obtains multimodal placeholder mask from `input_ids` or `inputs_embeds`, and checks that the placeholder token
        count is equal to the length of multimodal features. If the lengths are different, an error is raised. The
        placeholders are the high- and low-resolution image tokens, which are also used for video frames.
        """
        image_token_ids = torch.tensor(
            [self.config.image_patch_id, self.config.image_low_res_id], dtype=torch.long, device=inputs_embeds.device
        )
        if input_ids is None:
            special_image_mask = inputs_embeds[..., None, :] == self.get_input_embeddings()(image_token_ids)
            special_image_mask = special_image_mask.all(-1).any(-1)
        else:
            special_image_mask = (input_ids[..., None] == image_token_ids).any(-1)

        n_image_tokens = special_image_mask.sum()
        n_image_features = image_features.shape[0]
        special_image_mask = special_image_mask.unsqueeze(-1).to(inputs_embeds.device)
        torch_compilable_check(
            n_image_tokens * inputs_embeds.shape[-1] == image_features.numel(),
            f"Image features and image tokens do not match, tokens: {n_image_tokens}, features: {n_image_features}",
        )
        return special_image_mask

    @can_return_tuple
    @auto_docstring
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_token_pooling: torch.Tensor | None = None,
        image_grids: torch.Tensor | None = None,
        image_num_crops: torch.Tensor | None = None,
        image_position_ids: torch.Tensor | None = None,
        grounding_indices: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        cache: Cache | None = None,
        mm_token_type_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        mm_encoder_outputs: dict[str, Molmo3ImageFeaturesOutput] | None = None,
        grounding_state: Molmo3GroundingState | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | Molmo3ModelOutputWithPast:
        r"""
        image_position_ids (`torch.Tensor` of shape `(num_crops, num_patches, 3)`, *optional*):
            The (time, row, column) position of each ViT patch of the image crops or video frames.
        grounding_indices (`torch.LongTensor` of shape `(batch_size, sequence_length, 3)`, *optional*):
            The `(pooled_patch_index, subpatch_index, location)` selected at each grounding token of `input_ids`, -1
            elsewhere (see [`Molmo3GroundingEmbedding.forward`]). The processor computes them for the points and masks
            of the prompt. Each selection is added to the embedding of the token after it.
        grounding_state (`Molmo3GroundingState`, *optional*):
            The pointing and segmentation state of a generation, created by [`~Molmo3ForConditionalGeneration.generate`].
            The forward pass returns the grounding image features at prefill and the queries for the last token.
        """
        # Both may be given: inputs_embeds are used as they are, and input_ids locate the image and grounding
        # tokens, which the grounding head needs
        if input_ids is None and inputs_embeds is None:
            raise ValueError("You must specify input_ids, inputs_embeds, or both")
        if pixel_values is not None and mm_encoder_outputs is not None:
            raise ValueError("You cannot specify both pixel_values and mm_encoder_outputs at the same time")
        if grounding_indices is not None and input_ids is None:
            raise ValueError("grounding_indices need input_ids to locate the grounding tokens")

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        # The processor packs image crops and video frames in prompt order.
        mm_encoder_outputs = mm_encoder_outputs if mm_encoder_outputs is not None else {}
        if mm_encoder_outputs.get("image") is None and pixel_values is not None:
            mm_encoder_outputs["image"] = self.get_image_features(
                pixel_values=pixel_values,
                image_token_pooling=image_token_pooling,
                image_grids=image_grids,
                image_position_ids=image_position_ids,
                image_num_crops=image_num_crops,
                return_dict=True,
            )
        image_outputs = mm_encoder_outputs.get("image")
        if image_outputs is not None and mm_token_type_ids is None:
            raise ValueError(
                "`mm_token_type_ids` is required with images or videos: the tokens of each image attend to each other "
                "bidirectionally. The processor returns them."
            )

        image_features = patch_features = token_pooling = subpatch_features = pooled_patch_offsets = None
        if image_outputs is not None:
            image_features = torch.cat(image_outputs.pooler_output, dim=0).to(inputs_embeds.device)
            special_image_mask = self.get_placeholder_mask(input_ids, inputs_embeds, image_features)
            inputs_embeds = inputs_embeds.masked_scatter(special_image_mask, image_features.to(inputs_embeds.dtype))
            if grounding_indices is not None or grounding_state is not None:
                patch_features = image_outputs.patch_features.to(inputs_embeds.device)
                token_pooling, subpatch_features, pooled_patch_offsets = self.grounding_subpatch_proj(
                    patch_features,
                    image_outputs.token_pooling.to(inputs_embeds.device),
                    special_image_mask[..., 0],
                )

            if grounding_indices is not None:
                inputs_embeds = self.grounding_embed(
                    inputs_embeds,
                    input_ids,
                    grounding_indices,
                    image_features,
                    subpatch_features,
                    pooled_patch_offsets,
                    is_prefill=True,
                )
        elif grounding_state is not None and grounding_state.last_input_ids is not None:
            image_encoder_output = grounding_state.image_encoder_output
            inputs_embeds = self.grounding_embed(
                inputs_embeds,
                grounding_state.last_input_ids[:, None],
                grounding_state.last_grounding_indices[:, None],
                image_encoder_output.pooled_patch_features,
                image_encoder_output.subpatch_features,
                image_encoder_output.pooled_patch_offsets,
                is_prefill=False,
            )

        mask_kwargs = {
            "config": self.config.get_text_config(),
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "cache": cache,
            "position_ids": position_ids,
        }

        # Only the prompt has image tokens, so the decoding steps are causal
        is_prefill = cache is None or not cache.is_initialized or image_outputs is not None
        if mm_token_type_ids is not None and is_prefill:
            mask_kwargs["block_sequence_ids"] = get_block_sequence_ids_for_mask(
                mm_token_type_ids, device=inputs_embeds.device
            )
        causal_mask = create_causal_mask(**mask_kwargs)

        outputs = self.language_model(
            attention_mask=causal_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )

        grounding_outputs = None
        if grounding_state is not None:
            grounding_outputs = self.grounding(
                outputs.pre_norm_last_hidden_state,
                input_ids=input_ids,
                image_features=image_features,
                patch_features=patch_features,
                token_pooling=token_pooling,
                subpatch_features=subpatch_features,
                pooled_patch_offsets=pooled_patch_offsets,
            )

        return Molmo3ModelOutputWithPast(
            last_hidden_state=outputs.last_hidden_state,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=mm_encoder_outputs.get("image"),
            grounding_outputs=grounding_outputs,
        )


@auto_docstring(
    custom_intro="""
    The Molmo3 model which consists of a vision backbone, a pooling adapter, a language model with a language modeling
    head, and a grounding head for pointing and segmentation.
    """
)
class Molmo3ForConditionalGeneration(Molmo3GenerationMixin, Molmo2ForConditionalGeneration):
    @auto_docstring
    def get_image_features(
        self,
        pixel_values: torch.Tensor,
        image_token_pooling: torch.Tensor,
        image_grids: torch.Tensor,
        image_position_ids: torch.Tensor,
        image_num_crops: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        r"""
        image_position_ids (`torch.Tensor` of shape `(num_crops, num_patches, 3)`):
            The (time, row, column) position of each ViT patch.
        """
        return self.model.get_image_features(
            pixel_values, image_token_pooling, image_grids, image_position_ids, image_num_crops, **kwargs
        )

    @auto_docstring
    def get_video_features(
        self,
        pixel_values_videos: torch.Tensor,
        video_token_pooling: torch.Tensor,
        video_grids: torch.Tensor,
        video_position_ids: torch.Tensor,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        r"""
        video_position_ids (`torch.Tensor` of shape `(num_frames, num_patches, 3)`):
            The (time, row, column) position of each ViT patch.
        """
        return self.model.get_video_features(
            pixel_values_videos, video_token_pooling, video_grids, video_position_ids, **kwargs
        )

    @can_return_tuple
    @auto_docstring
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        pixel_values: torch.Tensor | None = None,
        image_token_pooling: torch.Tensor | None = None,
        image_grids: torch.Tensor | None = None,
        image_num_crops: torch.Tensor | None = None,
        image_position_ids: torch.Tensor | None = None,
        grounding_indices: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        mm_token_type_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        mm_encoder_outputs: dict[str, Molmo3ImageFeaturesOutput] | None = None,
        grounding_state: Molmo3GroundingState | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | Molmo3CausalLMOutputWithPast:
        r"""
        image_position_ids (`torch.Tensor` of shape `(num_crops, num_patches, 3)`, *optional*):
            The (time, row, column) position of each ViT patch of the image crops or video frames.
        grounding_indices (`torch.LongTensor` of shape `(batch_size, sequence_length, 3)`, *optional*):
            The `(pooled_patch_index, subpatch_index, location)` selected at each grounding token of `input_ids`, -1
            elsewhere (see [`Molmo3GroundingEmbedding.forward`]). The processor computes them for the points and masks
            of the prompt. Each selection is added to the embedding of the token after it.
        grounding_state (`Molmo3GroundingState`, *optional*):
            The pointing and segmentation state of a generation, created by [`~Molmo3ForConditionalGeneration.generate`].
            The forward pass returns the grounding image features at prefill and the queries for the last token.
            In a manual decoding loop, call `model.update_grounding_state(outputs, grounding_state)` before
            applying logits processors or feeding the next token. `generate` does this automatically.

        Example:

        ```python
        >>> from transformers import AutoProcessor, Molmo3ForConditionalGeneration
        >>> from transformers.image_utils import load_image

        >>> model = Molmo3ForConditionalGeneration.from_pretrained("allenai/Molmo3-4B", device_map="auto")
        >>> processor = AutoProcessor.from_pretrained("allenai/Molmo3-4B")

        >>> url = "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.19.3/skimage/data/coffee.png"
        >>> image = load_image(url)
        >>> messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Point to the spoon."}]}]
        >>> prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
        >>> inputs = processor(images=[image], text=prompt, return_tensors="pt").to(model.device)

        >>> output = model.generate(**inputs, max_new_tokens=64, return_dict_in_generate=True)
        >>> generated_ids = output.sequences[:, inputs["input_ids"].shape[1] :]
        >>> target_sizes = [[(image.height, image.width)]]
        >>> processor.post_process_grounding(generated_ids, output.grounding, inputs, target_sizes=target_sizes)
        ```"""
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_token_pooling=image_token_pooling,
            image_grids=image_grids,
            image_num_crops=image_num_crops,
            image_position_ids=image_position_ids,
            grounding_indices=grounding_indices,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            mm_token_type_ids=mm_token_type_ids,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            mm_encoder_outputs=mm_encoder_outputs,
            grounding_state=grounding_state,
            **kwargs,
        )

        hidden_states = slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep)
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.vocab_size, **kwargs)

        return Molmo3CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
            grounding_outputs=outputs.grounding_outputs,
        )

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def prepare_inputs_for_generation(
        self, input_ids, inputs_embeds=None, use_cache=True, is_first_iteration=False, **kwargs
    ):
        model_inputs = GenerationMixin.prepare_inputs_for_generation(
            self,
            input_ids,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            is_first_iteration=is_first_iteration,
            **kwargs,
        )
        if is_first_iteration and model_inputs.get("inputs_embeds") is not None and input_ids.shape[1] > 0:
            # `GenerationMixin` drops `input_ids` when prefilling from `inputs_embeds`, but the grounding head reads the
            # positions of the image tokens from them
            model_inputs["input_ids"] = input_ids[:, -model_inputs["inputs_embeds"].shape[1] :]
        if is_first_iteration or not use_cache:
            # The block mask reads them by position, so a prefill chunk needs them from the start of the sequence
            model_inputs["mm_token_type_ids"] = kwargs.get("mm_token_type_ids")
        else:
            model_inputs["mm_token_type_ids"] = None
        if not is_first_iteration and use_cache:
            # Only read at prefill
            for key in (
                "image_position_ids",
                "grounding_indices",
            ):
                model_inputs.pop(key, None)
        return model_inputs

    @staticmethod
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def create_masks_for_generate(
        config: PreTrainedConfig,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None,
        cache: Cache | None,
        position_ids: torch.Tensor | None,
        mm_token_type_ids: torch.Tensor | None = None,
        is_first_iteration: bool | None = False,
        **kwargs,
    ) -> dict:
        mask_kwargs = {
            "config": config.get_text_config(),
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "cache": cache,
            "position_ids": position_ids,
        }
        # Only the prompt has image tokens, so the decoding steps are causal
        if mm_token_type_ids is not None and is_first_iteration:
            mask_kwargs["block_sequence_ids"] = get_block_sequence_ids_for_mask(
                mm_token_type_ids, device=inputs_embeds.device
            )
        return create_masks_for_generate(**mask_kwargs)


def get_image_position_ids(
    token_pooling: torch.Tensor, image_grid: list[int], pooling_size: list[int], num_patches: int
) -> torch.Tensor:
    """The `(time, row, column)` of each ViT patch of an image: time 0 for the global crop, time 1 and the position in
    the resized image for the high-resolution crops, zeros for the overlap margins, which no image token pools."""
    low_res_rows, low_res_cols, rows, cols = image_grid
    pooling_h, pooling_w = pooling_size
    position_ids = token_pooling.new_zeros(num_patches, 3)
    views = [(0, low_res_rows, low_res_cols), (low_res_rows * low_res_cols, rows, cols)]
    for time, (start, view_rows, view_cols) in enumerate(views):
        patch_grid = token_pooling[start : start + view_rows * view_cols]
        patch_grid = patch_grid.reshape(view_rows, view_cols, pooling_h, pooling_w).permute(0, 2, 1, 3)
        patch_grid = patch_grid.reshape(view_rows * pooling_h, view_cols * pooling_w)
        patch_rows, patch_cols = (patch_grid >= 0).nonzero(as_tuple=True)
        position_ids[patch_grid[patch_rows, patch_cols].long()] = torch.stack(
            [torch.full_like(patch_rows, time), patch_rows - patch_rows.min(), patch_cols - patch_cols.min()], dim=-1
        ).to(position_ids.dtype)
    return position_ids


@auto_docstring
class Molmo3ImageProcessor(Molmo2ImageProcessor):
    model_input_names = [
        "pixel_values",
        "image_token_pooling",
        "image_grids",
        "image_num_crops",
        "image_position_ids",
    ]

    def _preprocess(
        self,
        images: list["torch.Tensor"],
        do_resize: bool,
        size: SizeDict,
        resample: PILImageResampling,
        do_rescale: bool,
        rescale_factor: float,
        do_normalize: bool,
        image_mean: list[float],
        image_std: list[float],
        do_convert_rgb: bool,
        max_crops: int,
        overlap_margins: list[int],
        patch_size: int,
        pooling_size: list[int],
        disable_grouping: bool | None,
        return_tensors: str | TensorType | None,
        **kwargs,
    ) -> BatchFeature:
        if size.height != size.width:
            raise ValueError(f"Molmo3 only supports a square `size`, got height={size.height}, width={size.width}.")
        crop_size = size.height
        image_pooling_h, image_pooling_w = pooling_size

        # Group images by shape and process each unique shape as a single batch (the tiling and all
        # patch/pooling indices are shape-dependent only), then restore the original order.
        device = images[0].device
        grouped_images, grouped_index = group_images_by_shape(images, disable_grouping=disable_grouping)

        grids_grouped: dict = {}
        patches_grouped: dict = {}
        pooled_grouped: dict = {}
        position_ids_grouped: dict = {}
        for shape, stacked_images in grouped_images.items():
            image_grid, patches, pooled_indices = self._image_batch_to_patches_and_grids(
                stacked_images,
                max_crops=max_crops,
                overlap_margins=overlap_margins,
                crop_size=crop_size,
                resample=resample,
                do_rescale=do_rescale,
                rescale_factor=rescale_factor,
                do_normalize=do_normalize,
                image_mean=image_mean,
                image_std=image_std,
                image_patch_size=patch_size,
                image_pooling_w=image_pooling_w,
                image_pooling_h=image_pooling_h,
            )
            grids_grouped[shape] = image_grid
            patches_grouped[shape] = patches
            pooled_grouped[shape] = pooled_indices
            # Difference to Molmo2, which has no position ids
            num_images, num_crops, patches_per_crop = patches.shape[:3]
            position_ids = get_image_position_ids(
                pooled_indices[0], image_grid[0].tolist(), pooling_size, num_crops * patches_per_crop
            )
            position_ids_grouped[shape] = position_ids.reshape(1, num_crops, patches_per_crop, 3).expand(
                num_images, -1, -1, -1
            )

        grids = reorder_images(grids_grouped, grouped_index)
        patches = reorder_images(patches_grouped, grouped_index)
        pooled = reorder_images(pooled_grouped, grouped_index)
        position_ids = reorder_images(position_ids_grouped, grouped_index)

        data = {
            "pixel_values": torch.cat(patches, dim=0),
            "image_token_pooling": torch.cat(pooled, dim=0),
            "image_grids": torch.stack(grids, dim=0),
            "image_num_crops": torch.tensor([crops.shape[0] for crops in patches], dtype=torch.int64, device=device),
            "image_position_ids": torch.cat(position_ids, dim=0).long(),
            # (height, width) of each image before resizing, to read points given in pixels
            "image_sizes": torch.tensor([image.shape[-2:] for image in images], dtype=torch.int64, device=device),
        }
        return BatchFeature(data=data, tensor_type=return_tensors)


class Molmo3VideoProcessorKwargs(Molmo2VideoProcessorKwargs, total=False):
    pass


@auto_docstring
class Molmo3VideoProcessor(Molmo2VideoProcessor):
    do_resize = True
    do_rescale = True
    do_normalize = True
    do_convert_rgb = True
    num_frames = 128
    model_input_names = ["pixel_values_videos", "video_token_pooling", "video_grids", "video_position_ids"]

    def sample_frames(
        self,
        metadata: VideoMetadata,
        num_frames: int | None = None,
        fps: int | float | None = None,
        max_fps: int | float | None = None,
        **kwargs,
    ):
        if fps is not None and num_frames is not None:
            raise ValueError("`num_frames` and `fps` are mutually exclusive arguments, please use only one!")

        max_fps = max_fps if max_fps is not None else self.max_fps

        if metadata.fps is None:
            metadata.fps = fps if fps is not None else max_fps
            logger.warning_once(
                "Molmo3 inserts frame timestamps into video prompts, but the input video's `fps` was not provided "
                f"or could not be inferred. Defaulting to `fps={metadata.fps}`. Please provide `video_metadata` "
                "for more accurate timestamps."
            )
        if metadata.duration is None:
            metadata.duration = metadata.total_num_frames / metadata.fps

        # Difference to Molmo2: evenly spaced frames from the first one, without adding the last frame
        if fps is not None:
            target_num_frames = int(metadata.duration * fps)
        else:
            target_num_frames = num_frames if num_frames is not None else self.num_frames
            if max_fps is not None and metadata.fps > max_fps:
                target_num_frames = min(target_num_frames, int(metadata.duration * max_fps))

        target_num_frames = max(min(target_num_frames, metadata.total_num_frames), 1)
        total = metadata.total_num_frames
        return torch.arange(0, total, total / target_num_frames).int()

    def _preprocess(
        self,
        videos: list["torch.Tensor"],
        size: SizeDict,
        resample: PILImageResampling | None,
        do_rescale: bool,
        rescale_factor: float,
        do_normalize: bool,
        image_mean: float | list[float] | None,
        image_std: float | list[float] | None,
        patch_size: int,
        pooling_size: list[int],
        return_tensors: str | TensorType | None = None,
        **kwargs,
    ) -> BatchFeature:
        if size.height != size.width:
            raise ValueError(f"Molmo3 only supports a square `size`, got height={size.height}, width={size.width}.")
        crop_size = size.height
        image_pooling_h, image_pooling_w = pooling_size

        all_crops: list[torch.Tensor] = []
        all_pooled: list[torch.Tensor] = []
        all_grids: list[torch.Tensor] = []
        all_position_ids: list[torch.Tensor] = []

        for video in videos:
            image_grid, patches, pooling_indices = self._build_video_patches(
                video,
                crop_size=crop_size,
                resample=resample,
                do_rescale=do_rescale,
                rescale_factor=rescale_factor,
                do_normalize=do_normalize,
                image_mean=image_mean,
                image_std=image_std,
                image_patch_size=patch_size,
                image_pooling_h=image_pooling_h,
                image_pooling_w=image_pooling_w,
            )
            num_frames, patches_per_frame = patches.shape[:2]
            frame_offsets = torch.arange(num_frames, device=pooling_indices.device).view(-1, 1, 1) * patches_per_frame
            pooled_indices = torch.where(pooling_indices >= 0, pooling_indices + frame_offsets, pooling_indices)
            all_pooled.append(pooled_indices.reshape(-1, pooling_indices.shape[-1]))
            all_crops.append(patches)

            all_grids.append(torch.tensor([num_frames, image_grid[0], image_grid[1]], dtype=torch.int64))

            # Difference to Molmo2: the (time, row, column) of each ViT patch, the frame index and the patch grid
            patches_per_side = crop_size // patch_size
            frame_grid = torch.meshgrid(
                torch.arange(num_frames, device=patches.device),
                torch.arange(patches_per_side, device=patches.device),
                torch.arange(patches_per_side, device=patches.device),
                indexing="ij",
            )
            all_position_ids.append(torch.stack(frame_grid, dim=-1).reshape(num_frames, patches_per_frame, 3))

        data = {
            "pixel_values_videos": torch.cat(all_crops, dim=0),
            "video_token_pooling": torch.cat(all_pooled, dim=0),
            "video_grids": torch.stack(all_grids, dim=0),
            "video_position_ids": torch.cat(all_position_ids, dim=0),
            # (height, width) of the frames of each video before resizing, to read points given in pixels
            "video_sizes": torch.tensor([video.shape[-2:] for video in videos], dtype=torch.int64),
        }
        return BatchFeature(data, tensor_type=return_tensors)


GROUNDING_TAGS = ("points3d", "pointsn", "points", "trace", "tracks", "bboxes", "seg", "box3d", "dopoints")
POINT_TAG_TYPES = {"points": "points", "trace": "trace", "points3d": "points_3d", "pointsn": "points_normal"}
# Each pattern captures the tag name, its `coords` and its label. Boxes and tracks may hold nested tags.
GROUNDING_TAG_PATTERNS = (
    re.compile(r'<(tracks|bboxes|box3d) coords="([^"]+)">(.*?)</(?:tracks|bboxes|seg|point|box3d)>', re.DOTALL),
    re.compile(r'<(points|trace) coords="([^"]+)"(?:/>|>(?:([^<]*)</(?:points?|trace)>)?)'),
    re.compile(r'<(seg|points3d|pointsn) coords="([^"]+)"(?:/>|>(?:([^<]*)</\1>)?)'),
)
NUMBER_PATTERN = re.compile(r"-?\d+(?:\.\d+)?")
POINT_ID_PATTERN = re.compile(r" ?([0-9]+)")
POINT_DEPTH_PATTERN = re.compile(r"\s*\d+\s+1\s+(\d+(?:\.\d+)?)")
POINT_NORMAL_PATTERN = re.compile(r"\s*\d+\s+([12])\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)")
CAMERA_PATTERN = re.compile(r"<camera\s+hfov=(\d+(?:\.\d+)?)\s+vfov=(\d+(?:\.\d+)?)\s*/?>")


# Not a Molmo2Processor: Molmo3 has a single prompt format, and adds grounding
@auto_docstring
class Molmo3Processor(ProcessorMixin):
    videos_kwargs = {"return_metadata": True}
    return_mm_token_type_ids = True

    def __init__(
        self,
        image_processor=None,
        video_processor=None,
        tokenizer=None,
        chat_template: str | None = None,
        subpatch_location_size: int = 4,
        **kwargs,
    ):
        r"""
        subpatch_location_size (`int`, *optional*, defaults to 4):
            Side length of the square grid of grounding locations within each subpatch (one ViT patch), as in
            [`Molmo3Config`].
        """
        self.subpatch_location_size = subpatch_location_size
        self.image_token = tokenizer.image_token
        self.video_token = tokenizer.video_token
        self.image_token_id = tokenizer.image_token_id
        self.video_token_id = tokenizer.video_token_id
        self.image_token_ids = tokenizer.convert_tokens_to_ids(
            [
                tokenizer.image_patch_token,
                tokenizer.image_col_token,
                tokenizer.image_start_token,
                tokenizer.low_res_image_start_token,
                tokenizer.frame_start_token,
                tokenizer.image_end_token,
                tokenizer.frame_end_token,
                tokenizer.image_low_res_token,
            ]
        )
        super().__init__(image_processor, video_processor, tokenizer, chat_template=chat_template)

    @property
    def model_input_names(self):
        # Videos are given to the model as images
        return (
            self.tokenizer.model_input_names
            + self.image_processor.model_input_names
            + ["mm_token_type_ids", "grounding_indices"]
        )

    @auto_docstring
    def __call__(
        self,
        images: ImageInput | None = None,
        text: TextInput | PreTokenizedInput | list[TextInput] | list[PreTokenizedInput] | None = None,
        videos: VideoInput | None = None,
        grounding: list | None = None,
        **kwargs: Unpack[ProcessingKwargs],
    ) -> BatchFeature:
        r"""
        grounding (`list[list[dict]]`, *optional*):
            For each text, what its points and masks point at, in order. Each entry is the `grounding` of an earlier
            answer, as [`~Molmo3Processor.parse_response`] stores it in the message (`{"point_indices",
            "mask_indices"}`), or the content of a `points` block (`{"coordinates": [{"mm_ix", "x", "y"}, ...]}`, in
            pixels of the original image; `x_norm` and `y_norm` for fractions of its size, and `time` instead of
            `mm_ix` for a video). [`~ProcessorMixin.apply_chat_template`] collects them from the chat. They become
            `grounding_indices`: each selection at the position of its grounding token, -1 elsewhere.
        """
        if text is None and grounding is not None:
            raise ValueError("`grounding` cannot be set without `text`")
        if isinstance(text, str):
            text = [text]
        if grounding is not None and len(grounding) != len(text):
            raise ValueError(f"Got {len(grounding)} groundings for {len(text)} texts.")

        # The video metadata gives the frame times that points on a video are read with
        return_metadata = kwargs.pop("return_metadata", False)
        outputs = super().__call__(images=images, text=text, videos=videos, return_metadata=True, **kwargs)
        video_metadata = outputs.pop("video_metadata", [])
        image_sizes = iter(torch.as_tensor(outputs.pop("image_sizes", [])).tolist())
        video_sizes = iter(torch.as_tensor(outputs.pop("video_sizes", [])).tolist())

        visual_tokens = None
        if text is not None:
            visual_pattern = f"{re.escape(self.image_token)}|{re.escape(self.video_token)}"
            visual_tokens = [re.findall(visual_pattern, prompt) for prompt in text]
        self._pack_visual_inputs(outputs, visual_tokens)

        if text is not None:
            visuals = [[] for _ in text]
            has_points = any("coordinates" in entry for entry in chain.from_iterable(grounding or []))
            if has_points and "image_grids" in outputs:
                sizes = [
                    next(image_sizes if token == self.image_token else video_sizes)
                    for token in chain.from_iterable(visual_tokens)
                ]
                visuals = self._get_visuals(outputs, sizes, video_metadata)
            outputs["grounding_indices"] = self._get_grounding_indices(outputs["input_ids"], grounding, visuals)
        if return_metadata and videos is not None:
            outputs["video_metadata"] = video_metadata
        return BatchFeature(
            dict(outputs),
            tensor_type=kwargs.get("return_tensors"),
            skip_tensor_conversion=self.skip_tensor_conversion,
        )

    def _pack_visual_inputs(self, outputs: BatchFeature, visual_tokens: list[list[str]] | None):
        """Gives videos to the model as images, in the order of the placeholders, and continues the time positions
        across the images and videos of each prompt."""
        names = ("pixel_values", "image_token_pooling", "image_grids", "image_num_crops", "image_position_ids")
        streams = {}
        if "pixel_values" in outputs:
            streams[self.image_token] = {name: torch.as_tensor(outputs.pop(name)) for name in names}
        if "pixel_values_videos" in outputs:
            num_frames, rows, cols = torch.as_tensor(outputs.pop("video_grids")).unbind(-1)
            # A video is `num_frames` views of `rows x cols` tokens, without high-resolution crops
            streams[self.video_token] = {
                "pixel_values": torch.as_tensor(outputs.pop("pixel_values_videos")),
                "image_token_pooling": torch.as_tensor(outputs.pop("video_token_pooling")),
                "image_grids": torch.stack(
                    [num_frames * rows, cols, torch.zeros_like(cols), torch.zeros_like(cols)], -1
                ),
                "image_num_crops": num_frames,
                "image_position_ids": torch.as_tensor(outputs.pop("video_position_ids")),
            }
        if not streams:
            return

        if visual_tokens is not None:
            # An image takes two time steps (global crop, high-resolution crops) and a video one per frame
            time_offsets = {token: [] for token in streams}
            for prompt_tokens in visual_tokens:
                time = 0
                for token in prompt_tokens:
                    num_crops = streams[token]["image_num_crops"][len(time_offsets[token])]
                    time_offsets[token].append(time)
                    time += 2 if token == self.image_token else int(num_crops)
            for token, stream in streams.items():
                position_ids = stream["image_position_ids"]
                offsets = torch.tensor(time_offsets[token], device=position_ids.device)
                position_ids[..., 0] += offsets.repeat_interleave(stream["image_num_crops"])[:, None]

        if len(streams) == 1:
            outputs.update(next(iter(streams.values())))
            return

        if visual_tokens is None:
            visual_tokens = [[token] * len(stream["image_grids"]) for token, stream in streams.items()]
        visuals = {}
        for token, stream in streams.items():
            grids, num_crops = stream["image_grids"], stream["image_num_crops"].tolist()
            num_tokens = (grids[:, 0] * grids[:, 1] + grids[:, 2] * grids[:, 3]).tolist()
            visuals[token] = zip(
                stream["pixel_values"].split(num_crops),
                stream["image_position_ids"].split(num_crops),
                stream["image_token_pooling"].split(num_tokens),
                grids,
            )
        pixel_values, position_ids, token_pooling, grids = zip(
            *(next(visuals[token]) for token in chain.from_iterable(visual_tokens))
        )
        # Images pool fewer ViT patches per token than videos
        num_subpatches = max(pooling.shape[1] for pooling in token_pooling)
        token_pooling = [F.pad(pooling, (0, num_subpatches - pooling.shape[1]), value=-1) for pooling in token_pooling]
        outputs.update(
            {
                "pixel_values": torch.cat(pixel_values),
                "image_token_pooling": torch.cat(token_pooling),
                "image_grids": torch.stack(grids),
                "image_num_crops": torch.tensor([len(crops) for crops in pixel_values], device=grids[0].device),
                "image_position_ids": torch.cat(position_ids),
            }
        )

    def replace_image_token(self, image_inputs: dict, image_idx: int, **kwargs) -> str:
        tokenizer = self.tokenizer
        low_res_rows, low_res_cols, rows, cols = image_inputs["image_grids"][image_idx].tolist()
        low_res_tokens = (
            tokenizer.low_res_image_start_token
            + tokenizer.image_low_res_token * (low_res_rows * low_res_cols)
            + tokenizer.image_end_token
        )
        high_res_tokens = (
            tokenizer.image_start_token
            + (tokenizer.image_patch_token * cols + tokenizer.image_col_token) * rows
            + tokenizer.image_end_token
        )
        return low_res_tokens + high_res_tokens

    def replace_video_token(self, video_inputs: dict, video_idx: int, **kwargs) -> str:
        tokenizer = self.tokenizer
        num_frames, rows, cols = video_inputs["video_grids"][video_idx].tolist()
        timestamps = self._get_frame_timestamps(video_inputs["video_metadata"][video_idx], num_frames)
        frame_tokens = tokenizer.image_patch_token * (rows * cols)
        frames = " ".join(f"{timestamp:.1f} " + frame_tokens for timestamp in timestamps)
        return tokenizer.frame_start_token + frames + tokenizer.frame_end_token

    def _get_frame_timestamps(self, metadata: VideoMetadata, num_frames: int) -> list[float]:
        fps = metadata.fps
        if fps is None:
            fps = self.video_processor.max_fps
            logger.warning_once(
                "Molmo3 inserts frame timestamps into video prompts, but the input video's `fps` was not provided or "
                f"could not be inferred. Defaulting to `fps={fps}`. Please provide `video_metadata` for more accurate "
                "timestamps."
            )
        frames_indices = metadata.frames_indices if metadata.frames_indices is not None else range(num_frames)
        return [index / fps for index in frames_indices]

    def create_mm_token_type_ids(self, input_ids: list) -> list[list[int]]:
        # Video frames use the image tokens, so a video is told apart by its span from `<frame_start>` to `<frame_end>`
        image_token_ids = torch.tensor(self.image_token_ids)
        mm_token_type_ids = []
        for ids in input_ids:
            ids = torch.as_tensor(ids)
            is_end = ids == self.tokenizer.frame_end_token_id
            is_video = (ids == self.tokenizer.frame_start_token_id).cumsum(-1) > is_end.cumsum(-1) - is_end.long()
            mm_token_type_ids.append((torch.isin(ids, image_token_ids) * torch.where(is_video, 2, 1)).tolist())
        return mm_token_type_ids

    def _get_num_multimodal_tokens(self, image_sizes=None, video_sizes=None, **kwargs):
        """
        Computes the number of placeholder tokens needed for multimodal inputs with the given sizes.

        Args:
            image_sizes (`list[list[int]]`, *optional*):
                The input sizes formatted as (height, width) per each image.
            video_sizes (`list[list[int]]`, *optional*):
                The input sizes formatted as (num_frames, height, width) per each video.

        Returns:
            `MultiModalData`: A `MultiModalData` object holding number of tokens per each of the provided
            input modalities, along with other useful data.
        """
        vision_data = {}
        merged_kwargs = self._merge_kwargs(**kwargs)
        if image_sizes is not None:
            num_image_tokens, num_image_patches = [], []
            for image_size in image_sizes:
                image_grid, num_crops = self.image_processor.get_image_grid_and_crops(
                    *image_size, merged_kwargs["images_kwargs"]
                )
                # The tokens of the low-resolution view followed by those of the high-resolution view
                low_res_rows, low_res_cols, rows, cols = image_grid
                num_image_tokens.append(low_res_rows * low_res_cols + rows * cols)
                num_image_patches.append(num_crops)
            vision_data.update({"num_image_tokens": num_image_tokens, "num_image_patches": num_image_patches})

        if video_sizes is not None:
            videos_kwargs = self.video_processor._merge_and_standardize_kwargs(**merged_kwargs["videos_kwargs"])
            pooling_h, pooling_w = videos_kwargs["pooling_size"]
            # Every frame is resized to `size`, so the count doesn't depend on the video's own size
            rows = math.ceil(videos_kwargs["size"]["height"] // videos_kwargs["patch_size"] / pooling_h)
            cols = math.ceil(videos_kwargs["size"]["width"] // videos_kwargs["patch_size"] / pooling_w)
            vision_data["num_video_tokens"] = [num_frames * rows * cols for num_frames, _, _ in video_sizes]
        return MultiModalData(**vision_data)

    def _multimodal_inputs_from_conversations(self, conversations, *args, **kwargs):
        """Also collects, for each chat, the `grounding` of its assistant messages and its `points` content blocks, in
        order, which `__call__` turns into `grounding_indices`."""
        batch_images, batch_videos, batch_audios, additional_inputs = super()._multimodal_inputs_from_conversations(
            conversations, *args, **kwargs
        )

        groundings = []
        for conversation in conversations:
            sample_grounding = []
            for message in conversation:
                if message.get("grounding") is not None:
                    sample_grounding.append(message["grounding"])
                content = message.get("content")
                if not isinstance(content, str):
                    sample_grounding.extend(block for block in content or [] if block.get("type") == "points")
            groundings.append(sample_grounding)
        if any(groundings):
            additional_inputs["grounding"] = groundings
        return batch_images, batch_videos, batch_audios, additional_inputs

    def _get_visuals(self, inputs, sizes: list | None = None, video_metadata: list | None = None) -> list[list[dict]]:
        """The images and videos of each prompt, in order, read from the model inputs. `positions` is the
        `(frame, row, column)` on the patch grid of the ViT patch in each slot of each pooled patch, -1 where a point
        cannot be: low-resolution tokens and padding."""
        tokenizer = self.tokenizer
        grids = torch.as_tensor(inputs["image_grids"]).cpu()
        num_crops = torch.as_tensor(inputs["image_num_crops"]).cpu()
        token_pooling = torch.as_tensor(inputs["image_token_pooling"]).cpu()
        position_ids = torch.as_tensor(inputs["image_position_ids"]).cpu()
        num_tokens = grids[:, 0] * grids[:, 1] + grids[:, 2] * grids[:, 3]
        # The pooling indices of each image or video index its own patches
        patch_starts = ((num_crops.cumsum(0) - num_crops) * position_ids.shape[1]).repeat_interleave(num_tokens)
        patch_indices = token_pooling + patch_starts[:, None]
        all_positions = torch.where(token_pooling[..., None] >= 0, position_ids.flatten(0, 1)[patch_indices], -1)
        num_tokens = num_tokens.tolist()
        pooled_token_ids = torch.tensor([tokenizer.image_patch_token_id, tokenizer.image_low_res_token_id])
        sizes = iter(sizes) if sizes is not None else None
        video_metadata = iter(video_metadata) if video_metadata is not None else None

        visuals = []
        visual_inputs = zip(all_positions.split(num_tokens), grids.tolist())
        for ids in inputs["input_ids"]:
            num_prompt_tokens = int(torch.isin(torch.as_tensor(ids).cpu(), pooled_token_ids).sum())
            prompt_visuals, offset, num_images = [], 0, 0
            while offset < num_prompt_tokens:
                positions, (low_res_rows, low_res_cols, rows, _) = next(visual_inputs)
                is_video = rows == 0
                if not is_video:
                    positions[: low_res_rows * low_res_cols] = -1
                is_patch = positions[..., 1] >= 0
                positions[..., 0][is_patch] -= positions[..., 0][is_patch].min()
                timestamps = None
                if is_video:
                    if video_metadata is None:
                        raise ValueError("A prompt has a video: pass the `video_metadata` the processor returns.")
                    num_frames = int(positions[..., 0].max()) + 1
                    timestamps = self._get_frame_timestamps(next(video_metadata), num_frames)
                prompt_visuals.append(
                    {
                        "offset": offset,
                        "positions": positions,
                        "grid_size": (positions[..., 1:].amax((0, 1)) + 1).tolist(),
                        "size": next(sizes) if sizes is not None else None,
                        "timestamps": timestamps,
                        "image_index": None if is_video else num_images,
                    }
                )
                offset += len(positions)
                num_images += not is_video
            visuals.append(prompt_visuals)
        return visuals

    def _get_grounding_indices(self, input_ids, grounding: list[list[dict]] | None, visuals: list[list[dict]]):
        """The `(pooled_patch_index, subpatch_index, location)` at each grounding token of each prompt, -1 elsewhere."""
        tokenizer = self.tokenizer
        patch_token_ids = torch.tensor(
            [tokenizer.point_patch_token_id, tokenizer.center_patch_token_id, tokenizer.corresponding_patch_token_id]
        )
        if grounding is None:
            grounding = [[] for _ in input_ids]

        grounding_indices = []
        for ids, prompt_grounding, prompt_visuals in zip(input_ids, grounding, visuals):
            point_indices, mask_indices = [], []
            for entry in prompt_grounding:
                if "coordinates" in entry:
                    # The points of a tag are listed in the order of their pooled patches
                    point_indices.extend(
                        sorted(
                            self._get_point_index(coordinate, prompt_visuals) for coordinate in entry["coordinates"]
                        )
                    )
                else:
                    point_indices.extend(entry["point_indices"])
                    mask_indices.extend(entry["mask_indices"])

            ids = torch.as_tensor(ids)
            next_ids = F.pad(ids[1:], [0, 1], value=-1)
            is_patch = torch.isin(ids, patch_token_ids)
            is_point = is_patch & (next_ids == tokenizer.point_subpatch_token_id)
            is_mask = is_patch & (next_ids == tokenizer.segmentation_mask_token_id)
            is_subpatch = ids == tokenizer.point_subpatch_token_id
            is_location = ids == tokenizer.point_location_token_id

            num_points, num_masks = int(is_location.sum()), int(is_mask.sum())
            point_counts = {len(point_indices), num_points, int(is_point.sum()), int(is_subpatch.sum())}
            if len(point_counts) > 1 or len(mask_indices) != num_masks:
                raise ValueError(
                    f"The prompt has {num_points} points and {num_masks} masks, but its grounding has "
                    f"{len(point_indices)} points and {len(mask_indices)} masks. Pass each earlier answer with its "
                    "`grounding` (see `Molmo3Processor.parse_response`) and points as `points` content blocks."
                )

            point_indices = torch.tensor(point_indices, dtype=torch.long).reshape(-1, 3)
            prompt_indices = torch.full((len(ids), 3), -1, dtype=torch.long)
            prompt_indices[is_point, 0] = point_indices[:, 0]
            prompt_indices[is_subpatch, :2] = point_indices[:, :2]
            prompt_indices[is_location] = point_indices
            prompt_indices[is_mask, 0] = torch.tensor(mask_indices, dtype=torch.long)
            grounding_indices.append(prompt_indices.tolist())
        return grounding_indices

    def _get_point_index(self, coordinate: dict, visuals: list[dict]) -> tuple[int, int, int]:
        """A point of a `points` block -> `(pooled_patch_index, subpatch_index, location)`, the inverse of
        `_locate_point`."""
        images = [visual for visual in visuals if visual["timestamps"] is None]
        video = next((visual for visual in visuals if visual["timestamps"] is not None), None)
        if not visuals:
            raise ValueError("Points were given for a text without images or videos.")
        frame = 0
        if video is not None and ("time" in coordinate or not images):
            visual = video
            time = float(coordinate.get("time", 0.0))
            frame = min(range(len(video["timestamps"])), key=lambda index: abs(video["timestamps"][index] - time))
        else:
            image_index = int(coordinate.get("mm_ix", 0))
            if not 0 <= image_index < len(images):
                raise ValueError(f"A point refers to image {image_index}, but there are {len(images)}.")
            visual = images[image_index]

        height, width = visual["size"]
        if "x" in coordinate and "y" in coordinate:
            x, y = float(coordinate["x"]) / width, float(coordinate["y"]) / height
        elif "x_norm" in coordinate and "y_norm" in coordinate:
            x, y = float(coordinate["x_norm"]), float(coordinate["y_norm"])
        else:
            raise ValueError(f"A point needs x and y, or x_norm and y_norm; got {sorted(coordinate)}.")

        num_rows, num_cols = visual["grid_size"]
        patch_x, patch_y = num_cols * x, num_rows * y
        col, row = min(math.floor(patch_x), num_cols - 1), min(math.floor(patch_y), num_rows - 1)
        is_patch = (visual["positions"] == torch.tensor([frame, row, col])).all(-1)
        pooled_patch_index, subpatch_index = is_patch.nonzero()[0].tolist()
        num_locations = self.subpatch_location_size
        location_x = min(math.floor((patch_x - col) * num_locations), num_locations - 1)
        location_y = min(math.floor((patch_y - row) * num_locations), num_locations - 1)
        return visual["offset"] + pooled_patch_index, subpatch_index, location_y + location_x * num_locations

    def _locate_point(self, point_index, visuals: list[dict]) -> dict | None:
        """`(pooled_patch_index, subpatch_index, location)` -> the `x` and `y` of the point and its `image` or `time`,
        or `None` for a pooled patch that cannot be pointed at."""
        pooled_patch_index, subpatch_index, location = (int(index) for index in point_index[:3])
        for visual in visuals:
            positions = visual["positions"]
            token = pooled_patch_index - visual["offset"]
            if 0 <= token < len(positions) and subpatch_index < positions.shape[1]:
                break
        else:
            return None
        frame, row, col = positions[token, subpatch_index].tolist()
        if row < 0:
            return None

        # The center of the location cell
        location_x, location_y = divmod(location, self.subpatch_location_size)
        num_rows, num_cols = visual["grid_size"]
        height, width = visual["size"] or (1.0, 1.0)
        point = {
            "x": (col + (location_x + 0.5) / self.subpatch_location_size) / num_cols * width,
            "y": (row + (location_y + 0.5) / self.subpatch_location_size) / num_rows * height,
        }
        if visual["timestamps"] is None:
            return {**point, "image": visual["image_index"]}
        return {**point, "time": visual["timestamps"][frame]}

    def parse_response(
        self,
        response,
        schema: dict | None = None,
        *,
        prefix=None,
        tools: list[dict | Callable] | None = None,
        grounding=None,
    ):
        """
        Same as [`~ProcessorMixin.parse_response`], and drops a grounding tag the answer was cut off in. With the
        `grounding` of the answer ([`Molmo3GroundingOutput`], or a list of them for a batch), the message also holds
        the indices of its points and masks as plain lists (`{"point_indices", "mask_indices"}`), which
        [`~ProcessorMixin.apply_chat_template`] passes back to the model.
        """
        parsed = super().parse_response(response, schema, prefix=prefix, tools=tools)
        is_batched = isinstance(parsed, list)
        messages, responses = (parsed, response) if is_batched else ([parsed], [response])
        groundings = grounding if is_batched and grounding is not None else [grounding] * len(messages)

        stop_tokens = (self.tokenizer.eos_token, self.tokenizer.pad_token)
        for message, answer, answer_grounding in zip(messages, responses, groundings, strict=True):
            text = message.get("content")
            if not isinstance(text, str):
                continue
            if not isinstance(answer, str):
                answer = self.tokenizer.convert_ids_to_tokens(int(answer[-1])) if len(answer) else ""
            if not answer.endswith(stop_tokens):
                text = message["content"] = self._drop_cut_off_tag(text).rstrip()

            # Each point of the text ends with a location token and each mask is a mask token
            num_points = text.count(self.tokenizer.point_location_token)
            num_masks = text.count(self.tokenizer.segmentation_mask_token)
            if answer_grounding is not None and (num_points or num_masks):
                message["grounding"] = {
                    "point_indices": [list(point) for point in answer_grounding.point_indices[:num_points]],
                    "mask_indices": answer_grounding.mask_indices[:num_masks],
                }
        return parsed

    def _drop_cut_off_tag(self, text: str) -> str:
        """The text of an answer that was cut off, without the grounding tag that never closed."""
        cut = len(text)
        for tag in GROUNDING_TAGS:
            start = text.rfind(f'<{tag} coords="')
            if start >= 0 and f"</{tag}>" not in text[start:] and '"/>' not in text[start:]:
                cut = min(cut, start)
        return text[:cut]

    def post_process_grounding(
        self,
        generated_ids,
        grounding,
        inputs: BatchFeature,
        target_sizes: list[list[tuple[int, int]]] | None = None,
        video_metadata: list[VideoMetadata] | None = None,
        mask_threshold: float = 0.5,
    ) -> list[list[dict]]:
        """
        Decodes the points, masks and 3D boxes of generated sequences into coordinates.

        Args:
            generated_ids (`torch.Tensor` or `list[list[int]]`):
                The generated token ids of each sequence, without the prompt.
            grounding (`list[Molmo3GroundingOutput]`):
                The grounding of each sequence, from `generate(..., return_dict_in_generate=True).grounding`.
            inputs ([`BatchFeature`]):
                The processor outputs the sequences were generated from.
            target_sizes (`list[list[tuple[int, int]]]`, *optional*):
                The `(height, width)` of each image or video of each prompt, in placeholder order. Coordinates are in
                pixels of that size and masks have that size. Without it, coordinates are fractions of the size, in
                `[0, 1]`, and masks have the resolution of the grounding head.
            video_metadata (`list[VideoMetadata]`, *optional*):
                The metadata of each video, as the processor returns it with `return_metadata=True`. Required for
                prompts with a video.
            mask_threshold (`float`, *optional*, defaults to 0.5):
                Probability above which a pixel belongs to a mask.

        Returns:
            `list[list[dict]]`: For each sequence, one dict per grounding tag of its answer, in text order, with its
            `type`, its `label` (the text the tag encloses, if any) and the fields below. A tag pointing to both images
            and a video yields one element per consecutive group of image or video points.

            - `"points"`, `"trace"`, `"points_3d"` and `"points_normal"`: `image_index` (`torch.LongTensor` of shape
              `(num_points,)`), the image of each point, and `points` (`torch.FloatTensor` of shape `(num_points, 2)`),
              its `(x, y)`. `"points_3d"` adds `depth` (`(num_points,)`, in meters, NaN where the model gives none),
              `"points_normal"` adds `normals` (`(num_points, 3)`, NaN where unattainable) and `flags`
              (`(num_points,)`).
            - `"video_points"`: `timestamps` (`(num_points,)`, in seconds) and `points`. `"video_tracks"` adds
              `object_ids` (`(num_points,)`).
            - `"segmentation"`: `image_index` (`(num_masks,)`) and `masks`, one boolean tensor per mask.
            - `"boxes_3d"`: `image_index`, `points` (the `(x, y)` each box center projects to), `depth`
              (`(num_boxes,)`, in meters), `sizes` (`(num_boxes, 3)`, width, height and length in meters), `rotations`
              (`(num_boxes, 3, 3)`, object to camera) and `reference_points` (`(num_boxes, 2)`, the point on the object
              the model pointed at first, NaN where it gave none). `"video_boxes_3d"` has `timestamps` and
              `object_ids` instead of `image_index`. With a predicted camera, `centers` (`(num_boxes, 3)`) are the
              box centers in meters in the camera frame.
            - `"camera"`: `image_index` and `fovs` (`(num_cameras, 2)`), the horizontal and vertical field of view in
              degrees the model predicted for each image.
        """
        if not len(generated_ids) == len(grounding) == len(inputs["input_ids"]):
            raise ValueError("Pass one `grounding` and one prompt per generated sequence.")
        sizes = list(chain.from_iterable(target_sizes)) if target_sizes is not None else None
        visuals = self._get_visuals(inputs, sizes, video_metadata) if "image_grids" in inputs else None
        results = []
        for index, (ids, sequence_grounding) in enumerate(zip(generated_ids, grounding)):
            # An answer that does not end with a stop token was cut off, and its last tag may not be closed
            stop_token_ids = (self.tokenizer.eos_token_id, self.tokenizer.pad_token_id)
            ids = [int(token_id) for token_id in ids]
            is_cut_off = not ids or ids[-1] not in stop_token_ids
            while ids and ids[-1] in stop_token_ids:
                ids.pop()
            text = self.tokenizer.decode(ids, skip_special_tokens=False)
            if is_cut_off:
                text = self._drop_cut_off_tag(text)
            results.append(
                self._decode_answer(text, sequence_grounding, visuals[index] if visuals else [], mask_threshold)
            )
        return results

    def _decode_answer(self, text: str, grounding, visuals: list[dict], mask_threshold: float) -> list[dict]:
        tokenizer = self.tokenizer
        fovs = [(float(horizontal), float(vertical)) for horizontal, vertical in CAMERA_PATTERN.findall(text)]
        elements = []
        previous_end = 0
        tags = (tag for pattern in GROUNDING_TAG_PATTERNS for tag in pattern.finditer(text))
        for tag in sorted(tags, key=lambda tag: tag.start()):
            kind, coords, label = tag.groups()
            if tag.start() < previous_end or kind == "bboxes":
                continue
            # The points and masks of a tag follow those of the text before it
            marker = tokenizer.segmentation_mask_token if kind == "seg" else tokenizer.point_location_token
            start = text.count(marker, 0, tag.start())
            end = start + coords.count(marker)
            if kind == "seg":
                decoded = self._decode_masks(
                    grounding.mask_scores[start:end], grounding.mask_indices[start:end], visuals, mask_threshold
                )
            elif kind == "box3d" or tokenizer.center_patch_token in coords:
                decoded = self._decode_boxes(kind, coords, grounding.point_indices[start:end], visuals, fovs)
            else:
                decoded = self._decode_points(kind, coords, grounding.point_indices[start:end], visuals)
            if decoded:
                elements.extend({"label": label or None, **element} for element in decoded)
                previous_end = tag.end()
        if fovs:
            elements.append(
                {"type": "camera", "label": None, "image_index": torch.arange(len(fovs)), "fovs": torch.tensor(fovs)}
            )
        return elements

    def _decode_points(self, kind: str, coords: str, point_indices: list, visuals: list[dict]) -> list[dict]:
        points = []
        # Each point is followed by its id, and by its depth or surface normal
        for point_index, suffix in zip(point_indices, coords.split(self.tokenizer.point_location_token)[1:]):
            point = self._locate_point(point_index, visuals)
            if point is None:
                continue
            if kind == "points3d":
                # After the id, "1 <depth>" gives a depth and "0" no depth
                depth = POINT_DEPTH_PATTERN.match(suffix)
                point["depth"] = float(depth[1]) if depth else math.nan
            elif kind == "pointsn":
                # An unattainable or missing normal has flag 1
                normal = POINT_NORMAL_PATTERN.match(suffix)
                point["flag"] = int(normal[1]) if normal else 1
                point["normal"] = [float(value) for value in normal.groups()[1:]] if normal else [math.nan] * 3
            else:
                object_id = POINT_ID_PATTERN.match(suffix)
                if object_id is None:
                    continue
                if kind == "tracks":
                    point["object_id"] = int(object_id[1])
            points.append(point)

        elements = []
        for is_video, group in groupby(points, key=lambda point: "time" in point):
            group = list(group)
            if kind == "tracks" and not is_video:
                continue
            element = {"points": torch.tensor([[point["x"], point["y"]] for point in group], dtype=torch.float32)}
            if is_video and kind in ("tracks", "points", "trace"):
                element["type"] = "video_tracks" if kind == "tracks" else "video_points"
                element["timestamps"] = torch.tensor([point["time"] for point in group], dtype=torch.float32)
                if kind == "tracks":
                    element["object_ids"] = torch.tensor([point["object_id"] for point in group])
            else:
                element["type"] = POINT_TAG_TYPES[kind]
                element["image_index"] = torch.tensor([point.get("image", 0) for point in group])
                if kind == "points3d":
                    element["depth"] = torch.tensor([point["depth"] for point in group], dtype=torch.float32)
                elif kind == "pointsn":
                    element["normals"] = torch.tensor([point["normal"] for point in group], dtype=torch.float32)
                    element["flags"] = torch.tensor([point["flag"] for point in group])
            elements.append(element)
        return elements

    def _decode_boxes(
        self, kind: str, coords: str, point_indices: list, visuals: list[dict], fovs: list[tuple[float, float]]
    ) -> list[dict]:
        """The 3D boxes of a `box3d` tag or of a track of boxes. Each box is an optional point on the object, the
        point its center projects to, then `log(depth) width height length` and a 6D rotation."""
        tokenizer = self.tokenizer
        location = tokenizer.point_subpatch_token + tokenizer.point_location_token
        reference_block = tokenizer.point_patch_token + location
        center_block = tokenizer.center_patch_token + location
        has_reference = reference_block in coords
        points_per_box = 2 if has_reference else 1
        # The id of a tracked box is written before its first patch token
        object_ids = re.findall(rf"(?<![\d.])([0-9]+) ?(?={re.escape(tokenizer.point_patch_token)})", coords)

        boxes = []
        box_parameters = coords.split(reference_block + center_block if has_reference else center_block)[1:]
        for box_index, parameters in enumerate(box_parameters):
            box_points = point_indices[box_index * points_per_box : (box_index + 1) * points_per_box]
            box_points = [self._locate_point(point_index, visuals) for point_index in box_points]
            numbers = [float(number) for number in NUMBER_PATTERN.findall(parameters)[:10]]
            if len(box_points) < points_per_box or box_points[-1] is None or len(numbers) < 10:
                continue
            first_axis = F.normalize(torch.tensor(numbers[4:7]), dim=0)
            second_axis = torch.tensor(numbers[7:10])
            second_axis = F.normalize(second_axis - (first_axis @ second_axis) * first_axis, dim=0)
            reference = (
                box_points[0] if has_reference and box_points[0] is not None else {"x": math.nan, "y": math.nan}
            )
            boxes.append(
                {
                    **box_points[-1],
                    "depth": math.exp(numbers[0]),
                    "size": numbers[1:4],
                    "rotation": torch.stack([first_axis, second_axis, torch.linalg.cross(first_axis, second_axis)], 1),
                    "reference_point": [reference["x"], reference["y"]],
                    "object_id": int(object_ids[box_index]) if box_index < len(object_ids) else -1,
                }
            )
        if not boxes:
            return []

        element = {
            "type": "video_boxes_3d" if "time" in boxes[0] else "boxes_3d",
            "points": torch.tensor([[box["x"], box["y"]] for box in boxes], dtype=torch.float32),
            "depth": torch.tensor([box["depth"] for box in boxes], dtype=torch.float32),
            "sizes": torch.tensor([box["size"] for box in boxes], dtype=torch.float32),
            "rotations": torch.stack([box["rotation"] for box in boxes]),
            "reference_points": torch.tensor([box["reference_point"] for box in boxes], dtype=torch.float32),
        }
        if "time" in boxes[0]:
            element["timestamps"] = torch.tensor([box["time"] for box in boxes], dtype=torch.float32)
            element["object_ids"] = torch.tensor([box["object_id"] for box in boxes])
            return [element]
        element["image_index"] = torch.tensor([box["image"] for box in boxes])
        if fovs:
            # Lifts each center into the camera frame with the field of view predicted for its image
            images = [visual for visual in visuals if visual["timestamps"] is None]
            centers = []
            for box in boxes:
                height, width = images[box["image"]]["size"] or (1.0, 1.0)
                horizontal, vertical = fovs[box["image"]] if box["image"] < len(fovs) else (math.nan, math.nan)
                centers.append(
                    [
                        box["depth"] * (2 * box["x"] / width - 1) * math.tan(math.radians(horizontal) / 2),
                        box["depth"] * (2 * box["y"] / height - 1) * math.tan(math.radians(vertical) / 2),
                        box["depth"],
                    ]
                )
            element["centers"] = torch.tensor(centers, dtype=torch.float32)
        return [element]

    def _decode_masks(self, mask_scores: list, mask_indices: list[int], visuals: list[dict], threshold: float):
        """The masks of a `seg` tag. Each `(num_pooled_patches, num_subpatches, num_locations)` tensor of
        probabilities becomes a boolean mask of its image. Masks are only decoded for images."""
        num_locations = self.subpatch_location_size
        image_indices, masks = [], []
        for scores, pooled_patch_index in zip(mask_scores, mask_indices):
            for visual in visuals:
                positions = visual["positions"]
                if 0 <= int(pooled_patch_index) - visual["offset"] < len(positions) and visual["timestamps"] is None:
                    break
            else:
                continue
            scores = torch.as_tensor(scores)[
                visual["offset"] : visual["offset"] + len(positions), : positions.shape[1]
            ]
            scores = scores.float().cpu()
            is_patch = positions[..., 1] >= 0
            rows, cols = positions[is_patch][:, 1:].unbind(-1)
            num_rows, num_cols = visual["grid_size"]
            # The scores of the locations of each ViT patch, at its position in the patch grid
            score = scores.new_zeros(num_rows, num_locations, num_cols, num_locations)
            score[rows, :, cols, :] = scores[is_patch].reshape(-1, num_locations, num_locations)
            score = score.reshape(num_rows * num_locations, num_cols * num_locations)
            if visual["size"] is not None:
                score = F.interpolate(score[None, None], size=visual["size"], mode="bilinear", align_corners=False)
                score = score[0, 0]
            image_indices.append(visual["image_index"])
            masks.append(score > threshold)
        if not masks:
            return []
        return [{"type": "segmentation", "image_index": torch.tensor(image_indices), "masks": masks}]


__all__ = [
    "Molmo3AdapterConfig",
    "Molmo3Config",
    "Molmo3TextConfig",
    "Molmo3VisionConfig",
    "Molmo3Adapter",
    "Molmo3ForConditionalGeneration",
    "Molmo3Model",
    "Molmo3PreTrainedModel",
    "Molmo3ImageProcessor",
    "Molmo3Processor",
    "Molmo3TextModel",
    "Molmo3VideoProcessor",
    "Molmo3VisionModel",
]
