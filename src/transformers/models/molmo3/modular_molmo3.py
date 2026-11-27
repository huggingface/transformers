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

import numpy as np
import torch
from huggingface_hub.dataclasses import strict
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from ... import initialization as init
from ...activations import ACT2FN
from ...backbone_utils import filter_output_hidden_states
from ...cache_utils import Cache, DynamicCache
from ...configuration_utils import PreTrainedConfig
from ...generation import GenerateDecoderOnlyOutput, GenerationMixin
from ...image_processing_utils import BatchFeature
from ...image_transforms import group_images_by_shape, reorder_images
from ...image_utils import (
    ImageInput,
    PILImageResampling,
    SizeDict,
    make_nested_list_of_images,
)
from ...masking_utils import create_bidirectional_mask, create_causal_mask, create_masks_for_generate
from ...modeling_outputs import (
    BaseModelOutput,
    BaseModelOutputWithPast,
    BaseModelOutputWithPooling,
    MultimodalBaseModelOutputWithPast,
    MultimodalCausalLMOutputWithPast,
)
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS, slice_logits_to_keep
from ...processing_utils import MultiModalData, ProcessingKwargs, ProcessorMixin, Unpack
from ...tokenization_utils_base import PreTokenizedInput, TextInput
from ...utils import (
    TensorType,
    TransformersKwargs,
    auto_docstring,
    can_return_tuple,
    logging,
    torch_compilable_check,
)
from ...utils.deprecation import deprecate_kwarg
from ...utils.generic import merge_with_config_defaults
from ...utils.output_capturing import capture_outputs
from ...video_utils import VideoInput, VideoMetadata
from ..llama.modeling_llama import LlamaDecoderLayer, LlamaModel
from ..molmo2.configuration_molmo2 import (
    Molmo2AdapterConfig,
    Molmo2Config,
    Molmo2TextConfig,
    Molmo2VisionConfig,
)
from ..molmo2.image_processing_molmo2 import Molmo2ImageProcessor, compute_crop_geometry
from ..molmo2.modeling_molmo2 import (
    Molmo2Adapter,
    Molmo2Attention,
    Molmo2ForConditionalGeneration,
    Molmo2ImageProjectorMLP,
    Molmo2MLP,
    Molmo2Model,
    Molmo2PreTrainedModel,
    Molmo2RMSNorm,
    Molmo2VisionAttention,
    Molmo2VisionModel,
)
from ..molmo2.video_processing_molmo2 import Molmo2VideoProcessor, Molmo2VideoProcessorKwargs

# The generated attention applies the rotary embedding with Olmo2's function, which casts back from float32
from ..olmo2.modeling_olmo2 import (
    Olmo2RotaryEmbedding,
    apply_rotary_pos_emb,  # noqa: F401
    eager_attention_forward,
    rotate_half,
)


logger = logging.get_logger(__name__)


@auto_docstring(checkpoint="allenai/Molmo3-4B")
@strict
class Molmo3VisionConfig(Molmo2VisionConfig):
    r"""
    image_size (`list[int]`, *optional*):
        Input image size as (height, width), `[378, 378]` when not provided.
    num_position_embeddings (`int`, *optional*):
        Number of positional embeddings, one per image patch. Derived from `image_size` and `patch_size` when not
        provided.
    """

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
    patch_location (`int`, *optional*, defaults to 4):
        Each ViT patch is split into a `patch_location x patch_location` grid of locations to point at.
    subpatch_hidden_size (`int`, *optional*, defaults to 512):
        Hidden size of the ViT patch features of the grounding head.
    subpatch_conv_kernel (`int`, *optional*, defaults to 3):
        Kernel size of the convolution mixing each ViT patch with its neighbours.
    mask_diffusion_steps (`int`, *optional*, defaults to 2):
        Number of diffusion steps that smooth the segmentation mask logits.
    pointer_rope_theta (`float`, *optional*, defaults to 50000.0):
        Base of the rotary embedding over the pooled patch positions of the grounding head.
    patch_position_embedding_size (`int`, *optional*, defaults to 512):
        Size of the sinusoidal embedding of each of the (time, row, column) coordinates of a ViT patch.
    """

    model_type = "molmo3"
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
    patch_location: int = 4
    subpatch_hidden_size: int = 512
    subpatch_conv_kernel: int = 3
    mask_diffusion_steps: int = 2
    pointer_rope_theta: float = 50000.0
    patch_position_embedding_size: int = 512

    def __post_init__(self, **kwargs):
        if self.point_query_dims is None:
            self.point_query_dims = [512, 512, 32]
        super().__post_init__(**kwargs)


@auto_docstring(
    custom_intro="""
    Base class for Molmo3 causal language model (or autoregressive) outputs.
    """
)
@dataclass
class Molmo3CausalLMOutputWithPast(MultimodalCausalLMOutputWithPast):
    pass


@auto_docstring(
    custom_intro="""
    Base class for Molmo3 outputs, with hidden states and attentions.
    """
)
@dataclass
class Molmo3ModelOutputWithPast(MultimodalBaseModelOutputWithPast):
    r"""
    grounding_queries (`tuple(torch.FloatTensor)`, *optional*):
        The output of [`Molmo3GroundingHead`] at the last position, returned when a `grounding_state` is passed: the
        pooled patch query, subpatch query, location logits and mask query of the token just fed.
    """

    grounding_queries: tuple[torch.FloatTensor, ...] | None = None


@auto_docstring(
    custom_intro="""
    Outputs of the Molmo3 text model.
    """
)
@dataclass
class Molmo3TextModelOutputWithPast(BaseModelOutputWithPast):
    r"""
    pre_norm_hidden_state (`torch.FloatTensor` of shape `(batch_size, sequence_length, hidden_size)`, *optional*):
        Output of the last decoder layer, before the final normalization.
    """

    # TODO: check how other models handle this
    pre_norm_hidden_state: torch.FloatTensor | None = None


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
    token_pooling (`torch.LongTensor` of shape `(num_image_tokens, pooling_size)`):
        Index into the flattened patches of `patch_features` of the subpatches of each pooled patch, `-1` for
        padding.
    """

    patch_features: torch.FloatTensor | None = None
    token_pooling: torch.LongTensor | None = None


@dataclass
class Molmo3GroundingOutput:
    r"""
    The grounding of one generated sequence, in output order.

    Args:
        point_indices (`list[tuple[int, int, int]]`):
            One `(pooled_patch_index, subpatch_index, location)` triple per generated point, with the same indexing as
            `grounding_indices`.
        mask_indices (`list[int]`):
            The pooled_patch_index of the pooled patch each generated segmentation mask is anchored on.
        mask_scores (`list[torch.Tensor]`):
            One `(num_image_tokens, pooling_size, patch_location**2)` tensor of mask probabilities per generated
            segmentation mask (`-1` where nothing can be selected).
        no_point (`float`, *optional*):
            Softmax probability of ending the list at the first point or corresponding-patch token, before the
            selection rules are applied. `None` until the sequence has processed such a token.
    """

    point_indices: list
    mask_indices: list
    mask_scores: list
    no_point: float | None = None


@auto_docstring(
    custom_intro="""
    Outputs of [`Molmo3ForConditionalGeneration.generate`] with `return_dict_in_generate=True`.
    """
)
@dataclass
class Molmo3GenerateOutput(GenerateDecoderOnlyOutput):
    r"""
    grounding (`list[Molmo3GroundingOutput]`, *optional*):
        The grounding of each generated sequence, which [`Molmo3Processor.post_process_grounding`] turns into
        coordinates and masks.
    """

    grounding: list[Molmo3GroundingOutput] | None = None


class Molmo3RMSNorm(Molmo2RMSNorm):
    pass


def compute_default_rotary_embeddings(
    position_ids: torch.Tensor, dim: int, theta: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the 1D RoPE tables in float32 on the device of the positions, including after model dtype conversions."""
    exponents = torch.arange(0, dim, 2, dtype=torch.float32, device=position_ids.device) / dim
    inv_freq = 1.0 / (theta**exponents)
    freqs = position_ids[..., None].float() * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def apply_pointer_rotary_embedding(features: torch.Tensor, position_ids: torch.Tensor, theta: float) -> torch.Tensor:
    """Rotate a pooled-patch key or query at its 1D pointer position."""
    cos, sin = compute_default_rotary_embeddings(position_ids, features.shape[-1], theta)
    features_float = features.float()
    return (features_float * cos + rotate_half(features_float) * sin).to(features.dtype)


class Molmo3RotaryEmbedding(Olmo2RotaryEmbedding):
    def forward(self, x, position_ids):
        if self.rope_type == "default":
            return compute_default_rotary_embeddings(
                position_ids, self.inv_freq.shape[0] * 2, self.config.rope_parameters["rope_theta"]
            )
        return super().forward(x, position_ids)


class Molmo3Attention(Molmo2Attention):
    """Attention with the per-head (`qwen3`) q/k norm. The rotary embedding is applied in float32 and cast back,
    as in Olmo2 (see `apply_rotary_pos_emb`), since `Molmo3RotaryEmbedding` returns float32 tables."""


# The decoder layer inherited from Llama uses it; without it, the converter would copy the Llama MLP (with `mlp_bias`)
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
    """Attention of the vision encoder, computed in float32 as in the original model."""

    # TODO: looks like other attns, check diff
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2).float()
        key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2).float()
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2).float()

        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            is_causal=False,
            scaling=self.scaling,
            dropout=0.0 if not self.training else self.attention_dropout,
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1).to(hidden_states.dtype).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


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
        """`(num_tokens, pooling_size, hidden_size)` -> the same, with the embedding of each slot added."""
        return features + self.bias[None, : features.shape[-2]].to(features.dtype)


class Molmo3ImageProjectorMLP(Molmo2ImageProjectorMLP):
    pass


class Molmo3PoolingAttention(Molmo2VisionAttention):
    """Single-query cross-attention pooling over the slots of a pooling window, in float32 and without output
    projection."""

    def __init__(self, config: Molmo3AdapterConfig):
        hidden_size = config.hidden_size * len(config.vision_feature_layer)
        super().__init__(config, hidden_size=hidden_size)
        del self.o_proj

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        r"""
        hidden_states (`torch.Tensor` of shape `(num_tokens, 1, hidden_size)`):
            The query of each pooled patch.
        encoder_hidden_states (`torch.Tensor` of shape `(num_tokens, pooling_size, hidden_size)`):
            The features of the slots of each pooling window.
        """
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        key_value_shape = (*encoder_hidden_states.shape[:-1], -1, self.head_dim)

        query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2).float()
        key_states = self.k_proj(encoder_hidden_states).view(key_value_shape).transpose(1, 2).float()
        value_states = self.v_proj(encoder_hidden_states).view(key_value_shape).transpose(1, 2).float()

        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            is_causal=self.is_causal,
            scaling=self.scaling,
            dropout=0.0 if not self.training else self.attention_dropout,
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1).to(hidden_states.dtype).contiguous()
        return attn_output, attn_weights


@auto_docstring(
    custom_intro="""
    The Molmo3 vision adapter: pools ViT patch features with a single-query attention layer and projects them into the
    language model's embedding space.
    """
)
class Molmo3Adapter(Molmo2Adapter):
    _no_split_modules = ["Molmo3PoolingAttention"]
    _can_record_outputs = {"attentions": Molmo3PoolingAttention}

    def __init__(self, config: Molmo3AdapterConfig):
        Molmo3PreTrainedModel.__init__(self, config)
        self.image_pooling_2d = Molmo3PoolingAttention(config)
        self.image_projector = Molmo3ImageProjectorMLP(config)
        self.positional_embeddings = Molmo3PoolingPositionEmbedding(config)
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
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
        pooled_features, _ = self.image_pooling_2d(query, patches_to_pool, attention_mask=attention_mask, **kwargs)
        pooled_features = pooled_features.squeeze(1)
        pooled_features = self.image_projector(pooled_features)
        return BaseModelOutput(last_hidden_state=pooled_features[valid_token_mask])


# TODO: check if we can inherit from somewhere
class Molmo3PatchPositionEmbedding(nn.Module):
    """Sinusoidal embedding of the (time, row, column) position of each ViT patch, projected to the ViT feature size
    and added to the ViT features before pooling."""

    def __init__(self, config: Molmo3Config):
        super().__init__()
        self.embedding_size = config.patch_position_embedding_size
        vision_feature_size = config.vision_config.hidden_size * len(config.adapter_config.vision_feature_layer)
        self.proj = nn.Linear(3 * self.embedding_size, vision_feature_size)

    def forward(self, position_ids: torch.Tensor) -> torch.Tensor:
        half = torch.arange(0, self.embedding_size, 2, device=position_ids.device, dtype=torch.float)
        inv_freq = torch.exp(half * (-math.log(10000.0) / self.embedding_size))
        angles = position_ids.float()[..., None] * inv_freq
        # sin and cos interleaved
        embedding = torch.stack([angles.sin(), angles.cos()], -1).flatten(-2)
        return self.proj(embedding.flatten(-2).to(self.proj.weight.dtype))


# TODO: check why we don't inherit from molmo2
class Molmo3TextModel(LlamaModel):
    config: Molmo3TextConfig

    def __init__(self, config: Molmo3TextConfig):
        Molmo3PreTrainedModel.__init__(self, config)
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        # trf-ignore: TRF034 (false positive: LlamaDecoderLayer subclasses GradientCheckpointingLayer)
        self.layers = nn.ModuleList(
            [Molmo3DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Molmo3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Molmo3RotaryEmbedding(config)
        # TODO: check
        self.gradient_checkpointing = False

        # Initialize weights and apply final processing
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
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

        # TODO: why not interate over all layers?
        for decoder_layer in self.layers[: self.config.num_hidden_layers]:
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
            pre_norm_hidden_state=hidden_states,
        )


class Molmo3GroundingKeyMLP(nn.Module):
    """Gated MLP over the hidden state of each pooled patch and the features of its subpatches, which outputs the keys
    of the subpatches and of the locations within them."""

    def __init__(self, config: Molmo3Config):
        super().__init__()
        self.pooled_patch_gate_proj = nn.Linear(
            config.text_config.hidden_size, 2 * config.subpatch_hidden_size, bias=False
        )
        self.subpatch_gate_proj = nn.Linear(config.subpatch_hidden_size, 2 * config.subpatch_hidden_size, bias=False)
        self.pooled_patch_up_proj = nn.Linear(
            config.text_config.hidden_size, 2 * config.subpatch_hidden_size, bias=False
        )
        self.subpatch_up_proj = nn.Linear(config.subpatch_hidden_size, 2 * config.subpatch_hidden_size, bias=False)
        self.act_fn = ACT2FN["silu"]
        # The keys of the subpatches, then those of the locations within them
        self.down_proj = nn.Linear(
            2 * config.subpatch_hidden_size,
            config.point_query_dims[1] + config.point_query_dims[2] * config.patch_location**2,
        )

    def forward(self, pooled_patch_hidden_states: torch.Tensor, subpatch_features: torch.Tensor) -> torch.Tensor:
        gate = self.pooled_patch_gate_proj(pooled_patch_hidden_states) + self.subpatch_gate_proj(subpatch_features)
        up = self.pooled_patch_up_proj(pooled_patch_hidden_states) + self.subpatch_up_proj(subpatch_features)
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
        grid = math.isqrt(num_patches)
        x = features.reshape(num_patch_grids, grid, grid, hidden_size).permute(0, 3, 1, 2)
        x = self.conv(F.gelu(self.proj(x)))
        return x.permute(0, 2, 3, 1).reshape(num_patch_grids, num_patches, -1)


# The 8 neighbours each mask location diffuses with
MASK_EDGES = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


class Molmo3MaskAffinity(nn.Module):
    """Per-location edge weights used to diffuse the mask logits, predicted from the image alone."""

    def __init__(self, config: Molmo3Config):
        super().__init__()
        self.upscale = config.patch_location
        self.conv = nn.Conv2d(
            config.vision_config.hidden_size * len(config.adapter_config.vision_feature_layer),
            len(MASK_EDGES) * config.patch_location**2,
            3,
            padding=1,
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """`(num_patch_grids, grid * grid, input_size)` -> `(num_patch_grids, 8, grid * upscale, grid * upscale)`."""
        num_patch_grids, num_patches, hidden_size = features.shape
        grid = math.isqrt(num_patches)
        x = features.reshape(num_patch_grids, grid, grid, hidden_size).permute(0, 3, 1, 2)
        return F.pixel_shuffle(self.conv(x), self.upscale)


@dataclass
class Molmo3GroundingCache:
    r"""
    Image-side tensors of the grounding head, computed once at prefill and reused by every decoding step.

    A pooled patch is the adapter output for one image token of the input sequence: `pooling_size` ViT patches (its
    subpatches) pooled into one feature. `num_pooled_patches` is the largest number of pooled patches of a sequence in
    the batch; shorter sequences are padded.

    Args:
        pooled_patch_keys (`torch.Tensor` of shape `(batch_size, num_pooled_patches, point_query_dims[0])`):
            Keys of the pooled patches of each sequence, zero for padding.
        pointable_mask (`torch.Tensor` of shape `(batch_size, num_pooled_patches, pooling_size)`):
            Which subpatches can be pointed at: the valid subpatches of the high-resolution pooled patches.
        subpatch_keys (`torch.Tensor` of shape `(batch_size, num_pooled_patches, pooling_size, point_query_dims[1])`):
            Keys of the subpatches of each pooled patch.
        location_keys (`torch.Tensor` of shape `(batch_size, num_pooled_patches, pooling_size, patch_location**2, point_query_dims[2])`):
            Keys of the locations within each subpatch.
        subpatch_features (`torch.Tensor` of shape `(batch_size, num_pooled_patches, pooling_size, subpatch_hidden_size)`):
            Features of the subpatches of each pooled patch.
        image_features (`torch.Tensor` of shape `(num_image_tokens, hidden_size)`):
            Features of the pooled patches of all sequences, concatenated.
        pooled_patch_offsets (`torch.Tensor` of shape `(batch_size,)`):
            Index in `image_features` of the first pooled patch of each sequence.
        pooled_patch_positions (`torch.Tensor` of shape `(batch_size, num_pooled_patches)`):
            Rotary position of each pooled patch.
        token_pooling (`torch.Tensor` of shape `(batch_size, num_pooled_patches, pooling_size)`):
            Index into the flattened ViT patches of each subpatch, `-1` for padding.
        diffusion_weights (`torch.Tensor` of shape `(num_patch_grids, 8, grid * patch_location, grid * patch_location)`):
            Edge weights between neighboring mask locations, one grid per vision encoder input.
    """

    pooled_patch_keys: torch.Tensor
    pointable_mask: torch.Tensor
    subpatch_keys: torch.Tensor
    location_keys: torch.Tensor
    subpatch_features: torch.Tensor
    image_features: torch.Tensor
    pooled_patch_offsets: torch.Tensor
    pooled_patch_positions: torch.Tensor
    token_pooling: torch.Tensor
    diffusion_weights: torch.Tensor


class Molmo3GroundingState:
    r"""
    Per-generation pointing and segmentation state, created by [`Molmo3ForConditionalGeneration.generate`], reset at
    prefill with the image side of the grounding head, and updated in place by [`Molmo3Grounding.update_state`] at every
    forward pass.

    Args:
        cache (`Molmo3GroundingCache`, *optional*):
            The image-side tensors of the grounding head, built at prefill. `None` before it.
        pooled_patch_index (`torch.LongTensor` of shape `(batch_size,)`):
            Index of the pooled patch selected by the last patch token (`<|POINT_PATCH|>`, `<|CENTER_PATCH|>` or
            `<|CORRESPONDING_PATCH|>`) of each sequence.
        subpatch_index (`torch.LongTensor` of shape `(batch_size,)`):
            Slot of the subpatch selected at the last `<|POINT_SUBPATCH|>`, in the pooling window of
            `pooled_patch_index`.
        rotate_by (`torch.LongTensor` of shape `(batch_size,)`):
            Pooled patch to whose rotary position the next pooled patch query is rotated: the pooled patch of the
            previous point of the list (center points excluded), `0` at the start of a list.
        pooled_patch_resolved (`torch.BoolTensor` of shape `(batch_size,)`):
            Whether the last patch token selected a pooled patch, rather than ending the list. Only a resolved
            selection is fed back into the embeddings.
        point_list_started (`torch.BoolTensor` of shape `(batch_size,)`):
            Whether the current `<|POINT_PATCH|>` list of each sequence (of points, or of masks anchored by
            `<|POINT_PATCH|><|SEG_MASK|>`) has selected at least one pooled patch. A `<|POINT_PATCH|>` sets it to
            whether it selected a pooled patch, rather than ending the list. It only picks how the next
            `<|POINT_PATCH|>` can end the list: inside a list, by plain argmax, and otherwise only if the end-of-list
            choice holds at least half the probability mass. `<|CORRESPONDING_PATCH|>` always uses that threshold
            and `<|CENTER_PATCH|>` can never end a list, so neither of them reads or changes this flag.
        last_patch_ids (`torch.LongTensor` of shape `(batch_size,)`):
            The id of the last patch token (`<|POINT_PATCH|>`, `<|CENTER_PATCH|>` or `<|CORRESPONDING_PATCH|>`) of
            each sequence, `-1` before the first one.
        last_ids (`torch.LongTensor` of shape `(batch_size,)`, *optional*):
            The last token id of each sequence fed to the model. `None` before the first forward pass.
        last_grounding_indices (`torch.LongTensor` of shape `(batch_size, 3)`, *optional*):
            The `grounding_indices` of `last_ids`: what it selected, which is added to the embedding of the next
            token. `None` before the first forward pass.
        grounding (`list[Molmo3GroundingOutput]`):
            The points and masks generated so far, one [`Molmo3GroundingOutput`] per sequence.
    """

    def __init__(self):
        self.cache: Molmo3GroundingCache | None = None
        self.pooled_patch_index = torch.zeros(0, dtype=torch.long)
        self.subpatch_index = torch.zeros(0, dtype=torch.long)
        self.rotate_by = torch.zeros(0, dtype=torch.long)
        self.pooled_patch_resolved = torch.zeros(0, dtype=torch.bool)
        self.point_list_started = torch.zeros(0, dtype=torch.bool)
        self.last_patch_ids = torch.empty(0, dtype=torch.long)
        self.last_ids: torch.Tensor | None = None
        self.last_grounding_indices: torch.Tensor | None = None
        self.grounding: list[Molmo3GroundingOutput] = []

    def reset(self, cache: Molmo3GroundingCache):
        batch_size, device = cache.pooled_patch_keys.shape[0], cache.pooled_patch_keys.device
        self.cache = cache
        self.pooled_patch_index = torch.zeros(batch_size, dtype=torch.long, device=device)
        self.subpatch_index = torch.zeros(batch_size, dtype=torch.long, device=device)
        self.rotate_by = torch.zeros(batch_size, dtype=torch.long, device=device)
        self.pooled_patch_resolved = torch.zeros(batch_size, dtype=torch.bool, device=device)
        self.point_list_started = torch.zeros(batch_size, dtype=torch.bool, device=device)
        self.last_patch_ids = torch.full((batch_size,), -1, dtype=torch.long, device=device)
        self.last_ids = None
        self.last_grounding_indices = None
        self.grounding = [Molmo3GroundingOutput([], [], []) for _ in range(batch_size)]


# Logit of the choices the grounding head rules out, and of the one it forces
SMALL_VALUE = -1000000
LARGE_VALUE = 100000


class Molmo3GroundingEmbedding(nn.Module):
    """Feeds the selection of each grounding token back into the embedding of the token that follows it."""

    def __init__(self, config: Molmo3Config):
        super().__init__()
        self.config = config
        hidden_size = config.text_config.hidden_size
        self.subpatch_embedding = nn.Linear(config.subpatch_hidden_size, hidden_size)
        self.location_embedding = nn.Embedding(config.patch_location**2, hidden_size)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        previous_ids: torch.Tensor,
        previous_grounding_indices: torch.Tensor,
        image_features: torch.Tensor,
        subpatch_features: torch.Tensor,
        pooled_patch_offsets: torch.Tensor,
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
            previous_ids (`torch.Tensor` of shape `(batch_size, sequence_length)`):
                The token right before each position, -1 where there is none: `input_ids` shifted right by one, or the
                last token of the previous forward pass at a decoding step.
            previous_grounding_indices (`torch.Tensor` of shape `(batch_size, sequence_length, 3)`):
                The `grounding_indices` of the tokens of `previous_ids`.
            image_features (`torch.Tensor` of shape `(num_image_tokens, hidden_size)`):
                Features of the pooled patches of all sequences, concatenated.
            subpatch_features (`torch.Tensor` of shape `(batch_size, num_pooled_patches, pooling_size, subpatch_hidden_size)`):
                Features of the subpatches of each pooled patch.
            pooled_patch_offsets (`torch.Tensor` of shape `(batch_size,)`):
                Index in `image_features` of the first pooled patch of each sequence.
        """
        # TODO: should we only return the embeddings to add and calculate input_embeds + grounding_embeds outside this module?
        config = self.config
        patch_token_ids = [config.point_patch_id, config.center_patch_id, config.corresponding_patch_id]
        pooled_patch_index, subpatch_index, location = previous_grounding_indices.unbind(-1)
        is_selected = pooled_patch_index >= 0
        is_patch = torch.isin(previous_ids, torch.tensor(patch_token_ids, device=previous_ids.device))
        is_subpatch = previous_ids == config.point_subpatch_id
        is_location = previous_ids == config.point_loc_id
        inputs_embeds = inputs_embeds.clone()

        batch_idx, seq_idx = (is_patch & is_selected).nonzero(as_tuple=True)
        features = image_features[pooled_patch_offsets[batch_idx] + pooled_patch_index[batch_idx, seq_idx]]
        inputs_embeds[batch_idx, seq_idx] += features.to(inputs_embeds.dtype)

        batch_idx, seq_idx = (is_subpatch & is_selected).nonzero(as_tuple=True)
        features = subpatch_features[
            batch_idx, pooled_patch_index[batch_idx, seq_idx], subpatch_index[batch_idx, seq_idx]
        ]
        inputs_embeds[batch_idx, seq_idx] += self.subpatch_embedding(features).to(inputs_embeds.dtype)

        batch_idx, seq_idx = (is_location & (location >= 0)).nonzero(as_tuple=True)
        inputs_embeds[batch_idx, seq_idx] += self.location_embedding(location[batch_idx, seq_idx]).to(
            inputs_embeds.dtype
        )
        return inputs_embeds


class Molmo3GroundingImageEncoder(nn.Module):
    """Prepares features and tensors for grounding in decoding steps."""

    def __init__(self, config: Molmo3Config):
        super().__init__()
        self.config = config
        self.pooled_patch_k_proj = nn.Linear(config.text_config.hidden_size, config.point_query_dims[0])
        self.subpatch_conv = Molmo3SubpatchConv(config)
        self.subpatch_location_k_mlp = Molmo3GroundingKeyMLP(config)
        self.mask_affinity = Molmo3MaskAffinity(config)

    def forward(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        image_features: torch.Tensor,
        patch_features: torch.Tensor,
        token_pooling: torch.Tensor,
        subpatch_features: torch.Tensor,
        pooled_patch_offsets: torch.Tensor,
    ) -> Molmo3GroundingCache:
        config = self.config
        batch_size, num_pooled_patches, pooling_size = token_pooling.shape
        _, subpatch_dim, location_dim = config.point_query_dims
        num_locations = config.patch_location**2
        is_high_res = input_ids == config.image_patch_id
        is_image = is_high_res | (input_ids == config.image_low_res_id)
        is_pooled_patch = (token_pooling >= 0).any(-1)

        pooled_patch_positions = torch.zeros_like(is_pooled_patch, dtype=torch.long)
        pooled_patch_positions[is_pooled_patch] = self.get_image_token_positions(input_ids)[is_image]
        pooled_patch_hidden_states = hidden_states.new_zeros(batch_size, num_pooled_patches, hidden_states.shape[-1])
        pooled_patch_hidden_states[is_pooled_patch] = hidden_states[is_image]

        pooled_patch_keys = self.pooled_patch_k_proj(pooled_patch_hidden_states)
        pooled_patch_keys = apply_pointer_rotary_embedding(
            pooled_patch_keys, pooled_patch_positions, config.pointer_rope_theta
        )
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
        subpatch_keys, location_keys = keys.split([subpatch_dim, location_dim * num_locations], dim=-1)
        diffusion_weights = self.mask_affinity(patch_features)

        return Molmo3GroundingCache(
            pooled_patch_keys=pooled_patch_keys,
            pointable_mask=pointable_mask,
            subpatch_keys=subpatch_keys,
            location_keys=location_keys.reshape(
                batch_size, num_pooled_patches, pooling_size, num_locations, location_dim
            ),
            subpatch_features=subpatch_features,
            image_features=image_features,
            pooled_patch_offsets=pooled_patch_offsets,
            pooled_patch_positions=pooled_patch_positions,
            token_pooling=token_pooling,
            diffusion_weights=diffusion_weights,
        )

    def get_image_token_positions(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Rotary position of each token of `input_ids` (only meaningful for image tokens): a running count of the
        high-resolution tokens, continued across images. The low-resolution tokens share the position of the first
        high-resolution token of their image, and an image without high-resolution tokens takes a single position."""
        config = self.config
        batch_size = input_ids.shape[0]
        is_high_res = (input_ids == config.image_patch_id).long()
        is_image = is_high_res.bool() | (input_ids == config.image_low_res_id)
        is_image_start = (input_ids == config.low_res_image_start_token_id) | (
            input_ids == config.frame_start_token_id
        )

        image_indices = is_image_start.long().cumsum(-1)
        num_images = int(image_indices.max()) + 1
        high_res_per_image = image_indices.new_zeros(batch_size, num_images).scatter_add_(
            1, image_indices, is_high_res
        )
        tokens_per_image = image_indices.new_zeros(batch_size, num_images).scatter_add_(
            1, image_indices, is_image.long()
        )

        # Each image spans as many positions as it has high-resolution tokens (at least one)
        image_lengths = torch.where(tokens_per_image > 0, high_res_per_image.clamp(min=1), 0)
        image_offsets = image_lengths.cumsum(-1) - image_lengths
        high_res_before_image = high_res_per_image.cumsum(-1) - high_res_per_image
        positions_in_image = is_high_res.cumsum(-1) - high_res_before_image.gather(1, image_indices) - 1
        image_token_positions = image_offsets.gather(1, image_indices) + positions_in_image.clamp(min=0)
        return image_token_positions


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
        self.location_classifier = nn.Linear(hidden_size, config.patch_location**2)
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
    """The grounding head: it selects image regions at the grounding tokens, and feeds each selection back into the
    embedding of the next token. `embedding` runs before the language model, `image_encoder` once after the prefill,
    and `decode_grounding_step` uses the queries from `head` and the cached image features to resolve the current
    token and constrain the next token's logits."""

    def __init__(self, config: Molmo3Config):
        super().__init__()
        self.config = config
        vision_feature_size = config.vision_config.hidden_size * len(config.adapter_config.vision_feature_layer)
        self.subpatch_proj = nn.Linear(vision_feature_size, config.subpatch_hidden_size)
        self.embedding = Molmo3GroundingEmbedding(config)
        self.norm = Molmo3RMSNorm(config.text_config.hidden_size, eps=config.text_config.rms_norm_eps)
        self.image_encoder = Molmo3GroundingImageEncoder(config)
        self.head = Molmo3GroundingHead(config)

    def get_subpatch_features(
        self, patch_features: torch.Tensor, token_pooling: torch.Tensor, is_image_token: torch.BoolTensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The pooled patches of each sequence, padded to the same number: their `token_pooling` of shape
        `(batch_size, num_pooled_patches, pooling_size)`, the features of their subpatches, and the index in the image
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
        subpatch_features = self.subpatch_proj(subpatch_features)
        pooled_patch_offsets = F.pad(pooled_patch_counts.cumsum(0)[:-1], [1, 0])
        return token_pooling, subpatch_features, pooled_patch_offsets

    def is_patch_token(self, tokens: torch.Tensor) -> torch.Tensor:
        config = self.config
        return (
            (tokens == config.point_patch_id)
            | (tokens == config.center_patch_id)
            | (tokens == config.corresponding_patch_id)
        )

    def pooled_patch_logits(
        self, queries: torch.Tensor, batch_indices: torch.Tensor, state: Molmo3GroundingState
    ) -> torch.Tensor:
        """One logit per pooled patch and a final end-of-list logit for each sequence of `batch_indices`, whose
        current token is a patch token."""
        position_ids = state.cache.pooled_patch_positions[batch_indices, state.rotate_by[batch_indices]]
        queries = apply_pointer_rotary_embedding(queries, position_ids, self.config.pointer_rope_theta)
        keys = state.cache.pooled_patch_keys[batch_indices]
        logits = (keys.float() @ queries.float().unsqueeze(-1)).squeeze(-1)
        logits = logits / math.sqrt(keys.shape[-1])
        logits = torch.where(state.cache.pointable_mask[batch_indices].any(-1), logits, SMALL_VALUE)
        return F.pad(logits, [0, 1])

    def subpatch_logits(
        self, queries: torch.Tensor, batch_indices: torch.Tensor, state: Molmo3GroundingState
    ) -> torch.Tensor:
        """One logit per subpatch of the selected pooled patch for each sequence of `batch_indices`, whose current
        token is `<|POINT_SUBPATCH|>`."""
        keys = state.cache.subpatch_keys[batch_indices, state.pooled_patch_index[batch_indices]]
        logits = (keys.float() @ queries.float().unsqueeze(-1)).squeeze(-1)
        return logits / math.sqrt(keys.shape[-1])

    def mask_scores(
        self,
        query: torch.Tensor,
        batch_idx: int,
        grounding_state: Molmo3GroundingState,
    ) -> torch.Tensor:
        """`(num_pooled_patches, pooling_size, num_locations)` mask probabilities for sequence `batch_idx`, -1 where nothing can be
        selected."""
        config = self.config
        pooled_patch_query, subpatch_query, location_query = query.float().split(config.point_query_dims, dim=-1)
        position_ids = grounding_state.cache.pooled_patch_positions[
            batch_idx, grounding_state.pooled_patch_index[batch_idx]
        ]
        pooled_patch_query = apply_pointer_rotary_embedding(
            pooled_patch_query, position_ids, config.pointer_rope_theta
        )
        pooled_patch_keys = grounding_state.cache.pooled_patch_keys[batch_idx]
        subpatch_keys = grounding_state.cache.subpatch_keys[batch_idx]
        location_keys = grounding_state.cache.location_keys[batch_idx]
        pooled_patch_logits = (pooled_patch_keys.float() @ pooled_patch_query) / math.sqrt(pooled_patch_keys.size(-1))
        subpatch_logits = (subpatch_keys.float() @ subpatch_query) / math.sqrt(subpatch_keys.size(-1))
        location_logits = (location_keys.float() @ location_query) / math.sqrt(location_keys.size(-1))
        mask_logits = pooled_patch_logits[:, None, None] + subpatch_logits[..., None] + location_logits
        mask_logits = self.diffuse_pooled_mask_logits(mask_logits, batch_idx, grounding_state.cache)
        return torch.where(grounding_state.cache.pointable_mask[batch_idx][..., None], mask_logits.sigmoid(), -1.0)

    def diffuse_pooled_mask_logits(
        self, mask_logits: torch.Tensor, batch_idx: int, grounding_cache: Molmo3GroundingCache
    ) -> torch.Tensor:
        """Diffuse one sequence's mask logits on each grid of mask locations, then return them in pooling order."""
        num_locations = mask_logits.shape[-1]
        locations_per_side = math.isqrt(num_locations)
        patches_per_side = grounding_cache.diffusion_weights.shape[-1] // locations_per_side
        patches_per_grid = patches_per_side**2

        token_pooling = grounding_cache.token_pooling[batch_idx]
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
            mask_grid_logits, grounding_cache.diffusion_weights[grid_indices]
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
        neighbor_weights = diffusion_weights.to(mask_grid_logits.dtype).tanh() / len(MASK_EDGES)
        for _ in range(self.config.mask_diffusion_steps):
            padded_logits = F.pad(mask_grid_logits, (1, 1, 1, 1), mode="replicate")
            logit_update = torch.zeros_like(mask_grid_logits)
            for edge_index, (row_offset, col_offset) in enumerate(MASK_EDGES):
                row_start, col_start = 1 + row_offset, 1 + col_offset
                neighbor_logits = padded_logits[..., row_start : row_start + height, col_start : col_start + width]
                edge_weight = neighbor_weights[:, edge_index : edge_index + 1]
                logit_update = logit_update + edge_weight * (neighbor_logits - mask_grid_logits)
            mask_grid_logits = mask_grid_logits + logit_update
        return mask_grid_logits

    def compute_grounding_indices(
        self,
        current_ids: torch.Tensor,
        grounding_queries: tuple[torch.Tensor, ...],
        state: Molmo3GroundingState,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the (patch, subpatch, location) choices and the end-of-list probability for each sequence.

        The probability is the softmax score of the end-of-list choice before applying selection rules, or -1 for
        tokens that cannot end a list. Missing indices are -1.
        """
        config = self.config
        patch_queries, subpatch_queries, location_logits, _ = grounding_queries
        grounding_indices = current_ids.new_full((current_ids.shape[0], 3), -1, dtype=torch.long)
        end_of_list_probs = torch.full(current_ids.shape, -1.0, device=current_ids.device, dtype=torch.float32)

        patch_batch_indices = self.is_patch_token(current_ids).nonzero(as_tuple=True)[0]
        if patch_batch_indices.numel():
            patch_ids = current_ids[patch_batch_indices]
            patch_logits = self.pooled_patch_logits(patch_queries[patch_batch_indices], patch_batch_indices, state)
            end_of_list_index = patch_logits.shape[-1] - 1
            patch_end_probs = patch_logits.softmax(-1, dtype=torch.float32)[:, end_of_list_index]
            is_point_patch = patch_ids == config.point_patch_id
            is_center_patch = patch_ids == config.center_patch_id
            end_of_list_probs[patch_batch_indices] = torch.where(is_center_patch, -1.0, patch_end_probs)

            # A new list can end only if the end token holds at least half the probability mass.
            continuing = is_point_patch & state.point_list_started[patch_batch_indices]
            patch_logits[:, end_of_list_index].masked_fill_(~continuing & (patch_end_probs < 0.5), SMALL_VALUE)

            # A center must choose a patch, even if every patch is masked out.
            patch_logits[:, end_of_list_index].masked_fill_(is_center_patch, -torch.inf)
            patch_indices = patch_logits.argmax(-1)
            grounding_indices[patch_batch_indices, 0] = torch.where(
                patch_indices == end_of_list_index, -1, patch_indices
            )

        is_subpatch = current_ids == config.point_subpatch_id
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

        is_location = current_ids == config.point_loc_id
        grounding_indices[is_location, 0] = state.pooled_patch_index[is_location]
        grounding_indices[is_location, 1] = state.subpatch_index[is_location]
        grounding_indices[is_location, 2] = location_logits[is_location].float().argmax(-1)
        return grounding_indices, end_of_list_probs

    def update_state(
        self,
        state: Molmo3GroundingState,
        current_ids: torch.Tensor,
        grounding_indices: torch.Tensor,
        end_of_list_probs: torch.Tensor,
        mask_scores: dict[int, torch.Tensor],
    ) -> None:
        """Commit this step's selections and append completed points and masks to their sequence outputs."""
        config = self.config
        pooled_patch_index, subpatch_index, location = grounding_indices.unbind(-1)
        is_patch = self.is_patch_token(current_ids)
        is_point_patch = current_ids == config.point_patch_id
        is_center_patch = current_ids == config.center_patch_id
        is_subpatch = current_ids == config.point_subpatch_id
        rotates = is_patch & ~is_center_patch

        state.last_patch_ids = torch.where(is_patch, current_ids, state.last_patch_ids)
        state.pooled_patch_resolved = torch.where(is_patch, pooled_patch_index >= 0, state.pooled_patch_resolved)
        state.pooled_patch_index = torch.where(is_patch, pooled_patch_index.clamp(min=0), state.pooled_patch_index)
        state.rotate_by = torch.where(rotates, state.pooled_patch_index, state.rotate_by)
        state.point_list_started = torch.where(is_point_patch, state.pooled_patch_resolved, state.point_list_started)
        state.subpatch_index = torch.where(is_subpatch, subpatch_index, state.subpatch_index)
        state.last_ids = current_ids
        # A forced subpatch after end-of-list is remembered above but has no embedding.
        state.last_grounding_indices = grounding_indices.masked_fill(pooled_patch_index[:, None] < 0, -1)

        probability_batch_indices = (end_of_list_probs != -1).nonzero(as_tuple=True)[0]
        for batch_idx, probability in zip(
            probability_batch_indices.tolist(), end_of_list_probs[probability_batch_indices].tolist()
        ):
            if state.grounding[batch_idx].no_point is None:
                state.grounding[batch_idx].no_point = probability
        point_batch_indices = (location >= 0).nonzero(as_tuple=True)[0]
        for batch_idx, point in zip(point_batch_indices.tolist(), grounding_indices[point_batch_indices].tolist()):
            state.grounding[batch_idx].point_indices.append(tuple(point))
        for batch_idx, scores in mask_scores.items():
            state.grounding[batch_idx].mask_indices.append(int(state.pooled_patch_index[batch_idx]))
            state.grounding[batch_idx].mask_scores.append(scores)

    def compute_next_token_logits(self, logits: torch.Tensor, state: Molmo3GroundingState) -> torch.Tensor:
        """Return the (batch_size, vocab_size) logits allowed by the most recently recorded token and selection."""
        config = self.config
        last_ids = state.last_ids
        small_value = max(SMALL_VALUE, torch.finfo(logits.dtype).min)
        large_value = min(LARGE_VALUE, torch.finfo(logits.dtype).max)
        is_patch = self.is_patch_token(last_ids)
        dependent_ids = [config.seg_mask_id, config.point_subpatch_id, config.point_loc_id]
        grounding_ids = [config.point_patch_id, config.center_patch_id, config.corresponding_patch_id, *dependent_ids]

        # A resolved patch allows only grounding tokens. An end-of-list choice rules them all out.
        next_logits = logits.clone()
        next_logits[is_patch & state.pooled_patch_resolved] = small_value
        ended = is_patch & ~state.pooled_patch_resolved
        next_logits[:, grounding_ids] = torch.where(ended[:, None], small_value, logits[:, grounding_ids])

        is_subpatch = last_ids == config.point_subpatch_id
        is_location = last_ids == config.point_loc_id
        is_seg_mask = last_ids == config.seg_mask_id
        next_logits[is_subpatch, config.point_loc_id] = large_value
        follows_center = state.last_patch_ids == config.center_patch_id
        next_logits[is_location & follows_center, config.center_patch_id] = small_value

        is_grounding = is_patch | is_subpatch | is_location | is_seg_mask
        ordinary_batch_indices = (~is_grounding).nonzero(as_tuple=True)[0]
        next_logits[ordinary_batch_indices[:, None], dependent_ids] = small_value
        return next_logits

    @torch.no_grad()
    def decode_grounding_step(
        self,
        current_ids: torch.LongTensor,
        grounding_queries: tuple[torch.Tensor, ...],
        logits: torch.Tensor,
        state: Molmo3GroundingState,
    ) -> torch.Tensor:
        """Resolve the current ids, record their selections, then constrain the next-token logits."""
        grounding_indices, end_of_list_probs = self.compute_grounding_indices(current_ids, grounding_queries, state)
        mask_queries = grounding_queries[-1]
        is_seg_mask = current_ids == self.config.seg_mask_id
        mask_batch_indices = is_seg_mask.nonzero(as_tuple=True)[0]
        mask_scores = {
            batch_idx: self.mask_scores(mask_queries[batch_idx], batch_idx, state).cpu()
            for batch_idx in mask_batch_indices.tolist()
        }

        self.update_state(state, current_ids, grounding_indices, end_of_list_probs, mask_scores)
        logits[:, -1] = self.compute_next_token_logits(logits[:, -1], state)
        return logits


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
        self.grounding = Molmo3Grounding(config)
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
        pooled_features = self.multi_modal_projector(patch_features, image_token_pooling).last_hidden_state
        split_sizes = (image_grids[:, 0] * image_grids[:, 1] + image_grids[:, 2] * image_grids[:, 3]).tolist()
        return Molmo3ImageFeaturesOutput(
            last_hidden_state=image_outputs.last_hidden_state,
            pooler_output=torch.split(pooled_features, split_sizes),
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
        # TODO: can we avoid this?
        image_grids = torch.stack([num_frames * rows, cols, torch.zeros_like(cols), torch.zeros_like(cols)], dim=-1)
        return self.get_image_features(
            pixel_values_videos, video_token_pooling, image_grids, video_position_ids, **kwargs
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
            Reset at prefill with the image side of the grounding head, and updated in place at every forward pass.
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
                return_dict=True,
            )
        image_outputs = mm_encoder_outputs.get("image")
        if image_outputs is not None and mm_token_type_ids is None:
            raise ValueError(
                "`mm_token_type_ids` is required with images or videos: the tokens of each image attend to each other "
                "bidirectionally. The processor returns them."
            )

        image_features = token_pooling = subpatch_features = pooled_patch_offsets = None
        if image_outputs is not None:
            image_features = torch.cat(image_outputs.pooler_output, dim=0).to(inputs_embeds.device)
            special_image_mask = self.get_placeholder_mask(input_ids, inputs_embeds, image_features)
            inputs_embeds = inputs_embeds.masked_scatter(special_image_mask, image_features.to(inputs_embeds.dtype))
            if grounding_indices is not None or grounding_state is not None:
                token_pooling, subpatch_features, pooled_patch_offsets = self.grounding.get_subpatch_features(
                    image_outputs.patch_features.to(inputs_embeds.device),
                    image_outputs.token_pooling.to(inputs_embeds.device),
                    special_image_mask[..., 0],
                )

        # Grounding selections come from `grounding_indices` (prefill) or `grounding_state` (decoding).
        previous_ids = previous_grounding_indices = None
        if subpatch_features is not None and grounding_indices is not None:
            previous_ids = F.pad(input_ids[:, :-1], [1, 0], value=-1)
            previous_grounding_indices = F.pad(grounding_indices[:, :-1], [0, 0, 1, 0], value=-1)
        elif image_outputs is None and grounding_state is not None and grounding_state.cache is not None:
            previous_ids = grounding_state.last_ids[:, None]
            previous_grounding_indices = grounding_state.last_grounding_indices[:, None]
            image_features = grounding_state.cache.image_features
            subpatch_features = grounding_state.cache.subpatch_features
            pooled_patch_offsets = grounding_state.cache.pooled_patch_offsets

        # Each grounding selection is added to the embedding of the token after it.
        if previous_ids is not None:
            inputs_embeds = self.grounding.embedding(
                inputs_embeds,
                previous_ids=previous_ids,
                previous_grounding_indices=previous_grounding_indices,
                image_features=image_features,
                subpatch_features=subpatch_features,
                pooled_patch_offsets=pooled_patch_offsets,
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

        grounding_queries = None
        if grounding_state is not None:
            grounding_hidden_states = self.grounding.norm(outputs.pre_norm_hidden_state)
            if image_outputs is not None and input_ids is not None:
                grounding_state.reset(
                    self.grounding.image_encoder(
                        input_ids,
                        grounding_hidden_states,
                        image_features,
                        image_outputs.patch_features.to(inputs_embeds.device),
                        token_pooling,
                        subpatch_features,
                        pooled_patch_offsets,
                    )
                )
            grounding_queries = self.grounding.head(grounding_hidden_states[:, -1])

        return Molmo3ModelOutputWithPast(
            last_hidden_state=outputs.last_hidden_state,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=mm_encoder_outputs.get("image"),
            grounding_queries=grounding_queries,
        )


@auto_docstring(
    custom_intro="""
    The Molmo3 model which consists of a vision backbone, a pooling adapter, a language model with a language modeling
    head, and a grounding head for pointing and segmentation.
    """
)
class Molmo3ForConditionalGeneration(Molmo2ForConditionalGeneration):
    @auto_docstring
    def get_image_features(
        self,
        pixel_values: torch.Tensor,
        image_token_pooling: torch.Tensor,
        image_grids: torch.Tensor,
        image_position_ids: torch.Tensor,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        r"""
        image_position_ids (`torch.Tensor` of shape `(num_crops, num_patches, 3)`):
            The (time, row, column) position of each ViT patch.
        """
        return self.model.get_image_features(
            pixel_values, image_token_pooling, image_grids, image_position_ids, **kwargs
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
            Reset at prefill with the image side of the grounding head, and updated in place at every forward pass,
            where the logits of the last position are constrained to what the grounding head allows next.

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
        >>> inputs = processor(images=[image], text=prompt, return_metadata=True, return_tensors="pt").to(model.device)
        >>> layouts = inputs.pop("layouts")

        >>> output = model.generate(**inputs, max_new_tokens=64, return_dict_in_generate=True)
        >>> generated_ids = output.sequences[:, inputs["input_ids"].shape[1] :]
        >>> processor.post_process_grounding(generated_ids, output.grounding, layouts)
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

        if grounding_state is not None and grounding_state.cache is not None and input_ids is not None:
            logits = self.model.grounding.decode_grounding_step(
                input_ids[:, -1], outputs.grounding_queries, logits, grounding_state
            )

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
        )

    # TODO: check if necessary, if yes then move to custom generation_molmo3.py file and mixin
    def generate(self, *args, **kwargs):
        r"""
        [`~generation.GenerationMixin.generate`]. With `return_dict_in_generate=True`, the output also has `grounding`,
        one [`Molmo3GroundingOutput`] per sequence, which [`Molmo3Processor.post_process_grounding`] turns into
        coordinates and masks.

        With images or videos, the grounding head keeps a state per sequence across the decoding steps, so beam
        search, `num_return_sequences > 1`, assisted decoding and decoding without cache are not supported, and
        `inputs_embeds` must come with their `input_ids`.
        """
        has_images = kwargs.get("pixel_values") is not None or kwargs.get("mm_encoder_outputs") is not None
        input_ids = kwargs.get("input_ids", kwargs.get("inputs", args[0] if args else None))
        if has_images and kwargs.get("inputs_embeds") is not None and input_ids is None:
            raise ValueError(
                "With images or videos, `generate` needs `input_ids` along with `inputs_embeds`: the grounding head "
                "reads the positions of the image tokens from them."
            )

        grounding_state = kwargs.pop("grounding_state", None)
        if has_images and grounding_state is None:
            generation_config = kwargs.get("generation_config") or self.generation_config

            def setting(name):
                return kwargs.get(name, getattr(generation_config, name, None))

            if (
                (setting("num_beams") or 1) > 1
                or (setting("num_return_sequences") or 1) > 1
                or kwargs.get("assistant_model") is not None
                or setting("prompt_lookup_num_tokens") is not None
                or setting("use_cache") is False
            ):
                raise NotImplementedError(
                    "The grounding head keeps a state per sequence across the decoding steps, so beam search, "
                    "`num_return_sequences > 1`, assisted decoding and decoding without cache are not supported with "
                    "images or videos."
                )
            # Grounding tokens are only decoded correctly with a grounding state, so always keep one
            grounding_state = Molmo3GroundingState()

        output = super().generate(*args, grounding_state=grounding_state, **kwargs)
        if not isinstance(output, GenerateDecoderOnlyOutput):
            return output

        grounding = grounding_state.grounding if grounding_state is not None else []
        if not grounding:
            # Nothing was grounded
            grounding = [Molmo3GroundingOutput([], [], []) for _ in range(output.sequences.shape[0])]
        return Molmo3GenerateOutput(**output, grounding=grounding)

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
    height: int, width: int, max_crops: int, overlap_margins: list[int], crop_size: int, patch_size: int
) -> torch.Tensor:
    """
    The `(time, row, column)` position of each ViT patch of an image, of shape `(num_crops, patches_per_crop, 3)`, in
    the order of the crops of `_build_overlapping_crops`: time 0 and its patch grid for the patches of the global crop,
    time 1 and the position in the resized image for the patches of the high-resolution crops, and zeros for the
    patches in the overlap margins, which no image token pools.
    """
    left_margin, right_margin = overlap_margins
    crop_patches = crop_size // patch_size
    tiling_h, tiling_w, _, _ = compute_crop_geometry(height, width, max_crops, overlap_margins, crop_size, patch_size)

    def axis_positions(num_crops: int) -> tuple[torch.Tensor, torch.Tensor]:
        # Along one axis: the position in the resized image of each patch of each crop, and whether it is outside the
        # overlap margins. The margins are dropped on the sides where a crop overlaps its neighbour.
        positions = torch.arange(num_crops)[:, None] * (crop_patches - left_margin - right_margin)
        positions = positions + torch.arange(crop_patches)
        is_kept = torch.ones(num_crops, crop_patches, dtype=torch.bool)
        is_kept[1:, :left_margin] = False
        is_kept[:-1, crop_patches - right_margin :] = False
        return positions, is_kept

    rows, is_row_kept = axis_positions(tiling_h)
    cols, is_col_kept = axis_positions(tiling_w)

    # (tiling_h, tiling_w, crop_patches, crop_patches), as the patches of the high-resolution crops
    shape = (tiling_h, tiling_w, crop_patches, crop_patches)
    rows, cols = rows[:, None, :, None].expand(shape), cols[None, :, None, :].expand(shape)
    is_kept = is_row_kept[:, None, :, None] & is_col_kept[None, :, None, :]
    high_res_positions = torch.stack([torch.ones_like(rows), rows, cols], dim=-1) * is_kept[..., None]

    global_rows, global_cols = torch.meshgrid(torch.arange(crop_patches), torch.arange(crop_patches), indexing="ij")
    global_positions = torch.stack([torch.zeros_like(global_rows), global_rows, global_cols], dim=-1)
    return torch.cat(
        [
            global_positions.reshape(1, crop_patches * crop_patches, 3),
            high_res_positions.reshape(tiling_h * tiling_w, crop_patches * crop_patches, 3),
        ]
    )


@auto_docstring
class Molmo3ImageProcessor(Molmo2ImageProcessor):
    model_input_names = [
        "pixel_values",
        "image_token_pooling",
        "image_grids",
        "image_num_crops",
        "image_position_ids",
    ]

    def _prepare_images_structure(self, images: ImageInput, expected_ndims: int = 3) -> ImageInput:
        """Images nested per sample: the time positions of the patches continue across the images of a sample."""
        images = self.fetch_images(images)
        return make_nested_list_of_images(images, expected_ndims=expected_ndims)

    def _preprocess(
        self,
        images: list[list["torch.Tensor"]],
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
        num_images = [len(sample) for sample in images]
        # The position of each image within its sample
        positions = [position for sample in images for position in range(len(sample))]
        images = [image for sample in images for image in sample]

        # Group images by shape and process each unique shape as a single batch (the tiling and all
        # patch/pooling indices are shape-dependent only), then restore the original order.
        device = images[0].device
        grouped_images, grouped_index = group_images_by_shape(images, disable_grouping=disable_grouping)

        grids_grouped: dict = {}
        patches_grouped: dict = {}
        pooled_grouped: dict = {}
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

        grids = reorder_images(grids_grouped, grouped_index)
        patches = reorder_images(patches_grouped, grouped_index)
        pooled = reorder_images(pooled_grouped, grouped_index)

        all_crops: list[torch.Tensor] = []
        all_pooled: list[torch.Tensor] = []
        patch_offset = 0
        for crops, pooled_indices in zip(patches, pooled):
            all_pooled.append(torch.where(pooled_indices >= 0, pooled_indices + patch_offset, pooled_indices))
            all_crops.append(crops)
            patch_offset += crops.shape[0] * crops.shape[1]

        # Difference to Molmo2 which doesn't have position ids and layouts
        all_image_position_ids = []
        image_layouts = []
        pooled_patch_offset = 0
        for image, grid, pooled_indices, position in zip(images, grids, pooled, positions):
            image_position_ids = get_image_position_ids(
                image.shape[-2], image.shape[-1], max_crops, overlap_margins, crop_size, patch_size
            )

            # The patches of the high-resolution crops, outside the overlap margins, are on the patch grid
            image_patch_positions = image_position_ids.reshape(-1, 3)
            is_on_grid = image_patch_positions[:, :1] == 1
            patch_positions = torch.where(is_on_grid, image_patch_positions * torch.tensor([0, 1, 1]), -1)
            pooled_patch_offset = (
                0 if position == 0 else pooled_patch_offset + len(image_layouts[-1]["token_patch_indices"])
            )

            image_layouts.append(
                {
                    "height": image.shape[-2],
                    "width": image.shape[-1],
                    "token_patch_indices": pooled_indices.cpu(),
                    "patch_positions": patch_positions,
                    "grid_size": tuple((patch_positions[:, 1:].amax(0) + 1).tolist()),
                    "num_low_res_tokens": int(grid[0] * grid[1]),
                    "pooled_patch_offset": pooled_patch_offset,
                    "timestamps": None,
                }
            )
            # Each image of a sample takes two time steps: one for its global crop and one for its high-resolution crops
            image_position_ids[..., 0] += 2 * position
            all_image_position_ids.append(image_position_ids)

        image_layout_iterator = iter(image_layouts)
        data = {
            "pixel_values": torch.cat(all_crops, dim=0),
            "image_token_pooling": torch.cat(all_pooled, dim=0),
            "image_grids": torch.stack(grids, dim=0),
            "image_num_crops": torch.tensor([crops.shape[0] for crops in patches], dtype=torch.int64, device=device),
            "image_position_ids": torch.cat(all_image_position_ids).to(device),
            # The layout of each image of each sample, to map between pixel coordinates and point indices (see
            # `Molmo3Processor.post_process_grounding`). Kept as a list so it stays on CPU and is never moved to the
            # processing device.
            "image_layouts": [[next(image_layout_iterator) for _ in range(count)] for count in num_images],
        }
        return BatchFeature(data=data, tensor_type=return_tensors, skip_tensor_conversion=["image_layouts"])


class Molmo3VideoProcessorKwargs(Molmo2VideoProcessorKwargs, total=False):
    pass


# TODO: check diffs to molmo2
@auto_docstring
class Molmo3VideoProcessor(Molmo2VideoProcessor):
    do_resize = True
    do_rescale = True
    do_normalize = True
    do_convert_rgb = True
    num_frames = 128
    model_input_names = ["pixel_values_videos", "video_token_pooling", "video_grids", "video_position_ids"]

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
        # Difference to Molmo2 which doesn't have position ids and layouts
        all_video_position_ids: list[torch.Tensor] = []
        video_layouts: list[dict] = []
        patch_offset = 0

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
            frame_offsets = (torch.arange(num_frames, device=pooling_indices.device) * patches_per_frame).view(
                -1, 1, 1
            )
            # The patches pooled by each token, among the patches of the video
            token_patch_indices = torch.where(pooling_indices >= 0, pooling_indices + frame_offsets, -1)
            token_patch_indices = token_patch_indices.reshape(-1, pooling_indices.shape[-1])
            all_pooled.append(torch.where(token_patch_indices >= 0, token_patch_indices + patch_offset, -1))
            all_crops.append(patches)
            patch_offset += num_frames * patches_per_frame

            all_grids.append(torch.tensor([num_frames, image_grid[0], image_grid[1]], dtype=torch.int64))

            # (time, row, column) of each ViT patch: the frame index and the patch grid
            crop_patches = crop_size // patch_size
            frame_grid = torch.meshgrid(
                torch.arange(num_frames, device=patches.device),
                torch.arange(crop_patches, device=patches.device),
                torch.arange(crop_patches, device=patches.device),
                indexing="ij",
            )
            video_position_ids = torch.stack(frame_grid, dim=-1).reshape(num_frames, patches_per_frame, 3)
            all_video_position_ids.append(video_position_ids)
            # All the patches of a video are on the patch grid of its frames. Its timestamps are set in `preprocess`.
            video_layouts.append(
                {
                    "height": video.shape[-2],
                    "width": video.shape[-1],
                    "token_patch_indices": token_patch_indices.cpu(),
                    "patch_positions": video_position_ids.reshape(-1, 3).cpu(),
                    "grid_size": (crop_patches, crop_patches),
                    "num_low_res_tokens": 0,
                    "pooled_patch_offset": 0,
                    "timestamps": None,
                }
            )

        data = {
            "pixel_values_videos": torch.cat(all_crops, dim=0),
            "video_token_pooling": torch.cat(all_pooled, dim=0),
            "video_grids": torch.stack(all_grids, dim=0),
            "video_position_ids": torch.cat(all_video_position_ids, dim=0),
            # The layout of each video, to map between pixel coordinates and point indices (see
            # `Molmo3Processor.post_process_grounding`)
            "video_layouts": video_layouts,
        }
        return BatchFeature(data, tensor_type=return_tensors, skip_tensor_conversion=["video_layouts"])

    def get_frame_timestamps(self, metadata: VideoMetadata, num_frames: int) -> list[float]:
        """Sampled frame times in seconds, at full precision for formatting in the prompt."""
        fps = metadata.fps
        if fps is None:
            fps = self.max_fps
            logger.warning_once(
                "The input video's `fps` was not provided or could not be inferred. "
                f"Defaulting to `fps={fps}`. Please provide `video_metadata` for more accurate timestamps."
            )
        indices = metadata.frames_indices if metadata.frames_indices is not None else range(num_frames)
        return [index / fps for index in indices]

    @auto_docstring
    def preprocess(self, videos: VideoInput, **kwargs: Unpack[Molmo3VideoProcessorKwargs]) -> BatchFeature:
        return_metadata = kwargs.get("return_metadata", self.return_metadata)
        outputs = super().preprocess(videos, **{**kwargs, "return_metadata": True})

        for video_layout, video_metadata, video_grid in zip(
            outputs["video_layouts"], outputs["video_metadata"], outputs["video_grids"]
        ):
            timestamps = self.get_frame_timestamps(video_metadata, int(video_grid[0]))
            video_layout["timestamps"] = torch.tensor(timestamps, dtype=torch.float32)

        if not return_metadata:
            outputs.pop("video_metadata")
        return outputs


# TODO: check if we can't inherit from Molmo2Processor again
@auto_docstring
class Molmo3Processor(ProcessorMixin):
    videos_kwargs = {"return_metadata": True}
    return_mm_token_type_ids = True
    # TODO: write list explicitly
    skip_tensor_conversion = [*ProcessorMixin.skip_tensor_conversion, "image_layouts", "video_layouts", "layouts"]

    # Every grounding tag the model writes. Boxes, center-point tracks and `dopoints` are not decoded.
    grounding_tags = ("points3d", "pointsn", "points", "trace", "tracks", "bboxes", "seg", "box3d", "dopoints")
    # The `type` that `post_process_grounding` gives the points of each point tag
    point_tag_types = {
        "points": "points",
        "trace": "trace",
        "points3d": "points_3d",
        "pointsn": "points_normal",
    }

    def __init__(
        self,
        image_processor=None,
        video_processor=None,
        tokenizer=None,
        chat_template: str | None = None,
        # TODO: do we need this?
        patch_location: int = 4,
        **kwargs,
    ):
        r"""
        patch_location (`int`, *optional*, defaults to 4):
            Each ViT patch is split into a `patch_location x patch_location` grid of locations to point at, as in
            [`Molmo3Config`].
        """
        # TODO: rename to patch_location_size or something
        self.patch_location = patch_location
        # TODO: `image_token` and `video_token` are not set in tokenizer_config.json, so these always use the defaults
        self.image_token = getattr(tokenizer, "image_token", "<|image|>")
        self.video_token = getattr(tokenizer, "video_token", "<|video|>")
        self.image_token_id = tokenizer.convert_tokens_to_ids(self.image_token)
        self.video_token_id = tokenizer.convert_tokens_to_ids(self.video_token)
        # Ends a chat turn (not to be confused with image_end_token = "<im_end>")
        self.end_of_turn_token = "<|im_end|>"
        # The tokens a complete answer ends with
        self.stop_tokens = [
            token for token in (tokenizer.eos_token, tokenizer.pad_token, self.end_of_turn_token) if token is not None
        ]
        self.stop_token_ids = tokenizer.convert_tokens_to_ids(self.stop_tokens)

        # The tokens images and videos expand to, which `mm_token_type_ids` marks
        # TODO: not set in tokenizer_config.json
        self.image_start_token = "<im_start>"
        self.low_res_image_start_token = "<low_res_im_start>"
        self.image_end_token = "<im_end>"
        self.image_patch_token = "<im_patch>"
        self.image_low_res_token = "<im_low>"
        self.image_col_token = "<im_col>"
        self.frame_start_token = "<frame_start>"
        self.frame_end_token = "<frame_end>"
        self.image_token_ids = tokenizer.convert_tokens_to_ids(
            [
                self.image_patch_token,
                self.image_col_token,
                self.image_start_token,
                self.low_res_image_start_token,
                self.frame_start_token,
                self.image_end_token,
                self.frame_end_token,
                self.image_low_res_token,
            ]
        )
        self.frame_start_token_id = tokenizer.convert_tokens_to_ids(self.frame_start_token)
        self.frame_end_token_id = tokenizer.convert_tokens_to_ids(self.frame_end_token)
        # A point selects a pooled patch, a subpatch and a location. Its object ID follows as text.
        # Center and corresponding points use a different patch token. A patch followed by SEG_MASK
        # anchors a mask, and a lone POINT_PATCH ends the list.
        # TODO: tokens are in extra_special_tokens in tokenizer_config.json but only as a list and not a dict
        # should we update the config to a dict?
        self.point_patch_token = "<|POINT_PATCH|>"
        self.point_subpatch_token = "<|POINT_SUBPATCH|>"
        self.point_location_token = "<|POINT_LOC|>"
        self.center_patch_token = "<|CENTER_PATCH|>"
        self.corresponding_patch_token = "<|CORRESPONDING_PATCH|>"
        self.segmentation_mask_token = "<|SEG_MASK|>"
        self.point_patch_token_id = tokenizer.convert_tokens_to_ids(self.point_patch_token)
        self.point_subpatch_token_id = tokenizer.convert_tokens_to_ids(self.point_subpatch_token)
        self.point_location_token_id = tokenizer.convert_tokens_to_ids(self.point_location_token)
        self.center_patch_token_id = tokenizer.convert_tokens_to_ids(self.center_patch_token)
        self.corresponding_patch_token_id = tokenizer.convert_tokens_to_ids(self.corresponding_patch_token)
        self.segmentation_mask_token_id = tokenizer.convert_tokens_to_ids(self.segmentation_mask_token)

        # Patterns to parse the grounding tags of generated answers. Each tag pattern captures the tag name, its
        # `coords` and its label (the text the tag encloses, if any).
        self.grounding_tag_patterns = (
            # Boxes and tracks may contain nested tags or use a different closing tag.
            re.compile(
                r'<(tracks|bboxes|box3d) coords="([^"]+)">(.*?)</(?:tracks|bboxes|seg|point|box3d)>', re.DOTALL
            ),
            re.compile(r'<(points|trace) coords="([^"]+)"(?:/>|>(?:([^<]*)</(?:points?|trace)>)?)'),
            re.compile(r'<(seg|points3d|pointsn) coords="([^"]+)"(?:/>|>(?:([^<]*)</\1>)?)'),
        )
        decimal = r"\d+(?:\.\d+)?"
        self.point_id_pattern = re.compile(r" ?([0-9]+)")
        self.point_depth_pattern = re.compile(rf"\s*\d+\s+1\s+({decimal})")
        self.point_normal_pattern = re.compile(rf"\s*\d+\s+([12])\s+(-?{decimal})\s+(-?{decimal})\s+(-?{decimal})")
        super().__init__(image_processor, video_processor, tokenizer, chat_template=chat_template)

    @property
    def model_input_names(self):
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
        if text is not None:
            if grounding is None:
                grounding = [[] for _ in text]
            if len(grounding) != len(text):
                raise ValueError(f"Got {len(grounding)} groundings for {len(text)} texts.")

        # TODO: code below needs cleanup :(
        # Points in image coordinates need the size and timestamps of their image or video
        return_metadata = kwargs.pop("return_metadata", False)
        merged_kwargs = self._merge_kwargs(tokenizer_init_kwargs=self.tokenizer.init_kwargs, **kwargs)
        if videos is not None and text is not None:
            # The mixin already records which modality it expanded in each prompt.
            kwargs["return_text_replacement_offsets"] = True
            kwargs["text_kwargs"] = {**kwargs.get("text_kwargs", {}), "return_text_replacement_offsets": True}
        outputs = super().__call__(images=images, text=text, videos=videos, return_metadata=True, **kwargs)

        image_layouts = outputs.pop("image_layouts", [])
        if videos is not None:
            video_layouts = outputs.pop("video_layouts")
            if text is None:
                layouts = image_layouts + [[video_layout] for video_layout in video_layouts]
            else:
                layout_iterators_by_modality = {
                    "image": chain.from_iterable(image_layouts),
                    "video": iter(video_layouts),
                }
                layouts = [
                    [next(layout_iterators_by_modality[replacement["type"]]) for replacement in prompt_replacements]
                    for prompt_replacements in outputs["text_replacement_offsets"]
                ]

            num_frames, rows, cols = torch.as_tensor(outputs.pop("video_grids")).unbind(-1)
            # Images and videos are merged into pixel_values.
            # A video contributes num_frames * rows * cols tokens to the shared encoder.
            video_inputs = {
                "pixel_values": outputs.pop("pixel_values_videos"),
                "image_position_ids": outputs.pop("video_position_ids"),
                "image_token_pooling": outputs.pop("video_token_pooling"),
                "image_grids": torch.stack(
                    (num_frames * rows, cols, torch.zeros_like(cols), torch.zeros_like(cols)), dim=-1
                ),
                "image_num_crops": num_frames,
            }

            if images is not None:
                outputs.update(self._pack_visual_inputs(outputs, video_inputs, layouts))
            else:
                outputs.update(video_inputs)
        elif text is not None and images is None:
            layouts = [[] for _ in text]
        else:
            layouts = image_layouts

        if text is not None:
            outputs["grounding_indices"] = self._get_grounding_indices(outputs["input_ids"], grounding, layouts)
        if return_metadata:
            outputs["layouts"] = layouts
        else:
            outputs.pop("video_metadata", None)
        if not merged_kwargs["return_text_replacement_offsets"]:
            outputs.pop("text_replacement_offsets", None)

        return_tensors = merged_kwargs["text_kwargs"].get("return_tensors")
        return BatchFeature(
            data=outputs, tensor_type=return_tensors, skip_tensor_conversion=self.skip_tensor_conversion
        )

    # TODO: why is this so complicated
    @staticmethod
    def _pack_visual_inputs(image_inputs, video_inputs, layouts):
        """Pack crops, positions and pooling indices in placeholder order."""

        def iter_visual_tensors(visual_inputs):
            crop_counts = visual_inputs["image_num_crops"].tolist()
            return zip(
                torch.as_tensor(visual_inputs["pixel_values"]).split(crop_counts),
                torch.as_tensor(visual_inputs["image_position_ids"]).split(crop_counts),
                torch.as_tensor(visual_inputs["image_grids"]),
                strict=True,
            )

        image_tensor_iterator = iter_visual_tensors(image_inputs)
        video_tensor_iterator = iter_visual_tensors(video_inputs)
        ordered_visual_tensors = []
        for prompt_layouts in layouts:
            pooled_patch_offset = 0
            for layout in prompt_layouts:
                layout["pooled_patch_offset"] = pooled_patch_offset
                pooled_patch_offset += len(layout["token_patch_indices"])
                ordered_visual_tensors.append(
                    next(image_tensor_iterator) if layout["timestamps"] is None else next(video_tensor_iterator)
                )
        pixel_values_per_visual, position_ids_per_visual, grids = zip(*ordered_visual_tensors)
        device = pixel_values_per_visual[0].device
        pooling_size = max(layout["token_patch_indices"].shape[-1] for layout in chain.from_iterable(layouts))
        token_pooling_per_visual = []
        patch_offset = 0
        for pixel_values, layout in zip(pixel_values_per_visual, chain.from_iterable(layouts)):
            token_patch_indices = layout["token_patch_indices"].to(device)
            token_patch_indices = torch.where(token_patch_indices >= 0, token_patch_indices + patch_offset, -1)
            token_pooling_per_visual.append(
                F.pad(token_patch_indices, (0, pooling_size - token_patch_indices.shape[-1]), value=-1)
            )
            patch_offset += pixel_values.shape[0] * pixel_values.shape[1]
        return {
            "pixel_values": torch.cat([pixel_values.to(device) for pixel_values in pixel_values_per_visual]),
            "image_position_ids": torch.cat([position_ids.to(device) for position_ids in position_ids_per_visual]),
            "image_grids": torch.stack([grid.to(device) for grid in grids]),
            "image_num_crops": torch.tensor(
                [len(pixel_values) for pixel_values in pixel_values_per_visual], device=device
            ),
            "image_token_pooling": torch.cat(token_pooling_per_visual),
        }

    def validate_inputs(self, images=None, text=None, videos=None, audio=None, **kwargs):
        super().validate_inputs(images=images, text=text, videos=videos, audio=audio, **kwargs)
        if images is not None and text is not None:
            num_images_in_text = [sample.count(self.image_token) for sample in text]
            num_images = [len(sample) for sample in make_nested_list_of_images(images)]
            if num_images_in_text != num_images:
                raise ValueError(
                    f"The number of {self.image_token} tokens in each prompt should be the same as the number of "
                    f"images passed for that prompt. Found {num_images_in_text} {self.image_token} tokens and "
                    f"{num_images} images per sample. Pass the images as a list of lists, one list per prompt."
                )
        if videos is not None and text is not None:
            for sample in text:
                if sample.count(self.video_token) > 1:
                    raise ValueError("At most one video is supported per sample.")

    def replace_image_token(self, image_inputs: dict, image_idx: int, **kwargs) -> str:
        resized_h, resized_w, height, width = image_inputs["image_grids"][image_idx].tolist()
        low_res_tokens = (
            self.low_res_image_start_token + self.image_low_res_token * (resized_h * resized_w) + self.image_end_token
        )
        high_res_tokens = (
            self.image_start_token
            + (self.image_patch_token * width + self.image_col_token) * height
            + self.image_end_token
        )
        return low_res_tokens + high_res_tokens

    def replace_video_token(self, video_inputs: dict, video_idx: int, **kwargs) -> str:
        num_frames, num_patch_rows, num_patch_cols = video_inputs["video_grids"][video_idx].tolist()
        timestamps = self.video_processor.get_frame_timestamps(video_inputs["video_metadata"][video_idx], num_frames)
        frame_tokens = self.image_patch_token * (num_patch_rows * num_patch_cols)
        frames = " ".join(f"{timestamp:.1f} " + frame_tokens for timestamp in timestamps)
        return self.frame_start_token + frames + self.frame_end_token

    def create_mm_token_type_ids(self, input_ids: list) -> list[list[int]]:
        # Video frames use the image tokens, so a video is told apart by its span from `<frame_start>` to `<frame_end>`
        mm_token_type_ids = []
        for ids in input_ids:
            ids = np.array(ids if isinstance(ids, list) else ids.tolist())
            is_end = ids == self.frame_end_token_id
            is_video = np.cumsum(ids == self.frame_start_token_id) > np.cumsum(is_end) - is_end
            is_vision = np.isin(ids, self.image_token_ids)
            mm_token_type_ids.append(np.where(is_vision, np.where(is_video, 2, 1), 0).tolist())
        return mm_token_type_ids

    def _get_num_multimodal_tokens(self, image_sizes=None, **kwargs):
        """
        Computes the number of placeholder tokens needed for multimodal inputs with the given sizes.

        Args:
            image_sizes (`list[list[int]]`, *optional*):
                The input sizes formatted as (height, width) per each image.

        Returns:
            `MultiModalData`: A `MultiModalData` object holding number of tokens per each of the provided
            input modalities, along with other useful data.
        """
        vision_data = {}
        if image_sizes is not None:
            images_kwargs = self._merge_kwargs(**kwargs)["images_kwargs"]
            num_image_tokens, num_image_patches = [], []
            for image_size in image_sizes:
                image_grid, num_crops = self.image_processor.get_image_grid_and_crops(*image_size, images_kwargs)
                image_string = self.replace_image_token({"image_grids": torch.tensor([image_grid])}, image_idx=0)
                num_image_tokens.append(len(self.tokenizer.tokenize(image_string)))
                num_image_patches.append(num_crops)
            vision_data.update({"num_image_tokens": num_image_tokens, "num_image_patches": num_image_patches})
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

    def _get_grounding_indices(
        self, input_ids, grounding: list[list[dict]], layouts: list[list[dict]]
    ) -> "torch.Tensor":
        """The grounding selection at each prompt token, with indices local to its sequence."""
        patch_token_ids = torch.tensor(
            [self.point_patch_token_id, self.center_patch_token_id, self.corresponding_patch_token_id]
        )
        subpatch_id = self.point_subpatch_token_id
        location_id = self.point_location_token_id
        mask_id = self.segmentation_mask_token_id

        grounding_indices = []
        for ids, sample_grounding, sample_layouts in zip(input_ids, grounding, layouts):
            point_indices, mask_indices = self._get_point_and_mask_indices(sample_grounding, sample_layouts)
            ids = torch.as_tensor(ids)
            next_ids = F.pad(ids[1:], [0, 1], value=-1)
            is_patch = torch.isin(ids, patch_token_ids)
            is_point = is_patch & (next_ids == subpatch_id)
            is_mask = is_patch & (next_ids == mask_id)
            is_subpatch = ids == subpatch_id
            is_location = ids == location_id

            num_points, num_masks = int(is_location.sum()), int(is_mask.sum())
            point_counts = {len(point_indices), num_points, int(is_point.sum()), int(is_subpatch.sum())}
            if len(point_counts) > 1 or len(mask_indices) != num_masks:
                raise ValueError(
                    f"The prompt has {num_points} points and {num_masks} masks, but its grounding has "
                    f"{len(point_indices)} points and {len(mask_indices)} masks. Pass each earlier answer with its "
                    "`grounding` (see `Molmo3Processor.parse_response`) and points as `points` content blocks."
                )

            point_indices = torch.tensor(point_indices, dtype=torch.long).reshape(-1, 3)
            sample_indices = torch.full((len(ids), 3), -1, dtype=torch.long)
            sample_indices[is_point, 0] = point_indices[:, 0]
            sample_indices[is_subpatch, :2] = point_indices[:, :2]
            sample_indices[is_location] = point_indices
            sample_indices[is_mask, 0] = torch.tensor(mask_indices, dtype=torch.long)
            grounding_indices.append(sample_indices)
        return pad_sequence(grounding_indices, batch_first=True, padding_value=-1)

    def _get_point_and_mask_indices(
        self, grounding: list[dict], layouts: list[dict]
    ) -> tuple[list[tuple[int, int, int]], list[int]]:
        """The `(pooled_patch_index, subpatch_index, location)` of each point and the pooled_patch_index of each mask of
        the grounding of one prompt, in order.

        - pooled_patch_index is the index of the pooled patch (an image token, which pools several ViT patches) among
          all pooled patches of the sequence, across all its images or video frames, low-resolution tokens included.
          A mask is anchored on one.
        - subpatch_index is the slot of the ViT patch in the pooling window of pooled_patch_index (a column of the
          layout's `token_patch_indices`), not the index of the ViT patch itself.
        - location is the cell of the point in the `patch_location x patch_location` grid the ViT patch is split into,
          `location_x * patch_location + location_y`.
        """
        point_indices, mask_indices = [], []
        for entry in grounding:
            if (coordinates := entry.get("coordinates")) is not None:
                point_indices.extend(self._point_indices_from_coordinates(coordinates, layouts))
            else:
                # The indices of an earlier answer, only valid for the same images and processor settings. Only earlier
                # answers have masks.
                point_indices.extend(entry["point_indices"])
                mask_indices.extend(entry["mask_indices"])
        return point_indices, mask_indices

    def _point_indices_from_coordinates(
        self, coordinates: list[dict], layouts: list[dict]
    ) -> list[tuple[int, int, int]]:
        """The indices of the points of a `points` content block, in the order the model reads them."""
        if not layouts:
            raise ValueError("Points were given for a text without images or videos.")

        image_layouts = [layout for layout in layouts if layout["timestamps"] is None]
        video_layout = next((layout for layout in layouts if layout["timestamps"] is not None), None)
        point_indices = []
        for coordinate in coordinates:
            time = None
            if video_layout is not None and ("time" in coordinate or not image_layouts):
                layout = video_layout
                time = float(coordinate.get("time", 0.0))
            else:
                image_index = int(coordinate.get("mm_ix", 0))
                if not 0 <= image_index < len(image_layouts):
                    raise ValueError(f"A point refers to image {image_index}, but there are {len(image_layouts)}.")
                layout = image_layouts[image_index]
            if "x" in coordinate and "y" in coordinate:
                x, y = float(coordinate["x"]), float(coordinate["y"])
            elif "x_norm" in coordinate and "y_norm" in coordinate:
                x, y = float(coordinate["x_norm"]) * layout["width"], float(coordinate["y_norm"]) * layout["height"]
            else:
                raise ValueError(f"A point needs x and y, or x_norm and y_norm; got {sorted(coordinate)}.")
            point_indices.append(self._point_index_from_pixels(layout, x, y, time))

        # The points of a tag are listed in the order of their pooled patches
        return sorted(point_indices)

    def _point_index_from_pixels(self, layout, x: float, y: float, time: float | None = None) -> tuple[int, int, int]:
        """Pixel coordinates -> `(pooled_patch_index, subpatch_index, location)`, the inverse of
        `_pixels_from_point_index`."""
        # The frame nearest to the time
        frame = 0 if time is None else int((layout["timestamps"] - time).abs().argmin())
        num_rows, num_cols = layout["grid_size"]
        patch_x = num_cols * x / layout["width"]
        patch_y = num_rows * y / layout["height"]
        col = min(math.floor(patch_x), num_cols - 1)
        row = min(math.floor(patch_y), num_rows - 1)

        # (num_patches,)
        is_patch = (layout["patch_positions"] == torch.tensor([frame, row, col])).all(-1)
        patch_index = is_patch.nonzero()[0, 0]

        # `subpatch_index` is the slot of the ViT patch in the pooling window of the pooled patch, not a ViT patch index
        token, subpatch_index = (layout["token_patch_indices"] == patch_index).nonzero()[0].tolist()
        pooled_patch_index = layout["pooled_patch_offset"] + token
        patch_location = self.patch_location
        location_x = min(math.floor((patch_x - col) * patch_location), patch_location - 1)
        location_y = min(math.floor((patch_y - row) * patch_location), patch_location - 1)
        location = location_y + location_x * patch_location
        return pooled_patch_index, subpatch_index, location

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
        Parses generated answers into assistant messages to continue the chat with, as
        [`~ProcessorMixin.parse_response`] does. A grounding tag an answer was cut off in is dropped. With the
        `grounding` of an answer, its message also holds the indices of its points and masks (`{"point_indices",
        "mask_indices"}`, as plain lists that can be saved as JSON), which [`~ProcessorMixin.apply_chat_template`]
        passes back to the model.

        Args:
            response (`str`, token ids, 1D/2D tensor, or a list of these):
                The generated answer (without its prompt), as text or token ids, or a batch of them.
            schema (`dict`, *optional*):
                A response template. Defaults to the `response_template` of the tokenizer.
            prefix (`str`, token ids, 1D/2D tensor, or a list of these):
                The prompt the answer was generated from, or one per answer of a batch.
            tools (`list[Union[Dict, Callable]]`, *optional*):
                The tools available to the model, as [`~ProcessorMixin.apply_chat_template`] accepts them.
            grounding ([`Molmo3GroundingOutput`] or `list[Molmo3GroundingOutput]`, *optional*):
                The grounding of the answer, or of each answer of a batch, from
                `generate(..., return_dict_in_generate=True).grounding`.

        Returns:
            `dict` or `list[dict]`: The message of the answer, or of each answer of a batch.
        """
        parsed = super().parse_response(response, schema, prefix=prefix, tools=tools)

        batched = isinstance(parsed, list)
        messages, responses = (parsed, list(response)) if batched else ([parsed], [response])
        groundings = grounding if batched else [grounding]
        if groundings is None:
            groundings = [None] * len(messages)
        if len(groundings) != len(messages):
            raise ValueError(f"Got {len(groundings)} groundings for {len(messages)} answers.")

        for message, answer, entry in zip(messages, responses, groundings):
            text = message.get("content")
            if not isinstance(text, str):
                continue
            if self._is_cut_off(answer):
                text = message["content"] = self._drop_cut_off_tag(text).rstrip()

            # Each point of the text ends with a location token and each mask is a mask token
            # Slice in case tag is cut off.
            num_points = text.count(self.point_location_token)
            num_masks = text.count(self.segmentation_mask_token)
            if entry is not None and (num_points or num_masks):
                message["grounding"] = {
                    "point_indices": [list(point) for point in entry.point_indices[:num_points]],
                    "mask_indices": entry.mask_indices[:num_masks],
                }
        return parsed

    def _is_cut_off(self, answer) -> bool:
        """Whether a generated answer (text or token ids) stopped before the end of its turn."""
        if isinstance(answer, str):
            return not answer.endswith(tuple(self.stop_tokens))
        return len(answer) == 0 or int(answer[-1]) not in self.stop_token_ids

    def _drop_cut_off_tag(self, text: str) -> str:
        """The text of an answer that was cut off, without the grounding tag it was cut off in (a tag that never
        closed)."""
        cut = len(text)
        for kind in self.grounding_tags:
            at = text.rfind(f'<{kind} coords="')
            if at >= 0 and f"</{kind}>" not in text[at:] and '"/>' not in text[at:]:
                cut = min(cut, at)
        return text[:cut]

    def post_process_grounding(
        self,
        generated_ids,
        grounding,
        layouts: list[list[dict]],
        mask_threshold: float = 0.5,
    ) -> list[list[dict]]:
        """
        Decodes the points and masks of generated sequences (without their prompt) into pixel coordinates and masks.

        The layout of an image or a video, which the processor returns with `return_metadata=True`, says which ViT
        patches its tokens pool and where each patch is in it, as a dict with:

        - `height`, `width`: its size before resizing.
        - `token_patch_indices` (`torch.LongTensor` of shape `(num_pooled_patches, pooling_size)`): the index of the
          ViT patches (among its own patches) each pooled patch pools, low-resolution tokens first, `-1` for padding.
        - `patch_positions` (`torch.LongTensor` of shape `(num_patches, 3)`): the (frame, row, column) of each ViT patch
          on the patch grid of the resized image, `-1` for the patches of the global crop and of the overlap margins of
          an image, which are not on it.
        - `grid_size`: the `(rows, columns)` of the patch grid.
        - `num_low_res_tokens`: the number of low-resolution tokens of an image, which cannot be pointed at.
        - `pooled_patch_offset`: the pooled_patch_index of its first pooled patch, among the pooled patches of its
          sequence.
        - `timestamps` (`torch.FloatTensor` of shape `(num_frames,)`): the timestamp of each frame of a video, in
          seconds, `None` for an image.

        Args:
            generated_ids (`torch.Tensor` or `list[list[int]]`):
                The generated token ids of each sequence, without the prompt.
            grounding (`list[Molmo3GroundingOutput]`):
                The grounding of each sequence, from `generate(..., return_dict_in_generate=True).grounding`.
            layouts (`list[list[dict]]`):
                The processor's `layouts` from `return_metadata=True`. Each sequence has one layout per image or video
                in placeholder order, or an empty list for a text-only prompt.
            mask_threshold (`float`, *optional*, defaults to 0.5):
                Probability above which a pixel belongs to a mask.

        Returns:
            `list[list[dict]]`: For each sequence, one dict per grounding tag of its answer, in text order, with its
            `type`, its `label` (the text the tag encloses, if any) and the fields below. A tag pointing to both images
            and a video yields one element per consecutive group of image or video points.

            - `"points"`, `"trace"`, `"points_3d"` and `"points_normal"`: `image_index` (`torch.LongTensor` of shape
              `(num_points,)`), the image of each point, and `points` (`torch.FloatTensor` of shape `(num_points, 2)`),
              its `(x, y)` pixel coordinates. `"points_3d"` adds `depth` (`(num_points,)`, in meters, NaN where the
              model gives none), `"points_normal"` adds `normals` (`(num_points, 3)`, NaN where unattainable) and
              `flags` (`(num_points,)`).
            - `"video_points"`: `timestamps` (`(num_points,)`, in seconds) and `points`. `"video_tracks"` adds
              `object_ids` (`(num_points,)`).
            - `"segmentation"`: `image_index` (`(num_masks,)`) and `masks`, one boolean `(height, width)` tensor per
              mask, the size of its image.
        """
        if not len(generated_ids) == len(grounding) == len(layouts):
            raise ValueError("Pass one `grounding` and the layouts of one prompt per generated sequence.")
        return [
            self._decode_answer(ids, entry, sample_layouts, mask_threshold)
            for ids, entry, sample_layouts in zip(generated_ids, grounding, layouts)
        ]

    def _decode_answer(self, generated_ids, grounding, layouts: list, mask_threshold: float) -> list[dict]:
        """The grounding tags of one answer as elements of `post_process_grounding`."""
        elements = []
        previous_end = 0
        for tag, grounding_start, grounding_end in self._iter_grounding_tags(self._answer_text(generated_ids)):
            if tag.start() < previous_end:
                continue
            kind, coords, label = tag.groups()
            if kind == "seg":
                element = self._decode_masks(
                    label or None,
                    grounding.mask_scores[grounding_start:grounding_end],
                    grounding.mask_indices[grounding_start:grounding_end],
                    layouts,
                    mask_threshold,
                )
                decoded = [element] if element is not None else []
            else:
                decoded = self._decode_points(
                    kind, coords, label or None, grounding.point_indices[grounding_start:grounding_end], layouts
                )
            if decoded:
                elements.extend(decoded)
                previous_end = tag.end()
        return elements

    def _answer_text(self, generated_ids) -> str:
        """Generated ids as text, without the stop tokens. An answer that does not end in one was cut off, and a
        trailing tag that never closed is dropped."""
        ids = [int(t) for t in generated_ids]
        truncated = not ids or ids[-1] not in self.stop_token_ids
        while ids and ids[-1] in self.stop_token_ids:
            ids.pop()
        text = self.tokenizer.decode(ids, skip_special_tokens=False)
        return self._drop_cut_off_tag(text) if truncated else text

    def _iter_grounding_tags(self, text: str):
        """Yield candidate tags in text order with the start and end of their points or masks in the list."""
        matches = (match for pattern in self.grounding_tag_patterns for match in pattern.finditer(text))
        for tag in sorted(matches, key=lambda match: match.start()):
            kind, coords, _ = tag.groups()
            if kind == "seg":
                marker = self.segmentation_mask_token
            elif kind in self.point_tag_types or (kind == "tracks" and self.center_patch_token not in coords):
                marker = self.point_location_token
            else:
                continue
            # Markers anywhere before this tag count, including those in unsupported tags.
            grounding_start = text.count(marker, 0, tag.start())
            yield tag, grounding_start, grounding_start + coords.count(marker)

    def _decode_points(self, kind: str, coords: str, label, point_indices: list, layouts: list) -> list[dict]:
        """Decode each location together with the metadata the model wrote immediately after it."""
        points = []
        for point_index, coordinate_suffix in zip(point_indices, coords.split(self.point_location_token)[1:]):
            point = self._pixels_from_point_index(point_index, layouts)
            if point is None:
                continue
            point_metadata = self._point_metadata(kind, coordinate_suffix)
            if point_metadata is not None:
                points.append({**point, **point_metadata})
        elements = []
        for is_video, point_group in groupby(points, key=lambda point: "time" in point):
            group_points = list(point_group)
            if kind == "tracks" and not is_video:
                continue
            element = {
                "label": label,
                "points": torch.tensor([[point["x"], point["y"]] for point in group_points], dtype=torch.float32),
            }
            if kind == "tracks" or (kind in ("points", "trace") and is_video):
                element["type"] = "video_tracks" if kind == "tracks" else "video_points"
                element["timestamps"] = torch.tensor([point["time"] for point in group_points], dtype=torch.float32)
                if kind == "tracks":
                    element["object_ids"] = torch.tensor([point["object_id"] for point in group_points])
            else:
                element["type"] = self.point_tag_types[kind]
                element["image_index"] = torch.tensor([point.get("image", 0) for point in group_points])
                if kind == "points3d":
                    element["depth"] = torch.tensor([point["depth"] for point in group_points], dtype=torch.float32)
                elif kind == "pointsn":
                    element["normals"] = torch.tensor([point["normal"] for point in group_points], dtype=torch.float32)
                    element["flags"] = torch.tensor([point["flag"] for point in group_points])
            elements.append(element)
        return elements

    def _point_metadata(self, kind: str, text: str) -> dict | None:
        """Read the object ID and any depth or surface normal following one location token."""
        if kind == "points3d":
            # After the ID, "1 <depth>" supplies a depth and "0" marks a missing depth.
            match = self.point_depth_pattern.match(text)
            return {"depth": float(match[1]) if match else math.nan}
        if kind == "pointsn":
            # An unattainable or missing normal has flag 1 and NaN components.
            match = self.point_normal_pattern.match(text)
            if match is None:
                return {"flag": 1, "normal": [math.nan] * 3}
            flag, *components = match.groups()
            return {"flag": int(flag), "normal": [float(value) for value in components]}

        # For ordinary points, traces and tracks the model must write an ID after the location.
        match = self.point_id_pattern.match(text)
        if match is None:
            return None
        return {"object_id": int(match[1])} if kind == "tracks" else {}

    def _pixels_from_point_index(self, point_index, layouts: list[dict]) -> dict[str, float] | None:
        """`(pooled_patch_index, subpatch_index, location)` -> the image (or the time in the video) and the pixel
        coordinates of the point, or `None` for a pooled patch that cannot be pointed at (a low-resolution token or
        padding)."""
        pooled_patch_index, subpatch_index, location = (int(v) for v in point_index[:3])
        layout_index = self._layout_index(pooled_patch_index, layouts)
        if layout_index is None:
            return None

        layout = layouts[layout_index]
        token_patch_indices = layout["token_patch_indices"]
        if subpatch_index >= token_patch_indices.shape[1]:
            return None

        patch_index = int(token_patch_indices[pooled_patch_index - layout["pooled_patch_offset"], subpatch_index])
        if patch_index < 0:
            return None

        frame, row, col = layout["patch_positions"][patch_index].tolist()
        if row < 0:
            return None

        if layout["timestamps"] is not None:
            point = {"time": float(layout["timestamps"][frame])}
        else:
            point = {"image": sum(previous_layout["timestamps"] is None for previous_layout in layouts[:layout_index])}
        num_rows, num_cols = layout["grid_size"]
        patch_location = self.patch_location
        location_x, location_y = divmod(location, patch_location)
        # The center of the location cell, in patch units
        patch_x = col + (location_x + 0.5) / patch_location
        patch_y = row + (location_y + 0.5) / patch_location
        return {**point, "x": patch_x / num_cols * layout["width"], "y": patch_y / num_rows * layout["height"]}

    @staticmethod
    def _layout_index(token: int, layouts: list) -> int | None:
        """The image (or video) whose tokens hold a token of the prompt, or `None` for a token outside them."""
        for index, layout in enumerate(layouts):
            if (
                layout["pooled_patch_offset"]
                <= token
                < layout["pooled_patch_offset"] + len(layout["token_patch_indices"])
            ):
                return index
        return None

    def _decode_masks(self, label, mask_scores: list, mask_indices: list[int], layouts: list, threshold: float):
        """The masks of a `seg` tag, each the size of its image. Masks are only decoded for images."""
        if not mask_scores:
            return None
        image_layouts = [layout for layout in layouts if layout["timestamps"] is None]
        image_indices, masks = [], []
        for scores, pooled_patch_index in zip(mask_scores, mask_indices):
            image_index = self._layout_index(int(pooled_patch_index), image_layouts)
            if image_index is not None:
                image_indices.append(image_index)
                masks.append(self._decode_mask(scores, image_layouts[image_index], threshold))
        if not masks:
            return None
        return {"type": "segmentation", "label": label, "image_index": torch.tensor(image_indices), "masks": masks}

    def _decode_mask(self, scores, layout, threshold: float) -> torch.Tensor:
        """`(num_pooled_patches, pooling_size, num_locations)` mask probabilities -> a boolean mask the size of its
        image."""
        n = self.patch_location
        num_rows, num_cols = layout["grid_size"]

        # The high-resolution tokens
        token_patch_indices = layout["token_patch_indices"][layout["num_low_res_tokens"] :]
        start = layout["pooled_patch_offset"] + layout["num_low_res_tokens"]
        scores = torch.as_tensor(scores)[start : start + len(token_patch_indices), : token_patch_indices.shape[1]]
        scores = scores.float()
        token_patch_indices = token_patch_indices.to(scores.device)
        is_patch = token_patch_indices >= 0
        rows, cols = layout["patch_positions"].to(scores.device)[token_patch_indices[is_patch], 1:].unbind(-1)

        # The scores of the `n x n` locations of each ViT patch, at its position in the patch grid
        score = scores.new_zeros(num_rows, n, num_cols, n)
        score[rows, :, cols, :] = scores[is_patch].reshape(-1, n, n)
        score = score.reshape(num_rows * n, num_cols * n)
        size = (layout["height"], layout["width"])
        score = F.interpolate(score[None, None], size=size, mode="bilinear", align_corners=False)[0, 0]
        return score > threshold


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
