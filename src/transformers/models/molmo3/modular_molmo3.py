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
from itertools import chain, repeat
from typing import Any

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
from ...masking_utils import create_causal_mask, create_masks_for_generate
from ...modeling_outputs import BaseModelOutput, BaseModelOutputWithPast, BaseModelOutputWithPooling
from ...modeling_rope_utils import dynamic_rope_update
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS, slice_logits_to_keep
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
)
from ...utils.deprecation import deprecate_kwarg
from ...utils.generic import merge_with_config_defaults
from ...utils.output_capturing import capture_outputs
from ...video_utils import VideoInput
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
    Molmo2CausalLMOutputWithPast,
    Molmo2ForConditionalGeneration,
    Molmo2ImageProjectorMLP,
    Molmo2MLP,
    Molmo2Model,
    Molmo2ModelOutputWithPast,
    Molmo2PreTrainedModel,
    Molmo2RMSNorm,
    Molmo2VisionAttention,
    Molmo2VisionEncoderLayer,
    Molmo2VisionMLP,
    Molmo2VisionModel,
)
from ..molmo2.video_processing_molmo2 import Molmo2VideoProcessor, Molmo2VideoProcessorKwargs

# The generated attention applies the rotary embedding with Olmo2's function, which casts back from float32
from ..olmo2.modeling_olmo2 import (
    Olmo2RotaryEmbedding,
    apply_rotary_pos_emb,  # noqa: F401
    eager_attention_forward,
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


@dataclass
@auto_docstring(
    custom_intro="""
    Base class for Molmo3 causal language model (or autoregressive) outputs.
    """
)
class Molmo3CausalLMOutputWithPast(Molmo2CausalLMOutputWithPast):
    r"""
    grounding_cache (`Molmo3GroundingCache`, *optional*):
        The image-side tensors of the grounding head, built at prefill when a `grounding_state` is passed, or the
        `grounding_cache` that was passed. Pass it to the next decoding steps.
    """

    grounding_cache: "Molmo3GroundingCache | None" = None


@dataclass
@auto_docstring(
    custom_intro="""
    Base class for Molmo3 outputs, with hidden states and attentions.
    """
)
class Molmo3ModelOutputWithPast(Molmo2ModelOutputWithPast):
    r"""
    cache (`Cache`, *optional*, returned when `use_cache=True` is passed or when `config.use_cache=True`):
        It is a [`~cache_utils.Cache`] instance. For more details, see our [kv cache guide](https://huggingface.co/docs/transformers/en/kv_cache).

        Contains pre-computed hidden-states (key and values in the self-attention blocks) that can be used (see
        `cache` input) to speed up sequential decoding.
    image_outputs (`BaseModelOutputWithPooling`, *optional*):
        Output of the image encoder: `last_hidden_state`, `pooler_output`, `hidden_states` and `attentions`.
    grounding_queries (`tuple(torch.FloatTensor)`, *optional*):
        The output of [`Molmo3GroundingHead`] at the last position, returned when a `grounding_state` is passed: the
        pooled patch query, subpatch query, location logits and mask query of the token just fed.
    grounding_cache (`Molmo3GroundingCache`, *optional*):
        The image-side tensors of the grounding head, built at prefill when a `grounding_state` is passed, or the
        `grounding_cache` that was passed. Pass it to the next decoding steps.
    """

    grounding_queries: tuple[torch.FloatTensor, ...] | None = None
    grounding_cache: "Molmo3GroundingCache | None" = None


@dataclass
@auto_docstring(
    custom_intro="""
    Outputs of the Molmo3 text model.
    """
)
class Molmo3TextModelOutputWithPast(BaseModelOutputWithPast):
    r"""
    cache (`Cache`, *optional*, returned when `use_cache=True` is passed or when `config.use_cache=True`):
        It is a [`~cache_utils.Cache`] instance. For more details, see our [kv cache guide](https://huggingface.co/docs/transformers/en/kv_cache).

        Contains pre-computed hidden-states (key and values in the self-attention blocks) that can be used (see
        `cache` input) to speed up sequential decoding.
    pre_norm_hidden_state (`torch.FloatTensor` of shape `(batch_size, sequence_length, hidden_size)`, *optional*):
        Output of the last decoder layer, before the final normalization.
    """

    # TODO: check how other models handle this
    pre_norm_hidden_state: torch.FloatTensor | None = None


@dataclass
@auto_docstring(
    custom_intro="""
    Image (or video) features of Molmo3: the outputs of the vision tower, the pooled patches, and what the grounding
    head reads.
    """
)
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
            `input_point_indices`.
        mask_indices (`list[int]`):
            The pooled_patch_index of the pooled patch each generated segmentation mask is anchored on.
        mask_scores (`list[torch.Tensor]`):
            One `(num_image_tokens, pooling_size, patch_location**2)` tensor of mask probabilities per generated
            segmentation mask (`-1` where nothing can be selected).
        no_point (`float`, *optional*):
            Probability of the end-of-points choice at the first pooled patch selection that could end a list of
            points.
    """

    point_indices: list
    mask_indices: list
    mask_scores: list
    no_point: float | None = None


@dataclass
@auto_docstring(
    custom_intro="""
    Outputs of [`Molmo3ForConditionalGeneration.generate`] with `return_dict_in_generate=True`.
    """
)
class Molmo3GenerateOutput(GenerateDecoderOnlyOutput):
    r"""
    grounding (`list[Molmo3GroundingOutput]`, *optional*):
        The grounding of each generated sequence, which [`Molmo3Processor.post_process_grounding`] turns into
        coordinates and masks.
    """

    grounding: list[Molmo3GroundingOutput] | None = None


class Molmo3RMSNorm(Molmo2RMSNorm):
    pass


class Molmo3RotaryEmbedding(Olmo2RotaryEmbedding):
    @torch.no_grad()
    @dynamic_rope_update
    def forward(self, x, position_ids):
        if self.rope_type == "default":
            # TODO: check if we really have to keep this.
            # As in the original model, the inverse frequencies are computed on the device of the inputs: the `pow` of
            # a GPU differs from the one of a CPU in the last bit for some frequencies.
            base = self.config.rope_parameters["rope_theta"]
            dim = 2 * self.inv_freq.shape[-1]
            inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, device=x.device, dtype=torch.float) / dim))
        else:
            inv_freq = self.inv_freq.to(device=x.device, dtype=torch.float)
        freqs = position_ids[..., None].float() * inv_freq
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos() * self.attention_scaling
        sin = emb.sin() * self.attention_scaling
        return cos, sin


class Molmo3Attention(Molmo2Attention):
    """Molmo2 attention with the per-head (`qwen3`) q/k norm. The rotary embedding is applied in float32 and cast back,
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


class Molmo3VisionMLP(Molmo2VisionMLP):
    pass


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


class Molmo3VisionEncoderLayer(Molmo2VisionEncoderLayer):
    pass


@auto_docstring
class Molmo3VisionModel(Molmo2VisionModel):
    pass


class Molmo3PoolingPositionEmbedding(nn.Module):
    """A learned embedding of each slot of a pooling window, added to the features pooled there."""

    def __init__(self, num_positions: int, hidden_size: int):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(num_positions, hidden_size))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """`(num_tokens, pooling_size, hidden_size)` -> the same, with the embedding of each slot added."""
        return features + self.bias[None, : features.shape[-2]].to(features.dtype)


class Molmo3PoolingAttention(Molmo2VisionAttention):
    """Single-query attention pooling over the slots of a pooling window, without output projection. As in the
    original model, it is computed explicitly in float32: the query is scaled before the product with the keys."""

    def __init__(self, config: Molmo3AdapterConfig, hidden_size: int):
        super().__init__(config, hidden_size=hidden_size)
        del self.o_proj

    # TODO: remove einsum and check where we can inherit from. looks identical to other attn layers
    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r"""
        hidden_states (`torch.Tensor` of shape `(num_tokens, 1, hidden_size)`):
            The query of each pooled patch.
        encoder_hidden_states (`torch.Tensor` of shape `(num_tokens, pooling_size, hidden_size)`):
            The features of the slots of each pooling window.
        attention_mask (`torch.Tensor` of shape `(num_tokens, pooling_size)`):
            Which slots hold a valid patch.
        """
        query_states = self.q_proj(hidden_states)
        query_states = query_states.reshape(*query_states.shape[:2], -1, self.head_dim).float()
        key_states = self.k_proj(encoder_hidden_states)
        key_states = key_states.reshape(*key_states.shape[:2], -1, self.head_dim).float()
        value_states = self.v_proj(encoder_hidden_states)
        value_states = value_states.reshape(*value_states.shape[:2], -1, self.head_dim).float()

        attn_weights = torch.einsum("nqhd,nkhd->nhqk", query_states / math.sqrt(self.head_dim), key_states)
        attn_weights = attn_weights.masked_fill(~attention_mask[:, None, None, :], torch.finfo(attn_weights.dtype).min)
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_output = torch.einsum("nhqk,nkhd->nqhd", attn_weights, value_states)
        attn_output = attn_output.to(hidden_states.dtype).reshape(*attn_output.shape[:2], -1)
        return attn_output, attn_weights


# TODO: check if we can drop from modular, should inherit automatically
class Molmo3ImageProjectorMLP(Molmo2ImageProjectorMLP):
    pass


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
        super().__init__(config)
        # TODO inline
        pooling_input_dim = config.hidden_size * len(config.vision_feature_layer)
        self.image_pooling_2d = Molmo3PoolingAttention(config, hidden_size=pooling_input_dim)
        self.positional_embeddings = Molmo3PoolingPositionEmbedding(config.num_pooling_positions, pooling_input_dim)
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
        # TODO: check diff with molmo2
        flat_features = image_features.reshape(-1, image_features.shape[-1])

        valid_mask = pooled_patches_idx >= 0
        valid_token_mask = torch.any(valid_mask, -1)

        patches_to_pool = flat_features[torch.clip(pooled_patches_idx, 0)]
        patches_to_pool = patches_to_pool * valid_mask.to(patches_to_pool.dtype)[..., None]
        # The position embedding is added after masking, so it also enters the mean over padding slots
        patches_to_pool = self.positional_embeddings(patches_to_pool)

        num_valid_patches = valid_mask.float().sum(-1).clamp(min=1)
        query = patches_to_pool.sum(-2, keepdim=True) / num_valid_patches[:, None, None].to(patches_to_pool.dtype)

        pooled_features, _ = self.image_pooling_2d(query, patches_to_pool, attention_mask=valid_mask, **kwargs)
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


# TODO: fns below should prob be importet from somewhere
def pointer_rotary_embedding(position_ids: torch.Tensor, dim: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """float32 `(cos, sin)` of the grounding head's rotary embedding at `position_ids`, of shape
    `position_ids.shape + (dim,)`."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, device=position_ids.device, dtype=torch.float) / dim))
    freqs = position_ids.float()[..., None] * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_pointer_rotary_embedding(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Applies the grounding head's rotary embedding in float32."""
    x_float = x.float()
    return (x_float * cos + rotate_half(x_float) * sin).to(x.dtype)


# TODO: check if we can import
class Molmo3GroundingKeyMLP(nn.Module):
    """Gated MLP over the hidden state of each pooled patch and the features of its subpatches."""

    def __init__(self, hidden_size: int, subpatch_hidden_size: int, intermediate_size: int, output_size: int):
        super().__init__()
        self.pooled_patch_gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.subpatch_gate_proj = nn.Linear(subpatch_hidden_size, intermediate_size, bias=False)
        self.pooled_patch_up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.subpatch_up_proj = nn.Linear(subpatch_hidden_size, intermediate_size, bias=False)
        self.act_fn = ACT2FN["silu"]
        self.down_proj = nn.Linear(intermediate_size, output_size)

    def forward(self, pooled_patch_hidden_states: torch.Tensor, subpatch_features: torch.Tensor) -> torch.Tensor:
        gate = self.pooled_patch_gate_proj(pooled_patch_hidden_states) + self.subpatch_gate_proj(subpatch_features)
        up = self.pooled_patch_up_proj(pooled_patch_hidden_states) + self.subpatch_up_proj(subpatch_features)
        return self.down_proj(self.act_fn(gate) * up)


# TODO: check if we can inherit from somewhere
class Molmo3SubpatchConv(nn.Module):
    """Mixes each ViT patch with its neighbours before the ViT patch keys are read off it."""

    def __init__(self, input_size: int, output_size: int, kernel_size: int):
        super().__init__()
        self.proj = nn.Conv2d(input_size, output_size, 1)
        self.conv = nn.Conv2d(output_size, output_size, kernel_size, padding=kernel_size // 2)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """`(num_crops, grid * grid, input_size)` -> `(num_crops, grid * grid, output_size)`."""
        num_crops, num_patches, hidden_size = features.shape
        grid = math.isqrt(num_patches)
        x = features.reshape(num_crops, grid, grid, hidden_size).permute(0, 3, 1, 2)
        x = self.conv(F.gelu(self.proj(x)))
        return x.permute(0, 2, 3, 1).reshape(num_crops, num_patches, -1)


# The 8 neighbours each mask location diffuses with
MASK_EDGES = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


# TODO: check if we can inherit from somewhere
class Molmo3MaskAffinity(nn.Module):
    """Per-location edge weights used to diffuse the mask logits, predicted from the image alone."""

    def __init__(self, input_size: int, num_locations: int):
        super().__init__()
        self.upscale = math.isqrt(num_locations)
        self.conv = nn.Conv2d(input_size, len(MASK_EDGES) * num_locations, 3, padding=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """`(num_crops, grid * grid, input_size)` -> `(num_crops, 8, grid * upscale, grid * upscale)`."""
        num_crops, num_patches, hidden_size = features.shape
        grid = math.isqrt(num_patches)
        x = features.reshape(num_crops, grid, grid, hidden_size).permute(0, 3, 1, 2)
        return F.pixel_shuffle(self.conv(x), self.upscale)


# TODO: looks like it should be a method or module
def diffuse_mask(mask: torch.Tensor, weights: torch.Tensor, steps: int) -> torch.Tensor:
    """`mask <- mask + sum_j w_j (mask_j - mask)` over the 8 neighbours, `steps` times."""
    height, width = mask.shape[-2:]
    bounded = torch.tanh(weights) / len(MASK_EDGES)
    for _ in range(steps):
        padded = F.pad(mask, (1, 1, 1, 1), mode="replicate")
        delta = torch.zeros_like(mask)
        for i, (dy, dx) in enumerate(MASK_EDGES):
            neighbour = padded[..., 1 + dy : 1 + dy + height, 1 + dx : 1 + dx + width]
            delta = delta + bounded[:, i : i + 1] * (neighbour - mask)
        mask = mask + delta
    return mask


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
        diffusion_weights (`torch.Tensor` of shape `(num_crops, 8, grid * patch_location, grid * patch_location)`):
            Edge weights of the mask diffusion over the locations of each crop.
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
    prefill and updated in place by [`Molmo3ForConditionalGeneration.resolve_grounding`] at every decoding step. The
    image-side tensors it is resolved against are in [`Molmo3GroundingCache`].

    Args:
        pooled_patch_index (`torch.LongTensor` of shape `(batch_size,)`):
            Index of the pooled patch selected by the last patch token (`<|POINT_PATCH|>`, `<|CENTER_PATCH|>` or
            `<|CORRESPONDING_PATCH|>`) of each sequence.
        subpatch_index (`torch.LongTensor` of shape `(batch_size,)`):
            Slot of the subpatch selected at the last `<|POINT_SUBPATCH|>`, in the pooling window of
            `pooled_patch_index`.
        location (`torch.LongTensor` of shape `(batch_size,)`):
            Cell of the location selected at the last `<|POINT_LOC|>`, in the `patch_location x patch_location` grid of
            the subpatch.
        rotate_by (`torch.LongTensor` of shape `(batch_size,)`):
            Pooled patch to whose rotary position the next pooled patch query is rotated: the pooled patch of the
            previous point of the list (center points excluded), `0` at the start of a list.
        pooled_patch_resolved (`torch.BoolTensor` of shape `(batch_size,)`):
            Whether the last patch token selected a pooled patch, rather than ending the list. Only a resolved
            selection is fed back into the embeddings.
        list_started (`list[bool]`):
            Whether each sequence is inside a list of points started by `<|POINT_PATCH|>`. Inside a list, the end of
            the list is chosen by plain argmax, without the `no_point` threshold.
        last_select_token (`list[int | None]`):
            The last patch token of each sequence, `None` before the first one. A center point cannot be directly
            followed by another `<|CENTER_PATCH|>`.
        prev_token (`torch.LongTensor` of shape `(batch_size,)`, *optional*):
            The token fed at the previous decoding step, whose selection is added to the embedding of the next token.
            `None` before the first step.
        grounding (`list[Molmo3GroundingOutput]`):
            The points and masks generated so far, one [`Molmo3GroundingOutput`] per sequence.
    """

    def __init__(self):
        self.pooled_patch_index = torch.zeros(0, dtype=torch.long)
        self.subpatch_index = torch.zeros(0, dtype=torch.long)
        self.location = torch.zeros(0, dtype=torch.long)
        self.rotate_by = torch.zeros(0, dtype=torch.long)
        self.pooled_patch_resolved = torch.zeros(0, dtype=torch.bool)
        self.list_started: list[bool] = []
        self.last_select_token: list[int | None] = []
        self.prev_token: torch.Tensor | None = None
        self.grounding: list[Molmo3GroundingOutput] = []

    def reset(self, batch_size: int, device: torch.device):
        self.pooled_patch_index = torch.zeros(batch_size, dtype=torch.long, device=device)
        self.subpatch_index = torch.zeros(batch_size, dtype=torch.long, device=device)
        self.location = torch.zeros(batch_size, dtype=torch.long, device=device)
        self.rotate_by = torch.zeros(batch_size, dtype=torch.long, device=device)
        self.pooled_patch_resolved = torch.zeros(batch_size, dtype=torch.bool, device=device)
        self.list_started = [False] * batch_size
        self.last_select_token = [None] * batch_size
        self.prev_token = None
        self.grounding = [Molmo3GroundingOutput([], [], []) for _ in range(batch_size)]

    def get_selected_grounding_token_indices(self, sequence_length: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The `previous_ids` and `selected_grounding_token_indices` of [`Molmo3GroundingEmbedding.forward`] for a
        decoding step: the previous token of each sequence and its current selection, at the last of `sequence_length`
        positions."""
        pooled_patch_index = torch.where(self.pooled_patch_resolved, self.pooled_patch_index, -1)
        selected_grounding_token_indices = torch.stack(
            [pooled_patch_index, self.subpatch_index, self.location], dim=-1
        )
        previous_ids = F.pad(self.prev_token[:, None], [sequence_length - 1, 0], value=-1)
        selected_grounding_token_indices = F.pad(
            selected_grounding_token_indices[:, None], [0, 0, sequence_length - 1, 0], value=-1
        )
        return previous_ids, selected_grounding_token_indices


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

    def get_selected_grounding_token_indices(
        self, input_ids: torch.Tensor, input_point_indices: torch.Tensor, input_mask_indices: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The `previous_ids` and `selected_grounding_token_indices` of `forward` for the points and masks already in
        the input sequence (the prompt at prefill, or the full sequence in a forward pass without cache), read from
        `input_point_indices` and `input_mask_indices`.

        A point is a patch token (`<|POINT_PATCH|>`, `<|CENTER_PATCH|>` or `<|CORRESPONDING_PATCH|>`) followed by
        `<|POINT_SUBPATCH|><|POINT_LOC|>`, and takes the next entry of `input_point_indices`. A mask is a patch token
        followed by `<|SEG_MASK|>`, and takes the next entry of `input_mask_indices`. A patch token followed by neither
        ends a list of points or masks and selects nothing. Each grounding token's selection is placed on the token
        after it, where it is fed back, as in generation:

        ```
        <|POINT_PATCH|>     <|POINT_SUBPATCH|>          <|POINT_LOC|>            1 (the object id)
                            + pooled patch features     + subpatch embedding     + location embedding

        <|POINT_PATCH|>     <|SEG_MASK|>
                            + pooled patch features
        ```

        Args:
            input_ids (`torch.Tensor` of shape `(batch_size, sequence_length)`):
                Indices of the input sequence tokens.
            input_point_indices (`torch.Tensor` of shape `(batch_size, num_points, 3)`):
                One `(pooled_patch_index, subpatch_index, location)` triple per point of the prompt, padded with -1:

                - pooled_patch_index is the index of the pooled patch (an image token, which pools `pooling_size`
                  ViT patches) among all pooled patches of the sequence, across all its images or video frames,
                  low-resolution tokens included. `<|POINT_PATCH|>`, `<|CENTER_PATCH|>` and
                  `<|CORRESPONDING_PATCH|>` select it.
                - subpatch_index is the slot of the ViT patch in the pooling window of pooled_patch_index (a column of
                  `token_pooling`), not the index of the ViT patch itself.
                - location is the cell of the point in the `patch_location x patch_location` grid the ViT patch is
                  split into, `location_x * patch_location + location_y`.
            input_mask_indices (`torch.Tensor` of shape `(batch_size, num_masks)`):
                One pooled_patch_index per segmentation mask of the prompt, in prompt order, padded with -1: the
                pooled patch the mask is anchored on, indexed like the pooled_patch_index of `input_point_indices`.

        Returns:
            `tuple(torch.Tensor)`: `previous_ids` of shape `(batch_size, sequence_length)`, `input_ids` shifted right
            by one, and `selected_grounding_token_indices` of shape `(batch_size, sequence_length, 3)`, the selection
            of the token before each position.
        """
        config = self.config
        select_token_ids = [config.point_patch_id, config.center_patch_id, config.corresponding_patch_id]
        selects_token = torch.isin(input_ids, torch.tensor(select_token_ids, device=input_ids.device))
        next_ids = F.pad(input_ids[:, 1:], [0, 1], value=-1)
        is_point = selects_token & (next_ids == config.point_subpatch_id)
        is_mask = selects_token & (next_ids == config.seg_mask_id)
        is_subpatch = input_ids == config.point_subpatch_id
        is_location = input_ids == config.point_loc_id

        # TODO: check if we can drop this
        # (batch_size,) counts of the points and masks in the prompt and in `input_point_indices`/`input_mask_indices`
        is_point_index = input_point_indices[..., 0] >= 0
        is_mask_index = input_mask_indices >= 0
        num_points, num_masks = is_point.sum(-1), is_mask.sum(-1)
        num_point_indices, num_mask_indices = is_point_index.sum(-1), is_mask_index.sum(-1)
        torch_compilable_check(
            (num_point_indices == num_points)
            & (num_point_indices == is_subpatch.sum(-1))
            & (num_point_indices == is_location.sum(-1))
            & (num_mask_indices == num_masks),
            lambda: (
                f"The prompts have {num_points.tolist()} points and {num_masks.tolist()} masks, but "
                f"`input_point_indices` has {num_point_indices.tolist()} and `input_mask_indices` {num_mask_indices.tolist()}. "
                "Pass each earlier answer with its `grounding` (see `Molmo3Processor.parse_response`) and points as "
                "`points` content blocks, or the `point_indices` and `mask_indices` of its grounding to the model."
            ),
        )

        # The selection of each grounding token, at its own position. Boolean indexing is row-major on both sides, so
        # the n-th point (mask) of each sequence takes the n-th valid entry of `input_point_indices` (`input_mask_indices`).
        selected_grounding_token_indices = input_point_indices.new_full((*input_ids.shape, 3), -1)
        point_indices = input_point_indices[is_point_index]
        selected_grounding_token_indices[is_point] = point_indices
        selected_grounding_token_indices[is_subpatch] = point_indices
        selected_grounding_token_indices[is_location] = point_indices
        selected_grounding_token_indices[..., 0][is_mask] = input_mask_indices[is_mask_index]

        # Each selection is added to the token after its grounding token
        previous_ids = F.pad(input_ids[:, :-1], [1, 0], value=-1)
        selected_grounding_token_indices = F.pad(selected_grounding_token_indices[:, :-1], [0, 0, 1, 0], value=-1)
        return previous_ids, selected_grounding_token_indices

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        previous_ids: torch.Tensor,
        selected_grounding_token_indices: torch.Tensor,
        image_features: torch.Tensor,
        subpatch_features: torch.Tensor,
        pooled_patch_offsets: torch.Tensor,
    ) -> torch.Tensor:
        """Adds the selection of each grounding token to the embedding of the token that follows it: the pooled patch
        features after a patch token, the subpatch embedding after `<|POINT_SUBPATCH|>` and the location embedding
        after `<|POINT_LOC|>`. `previous_ids` and `selected_grounding_token_indices` come from the prompt
        (`get_selected_grounding_token_indices`) or from the grounding state of a decoding step
        (`Molmo3GroundingState.get_selected_grounding_token_indices`).

        Args:
            inputs_embeds (`torch.Tensor` of shape `(batch_size, sequence_length, hidden_size)`):
                Input embeddings, with the image features already scattered into the image tokens.
            previous_ids (`torch.Tensor` of shape `(batch_size, sequence_length)`):
                The token right before each position (`input_ids` shifted right by one), -1 where unknown.
            selected_grounding_token_indices (`torch.Tensor` of shape `(batch_size, sequence_length, 3)`):
                The `(pooled_patch_index, subpatch_index, location)` selected by the token before each position, -1
                where nothing is selected.
            image_features (`torch.Tensor` of shape `(num_image_tokens, hidden_size)`):
                Features of the pooled patches of all sequences, concatenated.
            subpatch_features (`torch.Tensor` of shape `(batch_size, num_pooled_patches, pooling_size, subpatch_hidden_size)`):
                Features of the subpatches of each pooled patch.
            pooled_patch_offsets (`torch.Tensor` of shape `(batch_size,)`):
                Index in `image_features` of the first pooled patch of each sequence.
        """
        config = self.config
        select_token_ids = [config.point_patch_id, config.center_patch_id, config.corresponding_patch_id]
        pooled_patch_index, subpatch_index, location = selected_grounding_token_indices.unbind(-1)
        is_selected = pooled_patch_index >= 0
        inputs_embeds = inputs_embeds.clone()

        batch_idx, seq_idx = (
            torch.isin(previous_ids, torch.tensor(select_token_ids, device=previous_ids.device)) & is_selected
        ).nonzero(as_tuple=True)
        features = image_features[pooled_patch_offsets[batch_idx] + pooled_patch_index[batch_idx, seq_idx]]
        inputs_embeds[batch_idx, seq_idx] += features.to(inputs_embeds.dtype)

        batch_idx, seq_idx = ((previous_ids == config.point_subpatch_id) & is_selected).nonzero(as_tuple=True)
        features = subpatch_features[
            batch_idx, pooled_patch_index[batch_idx, seq_idx], subpatch_index[batch_idx, seq_idx]
        ]
        inputs_embeds[batch_idx, seq_idx] += self.subpatch_embedding(features).to(inputs_embeds.dtype)

        batch_idx, seq_idx = ((previous_ids == config.point_loc_id) & (location >= 0)).nonzero(as_tuple=True)
        inputs_embeds[batch_idx, seq_idx] += self.location_embedding(location[batch_idx, seq_idx]).to(
            inputs_embeds.dtype
        )
        return inputs_embeds


class Molmo3GroundingImageEncoder(nn.Module):
    """Encodes the image side of the grounding head once, at prefill: the keys of the pooled patches, their subpatches and
    the locations within these are pointed at by, and the edge weights of the mask diffusion."""

    def __init__(self, config: Molmo3Config):
        super().__init__()
        self.config = config
        hidden_size = config.text_config.hidden_size
        vision_feature_size = config.vision_config.hidden_size * len(config.adapter_config.vision_feature_layer)
        pooled_patch_dim, subpatch_dim, location_dim = config.point_query_dims
        num_locations = config.patch_location**2
        subpatch_hidden_size = config.subpatch_hidden_size

        self.pooled_patch_k_proj = nn.Linear(hidden_size, pooled_patch_dim)
        self.subpatch_conv = Molmo3SubpatchConv(vision_feature_size, subpatch_hidden_size, config.subpatch_conv_kernel)
        self.subpatch_location_k_mlp = Molmo3GroundingKeyMLP(
            hidden_size, subpatch_hidden_size, subpatch_hidden_size * 2, subpatch_dim + location_dim * num_locations
        )
        self.mask_affinity = Molmo3MaskAffinity(vision_feature_size, num_locations)

    def get_pooled_patch_positions(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Rotary position of each pooled patch of each sequence: a running count of the high-resolution tokens, continued
        across images; the low-resolution tokens share the position of the first high-resolution token."""
        config = self.config
        is_high_res = input_ids == config.image_patch_id
        is_image = is_high_res | (input_ids == config.image_low_res_id)
        starts = (input_ids == config.low_res_image_start_token_id) | (input_ids == config.frame_start_token_id)
        positions = torch.zeros(
            input_ids.shape[0], int(is_image.sum(-1).max()), dtype=torch.long, device=input_ids.device
        )
        for b in range(input_ids.shape[0]):
            owner = (torch.cumsum(starts[b].long(), 0) - 1)[is_image[b]]
            high_res = is_high_res[b][is_image[b]].long()
            sequence_positions, offset = torch.zeros_like(owner), 0
            for i in torch.unique(owner).tolist():
                is_owned = owner == i
                local = (torch.cumsum(high_res[is_owned], 0) - 1).clamp(min=0)
                sequence_positions[is_owned] = local + offset
                offset += int(local.max()) + 1
            positions[b, : len(sequence_positions)] = sequence_positions
        return positions

    # TODO: This needs refactor
    def forward(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        image_features: torch.Tensor,
        patch_features: torch.Tensor,
        token_pooling: torch.Tensor,
        subpatch_features: torch.Tensor,
    ) -> Molmo3GroundingCache:
        """`hidden_states` are the hidden states of the prompt, normalized by `Molmo3Model.grounding_norm`."""
        config = self.config
        batch_size, num_pooled_patches, pooling_size = token_pooling.shape
        pooled_patch_dim, subpatch_dim, location_dim = config.point_query_dims
        num_locations = config.patch_location**2
        is_high_res = input_ids == config.image_patch_id
        is_image = is_high_res | (input_ids == config.image_low_res_id)
        is_pooled_patch = (token_pooling >= 0).any(-1)

        pooled_patch_positions = self.get_pooled_patch_positions(input_ids)
        pooled_patch_positions = F.pad(
            pooled_patch_positions, [0, max(0, num_pooled_patches - pooled_patch_positions.shape[1])]
        )[:, :num_pooled_patches]
        pooled_patch_hidden_states = hidden_states.new_zeros(batch_size, num_pooled_patches, hidden_states.shape[-1])
        pooled_patch_hidden_states[is_pooled_patch] = hidden_states[is_image]

        pooled_patch_keys = self.pooled_patch_k_proj(pooled_patch_hidden_states)
        cos, sin = pointer_rotary_embedding(pooled_patch_positions, pooled_patch_dim, config.pointer_rope_theta)
        pooled_patch_keys = apply_pointer_rotary_embedding(pooled_patch_keys, cos, sin) * is_pooled_patch[
            ..., None
        ].to(pooled_patch_keys.dtype)
        is_high_res_pooled_patch = torch.zeros_like(is_pooled_patch)
        is_high_res_pooled_patch[is_pooled_patch] = is_high_res[is_image]
        # Only the high-resolution tokens can be pointed at
        pointable_mask = (token_pooling >= 0) & is_high_res_pooled_patch[..., None]

        # The convolutions run on the ViT raster of each crop, before the gather by pooled patch reorders it
        valid = (token_pooling >= 0)[..., None]
        conv_features = self.subpatch_conv(patch_features)
        conv_features = conv_features.reshape(-1, conv_features.shape[-1])[token_pooling.clamp(min=0)]
        conv_features = conv_features * valid.to(conv_features.dtype)

        keys = self.subpatch_location_k_mlp(
            pooled_patch_hidden_states[:, :, None], subpatch_features + conv_features.to(subpatch_features.dtype)
        )
        subpatch_keys, location_keys = keys.split([subpatch_dim, location_dim * num_locations], dim=-1)
        diffusion_weights = self.mask_affinity(patch_features)

        pooled_patch_counts = is_pooled_patch.sum(-1)
        return Molmo3GroundingCache(
            pooled_patch_keys=pooled_patch_keys,
            pointable_mask=pointable_mask,
            subpatch_keys=subpatch_keys,
            location_keys=location_keys.reshape(
                batch_size, num_pooled_patches, pooling_size, num_locations, location_dim
            ),
            subpatch_features=subpatch_features,
            image_features=image_features,
            pooled_patch_offsets=F.pad(pooled_patch_counts.cumsum(0)[:-1], [1, 0]),
            pooled_patch_positions=pooled_patch_positions,
            token_pooling=token_pooling,
            diffusion_weights=diffusion_weights,
        )


class Molmo3GroundingHead(nn.Module):
    """Projects the hidden state of a grounding token to the queries that select a pooled patch, a
    subpatch (a ViT patch in it) and a location in that subpatch, or a segmentation mask, and scores these against the
    image side of the grounding head (`Molmo3GroundingCache`)."""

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
        """The pooled patch query, subpatch query, location logits and mask query of `hidden_states`, the hidden
        states normalized by `Molmo3Model.grounding_norm`."""
        return (
            self.pooled_patch_q_proj(hidden_states),
            self.subpatch_q_proj(hidden_states),
            self.location_classifier(hidden_states),
            self.mask_q_proj(hidden_states),
        )

    def pooled_patch_logits(
        self,
        query: torch.Tensor,
        b: int,
        grounding_cache: Molmo3GroundingCache,
        state: Molmo3GroundingState,
    ) -> torch.Tensor:
        """`(num_pooled_patches + 1,)` logits for sequence `b`, the last one being the end of the list of points."""
        cos, sin = pointer_rotary_embedding(
            grounding_cache.pooled_patch_positions[b, state.rotate_by[b]],
            query.shape[-1],
            self.config.pointer_rope_theta,
        )
        query = apply_pointer_rotary_embedding(query, cos, sin)
        logits = (grounding_cache.pooled_patch_keys[b].float() @ query.float()) / math.sqrt(query.shape[-1])
        logits = torch.where(grounding_cache.pointable_mask[b].any(-1), logits, SMALL_VALUE)
        return F.pad(logits, [0, 1])

    def subpatch_logits(
        self,
        query: torch.Tensor,
        b: int,
        grounding_cache: Molmo3GroundingCache,
        state: Molmo3GroundingState,
    ) -> torch.Tensor:
        keys = grounding_cache.subpatch_keys[b, state.pooled_patch_index[b]]
        return (keys.float() @ query.float()) / math.sqrt(keys.shape[-1])

    def mask_scores(
        self,
        query: torch.Tensor,
        b: int,
        grounding_cache: Molmo3GroundingCache,
        state: Molmo3GroundingState,
    ) -> torch.Tensor:
        """`(num_pooled_patches, pooling_size, num_locations)` mask probabilities for sequence `b`, -1 where nothing can be
        selected."""
        config = self.config
        pooled_patch_query, subpatch_query, location_query = query.float().split(config.point_query_dims, dim=-1)
        cos, sin = pointer_rotary_embedding(
            grounding_cache.pooled_patch_positions[b, state.pooled_patch_index[b]],
            pooled_patch_query.shape[-1],
            config.pointer_rope_theta,
        )
        pooled_patch_query = apply_pointer_rotary_embedding(pooled_patch_query, cos, sin)
        scores = (
            (grounding_cache.pooled_patch_keys[b].float() @ pooled_patch_query)[:, None, None]
            / math.sqrt(pooled_patch_query.shape[-1])
            + (grounding_cache.subpatch_keys[b].float() @ subpatch_query)[..., None]
            / math.sqrt(subpatch_query.shape[-1])
            + (grounding_cache.location_keys[b].float() @ location_query) / math.sqrt(location_query.shape[-1])
        )
        scores = self.diffuse(scores, b, grounding_cache)
        return torch.where(grounding_cache.pointable_mask[b][..., None], torch.sigmoid(scores), -1.0)

    def diffuse(self, scores: torch.Tensor, b: int, grounding_cache: Molmo3GroundingCache) -> torch.Tensor:
        """Scatters the scores onto the ViT raster of each crop of sequence `b`, diffuses them, and reads them back."""
        num_pooled_patches, pooling_size, num_locations = scores.shape
        num_crops, _, raster_size, _ = grounding_cache.diffusion_weights.shape
        upscale = math.isqrt(num_locations)
        grid = raster_size // upscale
        num_patches = grid * grid
        pooling = grounding_cache.token_pooling[b]
        keep = pooling >= 0
        crops = torch.unique(pooling[keep] // num_patches)
        crop_index = torch.full((num_crops,), -1, dtype=torch.long, device=crops.device)
        crop_index[crops] = torch.arange(len(crops), device=crops.device)
        local_index = crop_index[pooling[keep] // num_patches] * num_patches + pooling[keep] % num_patches

        raster = scores.new_zeros(len(crops) * num_patches, num_locations)
        raster[local_index] = scores[keep]
        mask = raster.reshape(len(crops), grid, grid, upscale, upscale).permute(0, 1, 3, 2, 4)
        mask = diffuse_mask(
            mask.reshape(len(crops), 1, grid * upscale, grid * upscale),
            grounding_cache.diffusion_weights[crops].to(mask.dtype),
            self.config.mask_diffusion_steps,
        )
        mask = mask.reshape(len(crops), grid, upscale, grid, upscale).permute(0, 1, 3, 2, 4)
        mask = mask.reshape(-1, num_locations)
        out = scores.clone()
        out[keep] = mask[local_index]
        return out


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
        self.grounding_subpatch_proj = nn.Linear(
            config.vision_config.hidden_size * len(config.adapter_config.vision_feature_layer),
            config.subpatch_hidden_size,
        )
        self.grounding_embedding = Molmo3GroundingEmbedding(config)
        self.language_model = Molmo3TextModel(config.text_config)
        self.grounding_norm = Molmo3RMSNorm(config.text_config.hidden_size, eps=config.text_config.rms_norm_eps)
        self.grounding_image_encoder = Molmo3GroundingImageEncoder(config)
        self.grounding_head = Molmo3GroundingHead(config)
        # Tokens that attend bidirectionally within a contiguous run of them
        self.vision_token_ids = [
            config.image_patch_id,
            config.image_low_res_id,
            config.image_col_id,
            config.image_start_token_id,
            config.low_res_image_start_token_id,
            config.image_end_token_id,
            config.frame_start_token_id,
            config.frame_end_token_id,
        ]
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
        image_patch_position_ids: torch.Tensor,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | Molmo3ImageFeaturesOutput:
        r"""
        image_patch_position_ids (`torch.Tensor` of shape `(num_crops, num_patches, 3)`):
            The (time, row, column) position of each ViT patch.
        """
        image_outputs: BaseModelOutputWithPooling = self.vision_tower(pixel_values, **kwargs)
        patch_features = torch.cat(
            [
                # TODO: this looks weird
                image_outputs.hidden_states[layer + 1 if layer >= 0 else layer]
                for layer in self.config.adapter_config.vision_feature_layer
            ],
            dim=-1,
        )
        position_embeddings = self.patch_position_embedding(image_patch_position_ids.clamp(min=0))
        patch_features = patch_features + position_embeddings.to(patch_features.dtype)

        pooled_features = self.multi_modal_projector(patch_features, image_token_pooling).last_hidden_state
        split_sizes = (image_grids[:, 0] * image_grids[:, 1] + image_grids[:, 2] * image_grids[:, 3]).tolist()
        # TODO: we usually don't have these classes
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
        video_patch_position_ids: torch.Tensor,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | Molmo3ImageFeaturesOutput:
        r"""
        video_patch_position_ids (`torch.Tensor` of shape `(num_frames, num_patches, 3)`):
            The (time, row, column) position of each ViT patch.
        """
        # Video frames only go through the low-res path: `num_frames` frames of `rows x cols` tokens, no high-res crops.
        num_frames, rows, cols = video_grids.unbind(-1)
        # TODO: can we avoid this?
        image_grids = torch.stack([num_frames * rows, cols, torch.zeros_like(cols), torch.zeros_like(cols)], dim=-1)
        return self.get_image_features(
            pixel_values_videos, video_token_pooling, image_grids, video_patch_position_ids, **kwargs
        )

    def get_token_type_masks(
        self, input_ids: torch.LongTensor | None, inputs_embeds: torch.Tensor, token_ids: list[int]
    ) -> torch.BoolTensor:
        """`(batch_size, sequence_length, len(token_ids))`: where each of `token_ids` is, from `input_ids` or, without
        them, from the embeddings (before the image features replace those of the image tokens)."""
        token_ids = torch.tensor(token_ids, device=inputs_embeds.device)
        if input_ids is not None:
            return input_ids[..., None] == token_ids
        embeddings = self.get_input_embeddings()(token_ids)
        return (inputs_embeds[..., None, :] == embeddings).all(-1)

    def get_placeholder_mask(self, input_ids: torch.LongTensor, inputs_embeds: torch.Tensor, image_features):
        """The high- and low-resolution image tokens and the video tokens, which take the image features."""
        special_image_mask = self.get_token_type_masks(
            input_ids, inputs_embeds, [self.config.image_patch_id, self.config.image_low_res_id]
        ).any(-1)
        n_image_tokens = special_image_mask.sum()
        torch_compilable_check(
            n_image_tokens * inputs_embeds.shape[-1] == image_features.numel(),
            f"Image features and image tokens do not match, tokens: {n_image_tokens}, features: {image_features.shape[0]}",
        )
        return special_image_mask.unsqueeze(-1).to(inputs_embeds.device)

    def get_block_sequence_ids(
        self, input_ids: torch.LongTensor | None, inputs_embeds: torch.Tensor
    ) -> torch.LongTensor:
        """Contiguous runs of vision tokens attend to each other bidirectionally; a `<frame_start>` starts a new run.
        Returns the run of each vision token, and -1 for the other tokens."""
        vision_token_ids = self.vision_token_ids
        masks = self.get_token_type_masks(input_ids, inputs_embeds, vision_token_ids)
        is_vision = masks.any(-1)
        is_frame_start = masks[..., vision_token_ids.index(self.config.frame_start_token_id)]
        runs = torch.cumsum((~is_vision) | is_frame_start, -1)
        return torch.where(is_vision, runs, -1)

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
        image_patch_position_ids: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        video_token_pooling: torch.Tensor | None = None,
        video_grids: torch.Tensor | None = None,
        video_patch_position_ids: torch.Tensor | None = None,
        input_point_indices: torch.Tensor | None = None,
        input_mask_indices: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        mm_encoder_outputs: dict[str, Molmo3ImageFeaturesOutput] | None = None,
        grounding_state: Molmo3GroundingState | None = None,
        grounding_cache: Molmo3GroundingCache | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | Molmo3ModelOutputWithPast:
        r"""
        image_patch_position_ids (`torch.Tensor` of shape `(num_crops, num_patches, 3)`, *optional*):
            The (time, row, column) position of each ViT patch of the images.
        video_patch_position_ids (`torch.Tensor` of shape `(num_frames, num_patches, 3)`, *optional*):
            The (time, row, column) position of each ViT patch of the videos.
        input_point_indices (`torch.Tensor` of shape `(batch_size, num_points, 3)`, *optional*):
            The `(pooled_patch_index, subpatch_index, location)` of each point of the prompt, in order, padded with
            -1 (see [`Molmo3GroundingEmbedding.get_selected_grounding_token_indices`]): the
            `point_indices` of the groundings of earlier answers, or of points given in the prompt.
        input_mask_indices (`torch.Tensor` of shape `(batch_size, num_masks)`, *optional*):
            The pooled_patch_index of each segmentation mask of the prompt, in order, padded with -1: the
            `mask_indices` of the groundings of earlier answers.
        grounding_state (`Molmo3GroundingState`, *optional*):
            The pointing and segmentation state of a generation, created by [`~Molmo3ForConditionalGeneration.generate`].
            Reset at prefill and updated in place at every decoding step.
        grounding_cache (`Molmo3GroundingCache`, *optional*):
            The image-side tensors of the grounding head, as returned by the prefill forward pass. Only read at the
            decoding steps.
        """
        # Both may be given: inputs_embeds are used as they are, and input_ids locate the image and grounding
        # tokens, which the grounding head needs
        if input_ids is None and inputs_embeds is None:
            raise ValueError("You must specify input_ids, inputs_embeds, or both")
        if pixel_values is not None and pixel_values_videos is not None:
            raise ValueError("pixel_values and pixel_values_videos are provided at the same time")
        if (pixel_values is not None or pixel_values_videos is not None) and mm_encoder_outputs is not None:
            raise ValueError(
                "You cannot specify both pixel_values/pixel_values_videos and mm_encoder_outputs at the same time"
            )
        if (input_point_indices is None) ^ (input_mask_indices is None):
            raise ValueError("You must specify both or neither of input_point_indices and input_mask_indices")

        has_input_grounding = input_point_indices is not None and (
            input_point_indices.shape[1] > 0 or input_mask_indices.shape[1] > 0
        )
        if has_input_grounding and input_ids is None:
            raise ValueError(
                "input_point_indices and input_mask_indices need input_ids to locate the points and masks"
            )

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        mm_encoder_outputs = mm_encoder_outputs if mm_encoder_outputs is not None else {}
        if mm_encoder_outputs.get("image") is None and pixel_values is not None:
            mm_encoder_outputs["image"] = self.get_image_features(
                pixel_values, image_token_pooling, image_grids, image_patch_position_ids
            )
        if mm_encoder_outputs.get("video") is None and pixel_values_videos is not None:
            mm_encoder_outputs["video"] = self.get_video_features(
                pixel_values_videos, video_token_pooling, video_grids, video_patch_position_ids
            )
        image_outputs = mm_encoder_outputs.get("image")
        if image_outputs is None:
            image_outputs = mm_encoder_outputs.get("video")

        # Computed before the image features replace the embeddings of the image tokens
        is_prefill = cache is None or not cache.is_initialized or image_outputs is not None
        block_sequence_ids = self.get_block_sequence_ids(input_ids, inputs_embeds) if is_prefill else None

        # TODO: cleanup or move to method
        image_features = patch_features = token_pooling = subpatch_features = None
        if image_outputs is not None:
            image_features = torch.cat(image_outputs.pooler_output, dim=0).to(inputs_embeds.device)
            special_image_mask = self.get_placeholder_mask(input_ids, inputs_embeds, image_features)
            inputs_embeds = inputs_embeds.masked_scatter(special_image_mask, image_features.to(inputs_embeds.dtype))

            # Add grounding inputs
            # The pooled patches of each sequence, padded to the same number: (batch_size, num_pooled_patches, pooling_size)
            token_pooling = image_outputs.token_pooling.to(inputs_embeds.device)
            pooled_patch_counts = special_image_mask[..., 0].sum(-1)
            is_pooled_patch = (
                torch.arange(int(pooled_patch_counts.max()), device=pooled_patch_counts.device)
                < pooled_patch_counts[:, None]
            )
            token_pooling = token_pooling.new_full(
                (*is_pooled_patch.shape, token_pooling.shape[-1]), -1
            ).masked_scatter(is_pooled_patch[..., None], token_pooling)
            patch_features = image_outputs.patch_features.to(inputs_embeds.device)
            gathered_patch_features = patch_features.reshape(-1, patch_features.shape[-1])[token_pooling.clamp(min=0)]
            gathered_patch_features = gathered_patch_features * (token_pooling >= 0)[..., None].to(
                patch_features.dtype
            )

            if has_input_grounding or grounding_state is not None:
                subpatch_features = self.grounding_subpatch_proj(gathered_patch_features)
            if has_input_grounding:
                previous_ids, selected_grounding_token_indices = (
                    self.grounding_embedding.get_selected_grounding_token_indices(
                        input_ids, input_point_indices, input_mask_indices
                    )
                )
                inputs_embeds = self.grounding_embedding(
                    inputs_embeds,
                    previous_ids,
                    selected_grounding_token_indices,
                    image_features,
                    subpatch_features,
                    pooled_patch_offsets=F.pad(pooled_patch_counts.cumsum(0)[:-1], [1, 0]),
                )
        elif grounding_state is not None and grounding_cache is not None:
            previous_ids, selected_grounding_token_indices = grounding_state.get_selected_grounding_token_indices(
                inputs_embeds.shape[1]
            )
            inputs_embeds = self.grounding_embedding(
                inputs_embeds,
                previous_ids,
                selected_grounding_token_indices,
                grounding_cache.image_features,
                grounding_cache.subpatch_features,
                grounding_cache.pooled_patch_offsets,
            )

        # TODO: format as other causal mask calls
        # An already prepared 4D mask (e.g. from `generate`) is returned as is by `create_causal_mask`
        causal_mask = create_causal_mask(
            config=self.config.get_text_config(),
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache=cache,
            position_ids=position_ids,
            block_sequence_ids=block_sequence_ids,
        )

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
            grounding_hidden_states = self.grounding_norm(outputs.pre_norm_hidden_state)
            # only called at end of prefill
            if image_features is not None and input_ids is not None:
                grounding_state.reset(inputs_embeds.shape[0], inputs_embeds.device)
                grounding_cache = self.grounding_image_encoder(
                    input_ids,
                    grounding_hidden_states,
                    image_features,
                    patch_features,
                    token_pooling,
                    subpatch_features,
                )
            grounding_queries = self.grounding_head(grounding_hidden_states[:, -1])

        return Molmo3ModelOutputWithPast(
            last_hidden_state=outputs.last_hidden_state,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=mm_encoder_outputs.get("image"),
            grounding_queries=grounding_queries,
            grounding_cache=grounding_cache,
        )


@auto_docstring(
    custom_intro="""
    The Molmo3 model which consists of a vision backbone, a pooling adapter, a language model with a language modeling
    head, and a grounding head for pointing and segmentation.
    """
)
class Molmo3ForConditionalGeneration(Molmo2ForConditionalGeneration):
    def __init__(self, config: Molmo3Config):
        super().__init__(config)
        self.model = Molmo3Model(config)
        self.post_init()

    @auto_docstring
    def get_image_features(
        self,
        pixel_values: torch.Tensor,
        image_token_pooling: torch.Tensor,
        image_grids: torch.Tensor,
        # TODO: check that image_patch_position_ids is best way to do this (standard), check videos as well
        image_patch_position_ids: torch.Tensor,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        r"""
        image_patch_position_ids (`torch.Tensor` of shape `(num_crops, num_patches, 3)`):
            The (time, row, column) position of each ViT patch.
        """
        return self.model.get_image_features(
            pixel_values, image_token_pooling, image_grids, image_patch_position_ids, **kwargs
        )

    @auto_docstring
    def get_video_features(
        self,
        pixel_values_videos: torch.Tensor,
        video_token_pooling: torch.Tensor,
        video_grids: torch.Tensor,
        video_patch_position_ids: torch.Tensor,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        r"""
        video_patch_position_ids (`torch.Tensor` of shape `(num_frames, num_patches, 3)`):
            The (time, row, column) position of each ViT patch.
        """
        return self.model.get_video_features(
            pixel_values_videos, video_token_pooling, video_grids, video_patch_position_ids, **kwargs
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
        image_patch_position_ids: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        video_token_pooling: torch.Tensor | None = None,
        video_grids: torch.Tensor | None = None,
        video_patch_position_ids: torch.Tensor | None = None,
        input_point_indices: torch.Tensor | None = None,
        input_mask_indices: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        mm_encoder_outputs: dict[str, Molmo3ImageFeaturesOutput] | None = None,
        grounding_state: Molmo3GroundingState | None = None,
        grounding_cache: Molmo3GroundingCache | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | Molmo3CausalLMOutputWithPast:
        r"""
        image_patch_position_ids (`torch.Tensor` of shape `(num_crops, num_patches, 3)`, *optional*):
            The (time, row, column) position of each ViT patch of the images.
        video_patch_position_ids (`torch.Tensor` of shape `(num_frames, num_patches, 3)`, *optional*):
            The (time, row, column) position of each ViT patch of the videos.
        input_point_indices (`torch.Tensor` of shape `(batch_size, num_points, 3)`, *optional*):
            The `(pooled_patch_index, subpatch_index, location)` of each point of the prompt, in order, padded with
            -1 (see [`Molmo3GroundingEmbedding.get_selected_grounding_token_indices`]): the
            `point_indices` of the groundings of earlier answers, or of points given in the prompt.
        input_mask_indices (`torch.Tensor` of shape `(batch_size, num_masks)`, *optional*):
            The pooled_patch_index of each segmentation mask of the prompt, in order, padded with -1: the
            `mask_indices` of the groundings of earlier answers.
        grounding_state (`Molmo3GroundingState`, *optional*):
            The pointing and segmentation state of a generation, created by [`~Molmo3ForConditionalGeneration.generate`].
            Reset at prefill and updated in place at every decoding step. When given together with a
            `grounding_cache`, the logits of the last position are constrained to what the grounding head allows
            next.
        grounding_cache (`Molmo3GroundingCache`, *optional*):
            The image-side tensors of the grounding head, as returned by the prefill forward pass. Only read at the
            decoding steps.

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
        >>> generated_ids = output.sequences[0, inputs["input_ids"].shape[1] :]
        >>> processor.post_process_grounding(generated_ids, output.grounding[0], images=[image])
        ```"""
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_token_pooling=image_token_pooling,
            image_grids=image_grids,
            image_num_crops=image_num_crops,
            image_patch_position_ids=image_patch_position_ids,
            pixel_values_videos=pixel_values_videos,
            video_token_pooling=video_token_pooling,
            video_grids=video_grids,
            video_patch_position_ids=video_patch_position_ids,
            input_point_indices=input_point_indices,
            input_mask_indices=input_mask_indices,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            mm_encoder_outputs=mm_encoder_outputs,
            grounding_state=grounding_state,
            grounding_cache=grounding_cache,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        # Only compute necessary logits, and do not upcast them to float if we are not computing the loss
        hidden_states = slice_logits_to_keep(hidden_states, logits_to_keep)
        logits = self.lm_head(hidden_states)

        if grounding_state is not None and outputs.grounding_cache is not None and input_ids is not None:
            logits = self.resolve_grounding(
                input_ids[:, -1], outputs.grounding_queries, logits, outputs.grounding_cache, grounding_state
            )
            grounding_state.prev_token = input_ids[:, -1]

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
            grounding_cache=outputs.grounding_cache,
        )

    @torch.no_grad()
    def resolve_grounding(
        self,
        tokens: torch.LongTensor,
        grounding_queries: tuple[torch.Tensor, ...],
        logits: torch.Tensor,
        grounding_cache: Molmo3GroundingCache,
        state: Molmo3GroundingState,
    ) -> torch.Tensor:
        """Resolves the grounding token each sequence was fed, and constrains the logits of its next token."""
        config, head = self.config, self.model.grounding_head
        grounding_ids = [
            config.point_patch_id,
            config.point_subpatch_id,
            config.point_loc_id,
            config.seg_mask_id,
            config.center_patch_id,
            config.corresponding_patch_id,
        ]
        pooled_patch_queries, subpatch_queries, location_logits, mask_queries = grounding_queries
        # The constants of the original model, within the range of the logits' dtype
        small_value = max(SMALL_VALUE, torch.finfo(logits.dtype).min)
        large_value = min(LARGE_VALUE, torch.finfo(logits.dtype).max)
        select_tokens = (config.point_patch_id, config.center_patch_id, config.corresponding_patch_id)

        for b, token in enumerate(tokens.tolist()):
            next_logits, grounding = logits[b, -1], state.grounding[b]
            if token in select_tokens:
                state.last_select_token[b] = token
                pooled_patch_logits = head.pooled_patch_logits(pooled_patch_queries[b], b, grounding_cache, state)
                end_of_points = len(pooled_patch_logits) - 1
                if token == config.center_patch_id:
                    # A center point can never end a list
                    index = int(pooled_patch_logits[:-1].argmax())
                else:
                    no_point = float(torch.softmax(pooled_patch_logits.float(), -1)[-1])
                    if grounding.no_point is None:
                        grounding.no_point = no_point
                    # Stop only when the pooled patches hold less than half of the probability mass, except that a list
                    # already under way stops by plain argmax
                    continuing = token == config.point_patch_id and state.list_started[b]
                    if not continuing and no_point < 0.5:
                        pooled_patch_logits[-1] = SMALL_VALUE
                    index = int(pooled_patch_logits.argmax())
                if token == config.point_patch_id:
                    state.list_started[b] = index != end_of_points
                if index == end_of_points:
                    state.pooled_patch_index[b] = 0
                    state.rotate_by[b] = 0
                    state.pooled_patch_resolved[b] = False
                    next_logits[grounding_ids] = small_value
                else:
                    state.pooled_patch_index[b] = index
                    state.pooled_patch_resolved[b] = True
                    if token != config.center_patch_id:
                        # The next pooled patch query rotates to this one
                        state.rotate_by[b] = index
                    allowed = next_logits[grounding_ids].clone()
                    next_logits.fill_(small_value)
                    next_logits[grounding_ids] = allowed
            elif token == config.seg_mask_id:
                grounding.mask_scores.append(head.mask_scores(mask_queries[b], b, grounding_cache, state).cpu())
                grounding.mask_indices.append(int(state.pooled_patch_index[b]))
            elif token == config.point_subpatch_id:
                state.subpatch_index[b] = int(
                    head.subpatch_logits(subpatch_queries[b], b, grounding_cache, state).argmax()
                )
                next_logits[config.point_loc_id] = large_value
            elif token == config.point_loc_id:
                state.location[b] = int(location_logits[b].float().argmax())
                grounding.point_indices.append(
                    (int(state.pooled_patch_index[b]), int(state.subpatch_index[b]), int(state.location[b]))
                )
                if state.last_select_token[b] == config.center_patch_id:
                    next_logits[config.center_patch_id] = small_value
            else:
                # These can only follow a pooled patch selection
                next_logits[[config.seg_mask_id, config.point_subpatch_id, config.point_loc_id]] = small_value
        return logits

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
        has_images = any(
            kwargs.get(key) is not None for key in ("pixel_values", "pixel_values_videos", "mm_encoder_outputs")
        )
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

    def _update_model_kwargs_for_generation(
        self,
        outputs: ModelOutput,
        model_kwargs: dict[str, Any],
        is_encoder_decoder: bool = False,
        num_new_tokens: int = 1,
    ) -> dict[str, Any]:
        model_kwargs = super()._update_model_kwargs_for_generation(
            outputs, model_kwargs, is_encoder_decoder, num_new_tokens
        )
        # Built at prefill, then passed unchanged to every decoding step
        if outputs.get("grounding_cache") is not None:
            model_kwargs["grounding_cache"] = outputs.grounding_cache
        return model_kwargs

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
        if not is_first_iteration and use_cache:
            # Only read at prefill
            for key in (
                "image_patch_position_ids",
                "video_patch_position_ids",
                "input_point_indices",
                "input_mask_indices",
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
        **kwargs,
    ) -> dict:
        # The bidirectional blocks over image tokens are only needed at prefill, which builds its own mask
        return create_masks_for_generate(
            config=config.get_text_config(),
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache=cache,
            position_ids=position_ids,
        )


def get_image_patch_position_ids(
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
        "image_patch_position_ids",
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

        # Difference to Molmo2 which doesn't have patch_position_ids and layouts
        patch_position_ids, layouts, pooled_patch_offset = [], [], 0
        for image, grid, pooled_indices, position in zip(images, grids, pooled, positions):
            image_patch_position_ids = get_image_patch_position_ids(
                image.shape[-2], image.shape[-1], max_crops, overlap_margins, crop_size, patch_size
            )
            # The patches of the high-resolution crops, outside the overlap margins, are on the patch grid
            image_patch_positions = image_patch_position_ids.reshape(-1, 3)
            is_on_grid = image_patch_positions[:, :1] == 1
            patch_positions = torch.where(is_on_grid, image_patch_positions * torch.tensor([0, 1, 1]), -1)
            pooled_patch_offset = 0 if position == 0 else pooled_patch_offset + len(layouts[-1]["token_patch_indices"])
            layouts.append(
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
            image_patch_position_ids[..., 0] += 2 * position
            patch_position_ids.append(image_patch_position_ids)

        layouts = iter(layouts)
        data = {
            "pixel_values": torch.cat(all_crops, dim=0),
            "image_token_pooling": torch.cat(all_pooled, dim=0),
            "image_grids": torch.stack(grids, dim=0),
            "image_num_crops": torch.tensor([crops.shape[0] for crops in patches], dtype=torch.int64, device=device),
            "image_patch_position_ids": torch.cat(patch_position_ids).to(device),
            # The layout of each image of each sample, to map between pixel coordinates and point indices (see
            # `Molmo3Processor.post_process_grounding`). Kept as a list so it stays on CPU and is never moved to the
            # processing device.
            "image_layouts": [[next(layouts) for _ in range(count)] for count in num_images],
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
    model_input_names = ["pixel_values_videos", "video_token_pooling", "video_grids", "video_patch_position_ids"]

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
        # Difference to Molmo2 which doesn't have all_positions and layouts
        all_video_patch_position_ids: list[torch.Tensor] = []
        layouts: list[dict] = []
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
            video_patch_position_ids = torch.stack(frame_grid, dim=-1).reshape(num_frames, patches_per_frame, 3)
            all_video_patch_position_ids.append(video_patch_position_ids)
            # All the patches of a video are on the patch grid of its frames. Its timestamps are set in `preprocess`.
            layouts.append(
                {
                    "height": video.shape[-2],
                    "width": video.shape[-1],
                    "token_patch_indices": token_patch_indices.cpu(),
                    "patch_positions": video_patch_position_ids.reshape(-1, 3).cpu(),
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
            "video_patch_position_ids": torch.cat(all_video_patch_position_ids, dim=0),
            # The layout of each video, to map between pixel coordinates and point indices (see
            # `Molmo3Processor.post_process_grounding`)
            "video_layouts": layouts,
        }
        return BatchFeature(data, tensor_type=return_tensors, skip_tensor_conversion=["video_layouts"])

    @auto_docstring
    def preprocess(self, videos: VideoInput, **kwargs: Unpack[Molmo3VideoProcessorKwargs]) -> BatchFeature:
        return_metadata = kwargs.get("return_metadata", self.return_metadata)
        outputs = super().preprocess(videos, **{**kwargs, "return_metadata": True})

        # Add timestamps to layout data
        for layout, metadata, grid in zip(outputs["video_layouts"], outputs["video_metadata"], outputs["video_grids"]):
            fps = metadata.fps if metadata.fps is not None else self.max_fps
            frames_indices = metadata.frames_indices if metadata.frames_indices is not None else range(int(grid[0]))
            layout["timestamps"] = torch.tensor(list(frames_indices), dtype=torch.float32) / fps

        if not return_metadata:
            outputs.pop("video_metadata")
        return outputs


def _layout_index(token: int, layouts: list) -> int | None:
    """The image (or video) whose tokens hold a token of the prompt, or `None` for a token outside them."""
    for index, layout in enumerate(layouts):
        if layout["pooled_patch_offset"] <= token < layout["pooled_patch_offset"] + len(layout["token_patch_indices"]):
            return index
    return None


# TODO: check if we can't inherit from Molmo2Processor again
@auto_docstring
class Molmo3Processor(ProcessorMixin):
    videos_kwargs = {"return_metadata": True}
    # TODO: write list explicitly
    skip_tensor_conversion = [*ProcessorMixin.skip_tensor_conversion, "image_layouts", "video_layouts"]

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
        # The grounding tokens in the `coords` of a grounding tag. Each sequence starts with a patch token, which selects
        # a pooled patch (an image token, which pools several ViT patches, its subpatches):
        #
        # - Point: `<|POINT_PATCH|><|POINT_SUBPATCH|><|POINT_LOC|>`, then the object id as text (and for `points3d` and
        #   `pointsn` the depth or normal). The subpatch selects a ViT patch of the pooled patch, the location a cell of
        #   that ViT patch.
        # - Segmentation mask: `<|POINT_PATCH|><|SEG_MASK|>`, the mask anchored on the selected pooled patch.
        # - End of a list of points or masks: a patch token alone, which selects no pooled patch.
        #
        # In a point, `<|CENTER_PATCH|>` (the center point of a track) or `<|CORRESPONDING_PATCH|>` (a point corresponding
        # to an earlier one) can take the place of `<|POINT_PATCH|>`. A center patch never ends a list and never directly
        # follows a center point. For example:
        # `<points coords="<|POINT_PATCH|><|POINT_SUBPATCH|><|POINT_LOC|>1<|POINT_PATCH|>">spoon</points>`
        # TODO: not set in tokenizer_config.json
        self.point_patch_token = "<|POINT_PATCH|>"
        self.point_subpatch_token = "<|POINT_SUBPATCH|>"
        self.point_location_token = "<|POINT_LOC|>"
        self.center_patch_token = "<|CENTER_PATCH|>"
        self.corresponding_patch_token = "<|CORRESPONDING_PATCH|>"
        # A segmentation mask
        self.segmentation_mask_token = "<|SEG_MASK|>"
        # Every grounding tag the model writes. Boxes, center-point tracks and `dopoints` are not decoded.
        self.grounding_tags = (
            "points3d",
            "pointsn",
            "points",
            "trace",
            "tracks",
            "bboxes",
            "seg",
            "box3d",
            "dopoints",
        )
        # The `type` that `post_process_grounding` gives the points of each point tag
        self.point_tag_types = {
            "points": "points",
            "trace": "trace",
            "points3d": "points_3d",
            "pointsn": "points_normal",
        }
        # Patterns to parse the grounding tags of generated answers. Each tag pattern captures the tag name, its
        # `coords` and its label (the text the tag encloses, if any).
        self.grounding_tag_patterns = [
            re.compile(pattern, re.DOTALL)
            for pattern in (
                # Boxes and tracks, always with a closing tag
                r'<(tracks|bboxes|box3d) coords="([^"]+)">(.*?)</(?:tracks|bboxes|seg|point|box3d)>',
                # 2D points and traces, self-closing or with a closing tag
                r'<(points|trace) coords="([^"]+)"(?:/>|>(?:([^<]*)</(?:points?|trace)>)?)',
                # Segmentation masks
                r'<(seg) coords="([^"]+)"(?:/>|>(?:([^<]*)</seg>)?)',
                # Points with depth
                r'<(points3d) coords="([^"]+)"(?:/>|>(?:([^<]*)</points3d>)?)',
                # Points with surface normals
                r'<(pointsn) coords="([^"]+)"(?:/>|>(?:([^<]*)</pointsn>)?)',
            )
        ]
        # The id the model writes after the location of a point
        self.point_id_pattern = re.compile(re.escape(self.point_location_token) + r" ?([0-9]+)")
        # The id at the start of the text after a point
        self.leading_point_id_pattern = re.compile(r"^\s*\d+")
        # The value after a point of a `points3d` tag: `1 <depth>`, or `0` without a depth
        self.point_depth_pattern = re.compile(r"^\s*(?:1\s+(\d+(?:\.\d+)?)|0(?![\d.]))")
        # The value after a point of a `pointsn` tag: `<flag> <nx> <ny> <nz>`, or `0` when the normal is unattainable
        self.point_normal_pattern = re.compile(
            r"^\s*(?:(0)(?!\S)|([12])\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?))"
        )
        super().__init__(image_processor, video_processor, tokenizer, chat_template=chat_template)

    @property
    def model_input_names(self):
        return super().model_input_names + ["input_point_indices", "input_mask_indices"]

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
            `input_point_indices` and `input_mask_indices`, padded with -1.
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

        # Points in image coordinates need the size and timestamps of their image or video
        return_metadata = kwargs.pop("return_metadata", False)
        outputs = super().__call__(images=images, text=text, videos=videos, return_metadata=True, **kwargs)

        image_layouts = outputs.get("image_layouts") or []
        video_layouts = outputs.get("video_layouts") or []
        if not return_metadata:
            for name in ("image_layouts", "video_layouts", "video_metadata"):
                outputs.pop(name, None)

        if text is None:
            return outputs

        merged_kwargs = self._merge_kwargs(tokenizer_init_kwargs=self.tokenizer.init_kwargs, **kwargs)
        grounding_inputs = self._get_grounding_inputs(
            text, grounding, image_layouts=image_layouts, video_layouts=video_layouts
        )
        return_tensors = merged_kwargs["text_kwargs"].get("return_tensors")
        outputs.update(BatchFeature(grounding_inputs, tensor_type=return_tensors))
        return outputs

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
        metadata = video_inputs["video_metadata"][video_idx]
        frames_indices = metadata.frames_indices if metadata.frames_indices is not None else range(num_frames)
        fps = metadata.fps
        if fps is None:
            fps = self.video_processor.max_fps
            logger.warning_once(
                "The input video's `fps` was not provided or could not be inferred. "
                f"Defaulting to `fps={fps}`. Please provide `video_metadata` for more accurate timestamps."
            )
        frame_tokens = self.image_patch_token * (num_patch_rows * num_patch_cols)
        frames = " ".join(f"{frame_idx / fps:.1f} " + frame_tokens for frame_idx in frames_indices)
        return self.frame_start_token + frames + self.frame_end_token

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
        order, which `__call__` turns into `input_point_indices` and `input_mask_indices`."""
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
            additional_inputs = {**additional_inputs, "grounding": groundings}
        return batch_images, batch_videos, batch_audios, additional_inputs

    def post_process_grounding(
        self,
        generated_ids,
        grounding,
        image_layouts: list[list[dict]] | None = None,
        video_layouts: list[dict] | None = None,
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
            image_layouts (`list[list[dict]]`, *optional*):
                For each sequence, the layout of each image of its prompt.
            video_layouts (`list[dict]`, *optional*):
                For each sequence, the layout of the video of its prompt.
            mask_threshold (`float`, *optional*, defaults to 0.5):
                Probability above which a pixel belongs to a mask.

        Returns:
            `list[list[dict]]`: For each sequence, one dict per grounding tag of its answer, in text order, with its
            `type`, its `label` (the text the tag encloses, if any) and:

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
        if image_layouts is None and video_layouts is None:
            raise ValueError(
                "`post_process_grounding` needs the `image_layouts` or the `video_layouts` of the prompts."
            )
        layouts = [[layout] for layout in video_layouts] if video_layouts is not None else image_layouts
        if not len(generated_ids) == len(grounding) == len(layouts):
            raise ValueError("Pass one `grounding` and the layouts of one prompt per generated sequence.")
        return [
            self._decode_answer(ids, entry, sample_layouts, mask_threshold)
            for ids, entry, sample_layouts in zip(generated_ids, grounding, layouts)
        ]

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
            num_points, num_masks = text.count(self.point_location_token), text.count(self.segmentation_mask_token)
            if entry is not None and (num_points or num_masks):
                message["grounding"] = {
                    "point_indices": [[int(v) for v in p[:3]] for p in entry.point_indices[:num_points]],
                    "mask_indices": [int(a) for a in entry.mask_indices[:num_masks]],
                }
        return parsed

    @property
    def _stop_tokens(self) -> list[str]:
        """The tokens a complete answer ends with: the end of its turn, then padding in a batch."""
        tokens = (self.tokenizer.eos_token, self.tokenizer.pad_token, "<|im_end|>")
        return [token for token in tokens if token is not None]

    def _is_cut_off(self, answer) -> bool:
        """Whether a generated answer (text or token ids) stopped before the end of its turn."""
        if isinstance(answer, str):
            return not answer.endswith(tuple(self._stop_tokens))
        ids = [int(t) for t in answer]
        return not ids or ids[-1] not in self.tokenizer.convert_tokens_to_ids(self._stop_tokens)

    def _drop_cut_off_tag(self, text: str) -> str:
        """The text of an answer that was cut off, without the grounding tag it was cut off in (a tag that never
        closed)."""
        cut = len(text)
        for kind in self.grounding_tags:
            at = text.rfind(f'<{kind} coords="')
            if at >= 0 and f"</{kind}>" not in text[at:] and '"/>' not in text[at:]:
                cut = min(cut, at)
        return text[:cut]

    def _point_values(self, coords: str) -> list[str]:
        """The text after each point of a `points3d` or `pointsn` tag, without the id of the point."""
        point = f"{self.point_patch_token}{self.point_subpatch_token}{self.point_location_token}"
        corresponding = f"{self.corresponding_patch_token}{self.point_subpatch_token}{self.point_location_token}"
        values = coords.split(corresponding if corresponding in coords else point)[1:]
        return [self.leading_point_id_pattern.sub("", value) for value in values]

    def _answer_text(self, generated_ids) -> str:
        """Generated ids as text, without the stop tokens. An answer that does not end in one was cut off, and a
        trailing tag that never closed is dropped."""
        ids = [int(t) for t in generated_ids]
        truncated = self._is_cut_off(ids)
        stop_ids = self.tokenizer.convert_tokens_to_ids(self._stop_tokens)
        while ids and ids[-1] in stop_ids:
            ids.pop()
        text = self.tokenizer.decode(ids, skip_special_tokens=False)
        return self._drop_cut_off_tag(text) if truncated else text

    def _get_grounding_inputs(
        self,
        text: list[str],
        grounding: list[list[dict]],
        image_layouts: list[list[dict]],
        video_layouts: list[dict],
    ) -> dict[str, "torch.Tensor"]:
        """`input_point_indices` and `input_mask_indices` of the groundings of each text, padded with -1."""
        # image or video layout of each sample
        video_layouts = iter(video_layouts)
        layouts = [
            [next(video_layouts)] if self.video_token in sample else sample_image_layouts
            for sample, sample_image_layouts in zip(text, chain(image_layouts, repeat([])))
        ]

        input_point_indices = self._get_input_point_indices(grounding, layouts)
        input_mask_indices = self._get_input_mask_indices(grounding)

        # TODO: check if we can drop this or move to validate_inputs
        # The model only adds the point and mask feedback when they are passed, so check here that none are missing
        for sample, point_indices, mask_indices in zip(text, input_point_indices, input_mask_indices):
            num_points, num_masks = sample.count(self.point_location_token), sample.count(self.segmentation_mask_token)
            num_point_indices, num_mask_indices = int((point_indices[:, 0] >= 0).sum()), int((mask_indices >= 0).sum())
            if num_points != num_point_indices or num_masks != num_mask_indices:
                raise ValueError(
                    f"The prompt has {num_points} points and {num_masks} masks, but its grounding has "
                    f"{num_point_indices} points and {num_mask_indices} masks. Pass each earlier answer with its "
                    "`grounding` (see `Molmo3Processor.parse_response`) and points as `points` content blocks."
                )
        return {"input_point_indices": input_point_indices, "input_mask_indices": input_mask_indices}

    def _get_input_point_indices(self, grounding: list[list[dict]], layouts: list[list[dict]]) -> "torch.Tensor":
        """Returns a (batch_size, num_points, 3) tensor where each point is defined as
        `(pooled_patch_index, subpatch_index, location)`.

        - pooled_patch_index is the index of the pooled patch (an image token, which pools several ViT patches) among
          all pooled patches of the sequence, across all its images or video frames, low-resolution tokens included.
        - subpatch_index is the slot of the ViT patch in the pooling window of pooled_patch_index (a column of the
          layout's `token_patch_indices`), not the index of the ViT patch itself.
        - location is the cell of the point in the `patch_location x patch_location` grid the ViT patch is split into,
          `location_x * patch_location + location_y`.

        The tensor is padded with -1 to num_points to accommodate samples with different numbers of points.
        """
        point_indices = []
        for sample_grounding, sample_layouts in zip(grounding, layouts):
            sample_point_indices = []
            for entry in sample_grounding:
                if (coordinates := entry.get("coordinates")) is not None:
                    sample_point_indices.extend(self._point_indices_from_coordinates(coordinates, sample_layouts))
                else:
                    # Pooled patch indices of an earlier answer, only valid for the same images and processor settings
                    sample_point_indices.extend(entry["point_indices"])
            point_indices.append(torch.tensor(sample_point_indices, dtype=torch.long).reshape(-1, 3))
        return pad_sequence(point_indices, batch_first=True, padding_value=-1)

    def _get_input_mask_indices(self, grounding: list[list[dict]]) -> "torch.Tensor":
        """Returns a (batch_size, num_masks) tensor with one pooled_patch_index per segmentation mask of the earlier
        answers, in prompt order.

        - pooled_patch_index is the pooled patch the mask is anchored on, with the same indexing as the
          pooled_patch_index of `_get_input_point_indices`. The model adds the image features of that pooled patch to
          the embedding after the mask token.
        - Only earlier answers, given by their `point_indices` and `mask_indices`, have masks. Points given as coordinates
          have none.

        The tensor is padded with -1 to num_masks to accommodate samples with different numbers of masks.
        """
        mask_indices = []
        for sample_grounding in grounding:
            sample_mask_indices = []
            for entry in sample_grounding:
                # Only earlier answers have masks, points given as coordinates don't
                if entry.get("coordinates") is None:
                    sample_mask_indices.extend(entry["mask_indices"])
            mask_indices.append(torch.tensor(sample_mask_indices, dtype=torch.long))
        return pad_sequence(mask_indices, batch_first=True, padding_value=-1)

    def _point_indices_from_coordinates(
        self, coordinates: list[dict], layouts: list[dict]
    ) -> list[tuple[int, int, int]]:
        """The indices of the points of a `points` content block, in the order the model reads them."""
        if not layouts:
            raise ValueError("Points were given for a text without images or videos.")

        is_video = layouts[0]["timestamps"] is not None
        point_indices = []
        for coordinate in coordinates:
            index = 0 if is_video else int(coordinate.get("mm_ix", 0))
            if not 0 <= index < len(layouts):
                raise ValueError(f"A point refers to image {index}, but there are {len(layouts)}.")
            layout = layouts[index]
            if "x" in coordinate and "y" in coordinate:
                x, y = float(coordinate["x"]), float(coordinate["y"])
            elif "x_norm" in coordinate and "y_norm" in coordinate:
                x, y = float(coordinate["x_norm"]) * layout["width"], float(coordinate["y_norm"]) * layout["height"]
            else:
                raise ValueError(f"A point needs x and y, or x_norm and y_norm; got {sorted(coordinate)}.")
            time = float(coordinate.get("time", 0.0)) if is_video else None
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

        # `subpatch` is the slot of the ViT patch in the pooling window of the pooled patch, not a ViT patch index
        token, subpatch = (layout["token_patch_indices"] == patch_index).nonzero()[0].tolist()
        pooled_patch_index = layout["pooled_patch_offset"] + token
        location_size = self.patch_location
        location_x = min(math.floor((patch_x - col) * location_size), location_size - 1)
        location_y = min(math.floor((patch_y - row) * location_size), location_size - 1)
        location = location_y + location_x * location_size
        return pooled_patch_index, subpatch, location

    def _pixels_from_point_index(
        self, point_index: list[int, int, int], layouts: list[dict]
    ) -> dict[str, float] | None:
        """`(pooled_patch_index, subpatch_index, location)` -> the image (or the time in the video) and the pixel
        coordinates of the point, or `None` for a pooled patch that cannot be pointed at (a low-resolution token or
        padding)."""
        pooled_patch_index, subpatch, location = point_index
        index = _layout_index(pooled_patch_index, layouts)
        if index is None:
            return None

        layout = layouts[index]
        token_patch_indices = layout["token_patch_indices"]
        if subpatch >= token_patch_indices.shape[1]:
            return None

        patch_index = int(token_patch_indices[pooled_patch_index - layout["pooled_patch_offset"], subpatch])
        if patch_index < 0:
            return None

        frame, row, col = layout["patch_positions"][patch_index].tolist()
        if row < 0:
            return None

        point = {"time": float(layout["timestamps"][frame])} if layout["timestamps"] is not None else {"image": index}
        num_rows, num_cols = layout["grid_size"]
        location_size = self.patch_location
        location_x, location_y = divmod(location, location_size)
        # The center of the location cell, in patch units
        patch_x = col + (location_x + 0.5) / location_size
        patch_y = row + (location_y + 0.5) / location_size
        return {**point, "x": patch_x / num_cols * layout["width"], "y": patch_y / num_rows * layout["height"]}

    def _decode_answer(self, generated_ids, grounding, layouts: list, mask_threshold: float) -> list[dict]:
        """The grounding tags of one answer as elements of `post_process_grounding`."""
        text = self._answer_text(generated_ids)
        point_indices = [tuple(int(v) for v in p[:3]) for p in grounding.point_indices]
        mask_indices = [int(a) for a in grounding.mask_indices]
        tags = sorted(
            (m for regex in self.grounding_tag_patterns for m in regex.finditer(text)), key=lambda m: m.start()
        )
        elements, position = [], 0
        for tag in tags:
            if tag.start() < position:
                continue
            kind, coords, label = tag.group(1), tag.group(2), tag.group(3) or None
            # The points and masks of the text before the tag come first in the grounding
            before = text[: tag.start()]
            points_before, masks_before = (
                before.count(self.point_location_token),
                before.count(self.segmentation_mask_token),
            )
            points = slice(points_before, points_before + coords.count(self.point_location_token))
            masks = slice(masks_before, masks_before + coords.count(self.segmentation_mask_token))
            if kind == "seg":
                element = self._decode_masks(
                    label, grounding.mask_scores[masks], mask_indices[masks], layouts, mask_threshold
                )
            elif kind in self.point_tag_types or (kind == "tracks" and self.center_patch_token not in coords):
                element = self._decode_points(kind, coords, label, point_indices[points], layouts)
            else:
                element = None
            if element is not None:
                position = tag.end()
                elements.append(element)
        return elements

    def _decode_points(self, kind: str, coords: str, label, point_indices: list, layouts: list) -> dict | None:
        """The points of a `points`, `trace`, `points3d`, `pointsn` or `tracks` tag."""
        if kind not in ("points3d", "pointsn"):
            # Only the points followed by their id
            point_indices = point_indices[: len(self.point_id_pattern.findall(coords))]
        decoded = [
            (i, self._pixels_from_point_index(point_index, layouts)) for i, point_index in enumerate(point_indices)
        ]
        kept = [i for i, point in decoded if point is not None]
        points = [point for _, point in decoded if point is not None]
        if not points:
            return None
        xy = torch.tensor([[point["x"], point["y"]] for point in points], dtype=torch.float32)

        if kind == "tracks" or (layouts[0]["timestamps"] is not None and kind in ("points", "trace")):
            element = {
                "type": "video_tracks" if kind == "tracks" else "video_points",
                "label": label,
                "timestamps": torch.tensor([point["time"] for point in points], dtype=torch.float32),
                "points": xy,
            }
            if kind == "tracks":
                object_ids = [int(x) for x in self.point_id_pattern.findall(coords)]
                element["object_ids"] = torch.tensor([object_ids[i] for i in kept])
            return element

        element = {
            "type": self.point_tag_types[kind],
            "label": label,
            "image_index": torch.tensor([point.get("image", 0) for point in points]),
            "points": xy,
        }
        values = self._point_values(coords) if kind in ("points3d", "pointsn") else []
        values = [values[i] if i < len(values) else "" for i in kept]
        if kind == "points3d":
            depths = [self.point_depth_pattern.match(value) for value in values]
            element["depth"] = torch.tensor(
                [float(m.group(1)) if m and m.group(1) is not None else float("nan") for m in depths],
                dtype=torch.float32,
            )
        if kind == "pointsn":
            normals = [self.point_normal_pattern.match(value) for value in values]
            # `0` marks an unattainable normal; a missing one is flagged like an unattainable one
            attainable = [m is not None and m.group(1) != "0" for m in normals]
            element["normals"] = torch.tensor(
                [
                    [float(m.group(j)) for j in (3, 4, 5)] if ok else [float("nan")] * 3
                    for m, ok in zip(normals, attainable)
                ],
                dtype=torch.float32,
            )
            element["flags"] = torch.tensor([int(m.group(2)) if ok else 1 for m, ok in zip(normals, attainable)])
        return element

    def _decode_masks(self, label, mask_scores: list, mask_indices: list[int], layouts: list, threshold: float):
        """The masks of a `seg` tag, each the size of its image. Masks are only decoded for images."""
        if not mask_scores or layouts[0]["timestamps"] is not None:
            return None
        image_index, masks = [], []
        for scores, pooled_patch_index in zip(mask_scores, mask_indices):
            index = _layout_index(pooled_patch_index, layouts)
            if index is not None:
                image_index.append(index)
                masks.append(self._decode_mask(scores, layouts[index], threshold))
        if not masks:
            return None
        return {"type": "segmentation", "label": label, "image_index": torch.tensor(image_index), "masks": masks}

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
