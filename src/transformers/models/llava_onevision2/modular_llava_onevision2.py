# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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

import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
from huggingface_hub.dataclasses import strict
from PIL import Image
from torch import nn

from ... import initialization as init
from ...cache_utils import Cache
from ...configuration_utils import PreTrainedConfig, SubConfigSpec
from ...image_processing_utils import BatchFeature
from ...image_utils import ChannelDimension, PILImageResampling, SizeDict
from ...modeling_outputs import (
    BaseModelOutputWithPooling,
    MultimodalBaseModelOutputWithPast,
    MultimodalCausalLMOutputWithPast,
)
from ...modeling_utils import PreTrainedModel, slice_logits_to_keep
from ...processing_utils import Unpack, VideosKwargs
from ...utils import (
    TransformersKwargs,
    auto_docstring,
    can_return_tuple,
    to_numpy,
    torch_compilable_check,
)
from ...utils.deprecation import deprecate_kwarg
from ...utils.generic import get_max_seqlen
from ...utils.output_capturing import capture_outputs
from ...video_processing_utils import BaseVideoProcessor
from ...video_utils import VideoInput, VideoMetadata
from ...vision_utils import get_vision_cu_seqlens, get_vision_position_ids
from ..auto import AutoConfig
from ..glm.modeling_glm import rotate_half  # noqa: F401
from ..glm_ocr.configuration_glm_ocr import GlmOcrVisionConfig
from ..llava.modeling_llava import (
    LlavaForConditionalGeneration,
    LlavaModel,
    LlavaPreTrainedModel,
)
from ..qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLVisionAttention
from ..qwen2_vl.video_processing_qwen2_vl import Qwen2VLVideoProcessor, smart_resize
from ..qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig
from ..qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionBlock
from ..siglip.modeling_siglip import SiglipMLP
from ..video_llama_3.modeling_video_llama_3 import VideoLlama3VisionEmbeddings


@auto_docstring(checkpoint="lmms-lab-encoder/LLaVA-OneVision-2-8B-Instruct")
@strict
class LlavaOnevision2VisionConfig(GlmOcrVisionConfig):
    r"""
    spatial_merge_size (`int`, *optional*, defaults to 2):
        Number of patches merged along each spatial dimension.
    out_hidden_size (`int`, *optional*, defaults to 4096):
        Output dimension of the patch merger, equal to the language model hidden size.
    frame_windows_size (`int`, *optional*, defaults to 4):
        Maximum number of consecutive frames attending jointly within one grid entry.
    use_patch_position_encoding (`bool`, *optional*, defaults to `False`):
        Whether the merger adds learned absolute spatial position embeddings.
    """

    model_type = "llava_onevision2_vision"
    base_config_key = "vision_config"
    attribute_map = {"num_heads": "num_attention_heads"}
    ignore_keys_at_rope_validation = {"mrope_section"}

    depth = AttributeError()
    num_heads = AttributeError()
    in_channels = AttributeError()
    attention_bias = AttributeError()
    rms_norm_eps = AttributeError()
    temporal_patch_size = AttributeError()

    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    num_channels: int = 3
    image_size: int = 448
    patch_size: int = 14
    out_hidden_size: int = 4096
    frame_windows_size: int = 4
    hidden_act: str = "gelu"
    layer_norm_eps: float = 1e-6
    attention_dropout: float = 0.0
    use_patch_position_encoding: bool = False
    max_position_embeddings: int = 8192

    def __post_init__(self, **kwargs):
        kwargs.pop("patch_position_encoding_type", None)  # Legacy configs only supported absolute positions.
        if kwargs.pop("temporal_patch_size", 1) != 1:
            raise ValueError("LLaVA-OneVision-2 requires temporal_patch_size=1")
        if kwargs.pop("layer_norm_type", "layer_norm") != "layer_norm":
            raise ValueError("LLaVA-OneVision-2 vision only supports LayerNorm.")
        # Normalize the legacy type from the public config before looking up weight conversions.
        if kwargs.get("model_type") == "onevision_encoder":
            kwargs["model_type"] = type(self).model_type
        PreTrainedConfig.__post_init__(self, **kwargs)

    def convert_rope_params_to_dict(self, **kwargs):
        kwargs = PreTrainedConfig.convert_rope_params_to_dict(self, **kwargs)
        unit = self.hidden_size // self.num_attention_heads // 32
        self.rope_parameters.setdefault("mrope_section", [4 * unit, 6 * unit, 6 * unit])
        return kwargs

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        rope_parameters = kwargs.pop("rope_parameters", None)
        rope_theta = kwargs.pop("rope_theta", None)
        if rope_parameters is not None or rope_theta is not None:
            config_dict = config_dict.copy()
            saved_rope_parameters = config_dict.pop("rope_scaling", None) or config_dict.get("rope_parameters")
            merged_rope_parameters = dict(saved_rope_parameters or {})
            if rope_theta is not None:
                merged_rope_parameters["rope_theta"] = rope_theta
            merged_rope_parameters.update(rope_parameters or {})
            config_dict["rope_parameters"] = merged_rope_parameters
        config = super().from_dict(config_dict, **kwargs)
        return config

    def validate_architecture(self):
        PreTrainedConfig.validate_architecture(self)
        head_dim = self.hidden_size // self.num_attention_heads
        if self.hidden_size % self.num_attention_heads or head_dim % 32:
            raise ValueError("Vision head dimension must be divisible by 32 for the 4:6:6 rotary split")
        mrope_section = self.rope_parameters["mrope_section"]
        if len(mrope_section) != 3 or min(mrope_section) <= 0 or sum(mrope_section) * 2 != head_dim:
            raise ValueError(
                "`mrope_section` must have three positive widths summing to half the vision head dimension"
            )


@auto_docstring(checkpoint="lmms-lab-encoder/LLaVA-OneVision-2-8B-Instruct")
@strict
class LlavaOnevision2Config(Qwen3VLConfig):
    """Configuration for the LLaVA-OneVision-2 vision and text backbones."""

    model_type = "llava_onevision2"
    sub_configs_defaults = {
        "vision_config": LlavaOnevision2VisionConfig,
        "text_config": SubConfigSpec(
            config_class=AutoConfig,
            model_type="qwen3",
            init_kwargs={
                "num_hidden_layers": 36,
                "max_window_layers": 36,
                "bos_token_id": 151643,
                "eos_token_id": 151645,
                "intermediate_size": 12288,
                "num_key_value_heads": 8,
                "max_position_embeddings": 262144,
                "rope_parameters": {"rope_type": "default", "rope_theta": 8000000},
            },
        ),
    }

    def __post_init__(self, **kwargs):
        raise AttributeError("LLaVA-OneVision-2 handles legacy types in its vision config")

    def validate_architecture(self):
        PreTrainedConfig.validate_architecture(self)
        if self.vision_config.out_hidden_size != self.text_config.hidden_size:
            raise ValueError("vision_config.out_hidden_size must match text_config.hidden_size")


class LlavaOnevision2VisionRotaryEmbedding(nn.Module):
    def __init__(self, config: LlavaOnevision2VisionConfig):
        super().__init__()
        self.config = config
        self.mrope_section = config.rope_parameters["mrope_section"]
        self.inv_freq = nn.Buffer(self.compute_inv_freq(), persistent=False)

    def compute_inv_freq(self):
        base = self.config.rope_parameters["rope_theta"]
        # The frequency schedule restarts for each axis.
        return torch.cat(
            [1.0 / (base ** (torch.arange(width, dtype=torch.float32) / width)) for width in self.mrope_section]
        )

    def forward(self, positions):
        inv_freq = self.inv_freq.float().split(self.mrope_section)
        frequencies = torch.cat(
            [
                position[:, None].float() * frequency
                for position, frequency in zip(positions.unbind(-1), inv_freq, strict=True)
            ],
            dim=-1,
        )
        # The checkpoint repeats the entire frequency table before interleaved rotation.
        frequencies = torch.cat((frequencies, frequencies), dim=-1)
        return frequencies.cos(), frequencies.sin()


class LlavaOnevision2VisionEmbeddings(VideoLlama3VisionEmbeddings):
    def __init__(self, config: LlavaOnevision2VisionConfig) -> None:
        super().__init__(config)
        self.patch_embedding.bias = None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states.to(self.patch_embedding.weight.dtype).contiguous()
        return super().forward(hidden_states)


class LlavaOnevision2VisionMLP(SiglipMLP):
    pass


class LlavaOnevision2VisionAttention(Qwen2_5_VLVisionAttention):
    def __init__(self, config: LlavaOnevision2VisionConfig):
        super().__init__(config)
        self.attention_dropout = config.attention_dropout


class LlavaOnevision2VisionBlock(Qwen3VLVisionBlock):
    def __init__(self, config: LlavaOnevision2VisionConfig):
        super().__init__(config)
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.attn = LlavaOnevision2VisionAttention(config)
        self.mlp = LlavaOnevision2VisionMLP(config)


class LlavaOnevision2VisionPatchMerger(nn.Module):
    def __init__(self, config: LlavaOnevision2VisionConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size * config.spatial_merge_size**2
        self.ln_q = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.fc1 = nn.Linear(self.hidden_size, self.hidden_size)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(self.hidden_size, config.out_hidden_size)
        if config.use_patch_position_encoding:
            self.pos_emb_h = nn.Embedding(config.max_position_embeddings, config.out_hidden_size)
            self.pos_emb_w = nn.Embedding(config.max_position_embeddings, config.out_hidden_size)

    def forward(self, hidden_states, patch_positions):
        hidden_states = self.ln_q(hidden_states)
        hidden_states = hidden_states.reshape(-1, self.hidden_size)
        hidden_states = self.fc1(hidden_states)
        hidden_states = self.act(hidden_states)
        hidden_states = self.fc2(hidden_states)
        if self.config.use_patch_position_encoding:
            positions = patch_positions[:: self.config.spatial_merge_size**2] // self.config.spatial_merge_size
            hidden_states = hidden_states + self.pos_emb_h(positions[:, 1]) + self.pos_emb_w(positions[:, 2])
        return hidden_states


class LlavaOnevision2PreTrainedModel(LlavaPreTrainedModel):
    config: LlavaOnevision2Config
    input_modalities = ("image", "video", "text")
    _no_split_modules = ["LlavaOnevision2VisionBlock"]
    _can_compile_fullgraph = False

    def _init_weights(self, module):
        PreTrainedModel._init_weights(self, module)
        if isinstance(module, LlavaOnevision2VisionRotaryEmbedding):
            init.copy_(module.inv_freq, module.compute_inv_freq())


@auto_docstring
class LlavaOnevision2VisionModel(LlavaOnevision2PreTrainedModel):
    config: LlavaOnevision2VisionConfig
    main_input_name = "pixel_values"
    input_modalities = ("image", "video")
    _can_record_outputs = {"hidden_states": LlavaOnevision2VisionBlock}

    def __init__(self, config: LlavaOnevision2VisionConfig):
        super().__init__(config)
        self.embeddings = LlavaOnevision2VisionEmbeddings(config)
        self.layernorm_pre = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.layers = nn.ModuleList([LlavaOnevision2VisionBlock(config) for _ in range(config.num_hidden_layers)])
        self.rotary_emb = LlavaOnevision2VisionRotaryEmbedding(config)
        self.merger = LlavaOnevision2VisionPatchMerger(config)
        self.post_init()

    @capture_outputs
    @auto_docstring
    def forward(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
        patch_positions: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPooling:
        r"""
        image_grid_thw (`torch.LongTensor` of shape `(num_images, 3)`):
            Temporal, height and width dimensions of each patch grid.
        patch_positions (`torch.LongTensor` of shape `(num_patches, 3)`, *optional*):
            Source `(time, height, width)` coordinates in spatial merge block order. If omitted, positions are
            computed from `image_grid_thw`. Sampled frames and codec canvases pass source positions explicitly.
        """
        hidden_states = self.layernorm_pre(self.embeddings(pixel_values))
        if patch_positions is None:
            patch_positions = get_vision_position_ids(
                image_grid_thw, self.config.spatial_merge_size, include_temporal=True
            )
        patch_positions = patch_positions.reshape(-1, 3)
        if len(patch_positions) != len(hidden_states):
            raise ValueError("patch_positions must contain one coordinate per input patch")
        attention_grid = image_grid_thw
        window_size = self.config.frame_windows_size
        if window_size and (image_grid_thw[:, 0] > window_size).any():
            # Standalone callers can still pass an unsplit video grid.
            attention_grid, _ = split_video_grid(image_grid_thw, window_size)
        cu_seqlens = get_vision_cu_seqlens(attention_grid, merge_temporal=True)
        cu_seqlens = cu_seqlens.to(hidden_states.device)
        max_seqlen = get_max_seqlen(cu_seqlens, self.config, kwargs=kwargs)
        position_embeddings = self.rotary_emb(patch_positions)
        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                cu_seqlens=cu_seqlens,
                position_embeddings=position_embeddings,
                max_seqlen=max_seqlen,
                **kwargs,
            )

        hidden_states = self.merger(hidden_states, patch_positions)
        return BaseModelOutputWithPooling(last_hidden_state=hidden_states)


@auto_docstring
class LlavaOnevision2Model(LlavaModel):
    def __init__(self, config: LlavaOnevision2Config):
        super().__init__(config)
        del self.vision_tower
        del self.multi_modal_projector
        self.visual = LlavaOnevision2VisionModel(config.vision_config)

    @can_return_tuple
    @auto_docstring
    def get_image_features(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
        patch_positions: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPooling:
        r"""
        image_grid_thw (`torch.LongTensor` of shape `(num_images, 3)`):
            Temporal, height and width dimensions of each patch grid.
        patch_positions (`torch.LongTensor` of shape `(num_patches, 3)`, *optional*):
            Source coordinates for image, frame or codec patches.
        """
        outputs = self.visual(
            pixel_values, image_grid_thw, patch_positions=patch_positions, return_dict=True, **kwargs
        )
        sizes = (image_grid_thw.prod(-1) // self.config.vision_config.spatial_merge_size**2).tolist()
        outputs.pooler_output = outputs.last_hidden_state.split(sizes)
        return outputs

    @auto_docstring
    def get_video_features(
        self,
        pixel_values_videos: torch.Tensor,
        video_grid_thw: torch.Tensor,
        patch_positions_videos: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPooling:
        r"""
        pixel_values_videos (`torch.FloatTensor` of shape `(num_video_patches, patch_dim)`):
            Flattened pixel patches from sampled video frames or codec canvases.
        video_grid_thw (`torch.LongTensor` of shape `(num_video_grids, 3)`):
            Temporal, height and width dimensions of each video patch grid.
        patch_positions_videos (`torch.LongTensor` of shape `(num_video_patches, 3)`, *optional*):
            Source coordinates for sampled frame or codec patches.
        """
        return self.get_image_features(pixel_values_videos, video_grid_thw, patch_positions_videos, **kwargs)

    def _get_video_placeholder_mask(self, input_ids, inputs_embeds, video_features):
        if input_ids is None:
            video_token = torch.full((), self.config.video_token_id, dtype=torch.long, device=inputs_embeds.device)
            video_mask = (inputs_embeds == self.get_input_embeddings()(video_token)).all(-1)
        else:
            video_mask = input_ids == self.config.video_token_id

        num_video_tokens = video_mask.sum()
        torch_compilable_check(
            num_video_tokens * inputs_embeds.shape[-1] == video_features.numel(),
            f"Video features and video tokens do not match, tokens: {num_video_tokens}, features: {video_features.shape[0]}",
        )
        return video_mask.unsqueeze(-1).to(inputs_embeds.device)

    @can_return_tuple
    @auto_docstring
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        patch_positions: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        mm_encoder_outputs: dict[str, BaseModelOutputWithPooling] | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        patch_positions_videos: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> MultimodalBaseModelOutputWithPast:
        r"""
        image_grid_thw (`torch.LongTensor` of shape `(num_images, 3)`, *optional*):
            Temporal, height and width dimensions of each patch grid.
        patch_positions (`torch.LongTensor` of shape `(num_patches, 3)`, *optional*):
            Source coordinates for image, frame or codec patches.
        pixel_values_videos (`torch.FloatTensor` of shape `(num_video_patches, patch_dim)`, *optional*):
            Flattened pixel patches from sampled video frames or codec canvases.
        video_grid_thw (`torch.LongTensor` of shape `(num_video_grids, 3)`, *optional*):
            Temporal, height and width dimensions of each video patch grid.
        patch_positions_videos (`torch.LongTensor` of shape `(num_video_patches, 3)`, *optional*):
            Source coordinates for sampled frame or codec patches.
        """
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds")
        if (pixel_values is not None or pixel_values_videos is not None) and mm_encoder_outputs is not None:
            raise ValueError("Specify pixel_values/pixel_values_videos or mm_encoder_outputs, not both")

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        encoder_outputs = mm_encoder_outputs or {}
        if pixel_values is not None:
            encoder_outputs["image"] = self.get_image_features(
                pixel_values, image_grid_thw, patch_positions, return_dict=True, **kwargs
            )
        if pixel_values_videos is not None:
            encoder_outputs["video"] = self.get_video_features(
                pixel_values_videos, video_grid_thw, patch_positions_videos, return_dict=True, **kwargs
            )

        token_embeddings = inputs_embeds
        if encoder_outputs.get("image") is not None:
            image_features = torch.cat(encoder_outputs["image"].pooler_output, dim=0).to(inputs_embeds)
            image_mask = self.get_placeholder_mask(input_ids, token_embeddings, image_features)
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_features)

        if encoder_outputs.get("video") is not None:
            video_features = torch.cat(encoder_outputs["video"].pooler_output, dim=0).to(inputs_embeds)
            video_mask = self._get_video_placeholder_mask(input_ids, token_embeddings, video_features)
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_features)

        outputs = self.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )

        return MultimodalBaseModelOutputWithPast(
            **outputs, image_outputs=encoder_outputs.get("image"), video_outputs=encoder_outputs.get("video")
        )


@auto_docstring
class LlavaOnevision2ForConditionalGeneration(LlavaForConditionalGeneration):
    config: LlavaOnevision2Config

    @auto_docstring
    def get_image_features(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
        patch_positions: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPooling:
        r"""
        image_grid_thw (`torch.LongTensor` of shape `(num_images, 3)`):
            Temporal, height and width dimensions of each patch grid.
        patch_positions (`torch.LongTensor` of shape `(num_patches, 3)`, *optional*):
            Source coordinates for image, frame or codec patches.
        """
        return self.model.get_image_features(pixel_values, image_grid_thw, patch_positions, **kwargs)

    @can_return_tuple
    @auto_docstring
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        patch_positions: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        mm_encoder_outputs: dict[str, BaseModelOutputWithPooling] | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        patch_positions_videos: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> MultimodalCausalLMOutputWithPast:
        r"""
        image_grid_thw (`torch.LongTensor` of shape `(num_images, 3)`, *optional*):
            Temporal, height and width dimensions of each patch grid.
        patch_positions (`torch.LongTensor` of shape `(num_patches, 3)`, *optional*):
            Source coordinates for image, frame or codec patches.
        pixel_values_videos (`torch.FloatTensor` of shape `(num_video_patches, patch_dim)`, *optional*):
            Flattened pixel patches from sampled video frames or codec canvases.
        video_grid_thw (`torch.LongTensor` of shape `(num_video_grids, 3)`, *optional*):
            Temporal, height and width dimensions of each video patch grid.
        patch_positions_videos (`torch.LongTensor` of shape `(num_video_patches, 3)`, *optional*):
            Source coordinates for sampled frame or codec patches.
        """
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            patch_positions=patch_positions,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            mm_encoder_outputs=mm_encoder_outputs,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            patch_positions_videos=patch_positions_videos,
            **kwargs,
        )

        hidden_states = outputs[0]
        hidden_states = slice_logits_to_keep(hidden_states, logits_to_keep)
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits, labels=labels, vocab_size=self.config.text_config.vocab_size, **kwargs
            )

        return MultimodalCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
            video_outputs=outputs.video_outputs,
        )


def split_video_grid(grid_thw: torch.Tensor, window_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    if not window_size:
        return grid_thw, torch.ones_like(grid_thw[:, 0])
    frame_counts = grid_thw[:, 0]
    num_chunks = (frame_counts + window_size - 1) // window_size
    chunks = grid_thw.repeat_interleave(num_chunks, dim=0)
    chunks[:, 0] = window_size
    chunks[num_chunks.cumsum(0) - 1, 0] = (frame_counts - 1) % window_size + 1
    return chunks, num_chunks


class LlavaOnevision2VideoProcessorInitKwargs(VideosKwargs, total=False):
    """
    patch_size (`int`, *optional*, defaults to 14):
        Spatial patch size.
    merge_size (`int`, *optional*, defaults to 2):
        Number of patches merged along each spatial dimension.
    temporal_patch_size (`int`, *optional*, defaults to 1):
        Number of frames represented by each input patch. Must be 1 for LLaVA-OneVision-2.
    min_pixels (`int`, *optional*):
        Minimum area per frame when resizing.
    max_pixels (`int`, *optional*):
        Maximum area per frame when resizing.
    max_frames (`int`, *optional*, defaults to 384):
        Maximum number of frames selected by duration-based sampling.
    frame_windows_size (`int`, *optional*, defaults to 4):
        Maximum codec canvases per attention window. Match the vision config when using a custom checkpoint.
    video_backend (`str`, *optional*, defaults to `"frames"`):
        Use uniform frame sampling or the optional `"codec"` canvas preprocessing backend.
    codec_config (`dict`, *optional*):
        Codec canvas settings: `target_canvas`, `group_size`, `images_per_group`,
        `min_group_frames`, and `max_group_frames`.
    """

    patch_size: int
    merge_size: int
    temporal_patch_size: int
    min_pixels: int
    max_pixels: int
    max_frames: int
    frame_windows_size: int
    video_backend: str
    codec_config: dict


@auto_docstring
class LlavaOnevision2VideoProcessor(Qwen2VLVideoProcessor):
    valid_kwargs = LlavaOnevision2VideoProcessorInitKwargs
    model_input_names = ["pixel_values_videos", "video_grid_thw", "patch_positions", "num_chunks_per_video"]
    size = {"shortest_edge": 256 * 28 * 28, "longest_edge": 1605632}
    do_sample_frames = True
    temporal_patch_size = 1
    max_frames = 384
    frame_windows_size = 4
    cap_pixels_per_frame = AttributeError()
    max_video_tokens = AttributeError()
    min_frames = AttributeError()
    video_backend = "frames"
    codec_config = None

    def __init__(self, **kwargs: Unpack[LlavaOnevision2VideoProcessorInitKwargs]):
        # The published legacy values for these fields match the native defaults.
        for name in ("spatial_merge_size", "fixed_num_frames", "target_fps", "resize_frames"):
            kwargs.pop(name, None)
        super().__init__(**kwargs)
        if self.temporal_patch_size != 1:
            raise ValueError("LLaVA-OneVision-2 requires temporal_patch_size=1")

    def sample_frames(self, metadata: VideoMetadata, num_frames=None, fps=None, max_frames=None, **kwargs):
        if num_frames is not None and fps is not None:
            raise ValueError("num_frames and fps are mutually exclusive")
        max_frames = self.max_frames if max_frames is None else max_frames
        for name, value in (("num_frames", num_frames), ("fps", fps), ("max_frames", max_frames)):
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be positive")
        count = metadata.total_num_frames
        if count <= 0:
            raise ValueError("The video must contain at least one frame")
        duration = count / metadata.fps if metadata.fps else count
        if fps is not None:
            target = min(max(1, int(duration * fps)), max_frames)
        elif num_frames is not None:
            target = num_frames
        else:
            target = 8 if duration < 10 else 16 if duration < 30 else max_frames
        return torch.linspace(0, count - 1, min(count, target)).round().long().numpy()

    def _merge_and_standardize_kwargs(self, **kwargs):
        # OV2 uses an independent pixel budget for each frame.
        kwargs["cap_pixels_per_frame"] = False
        return BaseVideoProcessor._merge_and_standardize_kwargs(self, **kwargs)

    @auto_docstring
    def preprocess(
        self, videos: VideoInput, **kwargs: Unpack[LlavaOnevision2VideoProcessorInitKwargs]
    ) -> BatchFeature:
        for name in ("patch_size", "merge_size", "temporal_patch_size"):
            if name in kwargs and kwargs[name] != getattr(self, name):
                raise ValueError(f"{name} must match the video processor configuration ({getattr(self, name)})")
        backend = kwargs.pop("video_backend", self.video_backend)
        if backend not in ("frames", "codec"):
            raise ValueError("video_backend must be 'frames' or 'codec'")
        is_codec = backend == "codec"
        window_size = kwargs.pop("frame_windows_size", self.frame_windows_size)
        if window_size < 0:
            raise ValueError("frame_windows_size must be non-negative")
        codec_config = kwargs.pop("codec_config", None)
        if is_codec:
            if kwargs.get("do_sample_frames"):
                raise ValueError("Set do_sample_frames=False for codec video preprocessing")
            size = kwargs.get("size")
            max_pixels = kwargs.get("max_pixels")
            if max_pixels is None and size is not None:
                max_pixels = size["longest_edge"]
            video_paths = [videos] if isinstance(videos, (str, Path)) else videos
            videos, video_metadata = self.fetch_videos(
                video_paths, video_backend=backend, codec_config=codec_config, max_pixels=max_pixels
            )
            # Codec canvases have already been selected and laid out on the patch grid.
            kwargs.update(
                do_sample_frames=False,
                do_resize=False,
                input_data_format=ChannelDimension.FIRST,
                video_metadata=video_metadata,
            )

        return_metadata = kwargs.pop("return_metadata", False)
        return_tensors = kwargs.pop("return_tensors", None)
        outputs = super().preprocess(videos, return_metadata=True, **kwargs)
        metadata = outputs["video_metadata"]
        grids = outputs["video_grid_thw"]
        positions = []
        if is_codec:
            timestamps = [item.fps or 30.0 for item in metadata]
            merge = self.merge_size
            for (time, height, width), item in zip(grids.tolist(), metadata):
                coordinates = item["_codec_source_positions"]
                delattr(item, "_codec_source_positions")
                if coordinates.shape[:2] != (time, height * width):
                    raise ValueError("Codec source positions do not match the canvas patch grid")
                positions.append(
                    coordinates.reshape(time, height // merge, merge, width // merge, merge, 3)
                    .transpose(0, 1, 3, 2, 4, 5)
                    .reshape(-1, 3)
                )
            outputs["is_codec"] = True
        else:
            timestamps = []
            for grid, item in zip(grids, metadata):
                indices = torch.as_tensor(item.frames_indices if item.frames_indices is not None else range(grid[0]))
                coordinates = get_vision_position_ids(grid[None], self.merge_size, include_temporal=True)
                coordinates[:, 0] = indices[coordinates[:, 0]]
                positions.append(coordinates.numpy())
                timestamps.append((indices / (item.fps or 1.0)).tolist())
        outputs["patch_positions"] = np.concatenate(positions)
        outputs["frame_timestamps"] = timestamps
        if not return_metadata:
            outputs.pop("video_metadata")
        outputs["pixel_values_videos"] = outputs["pixel_values_videos"].float()
        grids, num_chunks = split_video_grid(grids, window_size if is_codec else 1)
        outputs["video_grid_thw"] = grids
        outputs["num_chunks_per_video"] = num_chunks
        if return_tensors in (None, "np"):
            outputs["pixel_values_videos"] = to_numpy(outputs["pixel_values_videos"])
            outputs["video_grid_thw"] = to_numpy(grids)
            outputs["num_chunks_per_video"] = to_numpy(num_chunks)
        return BatchFeature(
            dict(outputs),
            tensor_type=return_tensors,
            skip_tensor_conversion=["frame_timestamps", "video_metadata", "is_codec"],
        )

    def resize(self, videos, size, resample, factor, **kwargs):
        height, width = smart_resize(
            *videos.shape[-2:], factor=factor, min_pixels=size.shortest_edge, max_pixels=size.longest_edge
        )
        # Match the float interpolation and rounding used by the reference video processor.
        use_float_bicubic = videos.dtype == torch.uint8 and resample == PILImageResampling.BICUBIC
        if use_float_bicubic:
            videos = videos.float()
        videos = BaseVideoProcessor.resize(self, videos, size=SizeDict(height=height, width=width), resample=resample)
        if use_float_bicubic:
            videos = videos.clamp_(0, 255).round_().to(torch.uint8)
        return videos

    def fetch_videos(
        self,
        video_url_or_urls,
        sample_indices_fn=None,
        *,
        video_backend="frames",
        codec_config=None,
        max_pixels=None,
    ):
        """Read ordinary frames or codec canvases and return them with per-video metadata."""
        if video_backend == "frames":
            return super().fetch_videos(video_url_or_urls, sample_indices_fn=sample_indices_fn)
        if video_backend != "codec":
            raise ValueError("video_backend must be 'frames' or 'codec'")
        if sample_indices_fn is not None:
            raise ValueError("Set do_sample_frames=False for codec video preprocessing")
        max_pixels = 150000 if max_pixels is None else max_pixels

        try:
            from codec_video_prep import run_preinfer
        except ImportError as error:
            raise ImportError(
                "Install `codec-video-prep` and make sure `ffmpeg` and `ffprobe` are on PATH to use codec preprocessing"
            ) from error
        for executable in ("ffmpeg", "ffprobe"):
            if shutil.which(executable) is None:
                raise ImportError(f"Codec video preprocessing requires `{executable}` on PATH")
        config = {
            "target_canvas": 32,
            "group_size": 32,
            "images_per_group": 4,
            "min_group_frames": 8,
            "max_group_frames": 64,
            **(self.codec_config or {}),
            **(codec_config or {}),
        }
        target = config.pop("target_canvas")
        if (
            min(target, config["images_per_group"], config["group_size"]) <= 0
            or target % config["images_per_group"]
            or config["group_size"] % config["images_per_group"]
        ):
            raise ValueError("target_canvas and group_size must be positive multiples of images_per_group")
        single_video = isinstance(video_url_or_urls, (str, Path))
        if single_video:
            paths = [video_url_or_urls]
        elif isinstance(video_url_or_urls, (list, tuple)):
            paths = [
                path for item in video_url_or_urls for path in (item if isinstance(item, (list, tuple)) else [item])
            ]
        else:
            paths = []
        if not paths or not all(isinstance(path, (str, Path)) for path in paths):
            raise ValueError("The codec backend requires encoded video file paths")

        canvases, metadata = [], []
        for path in paths:
            with tempfile.TemporaryDirectory(prefix="ov2-codec-") as directory:
                result = run_preinfer(
                    str(path),
                    directory,
                    num_sampled_frames=target // config["images_per_group"] * config["group_size"],
                    patch=self.patch_size,
                    max_pixels=max_pixels,
                    block_size=self.merge_size,
                    canvas_format="jpg",
                    **config,
                )
                meta = json.loads(Path(result.meta_path).read_text(encoding="utf-8"))
                source = np.load(Path(directory) / "src_patch_position.npy").reshape(len(result.canvas_files), -1, 3)
                keep = (source[:, :, 0] >= 0).all(axis=1)
                if ((source[:, :, 0] >= 0).any(axis=1) != keep).any():
                    raise ValueError("Codec canvases must contain either valid patches or padding, not both")
                frames = []
                for name, valid in zip(result.canvas_files, keep):
                    if valid:
                        with Image.open(Path(directory) / name) as image:
                            canvas = torch.from_numpy(np.array(image.convert("RGB")))
                        frames.append(canvas.permute(2, 0, 1))
                if not frames:
                    raise ValueError("Codec preprocessing produced no usable canvases")
                source = source[keep]
                canvases.append(torch.stack(frames))
                height, width = meta.get("orig_hw", (None, None))
                total_frames = meta["total_frames"]
                fps = meta.get("fps") or None
                item = VideoMetadata(
                    total_num_frames=total_frames,
                    fps=fps,
                    width=width,
                    height=height,
                    duration=total_frames / fps if fps else None,
                    video_backend="codec",
                    frames_indices=np.unique(source[..., 0]).tolist(),
                )
                # Keep the source positions with the decoded video until patchification is complete.
                item["_codec_source_positions"] = source
                metadata.append(item)
        if single_video:
            return canvases[0], metadata[0]
        return canvases, metadata


__all__ = [
    "LlavaOnevision2Config",
    "LlavaOnevision2VisionConfig",
    "LlavaOnevision2PreTrainedModel",
    "LlavaOnevision2VisionModel",
    "LlavaOnevision2Model",
    "LlavaOnevision2ForConditionalGeneration",
    "LlavaOnevision2VideoProcessor",
]
