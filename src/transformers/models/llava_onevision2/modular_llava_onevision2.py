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
import tempfile
from functools import partial
from math import lcm
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from huggingface_hub.dataclasses import strict, validate_typed_dict
from huggingface_hub.utils import httpx
from PIL import Image
from torch import nn

from ...cache_utils import Cache
from ...configuration_utils import PreTrainedConfig, SubConfigSpec
from ...image_processing_utils import BatchFeature
from ...image_utils import ChannelDimension, ImageInput, PILImageResampling, SizeDict, validate_kwargs
from ...modeling_outputs import (
    BaseModelOutputWithPooling,
    MultimodalBaseModelOutputWithPast,
    MultimodalCausalLMOutputWithPast,
)
from ...modeling_utils import slice_logits_to_keep
from ...processing_utils import ProcessorMixin, Unpack, VideosKwargs
from ...utils import (
    TensorType,
    TransformersKwargs,
    auto_docstring,
    can_return_tuple,
    to_numpy,
)
from ...utils.deprecation import deprecate_kwarg
from ...utils.import_utils import requires
from ...utils.output_capturing import capture_outputs
from ...video_processing_utils import BaseVideoProcessor
from ...video_utils import VideoInput, VideoMetadata, group_videos_by_shape, reorder_videos
from ...vision_utils import get_vision_attention_seqlens, get_vision_position_ids
from ..auto import AutoConfig
from ..glm.modeling_glm import rotate_half  # noqa: F401
from ..glm_image.modeling_glm_image import GlmImageVisionBlock
from ..llava.modeling_llava import LlavaPreTrainedModel
from ..llava_onevision1_5.modeling_llava_onevision1_5 import (
    LlavaOnevision15ForConditionalGeneration,
    LlavaOnevision15Model,
)
from ..pixtral.configuration_pixtral import PixtralVisionConfig
from ..qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLVisionAttention
from ..qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil
from ..qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor, Qwen2VLImageProcessorKwargs
from ..qwen2_vl.modeling_qwen2_vl import Qwen2VLRotaryEmbedding
from ..qwen2_vl.video_processing_qwen2_vl import Qwen2VLVideoProcessor, smart_resize
from ..qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig
from ..qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionPatchMerger
from ..qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
from ..siglip.modeling_siglip import SiglipMLP
from ..video_llama_3.modeling_video_llama_3 import VideoLlama3VisionEmbeddings


@auto_docstring(checkpoint="lmms-lab-encoder/LLaVA-OneVision-2-8B-Instruct")
@strict
class LlavaOnevision2VisionConfig(PixtralVisionConfig):
    r"""
    spatial_merge_size (`int`, *optional*, defaults to 2):
        Number of patches merged along each spatial dimension.
    out_hidden_size (`int`, *optional*, defaults to 4096):
        Output dimension of the patch merger, equal to the language model hidden size.
    """

    model_type = "llava_onevision2_vision"
    base_config_key = "vision_config"
    attribute_map = {"num_heads": "num_attention_heads"}
    default_rope_type = AttributeError()
    ignore_keys_at_rope_validation = {"mrope_section"}

    max_position_embeddings: int = 8192
    image_size: int = 448
    patch_size: int = 14
    spatial_merge_size: int = 2
    out_hidden_size: int = 4096
    layer_norm_eps: float = 1e-6

    def __post_init__(self, **kwargs):
        # Normalize the legacy type from the public config before looking up weight conversions.
        if kwargs.get("model_type") == "onevision_encoder":
            kwargs["model_type"] = type(self).model_type
        PreTrainedConfig.__post_init__(self, **kwargs)

    def convert_rope_params_to_dict(self, **kwargs):
        kwargs = super().convert_rope_params_to_dict(**kwargs)
        unit = self.hidden_size // self.num_attention_heads // 32
        self.rope_parameters.setdefault("mrope_section", [4 * unit, 6 * unit, 6 * unit])
        return kwargs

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
        raise AttributeError("LLaVA-OneVision-2 doesn't need to override post-init")

    def validate_architecture(self):
        PreTrainedConfig.validate_architecture(self)
        if self.vision_config.out_hidden_size != self.text_config.hidden_size:
            raise ValueError("vision_config.out_hidden_size must match text_config.hidden_size")


class LlavaOnevision2VisionRotaryEmbedding(Qwen2VLRotaryEmbedding):
    def __init__(self, config: LlavaOnevision2VisionConfig):
        super().__init__(config)
        self.mrope_section = config.rope_parameters["mrope_section"]

    @staticmethod
    def compute_default_rope_parameters(config: LlavaOnevision2VisionConfig, **kwargs) -> tuple[torch.Tensor, float]:
        base = config.rope_parameters["rope_theta"]
        # The least common multiple lets each axis sample its frequency schedule with an integer stride.
        num_freqs = lcm(*config.rope_parameters["mrope_section"])
        inv_freq = 1.0 / (base ** (torch.arange(num_freqs, dtype=torch.float32) / num_freqs))
        return inv_freq, 1.0

    def forward(self, x, position_ids):
        # Transpose packed (N, 3) positions to compute the full frequency range for each axis.
        freqs = position_ids.T[..., None].float() * self.inv_freq.to(device=x.device, dtype=torch.float)
        cos = self.recomposition_frequencies(freqs.cos() * self.attention_scaling)
        sin = self.recomposition_frequencies(freqs.sin() * self.attention_scaling)
        # The vision attention rotates queries and keys in float32.
        return cos, sin

    def recomposition_frequencies(self, freq):
        strides = [freq.shape[-1] // size for size in self.mrope_section]
        freq = torch.cat([freq[i, :, ::stride] for i, stride in enumerate(strides)], dim=-1)
        return torch.cat((freq, freq), dim=-1)


class LlavaOnevision2VisionEmbeddings(VideoLlama3VisionEmbeddings):
    def __init__(self, config: LlavaOnevision2VisionConfig) -> None:
        super().__init__(config)
        self.patch_embedding = nn.Conv2d(
            in_channels=config.num_channels,
            out_channels=self.embed_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            bias=False,
        )


class LlavaOnevision2VisionMLP(SiglipMLP):
    pass


class LlavaOnevision2VisionAttention(Qwen2_5_VLVisionAttention):
    def __init__(self, config: LlavaOnevision2VisionConfig):
        super().__init__(config)
        self.attention_dropout = config.attention_dropout


class LlavaOnevision2VisionBlock(GlmImageVisionBlock):
    pass


class LlavaOnevision2VisionPatchMerger(Qwen3VLVisionPatchMerger):
    def __init__(self, config: LlavaOnevision2VisionConfig):
        super().__init__(config, use_postshuffle_norm=False)
        self.use_postshuffle_norm = False
        self.norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)


class LlavaOnevision2PreTrainedModel(LlavaPreTrainedModel):
    config: LlavaOnevision2Config
    input_modalities = ("image", "video", "text")
    _no_split_modules = ["LlavaOnevision2VisionBlock"]
    _can_compile_fullgraph = False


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
        patch_positions (`torch.LongTensor` of shape `(num_patches, 3)`, *optional*):
            Source `(time, height, width)` coordinates in spatial merge block order. If omitted, positions are
            computed from `image_grid_thw`. Sampled frames and codec canvases pass source positions explicitly.
        """
        hidden_states = self.embeddings(pixel_values.type(self.dtype))
        hidden_states = self.layernorm_pre(hidden_states)

        if patch_positions is None:
            patch_positions = get_vision_position_ids(
                image_grid_thw, self.config.spatial_merge_size, include_temporal=True
            )

        position_embeddings = self.rotary_emb(hidden_states, patch_positions)

        # Each grid entry is one attention window, including multi-frame codec windows.
        cu_seqlens, max_seqlen = get_vision_attention_seqlens(
            image_grid_thw, self.config, merge_temporal=True, kwargs=kwargs
        )
        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                cu_seqlens=cu_seqlens,
                position_embeddings=position_embeddings,
                max_seqlen=max_seqlen,
                **kwargs,
            )

        hidden_states = self.merger(hidden_states)
        return BaseModelOutputWithPooling(last_hidden_state=hidden_states)


@auto_docstring
class LlavaOnevision2Model(LlavaOnevision15Model):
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
        patch_positions_videos (`torch.LongTensor` of shape `(num_video_patches, 3)`, *optional*):
            Source coordinates for sampled frame or codec patches.
        """
        return self.get_image_features(pixel_values_videos, video_grid_thw, patch_positions_videos, **kwargs)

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
        patch_positions (`torch.LongTensor` of shape `(num_patches, 3)`, *optional*):
            Source coordinates for image, frame or codec patches.
        patch_positions_videos (`torch.LongTensor` of shape `(num_video_patches, 3)`, *optional*):
            Source coordinates for sampled frame or codec patches.
        """
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds")
        if (pixel_values is not None or pixel_values_videos is not None) and mm_encoder_outputs is not None:
            raise ValueError("Specify pixel_values/pixel_values_videos or mm_encoder_outputs, not both")

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        mm_encoder_outputs = mm_encoder_outputs if mm_encoder_outputs is not None else {}
        if pixel_values is not None:
            mm_encoder_outputs["image"] = self.get_image_features(
                pixel_values, image_grid_thw, patch_positions, return_dict=True, **kwargs
            )

        if pixel_values_videos is not None:
            mm_encoder_outputs["video"] = self.get_video_features(
                pixel_values_videos, video_grid_thw, patch_positions_videos, return_dict=True, **kwargs
            )

        if mm_encoder_outputs.get("image") is not None:
            image_embeds = torch.cat(mm_encoder_outputs["image"].pooler_output, dim=0).to(inputs_embeds)
            image_mask, _ = self.get_placeholder_mask(input_ids, inputs_embeds, image_features=image_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        if mm_encoder_outputs.get("video") is not None:
            video_embeds = torch.cat(mm_encoder_outputs["video"].pooler_output, dim=0).to(inputs_embeds)
            _, video_mask = self.get_placeholder_mask(input_ids, inputs_embeds, video_features=video_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

        outputs = self.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )

        return MultimodalBaseModelOutputWithPast(
            **outputs, image_outputs=mm_encoder_outputs.get("image"), video_outputs=mm_encoder_outputs.get("video")
        )


@auto_docstring
class LlavaOnevision2ForConditionalGeneration(LlavaOnevision15ForConditionalGeneration):
    @auto_docstring
    def get_image_features(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
        patch_positions: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPooling:
        r"""
        patch_positions (`torch.LongTensor` of shape `(num_patches, 3)`, *optional*):
            Source coordinates for image, frame or codec patches.
        """
        return self.model.get_image_features(pixel_values, image_grid_thw, patch_positions, **kwargs)

    @auto_docstring
    def get_video_features(
        self,
        pixel_values_videos: torch.Tensor,
        video_grid_thw: torch.Tensor,
        patch_positions_videos: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPooling:
        r"""
        patch_positions_videos (`torch.LongTensor` of shape `(num_video_patches, 3)`, *optional*):
            Source coordinates for sampled frame or codec patches.
        """
        return self.model.get_video_features(pixel_values_videos, video_grid_thw, patch_positions_videos, **kwargs)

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
        patch_positions (`torch.LongTensor` of shape `(num_patches, 3)`, *optional*):
            Source coordinates for image, frame or codec patches.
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
    size (`dict[str, int]`, *optional*):
        Minimum and maximum pixel area per frame for the `"frames"` backend, set by `shortest_edge` and `longest_edge`.
    max_frames (`int`, *optional*, defaults to 384):
        Maximum number of frames selected by duration-based sampling.
    frame_windows_size (`int`, *optional*, defaults to 4):
        Maximum number of codec canvases per attention window.
    video_backend (`str`, *optional*, defaults to `"frames"`):
        Use uniform frame sampling or the optional `"codec"` canvas preprocessing backend.
    codec_config (`dict`, *optional*):
        `target_canvas` controls the sampling budget and `max_pixels` limits the pixel area per canvas.
        The actual canvas count can vary by video. Per-call settings replace the saved codec configuration.
    """

    patch_size: int
    merge_size: int
    temporal_patch_size: int
    max_frames: int
    frame_windows_size: int
    video_backend: Literal["frames", "codec"]
    codec_config: dict


@auto_docstring
class LlavaOnevision2VideoProcessor(Qwen2VLVideoProcessor):
    valid_kwargs = LlavaOnevision2VideoProcessorInitKwargs
    model_input_names = ["pixel_values_videos", "video_grid_thw", "patch_positions_videos", "num_chunks_per_video"]
    size = {"shortest_edge": 256 * 28 * 28, "longest_edge": 1605632}
    do_sample_frames = True
    temporal_patch_size = 1
    max_frames = 384
    frame_windows_size = 4
    cap_pixels_per_frame = AttributeError()
    max_video_tokens = AttributeError()
    min_frames = AttributeError()
    video_backend = "frames"
    codec_config = {}

    def _standardize_kwargs(self, **super_kwargs):
        raise AttributeError("Use the base processor's size handling")

    def sample_frames(
        self,
        metadata: VideoMetadata,
        num_frames: int | None = None,
        fps: int | float | None = None,
        max_frames: int | None = None,
        **kwargs,
    ) -> np.ndarray:
        """
        Sample frames uniformly across the video. If neither `num_frames` nor `fps` is given, use the processor
        defaults or infer the number of frames from the video duration.

        Args:
            metadata (`VideoMetadata`):
                Video metadata containing the total frame count and source frame rate.
            num_frames (`int`, *optional*):
                Number of frames to sample. Mutually exclusive with `fps`.
            fps (`int` or `float`, *optional*):
                Target sampling rate in frames per second.
            max_frames (`int`, *optional*):
                Frame limit for FPS sampling and default frame count for videos of at least 30 seconds.
                Defaults to `self.max_frames`.

        Returns:
            `np.ndarray`: Indices of the sampled frames.
        """
        if num_frames is None and fps is None:
            num_frames, fps = self.num_frames, self.fps
        max_frames = max_frames if max_frames is not None else self.max_frames
        if num_frames is not None and fps is not None:
            raise ValueError("num_frames and fps are mutually exclusive")

        total_num_frames = metadata.total_num_frames
        duration = total_num_frames / (metadata.fps or 30.0)

        if fps is not None:
            num_frames = min(max(1, int(duration * fps)), max_frames)
        elif num_frames is None:
            # Match the duration thresholds in the released LLaVA-OneVision-2 processor's choose_target_frames.
            num_frames = 8 if duration < 10 else 16 if duration < 30 else max_frames

        return torch.linspace(0, total_num_frames - 1, min(total_num_frames, num_frames)).round().long().numpy()

    @auto_docstring
    def preprocess(
        self, videos: VideoInput, **kwargs: Unpack[LlavaOnevision2VideoProcessorInitKwargs]
    ) -> BatchFeature:
        validate_kwargs(captured_kwargs=kwargs.keys(), valid_processor_keys=list(self.valid_kwargs.__annotations__))
        validate_typed_dict(self.valid_kwargs, kwargs)

        # Bind before merging defaults so a per-call frame count can override a configured FPS and vice versa.
        sample_indices_fn = partial(self.sample_frames, **kwargs)
        kwargs = self._merge_and_standardize_kwargs(**kwargs)
        video_metadata = kwargs.pop("video_metadata")
        do_sample_frames = kwargs.pop("do_sample_frames")
        input_data_format = kwargs.pop("input_data_format")
        if kwargs["video_backend"] == "codec":
            videos, video_metadata = self.fetch_videos(
                [videos] if isinstance(videos, (str, Path)) else videos,
                video_backend="codec",
                codec_config=kwargs.pop("codec_config"),
                patch_size=kwargs["patch_size"],
                merge_size=kwargs["merge_size"],
            )
            # Codec canvases are already sampled and aligned to the patch grid.
            input_data_format = ChannelDimension.FIRST
            kwargs["do_resize"] = False
        else:
            videos, video_metadata = self._decode_and_sample_videos(
                videos,
                video_metadata=video_metadata,
                do_sample_frames=do_sample_frames,
                sample_indices_fn=sample_indices_fn if do_sample_frames else None,
            )

        videos = self._prepare_input_videos(
            videos=videos,
            do_convert_rgb=kwargs.pop("do_convert_rgb"),
            input_data_format=input_data_format,
            device=kwargs.pop("device"),
        )
        self._validate_preprocess_kwargs(**kwargs)
        kwargs.pop("data_format")
        return_metadata = kwargs.pop("return_metadata")
        outputs = self._preprocess(videos=videos, video_metadata=video_metadata, **kwargs)
        if return_metadata:
            outputs["video_metadata"] = video_metadata
        return outputs

    def _preprocess(
        self,
        videos: list[torch.Tensor],
        video_metadata: list[VideoMetadata],
        do_resize: bool,
        size: SizeDict,
        resample: PILImageResampling | int | None,
        do_rescale: bool,
        rescale_factor: float,
        do_normalize: bool,
        image_mean: float | list[float] | None,
        image_std: float | list[float] | None,
        patch_size: int,
        temporal_patch_size: int,
        merge_size: int,
        frame_windows_size: int,
        video_backend: str,
        return_tensors: str | TensorType | None = None,
        **kwargs,
    ) -> BatchFeature:
        grouped_videos, grouped_videos_index = group_videos_by_shape(videos)
        processed_videos, processed_grids = {}, {}
        for shape, stacked_videos in grouped_videos.items():
            if do_resize:
                stacked_videos = self.resize(stacked_videos, size, resample, factor=patch_size * merge_size)
            stacked_videos = self.rescale_and_normalize(
                stacked_videos, do_rescale, rescale_factor, do_normalize, image_mean, image_std
            )
            patches, grid_t, grid_h, grid_w = self.patchify(
                stacked_videos, patch_size, merge_size, temporal_patch_size
            )
            processed_videos[shape] = patches
            processed_grids[shape] = [[grid_t, grid_h, grid_w]] * len(stacked_videos)

        pixel_values_videos = torch.cat(reorder_videos(processed_videos, grouped_videos_index))
        grids = torch.tensor(reorder_videos(processed_grids, grouped_videos_index))
        positions = []
        is_codec = video_backend == "codec"
        for video, grid, metadata in zip(videos, grids, video_metadata):
            if is_codec:
                time, height, width = grid.tolist()
                # Match the block order used by patchify while keeping the original frame coordinates.
                coordinates = torch.from_numpy(metadata["_codec_source_positions"]).reshape(
                    time, height // merge_size, merge_size, width // merge_size, merge_size, 3
                )
                positions.append(coordinates.transpose(2, 3).reshape(-1, 3))
            else:
                # Pre-decoded videos can have an FPS but no frame indices when sampling is disabled.
                if metadata.frames_indices is None:
                    metadata.frames_indices = list(range(len(video)))
                indices = torch.as_tensor(metadata.frames_indices)[::temporal_patch_size]
                coordinates = get_vision_position_ids(grid[None], merge_size, include_temporal=True)
                coordinates[:, 0] = indices[coordinates[:, 0]]
                positions.append(coordinates)

        grids, num_chunks = split_video_grid(grids, frame_windows_size if is_codec else 1)
        return BatchFeature(
            data={
                "pixel_values_videos": pixel_values_videos,
                "video_grid_thw": grids,
                "patch_positions_videos": torch.cat(positions),
                "num_chunks_per_video": num_chunks,
            },
            tensor_type=return_tensors,
        )

    def resize(self, videos, size, resample, factor, **kwargs):
        height, width = smart_resize(
            *videos.shape[-2:], factor=factor, min_pixels=size.shortest_edge, max_pixels=size.longest_edge
        )
        return BaseVideoProcessor.resize(self, videos, size=SizeDict(height=height, width=width), resample=resample)

    def fetch_videos(self, video_url_or_urls, sample_indices_fn=None, *, video_backend="frames", **kwargs):
        """Read ordinary frames or codec canvases and return them with per-video metadata."""
        if video_backend != "codec":
            return super().fetch_videos(video_url_or_urls, sample_indices_fn=sample_indices_fn)

        codec_config = kwargs.pop("codec_config")
        if isinstance(video_url_or_urls, (str, Path)):
            return self.fetch_videos_with_codec(video_url_or_urls, **kwargs, **codec_config)

        videos, metadata = [], []
        for item in video_url_or_urls:
            urls = item if isinstance(item, (list, tuple)) else [item]
            for url in urls:
                video, info = self.fetch_videos_with_codec(url, **kwargs, **codec_config)
                videos.append(video)
                metadata.append(info)
        return videos, metadata

    @requires(backends=("codec_video_prep",))
    def fetch_videos_with_codec(
        self,
        video_url,
        *,
        patch_size,
        merge_size,
        target_canvas=32,
        group_size=32,
        images_per_group=4,
        min_group_frames=8,
        max_group_frames=64,
        max_pixels=150_000,
        **kwargs,
    ):
        """Build codec canvases from an encoded video and keep the source coordinates of each patch."""
        from codec_video_prep import run_preinfer

        if (
            min(target_canvas, images_per_group, group_size) <= 0
            or target_canvas % images_per_group
            or group_size % images_per_group
        ):
            raise ValueError("target_canvas and group_size must be positive multiples of images_per_group")

        with tempfile.TemporaryDirectory(prefix="ov2-codec-") as directory:
            path = str(video_url)
            if path.startswith(("http://", "https://")):
                # Some MP4s require seeking even when the server does not support range requests.
                with httpx.stream("GET", path, follow_redirects=True, timeout=10.0) as response:
                    response.raise_for_status()
                    with tempfile.NamedTemporaryFile(dir=directory, suffix=".mp4", delete=False) as file:
                        file.writelines(response.iter_bytes())
                        path = file.name

            result = run_preinfer(
                path,
                directory,
                num_sampled_frames=target_canvas // images_per_group * group_size,
                group_size=group_size,
                images_per_group=images_per_group,
                min_group_frames=min_group_frames,
                max_group_frames=max_group_frames,
                patch=patch_size,
                max_pixels=max_pixels,
                block_size=merge_size,
                canvas_format="jpg",
                **kwargs,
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

        height, width = meta.get("orig_hw", (None, None))
        total_frames = meta["total_frames"]
        fps = meta.get("fps") or None
        metadata = VideoMetadata(
            total_num_frames=total_frames,
            fps=fps,
            width=width,
            height=height,
            duration=total_frames / fps if fps else None,
            video_backend="codec",
            frames_indices=np.unique(source[..., 0]).tolist(),
        )
        # Keep the source positions with the decoded video until patchification is complete.
        metadata["_codec_source_positions"] = source
        return torch.stack(frames), metadata


class LlavaOnevision2ImageProcessorKwargs(Qwen2VLImageProcessorKwargs):
    r"""
    min_pixels (`int`, *optional*):
        Minimum number of pixels after resizing.
    max_pixels (`int`, *optional*):
        Maximum number of pixels after resizing.
    patch_size (`int`, *optional*, defaults to 14):
        Spatial patch size.
    temporal_patch_size (`int`, *optional*, defaults to 1):
        Number of frames per patch.
    merge_size (`int`, *optional*, defaults to 2):
        Number of patches merged along each spatial dimension.
    """


# Saved image processors are resolved by class name, so a model-type mapping alone cannot load them.
class LlavaOnevision2ImageProcessor(Qwen2VLImageProcessor):
    temporal_patch_size = 1
    model_input_names = ["pixel_values", "image_grid_thw", "patch_positions"]

    def _preprocess_image_like_inputs(
        self, images: ImageInput, return_tensors: str | TensorType | None, **kwargs
    ) -> BatchFeature:
        inputs = super()._preprocess_image_like_inputs(images, return_tensors=None, **kwargs)
        inputs["patch_positions"] = get_vision_position_ids(
            inputs["image_grid_thw"], kwargs["merge_size"], include_temporal=True
        )
        return inputs.convert_to_tensors(return_tensors)


class LlavaOnevision2ImageProcessorPil(Qwen2VLImageProcessorPil):
    temporal_patch_size = 1
    model_input_names = ["pixel_values", "image_grid_thw", "patch_positions"]

    def _preprocess_image_like_inputs(
        self, images: ImageInput, return_tensors: str | TensorType | None, **kwargs
    ) -> BatchFeature:
        inputs = super()._preprocess_image_like_inputs(images, return_tensors=None, **kwargs)
        merge_size = kwargs["merge_size"]
        positions = []
        for t, h, w in inputs["image_grid_thw"]:
            # Match the merge-block order of the flattened patches.
            coords = np.indices((t, h, w), dtype=np.int64)
            coords = coords.reshape(3, t, h // merge_size, merge_size, w // merge_size, merge_size)
            positions.append(coords.transpose(1, 2, 4, 3, 5, 0).reshape(-1, 3))
        inputs["patch_positions"] = np.concatenate(positions)
        return inputs.convert_to_tensors(return_tensors)


@auto_docstring
class LlavaOnevision2Processor(Qwen3VLProcessor):
    return_mm_token_type_ids = False
    videos_kwargs = AttributeError()

    def model_input_names(self):
        raise AttributeError("LLaVA-OneVision-2 does not use mm_token_type_ids")

    @property
    def unused_input_names(self):
        return ["num_chunks_per_video"]

    def _process_videos(self, videos: VideoInput, **kwargs):
        # Timestamp formatting needs metadata even when the caller excludes it from the output.
        kwargs["return_metadata"] = True
        return ProcessorMixin._process_videos(self, videos, **kwargs)

    def replace_video_token(self, video_inputs: dict, video_idx: int, **kwargs) -> str:
        merge_length = self.video_processor.merge_size**2
        num_chunks = to_numpy(video_inputs["num_chunks_per_video"])
        start = num_chunks[:video_idx].sum()
        grids = to_numpy(video_inputs["video_grid_thw"])
        patch_counts = grids[start : start + num_chunks[video_idx]].prod(axis=-1)

        metadata = video_inputs["video_metadata"][video_idx]
        fps = metadata.fps or 30.0
        if metadata.video_backend == "codec":
            # Codec canvases can contain patches from several source frames.
            offset = grids[:start].prod(axis=-1).sum()
            frame_ids = to_numpy(video_inputs["patch_positions_videos"][offset : offset + patch_counts.sum(), 0])
            starts = np.flatnonzero(np.diff(frame_ids, prepend=-1))
            patch_counts = np.diff(starts, append=frame_ids.size)
            frame_ids = frame_ids[starts]
            separator = "\n"
        else:
            indices = metadata.frames_indices[:: self.video_processor.temporal_patch_size]
            frame_ids = np.asarray(indices, dtype=np.float32)
            separator = ""

        return "".join(
            f"<{timestamp:.1f} seconds>{self.vision_start_token}"
            f"{self.video_token * count}{self.vision_end_token}{separator}"
            for timestamp, count in zip(frame_ids / fps, patch_counts // merge_length)
        )

    def _calculate_timestamps(self):
        raise AttributeError("Timestamps follow source frame IDs in patch order")


__all__ = [
    "LlavaOnevision2Config",
    "LlavaOnevision2VisionConfig",
    "LlavaOnevision2PreTrainedModel",
    "LlavaOnevision2VisionModel",
    "LlavaOnevision2Model",
    "LlavaOnevision2ForConditionalGeneration",
    "LlavaOnevision2ImageProcessor",
    "LlavaOnevision2ImageProcessorPil",
    "LlavaOnevision2VideoProcessor",
    "LlavaOnevision2Processor",
]
