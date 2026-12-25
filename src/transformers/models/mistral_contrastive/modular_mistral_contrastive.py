# Copyright 2026 Mistral AI and The HuggingFace Inc. team. All rights reserved.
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
"""PyTorch Mistral Multimodal Embed (Clipstral) model."""

from dataclasses import dataclass
from typing import Any

import torch
from huggingface_hub.dataclasses import strict
from torch import nn

from ... import initialization as init
from ...configuration_utils import PreTrainedConfig, SubConfigSpec
from ...image_processing_backends import TorchvisionBackend
from ...image_processing_utils import BatchFeature, get_size_dict
from ...image_utils import PILImageResampling, SizeDict
from ...modeling_outputs import BaseModelOutput, BaseModelOutputWithPooling
from ...modeling_utils import PreTrainedModel
from ...processing_utils import ImagesKwargs, ProcessorMixin, Unpack, VideosKwargs
from ...utils import ModelOutput, TensorType, TransformersKwargs, auto_docstring, can_return_tuple
from ...utils.constants import OPENAI_CLIP_MEAN, OPENAI_CLIP_STD
from ...utils.output_capturing import capture_outputs
from ...video_processing_utils import BaseVideoProcessor
from ...video_utils import default_sample_indices_fn
from ...vision_utils import get_vision_position_ids
from ..auto import AutoConfig, AutoModel
from ..clip.modeling_clip import CLIPModel, CLIPPreTrainedModel, _get_vector_norm
from ..mistral.modeling_mistral import MistralRMSNorm
from ..mistral3.modeling_mistral3 import Mistral3PatchMerger
from ..mlcd.configuration_mlcd import MLCDVisionConfig
from ..mlcd.modeling_mlcd import MLCDMLP, MLCDAttention, MLCDEncoderLayer
from ..pixtral.image_processing_pixtral import PixtralImageProcessor
from ..qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLVisionRotaryEmbedding


def get_keep_ratio_resize_size(height: int, width: int, longest_edge: int, grid_unit: int) -> tuple[int, int]:
    """
    Scales the longest side to `longest_edge` (up or down) keeping the aspect ratio, then rounds both sides **up** to a
    multiple of `grid_unit` (patch size times spatial merge size), as during training.
    """
    scale = longest_edge / max(height, width)
    new_height = max(round(height * scale), 1)
    new_width = max(round(width * scale), 1)
    new_height = ((new_height - 1) // grid_unit + 1) * grid_unit
    new_width = ((new_width - 1) // grid_unit + 1) * grid_unit
    return new_height, new_width


class MistralContrastiveImageProcessorKwargs(ImagesKwargs, total=False):
    r"""
    patch_size (`dict[str, int]`, *optional*, defaults to `{"height": 14, "width": 14}`):
        Patch size of the vision tower.
    spatial_merge_size (`int`, *optional*, defaults to 2):
        Side of the patch merger. Output sides are multiples of `patch_size * spatial_merge_size`.
    """

    patch_size: dict[str, int] | int
    spatial_merge_size: int


@auto_docstring
class MistralContrastiveImageProcessor(PixtralImageProcessor):
    r"""
    Resizes each image so that its longest side is `size["longest_edge"]` (448 by default) with the aspect ratio kept,
    then rounds both sides up to a multiple of 28. Images are padded into one batch and their sizes are returned in
    `image_sizes`.
    """

    resample = PILImageResampling.BICUBIC
    size = {"longest_edge": 448}
    patch_size = {"height": 14, "width": 14}
    spatial_merge_size = 2
    valid_kwargs = MistralContrastiveImageProcessorKwargs

    def resize(
        self,
        image: torch.Tensor,
        size: SizeDict,
        patch_size: SizeDict,
        resample: PILImageResampling | int | None = None,
        **kwargs,
    ) -> torch.Tensor:
        # `patch_size` is the merged patch here (see `_preprocess`): both output sides are multiples of it
        longest_edge = size.longest_edge or max(size.height, size.width)
        height, width = get_keep_ratio_resize_size(image.shape[-2], image.shape[-1], longest_edge, patch_size.height)
        return TorchvisionBackend.resize(
            self, image, size=SizeDict(height=height, width=width), resample=resample, **kwargs
        )

    def _preprocess(
        self,
        images: list[torch.Tensor],
        do_resize: bool,
        size: SizeDict,
        resample: PILImageResampling | int | None,
        do_center_crop: bool,
        crop_size: SizeDict,
        do_rescale: bool,
        rescale_factor: float,
        do_normalize: bool,
        image_mean: float | list[float] | None,
        image_std: float | list[float] | None,
        do_pad: bool,
        disable_grouping: bool | None,
        return_tensors: str | TensorType | None,
        spatial_merge_size: int,
        patch_size: dict[str, int] | SizeDict | None = None,
        **kwargs,
    ) -> BatchFeature:
        # Both output sides must be multiples of the merged patch, so it is used as the patch size of the resize
        patch_size = get_size_dict(patch_size or self.patch_size, default_to_square=True)
        patch_size = {
            "height": patch_size["height"] * spatial_merge_size,
            "width": patch_size["width"] * spatial_merge_size,
        }
        return super()._preprocess(
            images,
            do_resize,
            size,
            resample,
            do_center_crop,
            crop_size,
            do_rescale,
            rescale_factor,
            do_normalize,
            image_mean,
            image_std,
            do_pad,
            disable_grouping,
            return_tensors,
            patch_size=patch_size,
            **kwargs,
        )


class MistralContrastiveVideoProcessorKwargs(VideosKwargs, total=False):
    r"""
    patch_size (`dict[str, int]`, *optional*, defaults to `{"height": 14, "width": 14}`):
        Patch size of the vision tower.
    spatial_merge_size (`int`, *optional*, defaults to 2):
        Side of the patch merger. Output sides are multiples of `patch_size * spatial_merge_size`.
    """

    patch_size: dict[str, int] | int
    spatial_merge_size: int


@auto_docstring
class MistralContrastiveVideoProcessor(BaseVideoProcessor):
    r"""
    Samples `num_frames` (16 by default) frames from each video and resizes them like
    [`MistralContrastiveImageProcessor`], with a longest side of 224. Videos are padded into one batch and their sizes
    are returned in `video_sizes`.
    """

    resample = PILImageResampling.BICUBIC
    image_mean = OPENAI_CLIP_MEAN
    image_std = OPENAI_CLIP_STD
    size = {"longest_edge": 224}
    patch_size = {"height": 14, "width": 14}
    spatial_merge_size = 2
    do_resize = True
    do_rescale = True
    do_normalize = True
    do_convert_rgb = True
    do_sample_frames = True
    do_pad = True
    num_frames = 16
    valid_kwargs = MistralContrastiveVideoProcessorKwargs
    model_input_names = ["pixel_values_videos", "video_sizes"]

    def resize(
        self,
        video: torch.Tensor,
        size: SizeDict,
        grid_unit: int,
        resample: PILImageResampling | int | None = None,
        **kwargs,
    ) -> torch.Tensor:
        longest_edge = size.longest_edge or max(size.height, size.width)
        height, width = get_keep_ratio_resize_size(video.shape[-2], video.shape[-1], longest_edge, grid_unit)
        return super().resize(video, size=SizeDict(height=height, width=width), resample=resample, **kwargs)

    def sample_frames(self, metadata, num_frames=None, fps=None, **kwargs):
        # `num_frames` has a default (16 frames as in training), so an explicit `fps` must take precedence over it
        if fps is not None:
            return default_sample_indices_fn(metadata=metadata, fps=fps, **kwargs)
        return super().sample_frames(metadata, num_frames=num_frames, **kwargs)

    def _preprocess(
        self,
        videos: list[torch.Tensor],
        do_resize: bool,
        size: SizeDict,
        resample: PILImageResampling | int | None,
        patch_size: dict[str, int] | int,
        spatial_merge_size: int,
        do_pad: bool,
        return_tensors: str | TensorType | None = None,
        **kwargs,
    ) -> BatchFeature:
        if do_resize:
            # Both output sides are multiples of the merged patch
            grid_unit = get_size_dict(patch_size, default_to_square=True)["height"] * spatial_merge_size
            videos = [self.resize(video, size=size, grid_unit=grid_unit, resample=resample) for video in videos]
        pixel_values_videos = super()._preprocess(videos, do_resize=False, size=size, resample=resample, **kwargs)[
            "pixel_values_videos"
        ]
        video_sizes = [tuple(video.shape[-2:]) for video in pixel_values_videos]
        if do_pad:
            pad_size = SizeDict(
                height=max(size[0] for size in video_sizes), width=max(size[1] for size in video_sizes)
            )
            pixel_values_videos = self.pad(pixel_values_videos, pad_size=pad_size)
        return BatchFeature(
            data={"pixel_values_videos": pixel_values_videos, "video_sizes": video_sizes}, tensor_type=return_tensors
        )


@auto_docstring
class MistralContrastiveProcessor(ProcessorMixin):
    def __init__(self, image_processor=None, tokenizer=None, video_processor=None):
        super().__init__(image_processor, tokenizer, video_processor)


@auto_docstring(checkpoint="mistralai/mistral-multimodal-embed-1B")
@strict
class MistralContrastiveTemporalConfig(MLCDVisionConfig):
    r"""
    Configuration of the video encoder of Mistral Multimodal Embed: a small encoder over the merged patch tokens of all
    the frames of a clip, with a 3D (time, height, width) rotary position embedding. `rope_parameters["mrope_section"]`
    gives the number of rotary frequencies of the time, height and width axes.

    Example:

    ```python
    >>> from transformers import MistralContrastiveTemporalConfig

    >>> configuration = MistralContrastiveTemporalConfig()
    ```"""

    model_type = "mistral_contrastive_temporal"
    base_config_key = "temporal_config"
    ignore_keys_at_rope_validation = {"mrope_section"}

    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_hidden_layers: int = 4
    num_attention_heads: int = 8
    num_channels = AttributeError()
    image_size = AttributeError()
    patch_size = AttributeError()
    num_key_value_groups = AttributeError()

    def __post_init__(self, **kwargs):
        if self.rope_parameters is None:
            self.rope_parameters = {"rope_type": "axial", "rope_theta": kwargs.pop("rope_theta", 10000.0)}
        self.rope_parameters = dict(self.rope_parameters)
        num_freqs = self.hidden_size // self.num_attention_heads // 2
        if "mrope_section" not in self.rope_parameters:
            # Rotary frequencies of the time, height and width axes: 22, 21 and 21 for heads of 128
            self.rope_parameters["mrope_section"] = [num_freqs - 2 * (num_freqs // 3), num_freqs // 3, num_freqs // 3]
        if sum(self.rope_parameters["mrope_section"]) != num_freqs:
            raise ValueError(
                f"`mrope_section` {self.rope_parameters['mrope_section']} must add up to half the head dimension "
                f"({num_freqs})."
            )
        PreTrainedConfig.__post_init__(self, **kwargs)


@auto_docstring(checkpoint="mistralai/mistral-multimodal-embed-1B")
@strict
class MistralContrastiveConfig(PreTrainedConfig):
    r"""
    temporal_config (`dict` or [`MistralContrastiveTemporalConfig`], *optional*):
        Configuration of the video encoder that runs on top of the per-frame merged vision tokens.
    spatial_merge_size (`int`, *optional*, defaults to 2):
        Side of the square of neighbouring patches merged into one token after the vision tower.

    Example:

    ```python
    >>> from transformers import MistralContrastiveConfig, MistralContrastiveModel

    >>> configuration = MistralContrastiveConfig()
    >>> model = MistralContrastiveModel(configuration)
    >>> configuration = model.config
    ```"""

    model_type = "mistral_contrastive"
    # The flat keys of the original `config.json` that are not covered by the defaults below are kept as-is and unused
    attribute_map = {"logit_scale_init": "logit_scale_init_value"}
    sub_configs_defaults = {
        "text_config": SubConfigSpec(
            config_class=AutoConfig,
            model_type="mistral",
            init_kwargs={
                "vocab_size": 131072,
                "hidden_size": 1792,
                "intermediate_size": 4864,
                "num_hidden_layers": 14,
                "num_attention_heads": 14,
                "num_key_value_heads": 14,
                "head_dim": 128,
                "rms_norm_eps": 1e-5,
                "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0},
                "sliding_window": None,
                "use_cache": False,
                "pad_token_id": 11,
            },
        ),
        "vision_config": SubConfigSpec(
            config_class=AutoConfig,
            model_type="pixtral",
            init_kwargs={"num_attention_heads": 8, "image_size": 1036, "patch_size": 14, "hidden_act": "silu"},
        ),
        "temporal_config": MistralContrastiveTemporalConfig,
    }

    text_config: dict | PreTrainedConfig | None = None
    vision_config: dict | PreTrainedConfig | None = None
    temporal_config: dict | MistralContrastiveTemporalConfig | None = None
    projection_dim: int = 1024
    spatial_merge_size: int = 2
    logit_scale_init_value: float = 2.659260036932778
    initializer_range: float = 0.02


@auto_docstring
@dataclass
class MistralContrastiveOutput(ModelOutput):
    r"""
    logits_per_image (`torch.FloatTensor` of shape `(image_batch_size, text_batch_size)`, *optional*):
        Image-to-text scores: the scaled similarity of each image with each text.
    logits_per_text (`torch.FloatTensor` of shape `(text_batch_size, image_batch_size)`, *optional*):
        Text-to-image scores: the transpose of `logits_per_image`. Text-to-video scores are `logits_per_video.T`.
    logits_per_video (`torch.FloatTensor` of shape `(video_batch_size, text_batch_size)`, *optional*):
        Video-to-text scores: the scaled similarity of each video with each text.
    text_embeds (`torch.FloatTensor` of shape `(batch_size, projection_dim)`, *optional*):
        The L2-normalized text embeddings.
    image_embeds (`torch.FloatTensor` of shape `(batch_size, projection_dim)`, *optional*):
        The L2-normalized image embeddings.
    video_embeds (`torch.FloatTensor` of shape `(batch_size, projection_dim)`, *optional*):
        The L2-normalized video embeddings.
    text_model_output (`BaseModelOutputWithPooling`, *optional*):
        The output of [`MistralContrastiveModel.get_text_features`].
    image_model_output (`BaseModelOutputWithPooling`, *optional*):
        The output of [`MistralContrastiveModel.get_image_features`].
    video_model_output (`BaseModelOutputWithPooling`, *optional*):
        The output of [`MistralContrastiveModel.get_video_features`].
    """

    logits_per_image: torch.FloatTensor | None = None
    logits_per_text: torch.FloatTensor | None = None
    logits_per_video: torch.FloatTensor | None = None
    text_embeds: torch.FloatTensor | None = None
    image_embeds: torch.FloatTensor | None = None
    video_embeds: torch.FloatTensor | None = None
    text_model_output: BaseModelOutputWithPooling = None
    image_model_output: BaseModelOutputWithPooling = None
    video_model_output: BaseModelOutputWithPooling = None

    def to_tuple(self) -> tuple[Any]:
        return tuple(
            v.to_tuple() if k in ["text_model_output", "image_model_output", "video_model_output"] else v
            for k, v in self.items()
        )


class MistralContrastiveRMSNorm(MistralRMSNorm):
    pass


class MistralContrastivePatchMerger(Mistral3PatchMerger):
    pass


class MistralContrastiveTemporalRotaryEmbedding(Qwen2_5_VLVisionRotaryEmbedding):
    """
    3D (time, height, width) rotary embedding of the video encoder, like the text mRoPE of Qwen2-VL: the rotary
    frequencies are split into a time, a height and a width section (`mrope_section`). Unlike Qwen, each section has its
    own geometric frequencies `theta ** (-i / n)`, with `n` the size of the section.
    """

    def __init__(self, config: MistralContrastiveTemporalConfig):
        super().__init__(config)
        self.mrope_section = config.rope_parameters["mrope_section"]

    @staticmethod
    def compute_axial_rope_parameters(
        config: MistralContrastiveTemporalConfig, **kwargs
    ) -> tuple[torch.Tensor, float]:
        base = config.rope_parameters["rope_theta"]
        inv_freq = torch.cat(
            [
                base ** (-torch.arange(size, dtype=torch.float) / size)
                for size in config.rope_parameters["mrope_section"]
            ]
        )
        return inv_freq, 1.0

    def forward(self, x, position_ids):
        # position_ids: (seq_len, 3) with the time, height and width of each token
        freqs = position_ids.T[..., None].float() * self.inv_freq.to(device=x.device, dtype=torch.float)
        cos = self.recomposition_frequencies(freqs.cos() * self.attention_scaling)
        sin = self.recomposition_frequencies(freqs.sin() * self.attention_scaling)
        return cos, sin

    def recomposition_frequencies(self, freq):
        # freq: (3, seq_len, num_freqs) for the three axes; each section takes the frequencies of its own axis
        freq = torch.cat([m[i % 3] for i, m in enumerate(freq.split(self.mrope_section, dim=-1))], dim=-1)
        return torch.cat((freq, freq), dim=-1)


class MistralContrastiveTemporalAttention(MLCDAttention):
    def __init__(self, config: MistralContrastiveTemporalConfig):
        super().__init__(config)
        self.num_key_value_groups = 1


class MistralContrastiveTemporalMLP(MLCDMLP):
    pass


class MistralContrastiveTemporalLayer(MLCDEncoderLayer):
    def __init__(self, config: MistralContrastiveTemporalConfig):
        super().__init__(config)
        self.self_attn = MistralContrastiveTemporalAttention(config)
        self.mlp = MistralContrastiveTemporalMLP(config)


@auto_docstring
class MistralContrastivePreTrainedModel(CLIPPreTrainedModel):
    config: MistralContrastiveConfig
    base_model_prefix = "model"
    input_modalities = ("image", "text", "video")
    _no_split_modules = ["MistralContrastiveTemporalLayer"]
    _can_record_outputs = {
        "hidden_states": MistralContrastiveTemporalLayer,
        "attentions": MistralContrastiveTemporalAttention,
    }

    @torch.no_grad()
    def _init_weights(self, module):
        PreTrainedModel._init_weights(self, module)
        if isinstance(module, MistralContrastiveModel):
            init.constant_(module.logit_scale, module.config.logit_scale_init_value)


@auto_docstring(
    custom_intro="""
    The video encoder of Mistral Multimodal Embed: a joint space-time encoder over the merged patch tokens of all the
    frames of one clip, with a 3D (time, height, width) rotary position embedding.
    """
)
class MistralContrastiveTemporalModel(MistralContrastivePreTrainedModel):
    config: MistralContrastiveTemporalConfig
    main_input_name = "inputs_embeds"
    input_modalities = ("video",)

    def __init__(self, config: MistralContrastiveTemporalConfig):
        super().__init__(config)
        self.layers = nn.ModuleList([MistralContrastiveTemporalLayer(config) for _ in range(config.num_hidden_layers)])
        self.post_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.rotary_emb = MistralContrastiveTemporalRotaryEmbedding(config)
        self.post_init()

    @capture_outputs
    @auto_docstring
    def forward(
        self,
        inputs_embeds: torch.Tensor,
        grid_thw: torch.Tensor,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutput:
        r"""
        inputs_embeds (`torch.Tensor` of shape `(batch_size, num_frames * grid_height * grid_width, hidden_size)`):
            Merged patch tokens of all the frames of clips of the same size, frame after frame, each frame in
            row-major order.
        grid_thw (`torch.Tensor` of shape `(1, 3)`):
            Number of frames, height and width of the merged patch grid, shared by all the clips.
        """
        position_ids = get_vision_position_ids(grid_thw, spatial_merge_size=1, include_temporal=True)
        position_embeddings = self.rotary_emb(inputs_embeds, position_ids)
        hidden_states = inputs_embeds
        for layer in self.layers:
            hidden_states = layer(hidden_states, position_embeddings, **kwargs)
        hidden_states = self.post_layernorm(hidden_states)
        return BaseModelOutput(last_hidden_state=hidden_states)


@auto_docstring(
    custom_intro="""
    Mistral Multimodal Embed (Clipstral): a dual encoder that embeds text, images and videos into one shared space.
    The text tower is a Mistral decoder pooled on the first EOS token, the vision tower is a Pixtral encoder working at
    native resolution followed by a 2x2 patch merger and max pooling, and videos go through an additional joint
    space-time encoder over the merged tokens of all their frames.
    """
)
class MistralContrastiveModel(CLIPModel):
    def __init__(self, config: MistralContrastiveConfig):
        super().__init__(config)
        del self.text_model
        self.language_model = AutoModel.from_config(config.text_config)
        self.vision_model = AutoModel.from_config(config.vision_config)
        self.temporal_encoder = MistralContrastiveTemporalModel._from_config(config.temporal_config)
        self.pre_mm_projector_norm = MistralContrastiveRMSNorm(config.vision_config.hidden_size, eps=1e-5)
        self.patch_merger = MistralContrastivePatchMerger(config)
        self.contrastive_pre_norm = MistralContrastiveRMSNorm(config.vision_config.hidden_size, eps=1e-5)
        self.logit_scale = nn.Parameter(torch.tensor([config.logit_scale_init_value]))

    def _encode_frames(
        self, pixel_values: torch.Tensor, image_sizes: torch.Tensor, **kwargs: Unpack[TransformersKwargs]
    ) -> tuple[BaseModelOutputWithPooling, torch.Tensor, torch.Tensor]:
        """Runs the vision tower and the patch merger, returning the merged tokens and merged grid of all the images."""
        vision_outputs = self.vision_model(
            pixel_values=pixel_values, image_sizes=image_sizes, return_dict=True, **kwargs
        )
        hidden_states = self.pre_mm_projector_norm(vision_outputs.last_hidden_state.squeeze(0))
        merged = self.patch_merger(hidden_states, image_sizes)
        grids = image_sizes // (self.config.vision_config.patch_size * self.config.spatial_merge_size)
        return vision_outputs, merged, grids

    @can_return_tuple
    @auto_docstring
    def get_text_features(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        r"""
        Examples:

        ```python
        >>> from transformers import AutoTokenizer, MistralContrastiveModel

        >>> model = MistralContrastiveModel.from_pretrained("mistralai/mistral-multimodal-embed-1B")
        >>> tokenizer = AutoTokenizer.from_pretrained("mistralai/mistral-multimodal-embed-1B")

        >>> inputs = tokenizer(["iconic windmill", "a gothic cathedral"], padding=True, return_tensors="pt")
        >>> text_features = model.get_text_features(**inputs).pooler_output
        ```"""
        text_outputs: BaseModelOutputWithPooling = self.language_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            return_dict=True,
            **kwargs,
        )
        # The tokenizer appends EOS to every text (EOS and padding are different tokens): pool on the first EOS
        last_hidden_state = text_outputs.last_hidden_state
        eos_index = (input_ids == self.config.text_config.eos_token_id).int().argmax(dim=-1)
        pooled_output = last_hidden_state[
            torch.arange(last_hidden_state.shape[0], device=last_hidden_state.device), eos_index
        ]
        pooled_output = self.text_projection(pooled_output)
        return BaseModelOutputWithPooling(
            last_hidden_state=last_hidden_state,
            pooler_output=pooled_output,
            hidden_states=text_outputs.hidden_states,
            attentions=text_outputs.attentions,
        )

    @can_return_tuple
    @auto_docstring
    def get_image_features(
        self,
        pixel_values: torch.FloatTensor,
        image_sizes: torch.Tensor,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        r"""
        image_sizes (`torch.Tensor` of shape `(batch_size, 2)`):
            Height and width of each image before padding.

        Examples:

        ```python
        >>> from transformers import AutoProcessor, MistralContrastiveModel
        >>> from transformers.image_utils import load_image

        >>> model = MistralContrastiveModel.from_pretrained("mistralai/mistral-multimodal-embed-1B")
        >>> processor = AutoProcessor.from_pretrained("mistralai/mistral-multimodal-embed-1B")

        >>> image = load_image("http://images.cocodataset.org/val2017/000000039769.jpg")
        >>> inputs = processor(images=image, return_tensors="pt")
        >>> image_features = model.get_image_features(**inputs).pooler_output
        ```"""
        vision_outputs, merged, grids = self._encode_frames(pixel_values, image_sizes, **kwargs)
        last_hidden_state = self.contrastive_pre_norm(merged)
        tokens_per_image = last_hidden_state.split(grids.prod(dim=-1).tolist())
        pooled_output = torch.stack([tokens.amax(dim=0) for tokens in tokens_per_image])
        pooled_output = self.visual_projection(pooled_output)
        return BaseModelOutputWithPooling(
            last_hidden_state=last_hidden_state,
            pooler_output=pooled_output,
            hidden_states=vision_outputs.hidden_states,
            attentions=vision_outputs.attentions,
        )

    @can_return_tuple
    @auto_docstring
    def get_video_features(
        self,
        pixel_values_videos: torch.FloatTensor,
        video_sizes: torch.Tensor,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        r"""
        pixel_values_videos (`torch.FloatTensor` of shape `(batch_size, num_frames, num_channels, height, width)`):
            The frames of each video, padded at the bottom and right to the largest video of the batch.
        video_sizes (`torch.Tensor` of shape `(batch_size, 2)`):
            Height and width of each video before padding.
        """
        num_frames = pixel_values_videos.shape[1]
        # All the frames of all the videos go through the vision tower at once, like a batch of images
        _, merged, grids = self._encode_frames(
            pixel_values_videos.flatten(0, 1), video_sizes.repeat_interleave(num_frames, dim=0), **kwargs
        )
        grids = grids[::num_frames]
        tokens_per_video = merged.split((num_frames * grids.prod(dim=-1)).tolist())
        # The video encoder attends over all the frames of one clip: clips of the same size run as one batch
        last_hidden_states = [None] * len(tokens_per_video)
        for grid in grids.unique(dim=0):
            indices = (grids == grid).all(dim=-1).nonzero().flatten().tolist()
            grid_thw = torch.cat([grid.new_tensor([num_frames]), grid])[None]
            inputs_embeds = torch.stack([tokens_per_video[index] for index in indices])
            temporal_outputs = self.temporal_encoder(inputs_embeds, grid_thw=grid_thw, return_dict=True, **kwargs)
            for index, hidden_states in zip(indices, temporal_outputs.last_hidden_state):
                last_hidden_states[index] = self.contrastive_pre_norm(hidden_states)
        pooled_output = torch.stack([hidden_states.amax(dim=0) for hidden_states in last_hidden_states])
        pooled_output = self.visual_projection(pooled_output)
        return BaseModelOutputWithPooling(last_hidden_state=torch.cat(last_hidden_states), pooler_output=pooled_output)

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.FloatTensor | None = None,
        image_sizes: torch.Tensor | None = None,
        pixel_values_videos: torch.FloatTensor | None = None,
        video_sizes: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> MistralContrastiveOutput:
        r"""
        image_sizes (`torch.Tensor` of shape `(batch_size, 2)`, *optional*):
            Height and width of each image before padding.
        pixel_values_videos (`torch.FloatTensor` of shape `(batch_size, num_frames, num_channels, height, width)`, *optional*):
            The frames of each video, padded at the bottom and right to the largest video of the batch.
        video_sizes (`torch.Tensor` of shape `(batch_size, 2)`, *optional*):
            Height and width of each video before padding.

        Examples:

        ```python
        >>> import torch
        >>> from transformers import AutoProcessor, MistralContrastiveModel
        >>> from transformers.image_utils import load_image

        >>> model = MistralContrastiveModel.from_pretrained("mistralai/mistral-multimodal-embed-1B")
        >>> processor = AutoProcessor.from_pretrained("mistralai/mistral-multimodal-embed-1B")

        >>> image = load_image("http://images.cocodataset.org/val2017/000000039769.jpg")
        >>> inputs = processor(text=["two cats on a couch", "a dog"], images=image, padding=True, return_tensors="pt")

        >>> with torch.no_grad():
        ...     outputs = model(**inputs)
        >>> probs = outputs.logits_per_image.softmax(dim=1)
        ```"""
        text_outputs = text_embeds = None
        if input_ids is not None:
            text_outputs = self.get_text_features(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                return_dict=True,
                **kwargs,
            )
            # Embeddings are normalized and compared in float32 like in the original implementation, so that the scores
            # of half-precision models stay accurate
            text_embeds = text_outputs.pooler_output.float()
            text_embeds = text_embeds / _get_vector_norm(text_embeds)

        image_outputs = image_embeds = None
        if pixel_values is not None:
            image_outputs = self.get_image_features(
                pixel_values=pixel_values, image_sizes=image_sizes, return_dict=True, **kwargs
            )
            image_embeds = image_outputs.pooler_output.float()
            image_embeds = image_embeds / _get_vector_norm(image_embeds)

        video_outputs = video_embeds = None
        if pixel_values_videos is not None:
            video_outputs = self.get_video_features(
                pixel_values_videos=pixel_values_videos, video_sizes=video_sizes, return_dict=True, **kwargs
            )
            video_embeds = video_outputs.pooler_output.float()
            video_embeds = video_embeds / _get_vector_norm(video_embeds)

        logits_per_image = logits_per_text = logits_per_video = None
        logit_scale = self.logit_scale.float().exp()
        if text_embeds is not None and image_embeds is not None:
            logits_per_image = logit_scale * (image_embeds @ text_embeds.t().to(image_embeds.device))
            logits_per_text = logits_per_image.t()
        if text_embeds is not None and video_embeds is not None:
            logits_per_video = logit_scale * (video_embeds @ text_embeds.t().to(video_embeds.device))

        return MistralContrastiveOutput(
            logits_per_image=logits_per_image,
            logits_per_text=logits_per_text,
            logits_per_video=logits_per_video,
            text_embeds=text_embeds,
            image_embeds=image_embeds,
            video_embeds=video_embeds,
            text_model_output=text_outputs,
            image_model_output=image_outputs,
            video_model_output=video_outputs,
        )


__all__ = [
    "MistralContrastiveImageProcessor",
    "MistralContrastiveVideoProcessor",
    "MistralContrastiveProcessor",
    "MistralContrastiveConfig",
    "MistralContrastiveTemporalConfig",
    "MistralContrastiveModel",
    "MistralContrastivePreTrainedModel",
    "MistralContrastiveTemporalModel",
]
