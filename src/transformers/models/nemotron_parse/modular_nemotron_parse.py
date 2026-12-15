# Copyright 2026 NVIDIA Corporation and The HuggingFace Inc. team. All rights reserved.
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

import torch
from huggingface_hub.dataclasses import strict
from torch import nn
from torchvision.transforms.v2 import functional as tvF

from ... import initialization as init
from ...activations import ACT2FN
from ...cache_utils import Cache, DynamicCache, EncoderDecoderCache
from ...configuration_utils import PreTrainedConfig
from ...image_processing_utils import BatchFeature
from ...image_utils import OPENAI_CLIP_MEAN, OPENAI_CLIP_STD, ImageInput, PILImageResampling, SizeDict
from ...masking_utils import create_bidirectional_mask, create_causal_mask
from ...modeling_outputs import BaseModelOutputWithPastAndCrossAttentions, BaseModelOutputWithPooling
from ...modeling_utils import PreTrainedModel
from ...processing_utils import ProcessingKwargs, ProcessorMixin, Unpack
from ...tokenization_utils_base import PreTokenizedInput, TextInput
from ...utils import TransformersKwargs, auto_docstring, can_return_tuple, logging
from ...utils.deprecation import deprecate_kwarg
from ...utils.generic import merge_with_config_defaults
from ...utils.output_capturing import capture_outputs
from ..dinov2.modeling_dinov2 import Dinov2Attention
from ..donut.image_processing_donut import DonutImageProcessor, DonutImageProcessorKwargs
from ..pp_formulanet.modeling_pp_formulanet import (
    PPFormulaNetAttention,
    PPFormulaNetDecoderLayer,
    PPFormulaNetForConditionalGeneration,
    PPFormulaNetModel,
    PPFormulaNetPreTrainedModel,
    PPFormulaNetScaledWordEmbedding,
    PPFormulaNetTextModel,
)
from ..radio.configuration_radio import RadioConfig
from ..radio.modeling_radio import RadioLayerScale, RadioModel, RadioPatchEmbeddings, RadioPreTrainedModel


logger = logging.get_logger(__name__)


@auto_docstring(checkpoint="nvidia/NVIDIA-Nemotron-Parse-2.0")
@strict
class NemotronParseVisionConfig(RadioConfig):
    r"""
    mlp_ratio (`float`, *optional*, defaults to 4.0):
        Ratio of the hidden size of the MLP relative to `hidden_size`.
    use_swiglu_ffn (`bool`, *optional*, defaults to `False`):
        Whether to use a SwiGLU feed-forward network in the encoder layers instead of the standard MLP.
    layerscale_value (`float`, *optional*, defaults to 1.0):
        Initial value for the LayerScale parameters. C-RADIO has no LayerScale; the default of `1.0` makes the
        (inherited) LayerScale an identity operation.
    max_img_size (`int`, *optional*, defaults to 2048):
        Maximum supported image size (in pixels) used to size the position embedding table of the CPE patch generator.
    num_cls_tokens (`int`, *optional*, defaults to 4):
        Number of learned class (summary) tokens prepended to the patch sequence.
    num_registers (`int`, *optional*, defaults to 4):
        Number of learned register tokens prepended to the patch sequence.
    patch_dim (`int`, *optional*):
        Flattened size of one image patch. Derived from `num_channels` and `patch_size`.
    summary_idxs (`list[int]`, *optional*, defaults to `[0, 1, 2]`):
        Indices of the class tokens to gather and flatten into the summary token of the projector.
    decoder_hidden_size (`int`, *optional*, defaults to 1024):
        Hidden size of the text decoder, which the multimodal projector maps the vision features to.
    """

    model_type = "nemotron_parse_vision"
    base_config_key = "vision_config"

    # C-RADIO has no layerscale; 1.0 makes the (inherited) layerscale an identity op.
    layerscale_value: float = 1.0
    # C-RADIOv2-H: one cls token per teacher, padded with registers to 8 prefix tokens
    num_cls_tokens: int = 4
    num_registers: int = 4
    decoder_hidden_size: int = 1024
    hidden_dropout_prob = AttributeError()
    image_size = AttributeError()
    video_temporal_patch_size = AttributeError()
    video_patch_dim = AttributeError()
    norm_mean = AttributeError()
    norm_std = AttributeError()

    def __post_init__(self, **kwargs):
        # RADIO's version also derives the video and input conditioner fields this config drops
        self.patch_dim = self.num_channels * self.patch_size**2
        if self.summary_idxs is None:
            self.summary_idxs = [0, 1, 2]
        PreTrainedConfig.__post_init__(self, **kwargs)

    def validate_architecture(self):
        raise AttributeError("Not needed for NemotronParse")


@auto_docstring(checkpoint="nvidia/NVIDIA-Nemotron-Parse-2.0")
@strict
class NemotronParseTextConfig(PreTrainedConfig):
    r"""
    activation_dropout (`float`, *optional*, defaults to 0.0):
        The dropout ratio for activations inside the feed-forward layers.

    Example:

    ```python
    >>> from transformers import NemotronParseTextConfig, NemotronParseTextModel

    >>> configuration = NemotronParseTextConfig()
    >>> model = NemotronParseTextModel(configuration)
    >>> configuration = model.config
    ```"""

    model_type = "nemotron_parse_text"
    base_config_key = "text_config"

    vocab_size: int = 72256
    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_hidden_layers: int = 10
    num_attention_heads: int = 16
    hidden_act: str = "gelu"
    hidden_dropout: float | int = 0.1
    attention_dropout: float | int = 0.0
    activation_dropout: float | int = 0.0
    initializer_range: float = 0.02
    use_cache: bool = True
    pad_token_id: int | None = 1
    bos_token_id: int | None = 0
    eos_token_id: int | list[int] | None = 2
    is_encoder_decoder: bool = True


@auto_docstring(checkpoint="nvidia/NVIDIA-Nemotron-Parse-2.0")
@strict
class NemotronParseConfig(PreTrainedConfig):
    model_type = "nemotron_parse"
    sub_configs_defaults = {
        "text_config": NemotronParseTextConfig,
        "vision_config": NemotronParseVisionConfig,
    }

    text_config: dict | NemotronParseTextConfig | None = None
    vision_config: dict | NemotronParseVisionConfig | None = None
    decoder_start_token_id: int | None = 2
    is_encoder_decoder: bool = True
    tie_word_embeddings: bool = True

    def __post_init__(self, **kwargs):
        # BC: the released checkpoints store the sub-configs as `encoder`/`decoder`. Their encoder has an empty
        # `model_type` and forces eager attention, which would materialize 16 x 13k x 13k attention weights per
        # layer for a page. Their decoder is a standalone mBART decoder config: mBART names next to a stale
        # `num_hidden_layers` and a `hidden_size`, and `is_encoder_decoder: false`.
        if (decoder := kwargs.pop("decoder", None)) is not None:
            renamed = {
                "d_model": "hidden_size",
                "decoder_layers": "num_hidden_layers",
                "decoder_attention_heads": "num_attention_heads",
                "decoder_ffn_dim": "intermediate_size",
                "activation_function": "hidden_act",
                "init_std": "initializer_range",
                "dropout": "hidden_dropout",
            }
            dropped = {*renamed.values(), "is_encoder_decoder"}
            self.text_config = {renamed.get(k, k): v for k, v in decoder.items() if k not in dropped}
        if (encoder := kwargs.pop("encoder", None)) is not None:
            encoder = {k: v for k, v in encoder.items() if k not in ("model_type", "attn_implementation")}
            self.vision_config = {**encoder, "decoder_hidden_size": self.text_config["hidden_size"]}
        super().__post_init__(**kwargs)

    def validate_architecture(self):
        super().validate_architecture()
        if self.vision_config.decoder_hidden_size != self.text_config.hidden_size:
            raise ValueError(
                f"`vision_config.decoder_hidden_size` ({self.vision_config.decoder_hidden_size}) and "
                f"`text_config.hidden_size` ({self.text_config.hidden_size}) must be equal."
            )


class NemotronParseImageProcessorKwargs(DonutImageProcessorKwargs):
    pass


@auto_docstring
class NemotronParseImageProcessor(DonutImageProcessor):
    image_mean = OPENAI_CLIP_MEAN
    image_std = OPENAI_CLIP_STD
    size = {"height": 2048, "width": 1664}
    do_resize = False
    do_convert_rgb = True

    def __init__(self, **kwargs: Unpack[NemotronParseImageProcessorKwargs]):
        # BC: the released `preprocessor_config.json` files also store the size as a redundant `longest_edge`
        if isinstance(size := kwargs.get("size"), dict):
            kwargs["size"] = {key: value for key, value in size.items() if key != "longest_edge"}
        super().__init__(**kwargs)

    def thumbnail(
        self,
        image: "torch.Tensor",
        size: SizeDict,
        resample: "PILImageResampling | tvF.InterpolationMode | int | None" = None,
        **kwargs,
    ) -> "torch.Tensor":
        """Shrinks the image to fit into `size`, clamping the height first and then the width."""
        height, width = image.shape[-2:]
        aspect_ratio = width / height
        new_height, new_width = height, width

        if new_height > size.height:
            new_height, new_width = size.height, int(size.height * aspect_ratio)

        if new_width > size.width:
            new_height, new_width = int(size.width / aspect_ratio), size.width

        if (new_height, new_width) == (height, width):
            return image

        return self.resize(image, SizeDict(height=new_height, width=new_width), resample, **kwargs)

    def pad_image(self, image: "torch.Tensor", size: SizeDict, random_padding: bool = False) -> "torch.Tensor":
        """Centers the image on a white canvas of `size`."""
        delta_height, delta_width = size.height - image.shape[-2], size.width - image.shape[-1]
        pad_top, pad_left = delta_height // 2, delta_width // 2
        return tvF.pad(image, [pad_left, pad_top, delta_width - pad_left, delta_height - pad_top], fill=255)


@auto_docstring
class NemotronParseProcessor(ProcessorMixin):
    text_kwargs = {"add_special_tokens": False}

    def __init__(self, image_processor=None, tokenizer=None, chat_template=None):
        super().__init__(image_processor, tokenizer, chat_template=chat_template)

    @auto_docstring
    def __call__(
        self,
        images: ImageInput | None = None,
        text: TextInput | PreTokenizedInput | list[TextInput] | list[PreTokenizedInput] | None = None,
        **kwargs: Unpack[ProcessingKwargs],
    ) -> BatchFeature:
        r"""
        text (`str`, `list[str]`, *optional*):
            The task prompt(s), e.g. `"</s><s><predict_bbox><predict_classes><output_markdown><predict_no_text_in_pic>"`. They are tokenized
            into `decoder_input_ids`.
        """
        model_inputs = super().__call__(images=images, text=text, **kwargs)
        if text is not None:
            model_inputs["decoder_input_ids"] = model_inputs.pop("input_ids")
            model_inputs["decoder_attention_mask"] = model_inputs.pop("attention_mask")
        return model_inputs

    @property
    def model_input_names(self):
        return self.image_processor.model_input_names + ["decoder_input_ids", "decoder_attention_mask"]


@auto_docstring
class NemotronParsePreTrainedModel(PPFormulaNetPreTrainedModel):
    _no_split_modules = ["NemotronParseVisionModel", "NemotronParseDecoderLayer"]
    _keep_in_fp32_modules_strict = AttributeError()
    _supports_sdpa = True
    input_modalities = ("image", "text")

    def _init_weights(self, module):
        raise AttributeError("Not needed for NemotronParse")


class NemotronParseMultiModalProjector(nn.Module):
    def __init__(self, config: NemotronParseVisionConfig):
        super().__init__()
        self.patch_size = config.patch_size
        self.summary_idxs = config.summary_idxs
        self.num_summary_tokens = config.num_summary_tokens
        hidden_size = config.decoder_hidden_size
        self.conv1 = nn.Conv1d(config.hidden_size, hidden_size, kernel_size=1)
        self.layer_norm1 = nn.LayerNorm(hidden_size, eps=1e-6)
        self.conv2 = nn.Conv2d(hidden_size, hidden_size, kernel_size=(1, 4), stride=(1, 4), bias=False)
        self.layer_norm2 = nn.LayerNorm(hidden_size, eps=1e-6)
        self.sum_proj = nn.Linear(len(config.summary_idxs) * config.hidden_size, hidden_size)
        self.layer_norm3 = nn.LayerNorm(hidden_size, eps=1e-6)

    def forward(self, hidden_states: torch.Tensor, image_size: tuple[int, int]) -> torch.Tensor:
        summary = hidden_states[:, self.summary_idxs].flatten(1)
        features = hidden_states[:, self.num_summary_tokens :]
        grid = (image_size[0] // self.patch_size, image_size[1] // self.patch_size)

        features = self.layer_norm1(self.conv1(features.transpose(1, 2)).transpose(1, 2))
        features = self.conv2(features.transpose(1, 2).unflatten(2, grid))
        features = self.layer_norm2(features.flatten(2).transpose(1, 2))
        summary = self.layer_norm3(self.sum_proj(summary))

        return torch.cat([features, summary.unsqueeze(1)], dim=1)


class NemotronParseVisionPatchEmbeddings(RadioPatchEmbeddings):
    def __init__(self, config: NemotronParseVisionConfig):
        super().__init__(config)
        del self.video_patch_projection

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        # RADIO's dense image path
        patches = self.patch_projection(self._image_to_patches(pixel_values))
        input_dims = (pixel_values.shape[-2] // self.patch_size, pixel_values.shape[-1] // self.patch_size)
        patches = patches + self._interpolate_position_embedding(input_dims, patches.dtype)
        prefix = self.cls_register_token.unsqueeze(0).expand(patches.shape[0], -1, -1)
        return torch.cat([prefix, patches], dim=1)

    def embed_image(self):
        raise AttributeError("Not needed for NemotronParse")

    def embed_video(self):
        raise AttributeError("Not needed for NemotronParse")

    def _embed_dense_patches(self):
        raise AttributeError("Not needed for NemotronParse")

    def _embed_packed_patches(self):
        raise AttributeError("Not needed for NemotronParse")


class NemotronParseVisionLayerScale(RadioLayerScale):
    pass


class NemotronParseVisionAttention(Dinov2Attention):
    pass


class NemotronParseVisionPreTrainedModel(RadioPreTrainedModel):
    # RADIO's input conditioner is not used (the image processor normalizes), and its summary indices are in the config
    _keys_to_ignore_on_load_unexpected = [r"input_conditioner\.", r"summary_idxs"]

    def _init_weights(self, module):
        # RADIO's version also initializes the input conditioner and summary indices this model drops
        PreTrainedModel._init_weights(self, module)
        std = self.config.initializer_range
        if isinstance(module, NemotronParseVisionPatchEmbeddings):
            init.trunc_normal_(module.position_embedding, mean=0.0, std=std)
            init.trunc_normal_(module.cls_register_token, mean=0.0, std=std)
        elif isinstance(module, NemotronParseVisionLayerScale):
            init.constant_(module.lambda1, self.config.layerscale_value)


@auto_docstring
class NemotronParseVisionModel(RadioModel):
    def __init__(self, config: NemotronParseVisionConfig):
        super().__init__(config)
        del self.input_conditioner
        del self.summary_idxs
        self.multi_modal_projector = NemotronParseMultiModalProjector(config)

    def make_preprocessor_external(self):
        raise AttributeError("Not needed for NemotronParse")

    def _forward_packed(self):
        raise AttributeError("Not needed for NemotronParse")

    @can_return_tuple
    @auto_docstring
    def forward(self, pixel_values: torch.Tensor, **kwargs: Unpack[TransformersKwargs]) -> BaseModelOutputWithPooling:
        r"""
        pixel_values (`torch.Tensor` of shape `(batch_size, num_channels, height, width)`):
            The pixel values of the padded pages.
        """
        hidden_states = self.embeddings(pixel_values.to(self.dtype))
        encoder_outputs = self.encoder(hidden_states, **kwargs)

        image_features = self.multi_modal_projector(encoder_outputs.last_hidden_state, pixel_values.shape[-2:])

        return BaseModelOutputWithPooling(
            last_hidden_state=encoder_outputs.last_hidden_state,
            pooler_output=image_features,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
        )


# defined here so the decoder layer below can re-create its attention modules
class NemotronParseAttention(PPFormulaNetAttention):
    pass


class NemotronParseDecoderLayer(PPFormulaNetDecoderLayer):
    # re-creates the parts of the mBART layer that read the renamed config fields
    def __init__(self, config: NemotronParseTextConfig, layer_idx: int | None = None):
        super().__init__(config, layer_idx)
        self.embed_dim = config.hidden_size
        self.dropout = config.hidden_dropout

        self.self_attn = NemotronParseAttention(
            embed_dim=self.embed_dim,
            num_heads=config.num_attention_heads,
            dropout=config.attention_dropout,
            is_decoder=True,
            is_causal=True,
            config=config,
            layer_idx=layer_idx,
        )
        self.activation_fn = ACT2FN[config.hidden_act]
        self.encoder_attn = NemotronParseAttention(
            self.embed_dim,
            config.num_attention_heads,
            dropout=config.attention_dropout,
            is_decoder=True,
            config=config,
            layer_idx=layer_idx,
        )
        self.fc1 = nn.Linear(self.embed_dim, config.intermediate_size)
        self.fc2 = nn.Linear(config.intermediate_size, self.embed_dim)


# defined here so the text model below can re-create its embedding
class NemotronParseScaledWordEmbedding(PPFormulaNetScaledWordEmbedding):
    pass


@auto_docstring
class NemotronParseTextModel(PPFormulaNetTextModel):
    """MBart decoder without position embeddings."""

    # re-creates the parts of the mBART decoder that read the renamed config fields
    def __init__(self, config: NemotronParseTextConfig):
        super().__init__(config)
        del self.layerdrop
        del self.max_target_positions
        del self.embed_positions

        self.dropout = config.hidden_dropout
        embed_scale = math.sqrt(config.hidden_size)
        self.embed_tokens = NemotronParseScaledWordEmbedding(
            config.vocab_size, config.hidden_size, self.padding_idx, embed_scale=embed_scale
        )
        self.layers = nn.ModuleList(
            [NemotronParseDecoderLayer(config, layer_idx=i) for i in range(config.num_hidden_layers)]
        )
        self.layernorm_embedding = nn.LayerNorm(config.hidden_size)
        self.layer_norm = nn.LayerNorm(config.hidden_size)

    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        encoder_hidden_states: torch.Tensor | None = None,
        encoder_attention_mask: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPastAndCrossAttentions:
        r"""
        encoder_hidden_states (`torch.Tensor` of shape `(batch_size, encoder_sequence_length, hidden_size)`, *optional*):
            Sequence of hidden-states at the output of the vision encoder, used in the cross-attention of the decoder.
        encoder_attention_mask (`torch.LongTensor` of shape `(batch_size, encoder_sequence_length)`, *optional*):
            Mask to avoid performing cross-attention on padding tokens of the encoder outputs.
        """
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and cache is None:
            cache = EncoderDecoderCache(DynamicCache(config=self.config), DynamicCache(config=self.config))

        causal_mask = create_causal_mask(
            config=self.config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache=cache.self_attention_cache if cache is not None else None,
        )
        encoder_attention_mask = create_bidirectional_mask(
            config=self.config,
            inputs_embeds=inputs_embeds,
            attention_mask=encoder_attention_mask,
            encoder_hidden_states=encoder_hidden_states,
        )

        hidden_states = self.layernorm_embedding(inputs_embeds)
        hidden_states = nn.functional.dropout(hidden_states, p=self.dropout, training=self.training)

        for decoder_layer in self.layers:
            hidden_states = decoder_layer(
                hidden_states,
                causal_mask,
                encoder_hidden_states,  # as a positional argument for gradient checkpointing
                encoder_attention_mask=encoder_attention_mask,
                cache=cache,
                use_cache=use_cache,
                **kwargs,
            )

        hidden_states = self.layer_norm(hidden_states)

        return BaseModelOutputWithPastAndCrossAttentions(
            last_hidden_state=hidden_states,
            cache=cache,
        )


def shift_tokens_right(input_ids: torch.Tensor | None, pad_token_id: int):
    """
    Shift input ids one token to the right and move the last non-pad token to the front, as mBART does with its
    language id.
    """
    if input_ids is None:
        raise ValueError(
            "NemotronParse needs `decoder_input_ids`: the task prompt from the processor, or for training the labels "
            "shifted right by one."
        )
    prev_output_tokens = input_ids.clone()

    if pad_token_id is None:
        raise ValueError("self.model.config.pad_token_id has to be defined.")
    # replace possible -100 values in labels by `pad_token_id`
    prev_output_tokens.masked_fill_(prev_output_tokens == -100, pad_token_id)

    index_of_eos = (prev_output_tokens.ne(pad_token_id).sum(dim=1) - 1).unsqueeze(-1)
    decoder_start_tokens = prev_output_tokens.gather(1, index_of_eos).squeeze()
    prev_output_tokens[:, 1:] = prev_output_tokens[:, :-1].clone()
    prev_output_tokens[:, 0] = decoder_start_tokens

    return prev_output_tokens


@auto_docstring
class NemotronParseModel(PPFormulaNetModel):
    def get_input_embeddings(self):
        return self.decoder.embed_tokens

    def set_input_embeddings(self, value):
        self.decoder.embed_tokens = value


@auto_docstring
class NemotronParseForConditionalGeneration(PPFormulaNetForConditionalGeneration):
    _tied_weights_keys = {"lm_head.weight": "model.decoder.embed_tokens.weight"}
    # the decoder has no TP plan, so its embedding is never sharded and neither may the tied head be
    _tp_plan = AttributeError()

    def forward(**super_kwargs):
        r"""
        Example:

        ```python
        >>> from transformers import AutoProcessor, NemotronParseForConditionalGeneration
        >>> from transformers.image_utils import load_image

        >>> model = NemotronParseForConditionalGeneration.from_pretrained("nvidia/NVIDIA-Nemotron-Parse-2.0", device_map="auto")
        >>> processor = AutoProcessor.from_pretrained("nvidia/NVIDIA-Nemotron-Parse-2.0")

        >>> image = load_image("https://huggingface.co/datasets/hf-internal-testing/transformers-synthetic-assets/resolve/main/images/paddle_doc_test.jpg")
        >>> prompt = "</s><s><predict_bbox><predict_classes><output_markdown><predict_no_text_in_pic>"
        >>> inputs = processor(images=image, text=prompt, return_tensors="pt").to(model.device)
        >>> generated_ids = model.generate(**inputs, max_new_tokens=32)
        >>> processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        '<x_0.3018><y_0.2719># SCANNED DOCUMENT<x_0.6426><y_0.2953><class_Title>\n\n<x_0.3008><y_0.318>Bill To: Example Customer<x_0.5146><y_0.3328><class_Text>\n\n<x_0.3018><y_0.3406>In'
        ```"""
        return super().forward(**super_kwargs)


__all__ = [
    "NemotronParseConfig",
    "NemotronParseTextConfig",
    "NemotronParseVisionConfig",
    "NemotronParseImageProcessor",
    "NemotronParseProcessor",
    "NemotronParsePreTrainedModel",
    "NemotronParseTextModel",
    "NemotronParseVisionPreTrainedModel",
    "NemotronParseVisionModel",
    "NemotronParseModel",
    "NemotronParseForConditionalGeneration",
]
