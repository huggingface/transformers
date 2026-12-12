# Copyright 2026 ByteDance Ltd. and The HuggingFace Inc. team. All rights reserved.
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
"""PyTorch BAGEL model (image understanding)."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub.dataclasses import strict

from ... import initialization as init
from ...cache_utils import Cache
from ...configuration_utils import PreTrainedConfig
from ...generation import GenerationMixin
from ...image_processing_backends import PilBackend, TorchvisionBackend
from ...image_utils import SizeDict
from ...masking_utils import create_causal_mask
from ...modeling_outputs import (
    BaseModelOutputWithPooling,
    MultimodalBaseModelOutputWithPast,
    MultimodalCausalLMOutputWithPast,
)
from ...modeling_utils import PreTrainedModel, slice_logits_to_keep
from ...processing_utils import MultiModalData, ProcessorMixin, Unpack
from ...utils import TransformersKwargs, auto_docstring, can_return_tuple, logging
from ...utils.deprecation import deprecate_kwarg
from ...utils.generic import merge_with_config_defaults
from ...utils.output_capturing import capture_outputs
from ...vision_utils import get_vision_attention_seqlens, get_vision_position_ids
from ..cosmos3_edge.image_processing_cosmos3_edge import Cosmos3EdgeImageProcessor, Cosmos3EdgeImageProcessorKwargs
from ..cosmos3_edge.image_processing_pil_cosmos3_edge import Cosmos3EdgeImageProcessorPil
from ..cosmos3_edge.modeling_cosmos3_edge import Cosmos3EdgeVisionAttention, Cosmos3EdgeVisionEncoderLayer
from ..hunyuan_vl.modeling_hunyuan_vl import HunYuanVLForConditionalGeneration
from ..llava.modeling_llava import LlavaModel, LlavaMultiModalProjector, LlavaPreTrainedModel
from ..qwen2.configuration_qwen2 import Qwen2Config
from ..qwen2.modeling_qwen2 import Qwen2DecoderLayer, Qwen2Model, Qwen2RMSNorm
from ..qwen3.modeling_qwen3 import Qwen3Attention
from ..siglip.configuration_siglip import SiglipVisionConfig
from ..siglip2.modeling_siglip2 import Siglip2VisionEmbeddings


logger = logging.get_logger(__name__)


@auto_docstring(checkpoint="ByteDance-Seed/BAGEL-7B-MoT")
@strict
class BagelVisionConfig(SiglipVisionConfig):
    r"""
    Example:

    ```python
    >>> from transformers import BagelVisionConfig, BagelVisionModel

    >>> configuration = BagelVisionConfig()
    >>> model = BagelVisionModel(configuration)
    ```
    """

    model_type = "bagel_vision"
    base_config_key = "vision_config"

    hidden_size: int = 1152
    intermediate_size: int = 4304
    num_hidden_layers: int = 27
    num_attention_heads: int = 16
    image_size: int | list[int] | tuple[int, int] = 980
    patch_size: int | list[int] | tuple[int, int] = 14
    vision_use_head = AttributeError()

    @property
    def num_patches(self) -> int:
        return (self.image_size // self.patch_size) ** 2


@auto_docstring(checkpoint="ByteDance-Seed/BAGEL-7B-MoT")
@strict
class BagelTextConfig(Qwen2Config):
    r"""
    Example:

    ```python
    >>> from transformers import BagelTextConfig, BagelTextModel

    >>> configuration = BagelTextConfig()
    >>> model = BagelTextModel(configuration)
    ```
    """

    model_type = "bagel_text"
    base_config_key = "text_config"
    default_theta = 1_000_000.0

    vocab_size: int = 152064
    hidden_size: int = 3584
    intermediate_size: int = 18944
    num_hidden_layers: int = 28
    num_attention_heads: int = 28
    num_key_value_heads: int | None = 4
    bos_token_id: int | None = 151643
    eos_token_id: int | list[int] | None = 151645


@auto_docstring(checkpoint="ByteDance-Seed/BAGEL-7B-MoT")
@strict
class BagelConfig(PreTrainedConfig):
    r"""
    vision_feature_layer (`int`, *optional*, defaults to -2):
        The vision layer whose output, after `post_layernorm`, feeds the projector. The layers after it are not built.

    Example:

    ```python
    >>> from transformers import BagelConfig, BagelForConditionalGeneration

    >>> configuration = BagelConfig()
    >>> model = BagelForConditionalGeneration(configuration)
    ```
    """

    model_type = "bagel"
    sub_configs_defaults = {
        "vision_config": BagelVisionConfig,
        "text_config": BagelTextConfig,
    }

    text_config: BagelTextConfig | dict | None = None
    vision_config: BagelVisionConfig | dict | None = None
    vision_feature_layer: int = -2
    projector_hidden_act: str = "gelu_pytorch_tanh"
    multimodal_projector_bias: bool = True
    image_token_id: int = 151655
    vision_start_token_id: int = 151652
    vision_end_token_id: int = 151653
    tie_word_embeddings: bool = False

    def __post_init__(self, **kwargs):
        # Field names of the original BAGEL `config.json`
        self.text_config = kwargs.pop("llm_config", self.text_config)
        self.vision_config = kwargs.pop("vit_config", self.vision_config)
        self.projector_hidden_act = kwargs.pop("connector_act", self.projector_hidden_act)
        super().__post_init__(**kwargs)

        # The checkpoint has no weights after `vision_feature_layer`, so those layers are not built (as in Molmo2)
        self.vision_feature_layer %= self.vision_config.num_hidden_layers
        self.vision_config.num_hidden_layers = self.vision_feature_layer + 1


class BagelVisionEmbeddings(Siglip2VisionEmbeddings):
    def resize_positional_embeddings(self):
        raise AttributeError("Not needed for BAGEL")

    def forward(self, pixel_values: torch.Tensor, position_ids: torch.LongTensor) -> torch.Tensor:
        patch_embeds = self.patch_embedding(pixel_values.to(dtype=self.patch_embedding.weight.dtype))
        # Each patch reads the table at its own (row, column), without interpolation
        flat_position_ids = position_ids[:, 0] * self.position_embedding_size + position_ids[:, 1]
        return patch_embeds + self.position_embedding(flat_position_ids)


class BagelVisionAttention(Cosmos3EdgeVisionAttention):
    pass


class BagelVisionEncoderLayer(Cosmos3EdgeVisionEncoderLayer):
    pass


class BagelMultiModalProjector(LlavaMultiModalProjector):
    pass


class BagelVisionPositionEmbedding(nn.Module):
    """
    Fixed 2D sin-cos embedding of the `(row, column)` patch positions, added to the projected image features. Same as
    `MiniCPMV2_5PositionEmbedding` (#50929): the axial rope frequencies, laid out as [sin_col | cos_col | sin_row | cos_row].
    """

    def __init__(self, config: BagelConfig):
        super().__init__()
        self.embed_dim = config.text_config.hidden_size
        self.theta = 10000.0
        self.inv_freq = nn.Buffer(self.compute_inv_freq(self.embed_dim, self.theta), persistent=False)

    @staticmethod
    def compute_inv_freq(embed_dim: int, theta: float) -> torch.Tensor:
        spatial_dim = embed_dim // 2
        return 1.0 / (theta ** (torch.arange(0, spatial_dim, 2, dtype=torch.float) / spatial_dim))

    def forward(self, patch_position_ids: torch.Tensor) -> torch.Tensor:
        # (..., 2, embed_dim // 4): the same frequencies for rows (index 0) and columns (index 1)
        freqs = patch_position_ids[..., None].float() * self.inv_freq
        cos, sin = freqs.cos(), freqs.sin()
        return torch.cat([sin[..., 1, :], cos[..., 1, :], sin[..., 0, :], cos[..., 0, :]], dim=-1)


class BagelTextRMSNorm(Qwen2RMSNorm):
    pass


class BagelTextAttention(Qwen3Attention):
    def __init__(self, config: BagelTextConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=False)


class BagelTextDecoderLayer(Qwen2DecoderLayer):
    pass


@auto_docstring
class BagelPreTrainedModel(LlavaPreTrainedModel):
    _no_split_modules = ["BagelTextDecoderLayer", "BagelVisionEncoderLayer"]
    _can_compile_fullgraph = False  # packed images are split per image in Python
    _can_record_outputs = {
        "hidden_states": BagelTextDecoderLayer,
        "attentions": BagelTextAttention,
    }
    # Image-generation weights (MoT `*_moe_gen` copies, timestep/latent projections, FLUX VAE) are not loaded, and
    # the sin-cos table of the image positions is computed instead
    _keys_to_ignore_on_load_unexpected = [
        r"(?:^|\.)[a-z_]+_moe_gen\.",
        r"^(?:time_embedder|vae2llm|llm2vae|latent_pos_embed|vit_pos_embed)\.",
        r"^(?:encoder|decoder)\.",
    ]

    def _init_weights(self, module):
        PreTrainedModel._init_weights(self, module)
        if isinstance(module, BagelVisionPositionEmbedding):
            init.copy_(module.inv_freq, module.compute_inv_freq(module.embed_dim, module.theta))


@auto_docstring(custom_intro="The BAGEL language model, a Qwen2 decoder with query and key normalization.")
class BagelTextModel(Qwen2Model, BagelPreTrainedModel):
    config: BagelTextConfig
    input_modalities = ("text",)


@auto_docstring(custom_intro="The BAGEL vision encoder, a SigLIP encoder that reads packed images of any size.")
class BagelVisionModel(BagelPreTrainedModel):
    config: BagelVisionConfig
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    _can_record_outputs = {"hidden_states": BagelVisionEncoderLayer, "attentions": BagelVisionAttention}

    def __init__(self, config: BagelVisionConfig):
        super().__init__(config)
        self.embeddings = BagelVisionEmbeddings(config)
        self.layers = nn.ModuleList([BagelVisionEncoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.post_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs(tie_last_hidden_states=False)
    @auto_docstring
    def forward(
        self, pixel_values: torch.Tensor, grid_thw: torch.LongTensor, **kwargs: Unpack[TransformersKwargs]
    ) -> BaseModelOutputWithPooling:
        r"""
        grid_thw (`torch.LongTensor` of shape `(num_images, 3)`):
            The temporal, height, and width patch-grid dimensions of every packed image.
        """
        position_ids = get_vision_position_ids(grid_thw, spatial_merge_size=1, kwargs=kwargs)
        hidden_states = self.embeddings(pixel_values, position_ids)
        cu_seqlens, max_seqlen = get_vision_attention_seqlens(grid_thw, self.config, kwargs=kwargs)
        for encoder_layer in self.layers:
            hidden_states = encoder_layer(hidden_states, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen, **kwargs)
        hidden_states = self.post_layernorm(hidden_states)
        return BaseModelOutputWithPooling(last_hidden_state=hidden_states, pooler_output=hidden_states)


def get_block_sequence_ids_for_mask(mm_token_type_ids: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Number every image block (the image tokens with the `<|vision_start|>` before and the `<|vision_end|>` after
    them) from 0, and mark text with -1. Tokens of one block attend to each other in both directions."""
    is_image = mm_token_type_ids.to(device) == 1
    is_vision_start = F.pad(is_image[:, 1:] & ~is_image[:, :-1], (0, 1))
    is_vision_end = F.pad(is_image[:, :-1] & ~is_image[:, 1:], (1, 0))
    in_block = is_vision_start | is_image | is_vision_end
    return torch.where(in_block, is_vision_start.cumsum(-1) - 1, -1)


@auto_docstring(
    custom_intro="The BAGEL model: a SigLIP vision encoder, a projector and a Qwen2 language model, without a head."
)
class BagelModel(LlavaModel):
    def __init__(self, config: BagelConfig):
        super().__init__(config)
        self.vision_position_embedding = BagelVisionPositionEmbedding(config)
        self.rope_deltas = None  # offset from the cache length to the next position, set from the prompt

    @can_return_tuple
    @auto_docstring(custom_intro="Encodes the images and projects them into the language model's embedding space.")
    def get_image_features(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.LongTensor,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        # The (row, column) of every patch, read by both the vision embeddings and the position embedding below
        position_ids = get_vision_position_ids(image_grid_thw, spatial_merge_size=1)
        image_outputs = self.vision_tower(
            pixel_values, grid_thw=image_grid_thw, position_ids=position_ids, return_dict=True, **kwargs
        )
        image_features = self.multi_modal_projector(image_outputs.last_hidden_state)
        position_embeds = self.vision_position_embedding(position_ids)
        image_features = image_features + position_embeds.to(image_features.device, image_features.dtype)
        image_outputs.pooler_output = torch.split(image_features, image_grid_thw.prod(-1).tolist())
        return image_outputs

    def get_position_ids(
        self, mm_token_type_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> tuple[torch.LongTensor, torch.LongTensor]:
        """
        Every token of an image block shares the position of its `<|vision_start|>`, and left padding gets position 0.
        Also returns `rope_deltas`, the offset from the cache length to the position of the next token, as in Qwen2-VL.
        """
        is_image = mm_token_type_ids == 1
        is_vision_end = F.pad(is_image[:, :-1] & ~is_image[:, 1:], (1, 0))
        steps = (~is_image & ~is_vision_end).long()
        num_tokens = mm_token_type_ids.shape[-1]
        if attention_mask is not None:
            steps = steps * attention_mask.long()
            num_tokens = attention_mask.sum(-1, keepdim=True)
        position_ids = (steps.cumsum(-1) - 1).clamp(min=0)
        rope_deltas = position_ids.max(-1, keepdim=True).values + 1 - num_tokens
        return position_ids, rope_deltas

    @can_return_tuple
    @auto_docstring
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        mm_token_type_ids: torch.IntTensor | None = None,
        mm_encoder_outputs: dict[str, BaseModelOutputWithPooling] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | MultimodalBaseModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if pixel_values is not None and mm_encoder_outputs is not None:
            raise ValueError("You cannot specify both pixel_values and mm_encoder_outputs at the same time")

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        mm_encoder_outputs = mm_encoder_outputs if mm_encoder_outputs is not None else {}
        if mm_encoder_outputs.get("image") is None and pixel_values is not None:
            mm_encoder_outputs["image"] = self.get_image_features(
                pixel_values=pixel_values, image_grid_thw=image_grid_thw, return_dict=True, **kwargs
            )

        if mm_encoder_outputs.get("image") is not None:
            if mm_token_type_ids is None:
                raise ValueError(
                    "`mm_token_type_ids` is required with images, to find the image blocks. It is returned by the "
                    "processor alongside `input_ids`."
                )
            image_features = torch.cat(mm_encoder_outputs["image"].pooler_output, dim=0)
            image_features = image_features.to(inputs_embeds.device, inputs_embeds.dtype)
            special_image_mask = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_features
            )
            inputs_embeds = inputs_embeds.masked_scatter(special_image_mask, image_features)

        if position_ids is None:
            past_seen_tokens = cache.get_seq_length() if cache is not None else 0
            if past_seen_tokens == 0 and mm_token_type_ids is not None:
                position_ids, self.rope_deltas = self.get_position_ids(mm_token_type_ids, attention_mask)
            elif past_seen_tokens > 0 and self.rope_deltas is not None:
                position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
                position_ids = position_ids + self.rope_deltas

        block_sequence_ids = None
        if mm_token_type_ids is not None:
            block_sequence_ids = get_block_sequence_ids_for_mask(mm_token_type_ids, inputs_embeds.device)

        if not isinstance(attention_mask, dict):
            # Wrapped in a dict so the language model uses it as is: it would rebuild a tensor mask from
            # `position_ids`, where the image tokens sharing one position look like packed sequences
            attention_mask = {
                "full_attention": create_causal_mask(
                    config=self.config.text_config,
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    cache=cache,
                    block_sequence_ids=block_sequence_ids,
                )
            }

        outputs = self.language_model(
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )

        return MultimodalBaseModelOutputWithPast(**outputs, image_outputs=mm_encoder_outputs.get("image"))


@auto_docstring(custom_intro="The BAGEL model with a language-modeling head, for answering questions about images.")
class BagelForConditionalGeneration(HunYuanVLForConditionalGeneration):
    _tied_weights_keys = {}

    @can_return_tuple
    @auto_docstring
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        mm_token_type_ids: torch.IntTensor | None = None,
        mm_encoder_outputs: dict[str, BaseModelOutputWithPooling] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | MultimodalCausalLMOutputWithPast:
        r"""
        Example:

        ```python
        >>> from transformers import AutoProcessor, BagelForConditionalGeneration

        >>> model = BagelForConditionalGeneration.from_pretrained("ByteDance-Seed/BAGEL-7B-MoT", device_map="auto")
        >>> processor = AutoProcessor.from_pretrained("ByteDance-Seed/BAGEL-7B-MoT")

        >>> messages = [
        ...     {
        ...         "role": "user",
        ...         "content": [
        ...             {"type": "image", "url": "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/pipeline-cat-chonk.jpeg"},
        ...             {"type": "text", "text": "Describe this image."},
        ...         ],
        ...     }
        ... ]
        >>> inputs = processor.apply_chat_template(
        ...     messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        ... ).to(model.device)
        >>> output_ids = model.generate(**inputs, max_new_tokens=64)
        >>> processor.decode(output_ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        ```
        """
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )

        hidden_states = slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep)
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.vocab_size, **kwargs)

        return MultimodalCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
        )

    def _prepare_position_ids_for_generation(self, inputs_tensor, model_kwargs):
        # Image blocks share one position, so the prompt positions come from `mm_token_type_ids`. Continuing from a
        # cache, they are the attention-mask positions shifted by `rope_deltas`, as in Qwen2-VL
        text_positions = GenerationMixin._prepare_position_ids_for_generation(self, inputs_tensor, model_kwargs)
        past_length = cache.get_seq_length() if (cache := model_kwargs.get("cache")) is not None else 0
        if past_length != 0 and self.model.rope_deltas is not None:
            return text_positions + self.model.rope_deltas

        if (mm_token_type_ids := model_kwargs.get("mm_token_type_ids")) is not None:
            position_ids, self.model.rope_deltas = self.model.get_position_ids(
                mm_token_type_ids, model_kwargs.get("attention_mask")
            )
            return position_ids

        self.model.rope_deltas = None
        return text_positions

    @staticmethod
    def create_masks_for_generate(
        config: PreTrainedConfig,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None,
        cache: Cache | None,
        position_ids: torch.Tensor | None = None,
        mm_token_type_ids: torch.Tensor | None = None,
        **kwargs,
    ) -> dict:
        # Built without `position_ids`, where the image tokens sharing one position look like packed sequences
        block_sequence_ids = None
        if mm_token_type_ids is not None:
            block_sequence_ids = get_block_sequence_ids_for_mask(mm_token_type_ids, inputs_embeds.device)
        causal_mask = create_causal_mask(
            config=config.get_text_config(),
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache=cache,
            block_sequence_ids=block_sequence_ids,
        )
        return {"full_attention": causal_mask}

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def prepare_inputs_for_generation(self, input_ids, use_cache=True, is_first_iteration=False, **kwargs):
        model_inputs = super().prepare_inputs_for_generation(
            input_ids, use_cache=use_cache, is_first_iteration=is_first_iteration, **kwargs
        )
        # The image blocks need `mm_token_type_ids` from the start of the sequence; decoding steps are only causal
        if is_first_iteration or not use_cache:
            model_inputs["mm_token_type_ids"] = kwargs.get("mm_token_type_ids")
        else:
            model_inputs["mm_token_type_ids"] = None
        return model_inputs


class BagelImageProcessorKwargs(Cosmos3EdgeImageProcessorKwargs, total=False):
    """
    patch_size (`int`, *optional*, defaults to 14):
        The patch size of the vision encoder.
    temporal_patch_size (`int`, *optional*, defaults to 1):
        Unused, BAGEL encodes single images.
    merge_size (`int`, *optional*, defaults to 1):
        Unused, BAGEL does not merge patches.
    """


def scale_and_round(height: int, width: int, scale: float, factor: int) -> tuple[int, int]:
    """Scales both sides and rounds each to a multiple of `factor`, at least `factor`."""
    height = max(factor, int(round(round(height * scale) / factor) * factor))
    width = max(factor, int(round(round(width * scale) / factor) * factor))
    return height, width


def smart_resize(
    height: int,
    width: int,
    factor: int = 14,
    min_size: int = 224,
    max_size: int = 980,
    max_pixels: int = 14 * 14 * 9 * 1024,
) -> tuple[int, int]:
    """Port of BAGEL's `MaxLongEdgeMinShortEdgeResize`; returns `(height, width)`."""
    scale = min(max_size / max(height, width), 1.0)
    scale = max(scale, min_size / min(height, width))
    height, width = scale_and_round(height, width, scale, factor)
    if height * width > max_pixels:
        height, width = scale_and_round(height, width, max_pixels / (height * width), factor)
    if max(height, width) > max_size:
        height, width = scale_and_round(height, width, max_size / max(height, width), factor)
    return height, width


class BagelImageProcessor(Cosmos3EdgeImageProcessor):
    size = {"shortest_edge": 224, "longest_edge": 980}
    patch_size = 14
    merge_size = 1
    valid_kwargs = BagelImageProcessorKwargs

    def resize(self, images, size, resample, factor, **kwargs):
        height, width = smart_resize(*images.shape[-2:], factor, size.shortest_edge, size.longest_edge)
        return TorchvisionBackend.resize(self, images, SizeDict(height=height, width=width), resample)

    def get_number_of_image_patches(self, height: int, width: int, images_kwargs: dict | None = None) -> int:
        images_kwargs = self._merge_and_standardize_kwargs(**(images_kwargs or {}))
        size, patch_size = images_kwargs["size"], images_kwargs["patch_size"]
        height, width = smart_resize(height, width, patch_size, size.shortest_edge, size.longest_edge)
        return (height // patch_size) * (width // patch_size)


class BagelImageProcessorPil(Cosmos3EdgeImageProcessorPil):
    size = {"shortest_edge": 224, "longest_edge": 980}
    patch_size = 14
    merge_size = 1
    valid_kwargs = BagelImageProcessorKwargs

    def resize(self, image, size, resample, factor, **kwargs):
        height, width = smart_resize(*image.shape[-2:], factor, size.shortest_edge, size.longest_edge)
        return PilBackend.resize(self, image, SizeDict(height=height, width=width), resample)

    def get_number_of_image_patches(self, height: int, width: int, images_kwargs: dict | None = None) -> int:
        images_kwargs = self._merge_and_standardize_kwargs(**(images_kwargs or {}))
        size, patch_size = images_kwargs["size"], images_kwargs["patch_size"]
        height, width = smart_resize(height, width, patch_size, size.shortest_edge, size.longest_edge)
        return (height // patch_size) * (width // patch_size)


@auto_docstring
class BagelProcessor(ProcessorMixin):
    return_mm_token_type_ids = True

    def __init__(self, image_processor=None, tokenizer=None, chat_template=None, **kwargs):
        self.image_token = "<|image_pad|>"
        self.image_token_id = tokenizer.convert_tokens_to_ids(self.image_token)
        super().__init__(image_processor, tokenizer, chat_template=chat_template)

    def replace_image_token(self, image_inputs: dict, image_idx: int, **kwargs) -> str:
        return self.image_token * int(image_inputs["image_grid_thw"][image_idx].prod())

    def _get_num_multimodal_tokens(self, image_sizes=None, **kwargs):
        """Number of image placeholder tokens for each `(height, width)` in `image_sizes`, used by vLLM."""
        if image_sizes is None:
            return MultiModalData()
        images_kwargs = self._merge_kwargs(**kwargs)["images_kwargs"]
        # One token per patch: BAGEL does not merge patches
        num_tokens = [self.image_processor.get_number_of_image_patches(*size, images_kwargs) for size in image_sizes]
        return MultiModalData(num_image_tokens=num_tokens, num_image_patches=num_tokens)

    @property
    def model_input_names(self):
        return super().model_input_names + ["mm_token_type_ids"]


__all__ = [
    "BagelConfig",
    "BagelImageProcessor",
    "BagelImageProcessorPil",
    "BagelProcessor",
    "BagelTextConfig",
    "BagelVisionConfig",
    "BagelForConditionalGeneration",
    "BagelModel",
    "BagelPreTrainedModel",
    "BagelTextModel",
    "BagelVisionModel",
]
