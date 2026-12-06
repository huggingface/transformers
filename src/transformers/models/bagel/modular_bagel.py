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
from huggingface_hub.dataclasses import strict

from ... import initialization as init
from ...activations import ACT2FN
from ...cache_utils import Cache
from ...configuration_utils import PreTrainedConfig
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
from ...utils import (
    TransformersKwargs,
    auto_docstring,
    can_return_tuple,
    logging,
    torch_compilable_check,
)
from ...utils.deprecation import deprecate_kwarg
from ..cosmos3_edge.image_processing_cosmos3_edge import Cosmos3EdgeImageProcessor, Cosmos3EdgeImageProcessorKwargs
from ..cosmos3_edge.image_processing_pil_cosmos3_edge import Cosmos3EdgeImageProcessorPil
from ..cosmos3_edge.modeling_cosmos3_edge import (
    Cosmos3EdgeEncoder,
    Cosmos3EdgeVisionAttention,
    Cosmos3EdgeVisionEncoderLayer,
    Cosmos3EdgeVisionModel,
)
from ..llava.modeling_llava import LlavaForConditionalGeneration, LlavaModel, LlavaPreTrainedModel
from ..qwen2.configuration_qwen2 import Qwen2Config
from ..qwen2.modeling_qwen2 import Qwen2DecoderLayer, Qwen2Model, Qwen2RMSNorm
from ..qwen3.modeling_qwen3 import Qwen3Attention
from ..siglip.configuration_siglip import SiglipVisionConfig


logger = logging.get_logger(__name__)


# Image-generation weights (MoT `*_moe_gen` copies, timestep/latent projections, FLUX VAE) are not loaded.
_BAGEL_GENERATION_KEYS = [
    r"(?:^|\.)[a-z_]+_moe_gen\.",
    r"^(?:time_embedder|vae2llm|llm2vae|latent_pos_embed)\.",
    r"^(?:encoder|decoder)\.",
]


@auto_docstring(checkpoint="ByteDance-Seed/BAGEL-7B-MoT")
@strict
class BagelVisionConfig(SiglipVisionConfig):
    r"""
    vision_feature_layer (`int`, *optional*, defaults to -2):
        Negative index of the last encoder layer that is built; its output, after `post_layernorm`, feeds the projector.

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
    vision_feature_layer: int = -2
    vision_use_head = AttributeError()

    @property
    def num_patches_per_side(self) -> int:
        return self.image_size // self.patch_size

    @property
    def num_used_layers(self) -> int:
        return self.num_hidden_layers + self.vision_feature_layer + 1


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
    projector_hidden_act (`str`, *optional*, defaults to `"gelu_pytorch_tanh"`):
        The activation function of the MLP that maps image features into the language model.
    image_token_id (`int`, *optional*, defaults to 151655):
        The placeholder token that is replaced by one image feature.
    vision_start_token_id (`int`, *optional*, defaults to 151652):
        The token that opens an image block.
    vision_end_token_id (`int`, *optional*, defaults to 151653):
        The token that closes an image block.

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
    projector_hidden_act: str = "gelu_pytorch_tanh"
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


def get_vision_position_ids(image_grid_thw: torch.LongTensor, num_patches_per_side: int) -> torch.LongTensor:
    """Flattened `row * num_patches_per_side + column` index of every packed patch, image after image."""
    position_ids = []
    for _, height, width in image_grid_thw.tolist():
        rows = torch.arange(height, device=image_grid_thw.device)[:, None]
        columns = torch.arange(width, device=image_grid_thw.device)[None, :]
        position_ids.append((rows * num_patches_per_side + columns).flatten())
    return torch.cat(position_ids)


class BagelVisionEmbeddings(nn.Module):
    def __init__(self, config: BagelVisionConfig):
        super().__init__()
        self.num_patches_per_side = config.num_patches_per_side
        self.patch_embedding = nn.Linear(config.num_channels * config.patch_size**2, config.hidden_size)
        self.position_embedding = nn.Embedding(self.num_patches_per_side**2, config.hidden_size)

    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.LongTensor) -> torch.Tensor:
        patch_embeds = self.patch_embedding(pixel_values.to(dtype=self.patch_embedding.weight.dtype))
        return patch_embeds + self.position_embedding(get_vision_position_ids(grid_thw, self.num_patches_per_side))


class BagelVisionAttention(Cosmos3EdgeVisionAttention):
    pass


class BagelVisionEncoderLayer(Cosmos3EdgeVisionEncoderLayer):
    pass


class BagelVisionEncoder(Cosmos3EdgeEncoder):
    def __init__(self, config: BagelVisionConfig):
        super().__init__(config)
        self.layers = nn.ModuleList([BagelVisionEncoderLayer(config) for _ in range(config.num_used_layers)])


def get_2d_sincos_position_embedding(hidden_size: int, grid_size: int) -> torch.Tensor:
    """Fixed 2D sin-cos table of shape `(grid_size**2, hidden_size)`: `[sin, cos]` of the column, then of the row."""
    frequencies = 1.0 / 10000 ** (torch.arange(hidden_size // 4, dtype=torch.float64) / (hidden_size / 4))
    coordinates = torch.arange(grid_size, dtype=torch.float64)
    rows = coordinates[:, None].expand(grid_size, grid_size).flatten()
    columns = coordinates[None, :].expand(grid_size, grid_size).flatten()

    def encode(positions):
        angles = positions[:, None] * frequencies[None, :]
        return torch.cat([angles.sin(), angles.cos()], dim=-1)

    return torch.cat([encode(columns), encode(rows)], dim=-1).float()


class BagelMultiModalProjector(nn.Module):
    def __init__(self, config: BagelConfig):
        super().__init__()
        self.num_patches_per_side = config.vision_config.num_patches_per_side
        self.fc1 = nn.Linear(config.vision_config.hidden_size, config.text_config.hidden_size)
        self.act = ACT2FN[config.projector_hidden_act]
        self.fc2 = nn.Linear(config.text_config.hidden_size, config.text_config.hidden_size)
        self.register_buffer(
            "position_embedding",
            get_2d_sincos_position_embedding(config.text_config.hidden_size, self.num_patches_per_side),
        )

    def forward(self, image_features: torch.Tensor, position_ids: torch.LongTensor) -> torch.Tensor:
        hidden_states = self.fc2(self.act(self.fc1(image_features)))
        return hidden_states + self.position_embedding[position_ids].to(hidden_states.dtype)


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
    _keys_to_ignore_on_load_unexpected = _BAGEL_GENERATION_KEYS

    def _init_weights(self, module):
        PreTrainedModel._init_weights(self, module)
        if isinstance(module, BagelMultiModalProjector):
            init.copy_(
                module.position_embedding,
                get_2d_sincos_position_embedding(module.position_embedding.shape[-1], module.num_patches_per_side),
            )


@auto_docstring(custom_intro="The BAGEL language model, a Qwen2 decoder with query and key normalization.")
class BagelTextModel(Qwen2Model, BagelPreTrainedModel):
    config: BagelTextConfig
    input_modalities = ("text",)


@auto_docstring(custom_intro="The BAGEL vision encoder, a SigLIP encoder that reads packed images of any size.")
class BagelVisionModel(Cosmos3EdgeVisionModel):
    config: BagelVisionConfig
    input_modalities = ("image",)
    _can_record_outputs = {"hidden_states": BagelVisionEncoderLayer, "attentions": BagelVisionAttention}

    def __init__(self, config: BagelVisionConfig):
        BagelPreTrainedModel.__init__(self, config)
        self.embeddings = BagelVisionEmbeddings(config)
        self.encoder = BagelVisionEncoder(config)
        self.post_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.post_init()


def get_block_sequence_ids(input_ids: torch.LongTensor, vision_start_token_id: int, vision_end_token_id: int):
    """Number every image block (`<|vision_start|>` up to and including `<|vision_end|>`) from 0, and mark text with
    -1. Tokens of one block attend to each other in both directions."""
    is_start = input_ids == vision_start_token_id
    is_end = input_ids == vision_end_token_id
    opened = is_start.cumsum(-1)
    closed_before = (is_end.cumsum(-1) - is_end.long()).long()
    in_block = opened > closed_before
    return torch.where(in_block, opened - 1, -1)


def get_text_position_ids(
    input_ids: torch.LongTensor, attention_mask: torch.Tensor | None, image_token_id: int, vision_end_token_id: int
) -> torch.LongTensor:
    """Every token of an image block shares the position of its `<|vision_start|>`; left padding gets position 0."""
    steps = ((input_ids != image_token_id) & (input_ids != vision_end_token_id)).long()
    if attention_mask is not None:
        steps = steps * attention_mask.long()
    return (steps.cumsum(-1) - 1).clamp(min=0)


@auto_docstring(
    custom_intro="The BAGEL model: a SigLIP vision encoder, a projector and a Qwen2 language model, without a head."
)
class BagelModel(LlavaModel):
    def __init__(self, config: BagelConfig):
        BagelPreTrainedModel.__init__(self, config)
        self.vision_tower = BagelVisionModel._from_config(config.vision_config)
        self.multi_modal_projector = BagelMultiModalProjector(config)
        self.language_model = BagelTextModel._from_config(config.text_config)
        self.post_init()

    @can_return_tuple
    @auto_docstring(custom_intro="Encodes the images and projects them into the language model's embedding space.")
    def get_image_features(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.LongTensor,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        image_outputs = self.vision_tower(pixel_values, grid_thw=image_grid_thw, return_dict=True, **kwargs)
        position_ids = get_vision_position_ids(image_grid_thw, self.multi_modal_projector.num_patches_per_side)
        image_features = self.multi_modal_projector(image_outputs.last_hidden_state, position_ids)
        image_outputs.pooler_output = torch.split(image_features, image_grid_thw.prod(-1).tolist())
        return image_outputs

    def get_position_ids(self, input_ids: torch.LongTensor, attention_mask: torch.Tensor | None = None):
        return get_text_position_ids(
            input_ids, attention_mask, self.config.image_token_id, self.config.vision_end_token_id
        )

    def get_layout_ids(self, inputs_embeds: torch.Tensor) -> torch.LongTensor:
        """Recovers the image special tokens from `inputs_embeds` (-1 elsewhere)."""
        layout_ids = torch.full(inputs_embeds.shape[:-1], -1, dtype=torch.long, device=inputs_embeds.device)
        for token_id in (
            self.config.vision_start_token_id,
            self.config.image_token_id,
            self.config.vision_end_token_id,
        ):
            token_embedding = self.get_input_embeddings()(
                torch.tensor(token_id, dtype=torch.long, device=inputs_embeds.device)
            )
            layout_ids[(inputs_embeds == token_embedding).all(-1)] = token_id
        return layout_ids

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
        mm_encoder_outputs: dict[str, BaseModelOutputWithPooling] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | MultimodalBaseModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if pixel_values is not None and mm_encoder_outputs is not None:
            raise ValueError("You cannot specify both pixel_values and mm_encoder_outputs at the same time")

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
        layout_ids = input_ids if input_ids is not None else self.get_layout_ids(inputs_embeds)

        mm_encoder_outputs = mm_encoder_outputs if mm_encoder_outputs is not None else {}
        if mm_encoder_outputs.get("image") is None and pixel_values is not None:
            mm_encoder_outputs["image"] = self.get_image_features(
                pixel_values=pixel_values, image_grid_thw=image_grid_thw, return_dict=True, **kwargs
            )

        if mm_encoder_outputs.get("image") is not None:
            image_features = torch.cat(mm_encoder_outputs["image"].pooler_output, dim=0)
            image_features = image_features.to(inputs_embeds.device, inputs_embeds.dtype)
            special_image_mask = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_features
            )
            inputs_embeds = inputs_embeds.masked_scatter(special_image_mask, image_features)

        if position_ids is None:
            torch_compilable_check(
                cache is None or cache.get_seq_length() == 0,
                "Pass `position_ids` when continuing from a cache: BAGEL positions depend on the whole sequence.",
            )
            position_ids = self.get_position_ids(layout_ids, attention_mask)
        block_sequence_ids = None
        if (layout_ids == self.config.vision_start_token_id).any():
            block_sequence_ids = get_block_sequence_ids(
                layout_ids, self.config.vision_start_token_id, self.config.vision_end_token_id
            )

        if not isinstance(attention_mask, dict):
            # No `position_ids`: shared image positions would be detected as packed sequences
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
class BagelForConditionalGeneration(LlavaForConditionalGeneration):
    _tied_weights_keys = {}

    def __init__(self, config: BagelConfig):
        BagelPreTrainedModel.__init__(self, config)
        self.model = BagelModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        self.post_init()

    @auto_docstring
    def get_image_features(
        self, pixel_values: torch.Tensor, image_grid_thw: torch.LongTensor, **kwargs: Unpack[TransformersKwargs]
    ) -> tuple | BaseModelOutputWithPooling:
        return self.model.get_image_features(pixel_values=pixel_values, image_grid_thw=image_grid_thw, **kwargs)

    def _prepare_position_ids_for_generation(self, inputs_tensor, model_kwargs):
        # Image blocks share one position, so prompt positions cannot be derived from the attention mask alone
        if "input_ids" in model_kwargs and model_kwargs["input_ids"].shape[1] > 0:
            inputs_tensor = model_kwargs["input_ids"]
        attention_mask = model_kwargs.get("attention_mask")
        if (
            attention_mask is not None and attention_mask.shape[-1] != inputs_tensor.shape[1]
        ):  # continuing from a cache
            return super()._prepare_position_ids_for_generation(inputs_tensor, model_kwargs)
        if inputs_tensor.is_floating_point():
            inputs_tensor = self.model.get_layout_ids(inputs_tensor)
        return self.model.get_position_ids(inputs_tensor, attention_mask)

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
        labels: torch.LongTensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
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
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )

        hidden_states = slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep)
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
        )


class BagelImageProcessorKwargs(Cosmos3EdgeImageProcessorKwargs, total=False):
    """
    patch_size (`int`, *optional*, defaults to 14):
        The patch size of the vision encoder.
    temporal_patch_size (`int`, *optional*, defaults to 1):
        Unused, BAGEL encodes single images.
    merge_size (`int`, *optional*, defaults to 1):
        Unused, BAGEL does not merge patches.
    """


def get_resize_output_size(
    height: int, width: int, min_size: int, max_size: int, stride: int, max_pixels: int = 14 * 14 * 9 * 1024
) -> tuple[int, int]:
    """Port of BAGEL's `MaxLongEdgeMinShortEdgeResize`; returns `(height, width)`."""

    def apply_scale(width, height, scale):
        new_width = max(stride, int(round(round(width * scale) / stride) * stride))
        new_height = max(stride, int(round(round(height * scale) / stride) * stride))
        return new_width, new_height

    scale = min(max_size / max(width, height), 1.0)
    scale = max(scale, min_size / min(width, height))
    new_width, new_height = apply_scale(width, height, scale)
    if new_width * new_height > max_pixels:
        new_width, new_height = apply_scale(new_width, new_height, max_pixels / (new_width * new_height))
    if max(new_width, new_height) > max_size:
        new_width, new_height = apply_scale(new_width, new_height, max_size / max(new_width, new_height))
    return new_height, new_width


class BagelImageProcessor(Cosmos3EdgeImageProcessor):
    size = {"shortest_edge": 224, "longest_edge": 980}
    patch_size = 14
    merge_size = 1
    valid_kwargs = BagelImageProcessorKwargs

    def resize(self, images, size, resample, factor, **kwargs):
        height, width = get_resize_output_size(*images.shape[-2:], size.shortest_edge, size.longest_edge, factor)
        return TorchvisionBackend.resize(self, images, SizeDict(height=height, width=width), resample)

    def get_number_of_image_patches(self, height: int, width: int, images_kwargs: dict | None = None) -> int:
        images_kwargs = self._merge_and_standardize_kwargs(**(images_kwargs or {}))
        size, patch_size = images_kwargs["size"], images_kwargs["patch_size"]
        height, width = get_resize_output_size(height, width, size.shortest_edge, size.longest_edge, patch_size)
        return (height // patch_size) * (width // patch_size)


class BagelImageProcessorPil(Cosmos3EdgeImageProcessorPil):
    size = {"shortest_edge": 224, "longest_edge": 980}
    patch_size = 14
    merge_size = 1
    valid_kwargs = BagelImageProcessorKwargs

    def resize(self, image, size, resample, factor, **kwargs):
        height, width = get_resize_output_size(*image.shape[-2:], size.shortest_edge, size.longest_edge, factor)
        return PilBackend.resize(self, image, SizeDict(height=height, width=width), resample)

    def get_number_of_image_patches(self, height: int, width: int, images_kwargs: dict | None = None) -> int:
        images_kwargs = self._merge_and_standardize_kwargs(**(images_kwargs or {}))
        size, patch_size = images_kwargs["size"], images_kwargs["patch_size"]
        height, width = get_resize_output_size(height, width, size.shortest_edge, size.longest_edge, patch_size)
        return (height // patch_size) * (width // patch_size)


# Every image becomes `<|vision_start|><|image_pad|><|vision_end|>` and every text part `<|im_start|>text<|im_end|>`,
# whatever the role; the generation prompt is a bare `<|im_start|>`. The original checkpoint ships no chat template.
# fmt: off
DEFAULT_CHAT_TEMPLATE = (
    "{%- for message in messages -%}"
        "{%- if message['content'] is string -%}"
            "<|im_start|>{{ message['content'] }}<|im_end|>"
        "{%- else -%}"
            "{%- for content in message['content'] -%}"
                "{%- if content['type'] == 'image' or 'image' in content or 'image_url' in content -%}"
                    "<|vision_start|><|image_pad|><|vision_end|>"
                "{%- elif content['type'] == 'text' -%}"
                    "<|im_start|>{{ content['text'] }}<|im_end|>"
                "{%- endif -%}"
            "{%- endfor -%}"
        "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}<|im_start|>{%- endif -%}"
)
# fmt: on


@auto_docstring
class BagelProcessor(ProcessorMixin):
    def __init__(self, image_processor=None, tokenizer=None, chat_template=None, **kwargs):
        self.image_token = "<|image_pad|>"
        self.image_token_id = tokenizer.convert_tokens_to_ids(self.image_token)
        super().__init__(image_processor, tokenizer, chat_template=chat_template or DEFAULT_CHAT_TEMPLATE)

    def replace_image_token(self, image_inputs: dict, image_idx: int, **kwargs) -> str:
        return self.image_token * int(image_inputs["image_grid_thw"][image_idx].prod())

    def _get_num_multimodal_tokens(self, image_sizes=None, **kwargs):
        """Number of image placeholder tokens for each `(height, width)` in `image_sizes`, used by vLLM."""
        if image_sizes is None:
            return MultiModalData()
        images_kwargs = self._merge_kwargs(**kwargs)["images_kwargs"]
        num_tokens = [self.image_processor.get_number_of_image_patches(*size, images_kwargs) for size in image_sizes]
        return MultiModalData(num_image_tokens=num_tokens, num_image_patches=num_tokens)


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
