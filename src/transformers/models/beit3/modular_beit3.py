# Copyright 2026 Microsoft Research and The HuggingFace Inc. team. All rights reserved.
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
"""PyTorch BEiT-3 model."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import nn

from ... import initialization as init
from ...activations import ACT2FN
from ...backbone_utils import BackboneMixin, filter_output_hidden_states
from ...generation import GenerationMixin
from ...masking_utils import create_bidirectional_mask
from ...modeling_layers import GradientCheckpointingLayer
from ...modeling_outputs import (
    BackboneOutput,
    BaseModelOutput,
    BaseModelOutputWithPooling,
    CausalLMOutput,
    ImageClassifierOutput,
    SequenceClassifierOutput,
)
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from ...processing_utils import Unpack
from ...utils import ModelOutput, TransformersKwargs, auto_docstring, can_return_tuple
from ...utils.generic import merge_with_config_defaults
from ...utils.output_capturing import capture_outputs
from ..clip.modeling_clip import image_text_contrastive_loss
from ..siglip.modeling_siglip import eager_attention_forward
from .configuration_beit3 import Beit3Config


class Beit3Multiway(nn.Module):
    """
    Holds two copies of a module, one for vision tokens and one for text tokens ("multiway" network), and routes the
    tokens of `hidden_states` to the right copy. The sequence is laid out as `[vision tokens | text tokens]` and
    `split_position` is the number of vision tokens: `-1` means "vision tokens only", `0` means "text tokens only".
    """

    def __init__(self, module_factory: Callable[[], nn.Module]):
        super().__init__()
        self.vision = module_factory()
        self.text = module_factory()

    def forward(self, hidden_states: torch.Tensor, split_position: int) -> torch.Tensor:
        if split_position == -1:
            return self.vision(hidden_states)
        if split_position == 0:
            return self.text(hidden_states)
        vision_states, text_states = hidden_states.split(
            [split_position, hidden_states.shape[1] - split_position], dim=1
        )
        return torch.cat([self.vision(vision_states), self.text(text_states)], dim=1)


class Beit3VisionEmbeddings(nn.Module):
    """Patch embeddings with a prepended `[CLS]` token and learned position embeddings."""

    def __init__(self, config: Beit3Config, use_mask_token: bool = True):
        super().__init__()
        image_size = config.image_size if isinstance(config.image_size, (list, tuple)) else (config.image_size,) * 2
        patch_size = config.patch_size if isinstance(config.patch_size, (list, tuple)) else (config.patch_size,) * 2
        self.image_size = tuple(image_size)
        self.patch_size = tuple(patch_size)
        self.num_patches = (image_size[0] // patch_size[0]) * (image_size[1] // patch_size[1])
        self.num_positions = self.num_patches + 1

        self.patch_embedding = nn.Conv2d(
            config.num_channels, config.hidden_size, kernel_size=patch_size, stride=patch_size
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.hidden_size))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, config.hidden_size)) if use_mask_token else None
        self.position_embedding = nn.Embedding(self.num_positions, config.hidden_size)
        self.position_ids = nn.Buffer(torch.arange(self.num_positions).expand((1, -1)), persistent=False)

    def interpolate_pos_encoding(self, height: int, width: int) -> torch.Tensor:
        """
        Bicubically resample the position embeddings of the patches to a `height` x `width` image, the way the original
        implementation does when fine-tuning at another resolution. The `[CLS]` position embedding is kept unchanged.
        """
        position_embeddings = self.position_embedding.weight
        cls_position, patch_positions = position_embeddings[:1], position_embeddings[1:]
        grid_height, grid_width = (size // patch for size, patch in zip(self.image_size, self.patch_size))
        new_height, new_width = height // self.patch_size[0], width // self.patch_size[1]
        patch_positions = patch_positions.reshape(1, grid_height, grid_width, -1).permute(0, 3, 1, 2)
        patch_positions = nn.functional.interpolate(
            patch_positions, size=(new_height, new_width), mode="bicubic", align_corners=False
        )
        patch_positions = patch_positions.permute(0, 2, 3, 1).reshape(new_height * new_width, -1)
        return torch.cat([cls_position, patch_positions], dim=0).unsqueeze(0)

    def forward(
        self,
        pixel_values: torch.Tensor,
        bool_masked_pos: torch.BoolTensor | None = None,
        interpolate_pos_encoding: bool = False,
    ) -> torch.Tensor:
        if not interpolate_pos_encoding and pixel_values.shape[-2:] != self.image_size:
            raise ValueError(
                f"Input image size {tuple(pixel_values.shape[-2:])} doesn't match the model's image size "
                f"{self.image_size}. Set `interpolate_pos_encoding=True` to run the model at another resolution."
            )
        embeddings = (
            self.patch_embedding(pixel_values.to(self.patch_embedding.weight.dtype)).flatten(2).transpose(1, 2)
        )

        if bool_masked_pos is not None:
            if self.mask_token is None:
                raise ValueError("`bool_masked_pos` requires a model created with `use_mask_token=True`.")
            mask = bool_masked_pos.unsqueeze(-1).type_as(embeddings)
            embeddings = embeddings * (1 - mask) + self.mask_token.expand_as(embeddings) * mask

        embeddings = torch.cat([self.cls_token.expand(embeddings.shape[0], -1, -1), embeddings], dim=1)
        if interpolate_pos_encoding:
            return embeddings + self.interpolate_pos_encoding(*pixel_values.shape[-2:])
        return embeddings + self.position_embedding(self.position_ids)


class Beit3TextEmbeddings(nn.Module):
    """Token embeddings with learned position embeddings."""

    def __init__(self, config: Beit3Config):
        super().__init__()
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.position_embedding = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.position_ids = nn.Buffer(torch.arange(config.max_position_embeddings).expand((1, -1)), persistent=False)

    def forward(self, input_ids: torch.LongTensor, position_ids: torch.LongTensor | None = None) -> torch.Tensor:
        if position_ids is None:
            position_ids = self.position_ids[:, : input_ids.shape[1]]
        return self.token_embedding(input_ids) + self.position_embedding(position_ids)


class Beit3Attention(nn.Module):
    """Multiway multi-head self-attention with the extra "sub-LayerNorm" applied before the output projection."""

    def __init__(self, config: Beit3Config):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        if self.head_dim * self.num_heads != self.embed_dim:
            raise ValueError(
                f"embed_dim must be divisible by num_heads (got `embed_dim`: {self.embed_dim} and `num_heads`:"
                f" {self.num_heads})."
            )
        self.scale = self.head_dim**-0.5
        self.dropout = config.attention_dropout
        self.is_causal = False

        self.q_proj = Beit3Multiway(lambda: nn.Linear(self.embed_dim, self.embed_dim))
        self.k_proj = Beit3Multiway(lambda: nn.Linear(self.embed_dim, self.embed_dim))
        self.v_proj = Beit3Multiway(lambda: nn.Linear(self.embed_dim, self.embed_dim))
        self.inner_attn_layernorm = Beit3Multiway(lambda: nn.LayerNorm(self.embed_dim, eps=config.layer_norm_eps))
        self.out_proj = Beit3Multiway(lambda: nn.Linear(self.embed_dim, self.embed_dim))

    def forward(
        self,
        hidden_states: torch.Tensor,
        split_position: int,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        queries = self.q_proj(hidden_states, split_position).view(hidden_shape).transpose(1, 2)
        keys = self.k_proj(hidden_states, split_position).view(hidden_shape).transpose(1, 2)
        values = self.v_proj(hidden_states, split_position).view(hidden_shape).transpose(1, 2)

        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )
        attn_output, attn_weights = attention_interface(
            self,
            queries,
            keys,
            values,
            attention_mask,
            is_causal=self.is_causal,
            scaling=self.scale,
            dropout=0.0 if not self.training else self.dropout,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.inner_attn_layernorm(attn_output, split_position)
        attn_output = self.out_proj(attn_output, split_position)
        return attn_output, attn_weights


class Beit3MLP(nn.Module):
    """Feed-forward network with the extra "sub-LayerNorm" between the activation and the second projection."""

    def __init__(self, config: Beit3Config):
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.activation_fn = ACT2FN[config.hidden_act]
        self.ffn_layernorm = nn.LayerNorm(config.intermediate_size, eps=config.layer_norm_eps)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.activation_fn(self.fc1(hidden_states))
        return self.fc2(self.ffn_layernorm(hidden_states))


class Beit3EncoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: Beit3Config):
        super().__init__()
        self.self_attn_layer_norm = Beit3Multiway(lambda: nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps))
        self.self_attn = Beit3Attention(config)
        self.final_layer_norm = Beit3Multiway(lambda: nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps))
        self.mlp = Beit3Multiway(lambda: Beit3MLP(config))
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(
        self,
        hidden_states: torch.Tensor,
        split_position: int,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.self_attn_layer_norm(hidden_states, split_position)
        hidden_states, _ = self.self_attn(hidden_states, split_position, attention_mask=attention_mask, **kwargs)
        hidden_states = residual + self.dropout(hidden_states)

        residual = hidden_states
        hidden_states = self.final_layer_norm(hidden_states, split_position)
        hidden_states = self.mlp(hidden_states, split_position)
        return residual + self.dropout(hidden_states)


class Beit3Encoder(nn.Module):
    def __init__(self, config: Beit3Config):
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList([Beit3EncoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.gradient_checkpointing = False

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        split_position: int,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutput:
        hidden_states = inputs_embeds
        for layer in self.layers:
            hidden_states = layer(hidden_states, split_position, attention_mask=attention_mask, **kwargs)
        return BaseModelOutput(last_hidden_state=hidden_states)


@auto_docstring
class Beit3PreTrainedModel(PreTrainedModel):
    config: Beit3Config
    base_model_prefix = "beit3"
    # the mask token is only used by the base model
    _keys_to_ignore_on_load_unexpected = [r"vision_embeddings\.mask_token"]
    input_modalities = ("image", "text")
    supports_gradient_checkpointing = True
    _no_split_modules = ["Beit3VisionEmbeddings", "Beit3TextEmbeddings", "Beit3EncoderLayer"]
    _supports_sdpa = True
    _supports_flash_attn = True
    _supports_flex_attn = True
    _supports_attention_backend = True
    _can_record_outputs = {
        "hidden_states": Beit3EncoderLayer,
        "attentions": Beit3Attention,
    }

    def _init_weights(self, module):
        super()._init_weights(module)
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            init.trunc_normal_(module.weight, std=std, a=-std, b=std)
            if module.bias is not None:
                init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            init.ones_(module.weight)
            init.zeros_(module.bias)
        elif isinstance(module, Beit3VisionEmbeddings):
            init.zeros_(module.cls_token)
            if module.mask_token is not None:
                init.zeros_(module.mask_token)
            init.normal_(module.position_embedding.weight, std=std)
            init.copy_(module.position_ids, torch.arange(module.num_positions).expand((1, -1)))
        elif isinstance(module, Beit3TextEmbeddings):
            init.normal_(module.token_embedding.weight, std=self.config.hidden_size**-0.5)
            init.normal_(module.position_embedding.weight, std=std)
            init.copy_(module.position_ids, torch.arange(module.position_ids.shape[-1]).expand((1, -1)))


@auto_docstring(
    custom_intro="""
    The bare BEiT-3 multiway Transformer, which encodes images, text, or both (as one `[image | text]` sequence) and
    outputs raw hidden states without any task head.
    """
)
class Beit3Model(Beit3PreTrainedModel):
    def __init__(self, config: Beit3Config, use_mask_token: bool = True):
        r"""
        use_mask_token (`bool`, *optional*, defaults to `True`):
            Whether to add the learned mask token that replaces the masked image patches (`bool_masked_pos`), which is
            part of the pre-trained checkpoint. The task models do not use it.
        """
        super().__init__(config)
        self.vision_embeddings = Beit3VisionEmbeddings(config, use_mask_token=use_mask_token)
        self.text_embeddings = Beit3TextEmbeddings(config)
        self.encoder = Beit3Encoder(config)
        self.layernorm = (
            Beit3Multiway(lambda: nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps))
            if config.use_final_layernorm
            else None
        )
        self.post_init()

    def get_input_embeddings(self):
        return self.text_embeddings.token_embedding

    def set_input_embeddings(self, value):
        self.text_embeddings.token_embedding = value

    @merge_with_config_defaults
    @capture_outputs(tie_last_hidden_states=False)
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.FloatTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        bool_masked_pos: torch.BoolTensor | None = None,
        position_ids: torch.LongTensor | None = None,
        use_prefix_causal_mask: bool = False,
        interpolate_pos_encoding: bool = False,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutput:
        r"""
        input_ids (`torch.LongTensor` of shape `(batch_size, text_sequence_length)`, *optional*):
            Indices of the text tokens in the vocabulary. When both `input_ids` and `pixel_values` are given, the image
            tokens come first in the sequence, followed by the text tokens.
        pixel_values (`torch.FloatTensor` of shape `(batch_size, num_channels, height, width)`, *optional*):
            Pixel values of the image(s).
        attention_mask (`torch.Tensor` of shape `(batch_size, text_sequence_length)`, *optional*):
            Mask over the **text** tokens (`1` for tokens to attend to, `0` for padding). Image tokens are always
            attended to.
        bool_masked_pos (`torch.BoolTensor` of shape `(batch_size, num_patches)`, *optional*):
            Boolean masked positions of the image patches, which get replaced by the learned mask token.
        position_ids (`torch.LongTensor` of shape `(batch_size, text_sequence_length)`, *optional*):
            Position indices of the text tokens in the text position embeddings.
        use_prefix_causal_mask (`bool`, *optional*, defaults to `False`):
            Whether to use the attention pattern of captioning: image tokens only attend to image tokens, text tokens
            attend to all image tokens and causally to the previous text tokens.
        """
        if pixel_values is None and input_ids is None:
            raise ValueError("You have to specify at least one of `pixel_values` and `input_ids`.")

        embeddings, num_vision_tokens = [], 0
        if pixel_values is not None:
            vision_embeds = self.vision_embeddings(pixel_values, bool_masked_pos, interpolate_pos_encoding)
            num_vision_tokens = vision_embeds.shape[1]
            embeddings.append(vision_embeds)
        if input_ids is not None:
            embeddings.append(self.text_embeddings(input_ids, position_ids))
        hidden_states = torch.cat(embeddings, dim=1)

        # `-1`: only vision tokens, `0`: only text tokens, otherwise the number of leading vision tokens
        split_position = num_vision_tokens if input_ids is not None else -1

        if attention_mask is not None:
            if pixel_values is not None:
                vision_mask = attention_mask.new_ones(attention_mask.shape[0], num_vision_tokens)
                attention_mask = torch.cat([vision_mask, attention_mask], dim=1)
            # padded positions are zeroed out before the first layer
            hidden_states = hidden_states * attention_mask.unsqueeze(-1).to(hidden_states.dtype)
        and_mask_function = None
        if use_prefix_causal_mask:
            # keys are visible if they are image tokens, or text tokens not after the query
            def and_mask_function(batch_idx, head_idx, q_idx, kv_idx):
                return (kv_idx < num_vision_tokens) | ((q_idx >= num_vision_tokens) & (kv_idx <= q_idx))

        attention_mask = create_bidirectional_mask(
            config=self.config,
            inputs_embeds=hidden_states,
            attention_mask=attention_mask,
            and_mask_function=and_mask_function,
        )

        hidden_states = self.encoder(
            hidden_states, split_position, attention_mask=attention_mask, **kwargs
        ).last_hidden_state
        if self.layernorm is not None:
            hidden_states = self.layernorm(hidden_states, split_position)
        return BaseModelOutput(last_hidden_state=hidden_states)


@auto_docstring(
    custom_intro="""
    BEiT-3 with an image classification head on top (a LayerNorm + linear layer on the mean of the patch tokens).
    """
)
class Beit3ForImageClassification(Beit3PreTrainedModel):
    main_input_name = "pixel_values"
    input_modalities = ("image",)

    def __init__(self, config: Beit3Config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.beit3 = Beit3Model(config, use_mask_token=False)
        self.fc_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels) if config.num_labels > 0 else nn.Identity()
        self.post_init()

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        pixel_values: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        interpolate_pos_encoding: bool = False,
        **kwargs: Unpack[TransformersKwargs],
    ) -> ImageClassifierOutput:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size,)`, *optional*):
            Labels for computing the image classification/regression loss. Indices should be in `[0, ...,
            config.num_labels - 1]`. If `config.num_labels == 1` a regression loss is computed (Mean-Square loss), if
            `config.num_labels > 1` a classification loss is computed (Cross-Entropy).
        """
        outputs = self.beit3(pixel_values=pixel_values, interpolate_pos_encoding=interpolate_pos_encoding, **kwargs)
        pooled_output = self.fc_norm(outputs.last_hidden_state[:, 1:].mean(dim=1))
        logits = self.classifier(pooled_output)

        loss = None
        if labels is not None:
            loss = self.loss_function(labels, logits, self.config, **kwargs)

        return ImageClassifierOutput(
            loss=loss, logits=logits, hidden_states=outputs.hidden_states, attentions=outputs.attentions
        )


class Beit3Pooler(nn.Module):
    def __init__(self, config: Beit3Config):
        super().__init__()
        self.layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.activation = nn.Tanh()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.activation(self.dense(self.layernorm(hidden_states[:, 0])))


class Beit3VisualQuestionAnsweringHead(nn.Module):
    def __init__(self, config: Beit3Config):
        super().__init__()
        self.dense1 = nn.Linear(config.hidden_size, config.hidden_size * 2)
        self.layernorm = nn.LayerNorm(config.hidden_size * 2, eps=config.layer_norm_eps)
        self.activation = nn.GELU()
        self.dense2 = nn.Linear(config.hidden_size * 2, config.num_labels)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.dense2(self.activation(self.layernorm(self.dense1(hidden_states))))


@auto_docstring(
    custom_intro="""
    BEiT-3 with a visual question answering head on top: a pooler on the first (image `[CLS]`) token followed by an
    MLP classifier over the answer vocabulary.
    """
)
class Beit3ForVisualQuestionAnswering(Beit3PreTrainedModel):
    def __init__(self, config: Beit3Config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.beit3 = Beit3Model(config, use_mask_token=False)
        self.pooler = Beit3Pooler(config)
        self.classifier = Beit3VisualQuestionAnsweringHead(config)
        self.post_init()

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.FloatTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        labels: torch.FloatTensor | None = None,
        interpolate_pos_encoding: bool = False,
        **kwargs: Unpack[TransformersKwargs],
    ) -> SequenceClassifierOutput:
        r"""
        labels (`torch.FloatTensor` of shape `(batch_size, config.num_labels)`, *optional*):
            Soft target scores for each answer in the answer vocabulary. A binary cross-entropy loss (scaled by the
            number of answers, as in the original implementation) is computed when given.
        """
        outputs = self.beit3(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            interpolate_pos_encoding=interpolate_pos_encoding,
            **kwargs,
        )
        logits = self.classifier(self.pooler(outputs.last_hidden_state))

        loss = None
        if labels is not None:
            loss = nn.functional.binary_cross_entropy_with_logits(logits.float(), labels.float()) * labels.shape[-1]

        return SequenceClassifierOutput(
            loss=loss, logits=logits, hidden_states=outputs.hidden_states, attentions=outputs.attentions
        )


class Beit3VisualReasoningHead(nn.Module):
    def __init__(self, config: Beit3Config):
        super().__init__()
        self.layernorm1 = nn.LayerNorm(config.hidden_size * 4, eps=config.layer_norm_eps)
        self.dense1 = nn.Linear(config.hidden_size * 4, config.hidden_size * 2)
        self.layernorm2 = nn.LayerNorm(config.hidden_size * 2, eps=config.layer_norm_eps)
        self.activation = nn.GELU()
        self.dense2 = nn.Linear(config.hidden_size * 2, config.num_labels)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.dense1(self.layernorm1(hidden_states))
        return self.dense2(self.activation(self.layernorm2(hidden_states)))


@auto_docstring(
    custom_intro="""
    BEiT-3 with a head for visual reasoning over two images and a sentence (NLVR2): each image is encoded together with
    the text, and the first image token and first text token of both pairs are classified jointly.
    """
)
class Beit3ForVisualReasoning(Beit3PreTrainedModel):
    def __init__(self, config: Beit3Config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.beit3 = Beit3Model(config, use_mask_token=False)
        self.classifier = Beit3VisualReasoningHead(config)
        self.post_init()

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.FloatTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        interpolate_pos_encoding: bool = False,
        **kwargs: Unpack[TransformersKwargs],
    ) -> SequenceClassifierOutput:
        r"""
        pixel_values (`torch.FloatTensor` of shape `(batch_size, 2, num_channels, height, width)`):
            Pixel values of the pair of images each sentence refers to.
        labels (`torch.LongTensor` of shape `(batch_size,)`, *optional*):
            Labels for computing the classification loss (whether the sentence is true for the two images).
        """
        batch_size = input_ids.shape[0]
        # stack as `[first images; second images]` so each image is paired with the same sentence
        pixel_values = pixel_values.transpose(0, 1).reshape(-1, *pixel_values.shape[2:])
        input_ids = input_ids.repeat(2, 1)
        if attention_mask is not None:
            attention_mask = attention_mask.repeat(2, 1)

        outputs = self.beit3(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            interpolate_pos_encoding=interpolate_pos_encoding,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state
        num_vision_tokens = hidden_states.shape[1] - input_ids.shape[1]
        pair_states = torch.cat([hidden_states[:, 0], hidden_states[:, num_vision_tokens]], dim=-1)
        first, second = pair_states.split([batch_size, batch_size], dim=0)
        logits = self.classifier(torch.cat([first, second], dim=-1))

        loss = None
        if labels is not None:
            loss = nn.functional.cross_entropy(logits.view(-1, self.num_labels), labels.view(-1))

        return SequenceClassifierOutput(
            loss=loss, logits=logits, hidden_states=outputs.hidden_states, attentions=outputs.attentions
        )


@auto_docstring(
    custom_intro="""
    Output of [`Beit3ForImageTextRetrieval`].
    """
)
@dataclass
class Beit3ImageTextRetrievalOutput(ModelOutput):
    r"""
    loss (`torch.FloatTensor` of shape `(1,)`, *optional*, returned when `return_loss` is `True`):
        Contrastive image-text loss.
    logits_per_image (`torch.FloatTensor` of shape `(image_batch_size, text_batch_size)`):
        Scaled cosine similarity between the image embeddings and the text embeddings.
    logits_per_text (`torch.FloatTensor` of shape `(text_batch_size, image_batch_size)`):
        Scaled cosine similarity between the text embeddings and the image embeddings.
    image_embeds (`torch.FloatTensor` of shape `(image_batch_size, hidden_size)`):
        L2-normalized image embeddings.
    text_embeds (`torch.FloatTensor` of shape `(text_batch_size, hidden_size)`):
        L2-normalized text embeddings.
    vision_model_output (`BaseModelOutputWithPooling`):
        Output of the encoder on the images, from `get_image_features`.
    text_model_output (`BaseModelOutputWithPooling`):
        Output of the encoder on the texts, from `get_text_features`.
    """

    loss: torch.FloatTensor | None = None
    logits_per_image: torch.FloatTensor | None = None
    logits_per_text: torch.FloatTensor | None = None
    image_embeds: torch.FloatTensor | None = None
    text_embeds: torch.FloatTensor | None = None
    vision_model_output: BaseModelOutputWithPooling | None = None
    text_model_output: BaseModelOutputWithPooling | None = None


@auto_docstring(
    custom_intro="""
    BEiT-3 as a dual encoder for image-text retrieval. Images and texts are encoded separately by the shared multiway
    Transformer, projected, L2-normalized and compared by scaled cosine similarity.
    """
)
class Beit3ForImageTextRetrieval(Beit3PreTrainedModel):
    def __init__(self, config: Beit3Config):
        super().__init__(config)
        self.beit3 = Beit3Model(config, use_mask_token=False)
        self.vision_projection = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.text_projection = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(1 / 0.07).log())
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Beit3ForImageTextRetrieval):
            init.copy_(module.logit_scale, torch.tensor(1 / 0.07).log())

    @can_return_tuple
    @auto_docstring
    def get_image_features(
        self,
        pixel_values: torch.FloatTensor,
        interpolate_pos_encoding: bool = False,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        r"""
        The `pooler_output` of the returned output holds the L2-normalized image embeddings of shape
        `(batch_size, hidden_size)`.
        """
        outputs = self.beit3(
            pixel_values=pixel_values, interpolate_pos_encoding=interpolate_pos_encoding, return_dict=True, **kwargs
        )
        image_embeds = nn.functional.normalize(self.vision_projection(outputs.last_hidden_state[:, 0]), dim=-1)
        return BaseModelOutputWithPooling(
            last_hidden_state=outputs.last_hidden_state,
            pooler_output=image_embeds,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    @can_return_tuple
    @auto_docstring
    def get_text_features(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        r"""
        The `pooler_output` of the returned output holds the L2-normalized text embeddings of shape
        `(batch_size, hidden_size)`.
        """
        outputs = self.beit3(input_ids=input_ids, attention_mask=attention_mask, return_dict=True, **kwargs)
        text_embeds = nn.functional.normalize(self.text_projection(outputs.last_hidden_state[:, 0]), dim=-1)
        return BaseModelOutputWithPooling(
            last_hidden_state=outputs.last_hidden_state,
            pooler_output=text_embeds,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor,
        pixel_values: torch.FloatTensor,
        attention_mask: torch.Tensor | None = None,
        return_loss: bool | None = None,
        interpolate_pos_encoding: bool = False,
        **kwargs: Unpack[TransformersKwargs],
    ) -> Beit3ImageTextRetrievalOutput:
        r"""
        return_loss (`bool`, *optional*):
            Whether to return the contrastive loss.
        """
        vision_outputs = self.get_image_features(
            pixel_values, interpolate_pos_encoding=interpolate_pos_encoding, return_dict=True, **kwargs
        )
        text_outputs = self.get_text_features(input_ids, attention_mask, return_dict=True, **kwargs)
        image_embeds, text_embeds = vision_outputs.pooler_output, text_outputs.pooler_output

        logits_per_text = text_embeds @ image_embeds.t() * self.logit_scale.exp().to(text_embeds.device)
        logits_per_image = logits_per_text.t()

        loss = image_text_contrastive_loss(logits_per_text) if return_loss else None
        return Beit3ImageTextRetrievalOutput(
            loss=loss,
            logits_per_image=logits_per_image,
            logits_per_text=logits_per_text,
            image_embeds=image_embeds,
            text_embeds=text_embeds,
            vision_model_output=vision_outputs,
            text_model_output=text_outputs,
        )


@auto_docstring(
    custom_intro="""
    BEiT-3 with a language modeling head on top of the text tokens for image captioning. The text tokens attend to all
    image tokens and causally to the previous text tokens.
    """
)
class Beit3ForCaptioning(Beit3PreTrainedModel, GenerationMixin):
    def __init__(self, config: Beit3Config):
        super().__init__(config)
        self.beit3 = Beit3Model(config, use_mask_token=False)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size)
        self.post_init()

    def prepare_inputs_for_generation(
        self, input_ids, pixel_values=None, attention_mask=None, interpolate_pos_encoding=False, **kwargs
    ) -> dict[str, torch.Tensor | None]:
        # as in the original model, the next token is predicted at a trailing `[MASK]` token that is appended to the
        # tokens generated so far. There is no key/value cache: the whole sequence is recomputed at each step.
        mask_tokens = input_ids.new_full((input_ids.shape[0], 1), self.config.mask_token_id)
        if attention_mask is not None:
            attention_mask = torch.cat([attention_mask, attention_mask.new_ones(attention_mask.shape[0], 1)], dim=1)
        return {
            "input_ids": torch.cat([input_ids, mask_tokens], dim=1),
            "pixel_values": pixel_values,
            "attention_mask": attention_mask,
            "interpolate_pos_encoding": interpolate_pos_encoding,
            "use_cache": False,
        }

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor,
        pixel_values: torch.FloatTensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        interpolate_pos_encoding: bool = False,
        **kwargs: Unpack[TransformersKwargs],
    ) -> CausalLMOutput:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size, text_sequence_length)`, *optional*):
            Labels for the language modeling loss, aligned with `input_ids` (no shift is applied, as the original model
            predicts the tokens replaced by `[MASK]`). Positions set to `-100` are ignored.
        """
        outputs = self.beit3(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            use_prefix_causal_mask=True,
            interpolate_pos_encoding=interpolate_pos_encoding,
            **kwargs,
        )
        num_vision_tokens = outputs.last_hidden_state.shape[1] - input_ids.shape[1]
        logits = self.lm_head(outputs.last_hidden_state[:, num_vision_tokens:])

        loss = None
        if labels is not None:
            loss = nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), labels.reshape(-1))

        return CausalLMOutput(
            loss=loss, logits=logits, hidden_states=outputs.hidden_states, attentions=outputs.attentions
        )


@auto_docstring(
    custom_intro="""
    BEiT-3 vision tower as a backbone, to be used with frameworks like DETR and Mask R-CNN. The feature maps are the
    patch tokens of the selected layers, reshaped to `(batch_size, hidden_size, height / patch_size, width / patch_size)`.
    """
)
class Beit3Backbone(BackboneMixin, Beit3PreTrainedModel):
    main_input_name = "pixel_values"
    input_modalities = ("image",)

    def __init__(self, config: Beit3Config):
        super().__init__(config)
        self.num_features = [config.hidden_size for _ in range(config.num_hidden_layers + 1)]
        self.beit3 = Beit3Model(config, use_mask_token=False)
        self.post_init()

    @can_return_tuple
    @filter_output_hidden_states
    @auto_docstring
    def forward(
        self, pixel_values: torch.Tensor, interpolate_pos_encoding: bool = False, **kwargs: Unpack[TransformersKwargs]
    ) -> BackboneOutput:
        r"""
        Examples:

        ```python
        >>> from transformers import AutoBackbone
        >>> import torch

        >>> model = AutoBackbone.from_pretrained("omkar334/beit3-base-patch16-224", out_indices=[3, 5, 7, 11])
        >>> feature_maps = model(torch.randn(1, 3, 224, 224)).feature_maps
        >>> list(feature_maps[-1].shape)
        [1, 768, 14, 14]
        ```"""
        batch_size, _, height, width = pixel_values.shape
        patch_size = self.config.patch_size if isinstance(self.config.patch_size, int) else self.config.patch_size[0]
        outputs = self.beit3(pixel_values=pixel_values, interpolate_pos_encoding=interpolate_pos_encoding, **kwargs)

        feature_maps = ()
        for stage, hidden_state in zip(self.stage_names, outputs.hidden_states):
            if stage in self.out_features:
                if self.config.reshape_hidden_states:
                    hidden_state = hidden_state[:, 1:, :].transpose(1, 2)
                    hidden_state = hidden_state.reshape(batch_size, -1, height // patch_size, width // patch_size)
                feature_maps += (hidden_state,)

        return BackboneOutput(
            feature_maps=feature_maps, hidden_states=outputs.hidden_states, attentions=outputs.attentions
        )


__all__ = [
    "Beit3Model",
    "Beit3PreTrainedModel",
    "Beit3ForImageClassification",
    "Beit3ForVisualQuestionAnswering",
    "Beit3ForVisualReasoning",
    "Beit3ForImageTextRetrieval",
    "Beit3ForCaptioning",
    "Beit3Backbone",
]
