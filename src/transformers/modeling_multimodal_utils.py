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
"""What models taking images, videos or audio share: `get_{modality}_embeds` on models with a head
(`MultimodalMixin`, on every model), the deprecated `get_{modality}_features`, and the conversion of per-item
`mm_encoder_outputs` to `embeds`."""

import copy
import functools
import inspect

import torch

from .modeling_outputs import MultimodalEmbeddingOutput
from .utils import is_torchdynamo_compiling, logging


logger = logging.get_logger(__name__)


class BaseModelMethod:
    """
    Class attribute giving a model with a head the method of the same name of its base model. It only exists where the
    base model defines the method, so `hasattr` tells whether the model takes the modality.
    """

    def __set_name__(self, owner, name):
        self.name = self.__name__ = name

    def __get__(self, model, owner=None):
        if model is None:
            return self
        if not _is_head_of_getter(model, self.name):
            raise AttributeError(f"`{owner.__name__}` has no `{self.name}`")
        return getattr(model.base_model, self.name)


def _is_head_of_getter(model, name: str) -> bool:
    # A head shares its base model's config and the base model defines the getter itself. Wrappers (retrieval
    # models with their own config, wrappers of a model with a head) get none
    base_model = model.base_model
    return (
        base_model is not model
        and base_model.config is model.config
        and not isinstance(inspect.getattr_static(base_model, name, None), (BaseModelMethod, type(None)))
    )


LEGACY_FEATURES_LAYOUTS = ("tuple", "list", "flat", "stacked", "padded")


class DeprecatedMultimodalFeaturesGetter:
    """
    `get_{modality}_features`, the deprecated name of `get_{modality}_embeds`: warns, and returns the output of
    `get_{modality}_embeds` with the `pooler_output` `get_{modality}_features` returned. It only exists where
    `get_{modality}_embeds` does, and a model with a head gets the one of its base model.

    A model gives the layout of that `pooler_output` as `_{modality}_features_layout`: `"tuple"` (the default) or
    `"list"` of each item's `(num_item_tokens, hidden_size)` rows, `"flat"` (`embeds`), `"stacked"` (`(num_items,
    num_item_tokens, hidden_size)`), or `"padded"` (the same, padded with zeros to the longest item); `None` for no
    deprecated alias. Deepstack features are split per item like `pooler_output`.
    """

    def __set_name__(self, owner, name):
        self.name = self.__name__ = name
        self.embeds_name = name.replace("_features", "_embeds")
        self.layout_name = f"_{name.removeprefix('get_')}_layout"

    def __get__(self, model, owner=None):
        if model is None:
            return self
        if _is_head_of_getter(model, self.embeds_name):
            return getattr(model.base_model, self.name)
        layout = getattr(model, self.layout_name, "tuple")
        if layout is None:
            raise AttributeError(f"`{owner.__name__}` has no `{self.name}`")
        if layout not in LEGACY_FEATURES_LAYOUTS:
            raise ValueError(
                f"`{self.layout_name}` must be one of {LEGACY_FEATURES_LAYOUTS} or `None`, got {layout!r}"
            )
        get_embeds = getattr(model, self.embeds_name)

        @functools.wraps(get_embeds)
        def get_features(*args, **kwargs):
            logger.warning_once(
                f"`{self.name}` is deprecated and will be removed in v5.40: use `{self.embeds_name}`, whose `embeds` "
                "hold all items' rows and `num_tokens` each item's number of rows."
            )
            return_dict = kwargs.pop("return_dict", None)
            if return_dict is None:
                return_dict = getattr(model.config, "return_dict", True)
            outputs = get_embeds(*args, return_dict=True, **kwargs)
            if not isinstance(outputs, MultimodalEmbeddingOutput) or outputs.embeds is None:
                return outputs if return_dict else outputs.to_tuple()
            outputs = copy.copy(outputs)
            num_tokens = outputs.num_tokens.tolist()
            items = outputs.embeds.split(num_tokens)
            if layout == "list":
                pooler_output = list(items)
            elif layout == "flat":
                pooler_output = outputs.embeds
            elif layout == "stacked":
                pooler_output = torch.stack(items)
            elif layout == "padded":
                pooler_output = torch.nn.utils.rnn.pad_sequence(items, batch_first=True)
            else:
                pooler_output = items
            outputs.__dict__["_legacy_pooler_output"] = pooler_output
            if getattr(outputs, "deepstack_features", None) is not None:
                outputs.deepstack_features = [features.split(num_tokens) for features in outputs.deepstack_features]
            return outputs if return_dict else outputs.to_tuple()

        return get_features


class MultimodalMixin:
    """
    Gives a model with a head the `get_{modality}_embeds` of its base model, where it defines them. Each returns a
    [`~modeling_outputs.MultimodalEmbeddingOutput`] with the embeddings that replace the modality's placeholder tokens
    in the language model's `inputs_embeds`.
    """

    get_image_embeds = BaseModelMethod()
    get_video_embeds = BaseModelMethod()
    get_audio_embeds = BaseModelMethod()

    # TODO (v5.40): remove these with the models' `_{modality}_features_layout` attributes
    get_image_features = DeprecatedMultimodalFeaturesGetter()
    get_video_features = DeprecatedMultimodalFeaturesGetter()
    get_audio_features = DeprecatedMultimodalFeaturesGetter()


def placeholder_features(outputs):
    """The features of encoder `outputs` that fill the placeholder tokens: `embeds`, or the first deepstack layer's
    for models only returning deepstack features (Granite 4 Vision)."""
    embeds = getattr(outputs, "embeds", None)
    if embeds is not None:
        return embeds
    deepstack_features = getattr(outputs, "deepstack_features", None)
    return deepstack_features[0] if deepstack_features else None


def map_features(outputs, function):
    """Applies `function` to the embeddings and deepstack features of encoder `outputs`, in place."""
    if outputs.embeds is not None:
        outputs.embeds = function(outputs.embeds)
    if getattr(outputs, "deepstack_features", None) is not None:
        outputs.deepstack_features = [function(features) for features in outputs.deepstack_features]
    return outputs


def flatten_features(features):
    """One item's or all items' features as `(rows, hidden_size)`, and each item's number of rows."""
    if isinstance(features, torch.Tensor) and features.ndim == 2:
        return features, torch.tensor([features.shape[0]], device=features.device)
    if isinstance(features, torch.Tensor):
        rows = features.reshape(-1, features.shape[-1])
        return rows, torch.full((features.shape[0],), features.shape[1], device=features.device)
    num_tokens = torch.tensor([len(item) for item in features], device=features[0].device)
    return torch.cat(list(features)), num_tokens


def merge_modality_outputs(outputs):
    """Flat `embeds` from per-item encoder outputs: the ones of the deprecated `get_*_features`, or outputs built with
    a per-item `pooler_output`. Returns `outputs` itself if they are already flat."""
    deepstack_features = getattr(outputs, "deepstack_features", None)
    per_item_deepstack = bool(deepstack_features) and isinstance(deepstack_features[0], (tuple, list))
    if getattr(outputs, "embeds", None) is not None and not per_item_deepstack:
        return outputs
    outputs = copy.copy(outputs)
    if not isinstance(outputs, MultimodalEmbeddingOutput) and outputs.pooler_output is not None:
        # plain attributes: a `BaseModelOutputWithPooling` built by users has no such fields
        outputs.embeds, outputs.num_tokens = flatten_features(outputs.pooler_output)
    if per_item_deepstack:
        outputs.deepstack_features = [torch.cat(list(features)) for features in deepstack_features]
    return outputs


def merge_mm_encoder_outputs(forward):
    """Lets `forward` take per-item `mm_encoder_outputs`, by merging them into the flat `embeds` it consumes. Only for
    backward compatibility, and deprecated."""

    @functools.wraps(forward)
    def wrapper(self, *args, mm_encoder_outputs=None, **kwargs):
        # Idefics' deprecated `mm_encoder_outputs` can be a bare tensor: only a dict of outputs is merged
        if isinstance(mm_encoder_outputs, dict) and mm_encoder_outputs:
            merged = {modality: merge_modality_outputs(outputs) for modality, outputs in mm_encoder_outputs.items()}
            per_item = [
                modality for modality, outputs in mm_encoder_outputs.items() if merged[modality] is not outputs
            ]
            if per_item and not is_torchdynamo_compiling():
                modality = per_item[0]
                logger.warning_once(
                    f"Passing per-item `mm_encoder_outputs['{modality}']` (from `get_{modality}_features`) is deprecated "
                    f"and will be removed in v5.40: pass the outputs of `get_{modality}_embeds`."
                )
            mm_encoder_outputs = merged
        return forward(self, *args, mm_encoder_outputs=mm_encoder_outputs, **kwargs)

    return wrapper
