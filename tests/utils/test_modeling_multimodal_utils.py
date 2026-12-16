# Copyright 2026 The HuggingFace Team. All rights reserved.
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

import copy
import unittest

from parameterized import parameterized

from transformers import is_torch_available
from transformers.testing_utils import require_torch


if is_torch_available():
    import torch
    import torch.utils._pytree as pytree

    from transformers import PreTrainedConfig, PreTrainedModel
    from transformers.modeling_outputs import MultimodalEmbeddingOutput
    from transformers.utils import can_return_tuple

    class ToyConfig(PreTrainedConfig):
        def __init__(self, hidden_size=4, **kwargs):
            self.hidden_size = hidden_size
            super().__init__(**kwargs)

    class ToyPreTrainedModel(PreTrainedModel):
        config_class = ToyConfig
        base_model_prefix = "model"

    class ToyModel(ToyPreTrainedModel):
        """Encodes images of `num_tokens` tokens: `get_image_embeds` returns all their rows."""

        num_tokens = [2, 3]

        def __init__(self, config):
            super().__init__(config)
            self.proj = torch.nn.Linear(config.hidden_size, config.hidden_size)
            self.post_init()

        @can_return_tuple
        def get_image_embeds(self, pixel_values, **kwargs):
            return MultimodalEmbeddingOutput(
                last_hidden_state=pixel_values,
                embeds=self.proj(pixel_values),
                num_tokens=torch.tensor(self.num_tokens),
            )

    class ToyForConditionalGeneration(ToyPreTrainedModel):
        def __init__(self, config):
            super().__init__(config)
            self.model = ToyModel(config)
            self.post_init()

    class ToyForRetrieval(ToyPreTrainedModel):
        """A wrapper with its own config, like ColPali: it gets no getters."""

        base_model_prefix = "vlm"

        def __init__(self, config):
            super().__init__(config)
            self.vlm = ToyModel(ToyConfig(hidden_size=config.hidden_size))
            self.post_init()


@require_torch
class MultimodalGettersTest(unittest.TestCase):
    def setUp(self):
        self.pixel_values = torch.randn(5, 4)

    def test_head_gets_base_model_getters(self):
        model = ToyForConditionalGeneration(ToyConfig())
        expected = model.model.get_image_embeds(self.pixel_values)
        torch.testing.assert_close(model.get_image_embeds(self.pixel_values).embeds, expected.embeds)
        torch.testing.assert_close(model.get_image_features(self.pixel_values).embeds, expected.embeds)

    def test_getters_exist_only_where_the_base_model_has_them(self):
        model = ToyForConditionalGeneration(ToyConfig())
        self.assertFalse(hasattr(model, "get_video_embeds"))
        self.assertFalse(hasattr(model, "get_video_features"))
        self.assertFalse(hasattr(model.model, "get_audio_features"))

        wrapper = ToyForRetrieval(ToyConfig())
        self.assertFalse(hasattr(wrapper, "get_image_embeds"))
        self.assertFalse(hasattr(wrapper, "get_image_features"))

    @parameterized.expand(
        [
            ("tuple", [2, 3], tuple, [(2, 4), (3, 4)]),
            ("list", [2, 3], list, [(2, 4), (3, 4)]),
            ("flat", [2, 3], torch.Tensor, (5, 4)),
            ("stacked", [2, 2], torch.Tensor, (2, 2, 4)),
            ("padded", [2, 3], torch.Tensor, (2, 3, 4)),
        ]
    )
    def test_deprecated_getter_layouts(self, layout, num_tokens, container, shape):
        model = ToyModel(ToyConfig())
        model._deprecated_image_features_layout = layout
        model.num_tokens = num_tokens
        pixel_values = torch.randn(sum(num_tokens), 4)

        outputs = model.get_image_features(pixel_values)
        pooler_output = outputs.pooler_output
        self.assertIsInstance(pooler_output, container)
        if isinstance(pooler_output, torch.Tensor):
            self.assertEqual(tuple(pooler_output.shape), shape)
        else:
            self.assertEqual([tuple(item.shape) for item in pooler_output], shape)
        # `embeds` stays flat; key, index and tuple access give the old `pooler_output`
        self.assertEqual(tuple(outputs.embeds.shape), (sum(num_tokens), 4))
        self.assertIs(outputs["pooler_output"], pooler_output)
        self.assertIs(outputs[1], pooler_output)
        self.assertIsInstance(model.get_image_features(pixel_values, return_dict=False)[1], container)

    def test_deprecated_getter_layout_none_and_invalid(self):
        model = ToyModel(ToyConfig())
        model._deprecated_image_features_layout = None
        self.assertFalse(hasattr(model, "get_image_features"))
        model._deprecated_image_features_layout = "stack"
        with self.assertRaisesRegex(ValueError, "_deprecated_image_features_layout"):
            model.get_image_features(self.pixel_values)

    def test_deprecated_getter_outputs_copy_and_flatten(self):
        model = ToyModel(ToyConfig())
        model._deprecated_image_features_layout = "list"
        with torch.no_grad():
            outputs = model.get_image_features(self.pixel_values)
        self.assertIsInstance(copy.deepcopy(outputs).pooler_output, list)
        leaves, spec = pytree.tree_flatten(outputs)
        rebuilt = pytree.tree_unflatten(leaves, spec)
        torch.testing.assert_close(rebuilt.embeds, outputs.embeds)
