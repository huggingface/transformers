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

import unittest

import numpy as np

from transformers import MistralContrastiveProcessor
from transformers.testing_utils import require_tokenizers, require_torch, require_vision
from transformers.utils import is_tokenizers_available

from ...test_processing_common import ProcessorTesterMixin


if is_tokenizers_available():
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    from transformers import TokenizersBackend


@require_vision
@require_torch
@require_tokenizers
class MistralContrastiveProcessorTest(ProcessorTesterMixin, unittest.TestCase):
    processor_class = MistralContrastiveProcessor
    videos_input_name = "pixel_values_videos"

    @classmethod
    def _setup_tokenizer(cls):
        # A tiny word-level tokenizer that, like the Tekken tokenizer of the checkpoint, appends EOS to every text
        vocab = {"<unk>": 0, "<s>": 1, "</s>": 2, "<pad>": 3}
        for word in "lower newer upper a photo of cat dog the image video sample text".split():
            vocab[word] = len(vocab)
        backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        backend.post_processor = processors.TemplateProcessing(
            single="<s> $A </s>", pair="<s> $A </s> $B </s>", special_tokens=[("<s>", 1), ("</s>", 2)]
        )
        return TokenizersBackend(
            tokenizer_object=backend, bos_token="<s>", eos_token="</s>", unk_token="<unk>", pad_token="<pad>"
        )

    def test_text_is_padded_and_ends_with_eos(self):
        processor = self.get_processor()
        inputs = processor(text=["a photo of a cat", "dog"], return_tensors="pt")
        self.assertEqual(inputs.input_ids.shape, inputs.attention_mask.shape)
        for ids, mask in zip(inputs.input_ids, inputs.attention_mask):
            self.assertEqual(ids[mask.bool()][-1].item(), processor.tokenizer.eos_token_id)

    def test_images_and_videos(self):
        processor = self.get_processor()
        images = [np.zeros((30, 60, 3), dtype=np.uint8), np.zeros((60, 30, 3), dtype=np.uint8)]
        videos = [np.zeros((20, 40, 40, 3), dtype=np.uint8)]
        inputs = processor(text=["a cat"], images=images, videos=videos, return_tensors="pt")
        self.assertEqual(
            set(inputs.keys()),
            {"input_ids", "attention_mask", "pixel_values", "image_sizes", "pixel_values_videos", "video_sizes"},
        )
        self.assertEqual(inputs.image_sizes.tolist(), [[224, 448], [448, 224]])
        self.assertEqual(tuple(inputs.pixel_values_videos.shape), (1, 16, 3, 224, 224))

    def test_videos_of_different_sizes_are_padded(self):
        processor = self.get_processor()
        videos = [np.zeros((20, 360, 640, 3), dtype=np.uint8), np.zeros((20, 640, 360, 3), dtype=np.uint8)]
        outputs = processor(videos=videos, return_tensors="pt")
        self.assertEqual(tuple(outputs.pixel_values_videos.shape), (2, 16, 3, 224, 224))
        self.assertEqual(outputs.video_sizes.tolist(), [[140, 224], [224, 140]])
