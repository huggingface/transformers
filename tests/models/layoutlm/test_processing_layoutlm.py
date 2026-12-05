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

import tempfile
import unittest
from pathlib import Path
from unittest.mock import call, patch

from transformers import (
    AutoProcessor,
    AutoTokenizer,
    BertTokenizer,
    DataCollatorWithPadding,
    LayoutLMConfig,
    LayoutLMProcessor,
)
from transformers.testing_utils import require_pytesseract, require_tokenizers, require_torch, require_vision
from transformers.utils import is_vision_available


if is_vision_available():
    from PIL import Image


@require_tokenizers
@require_vision
class LayoutLMProcessorTest(unittest.TestCase):
    def setUp(self):
        self.vocab_tokens = [
            "[PAD]",
            "[UNK]",
            "[CLS]",
            "[SEP]",
            "[MASK]",
            "play",
            "##ing",
            "ball",
            "what",
            "red",
            "blue",
            "green",
        ]
        self.tokenizer = BertTokenizer(vocab={token: i for i, token in enumerate(self.vocab_tokens)})
        self.processor = LayoutLMProcessor(tokenizer=self.tokenizer)
        self.words = ["playing", "ball"]
        self.boxes = [[10, 20, 30, 40], [50, 60, 70, 80]]

    @require_torch
    def test_subword_boxes_and_model_inputs(self):
        import torch

        from transformers import LayoutLMModel

        inputs = self.processor(text=self.words, boxes=self.boxes, return_tensors="pt")
        self.assertEqual(set(inputs), {"input_ids", "token_type_ids", "attention_mask", "bbox"})
        self.assertEqual(set(self.processor.model_input_names), set(inputs))
        self.assertEqual(inputs.tokens(), ["[CLS]", "play", "##ing", "ball", "[SEP]"])
        self.assertEqual(inputs.bbox.tolist(), [[[0] * 4, self.boxes[0], self.boxes[0], self.boxes[1], [1000] * 4]])

        model = LayoutLMModel(
            LayoutLMConfig(
                vocab_size=len(self.tokenizer),
                hidden_size=16,
                num_attention_heads=2,
                num_hidden_layers=1,
                intermediate_size=32,
            )
        ).eval()
        with torch.no_grad():
            self.assertEqual(model(**inputs).last_hidden_state.shape, (1, 5, 16))

    def test_question_boxes_and_padding(self):
        for padding_side in ("left", "right"):
            with self.subTest(padding_side=padding_side):
                self.tokenizer.padding_side = padding_side
                inputs = self.processor(
                    text="what [SEP]", text_pair=self.words, boxes=self.boxes, padding="max_length", max_length=10
                )
                # The literal [SEP] in the question is distinct from the two inserted separators.
                boxes = [[0] * 4] * 3 + [[1000] * 4, self.boxes[0], self.boxes[0], self.boxes[1], [1000] * 4]
                padding_boxes = [[0] * 4] * 2
                self.assertEqual(
                    inputs.bbox, padding_boxes + boxes if padding_side == "left" else boxes + padding_boxes
                )

    def test_overflowing_pages_keep_their_boxes(self):
        pages = [["red", "ball", "blue", "green", "play"], ["playing"]]
        # Label boxes by page and word so reusing the first page's coordinates is visible.
        page_boxes = [[[i * 10] * 4 for i in range(1, 6)], [[200] * 4]]
        inputs = self.processor(
            text=["what", "what"],
            text_pair=pages,
            boxes=page_boxes,
            truncation="only_second",
            max_length=7,
            stride=1,
            padding=True,
            return_overflowing_tokens=True,
        )
        self.assertEqual(inputs.overflow_to_sample_mapping, [0, 0, 1])
        expected = [[10, 20, 30], [30, 40, 50], [200, 200]]
        for i, coords in enumerate(expected):
            with self.subTest(span=i):
                boxes = [box for seq_id, box in zip(inputs.sequence_ids(i), inputs.bbox[i]) if seq_id == 1]
                self.assertEqual(boxes, [[n] * 4 for n in coords])

    @require_pytesseract
    def test_image_ocr_and_precomputed_words(self):
        image = Image.new("RGB", (100, 50))
        questions = ["what", "what"]
        blank_page = {"text": [" "], "left": [0], "top": [0], "width": [100], "height": [50]}
        # A non-square page distinguishes horizontal from vertical normalization.
        page = {"text": self.words, "left": [1, 5], "top": [1, 3], "width": [2, 2], "height": [1, 1]}
        with patch("pytesseract.image_to_data", side_effect=[blank_page, page]) as ocr:
            from_image = self.processor(
                images=[image, image], text=questions, ocr_lang="deu", tesseract_config="--psm 6"
            )
            from_boxes = self.processor(
                images=[image, image], text=questions, text_pair=[[], self.words], boxes=[[], self.boxes]
            )
            self.assertEqual(ocr.call_args_list, [call(image, lang="deu", output_type="dict", config="--psm 6")] * 2)
        self.assertEqual(dict(from_image), dict(from_boxes))
        self.assertNotIn("pixel_values", from_image)
        blank = self.processor(text="what", text_pair=[], boxes=[])
        self.assertEqual(blank.tokens(), ["[CLS]", "what", "[SEP]", "[SEP]"])
        for key in blank:
            self.assertEqual(blank[key], from_image[key][0])

    @require_torch
    def test_empty_page_preserves_box_dimension(self):
        import torch

        blank = self.processor(text=[], boxes=[], add_special_tokens=False, return_tensors="pt")
        self.assertEqual(blank.input_ids.shape, (1, 0))
        self.assertEqual(blank.bbox.shape, (1, 0, 4))
        self.assertEqual(blank.bbox.dtype, torch.long)

    def test_dynamic_padding_of_document_boxes(self):
        pages = [self.words, ["red"]]
        boxes = [self.boxes, [[80, 60, 90, 70]]]
        collator = DataCollatorWithPadding(self.processor, return_tensors="np")
        for side in ("left", "right"):
            with self.subTest(padding_side=side):
                self.tokenizer.padding_side = side
                features = [self.processor(text=page, boxes=page_boxes) for page, page_boxes in zip(pages, boxes)]
                batch = collator(features)
                expected = self.processor(text=pages, boxes=boxes, padding=True)
                self.assertEqual({key: value.tolist() for key, value in batch.items()}, dict(expected))

    def test_box_count_must_match_document_words(self):
        with self.assertRaises(ValueError):
            self.processor(text=self.words, boxes=self.boxes[:1])
        with self.assertRaises(ValueError):
            self.processor(text=[self.words, self.words], boxes=[self.boxes])

    def test_invalid_box_coordinates(self):
        for box in ([0, 0, 1], [0, 0, 1001, 1], [10, 20, 5, 40], [0, 0, 0.5, 1]):
            with self.subTest(box=box), self.assertRaises(ValueError):
                self.processor(text=["ball"], boxes=[box])

    def test_legacy_checkpoint_and_roundtrip(self):
        with tempfile.TemporaryDirectory() as checkpoint, tempfile.TemporaryDirectory() as saved:
            LayoutLMConfig().save_pretrained(checkpoint)
            # Exercise the legacy config + vocab.txt layout, without any processor metadata.
            Path(checkpoint, "vocab.txt").write_text("\n".join(self.vocab_tokens) + "\n", encoding="utf-8")
            processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
            tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)

            self.assertIsInstance(processor, LayoutLMProcessor)
            self.assertIsInstance(tokenizer, BertTokenizer)
            self.assertEqual(dict(processor("playing ball")), dict(tokenizer("playing ball")))
            self.assertEqual(dict(processor("what", "playing ball")), dict(tokenizer("what", "playing ball")))
            self.assertEqual(
                dict(processor(text="what", text_pair="playing ball")), dict(tokenizer("what", "playing ball"))
            )
            texts = ["what", "playing ball"]
            batch = DataCollatorWithPadding(processor, return_tensors="np")([processor(text) for text in texts])
            self.assertEqual(
                {key: value.tolist() for key, value in batch.items()}, dict(tokenizer(texts, padding=True))
            )
            expected = processor(text=self.words, boxes=self.boxes)
            processor.save_pretrained(saved)
            reloaded = AutoProcessor.from_pretrained(saved, local_files_only=True)

            self.assertIsInstance(reloaded, LayoutLMProcessor)
            self.assertEqual(dict(reloaded(text=self.words, boxes=self.boxes)), dict(expected))
