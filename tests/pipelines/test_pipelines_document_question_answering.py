# Copyright 2022 The HuggingFace Team. All rights reserved.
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
from unittest.mock import patch

from transformers import (
    MODEL_FOR_DOCUMENT_QUESTION_ANSWERING_MAPPING,
    AutoTokenizer,
    BartConfig,
    BertTokenizer,
    DonutImageProcessor,
    DonutSwinConfig,
    LayoutLMConfig,
    LayoutLMForQuestionAnswering,
    LayoutLMv2ImageProcessorPil,
    VisionEncoderDecoderConfig,
    VisionEncoderDecoderModel,
    is_torch_available,
    is_vision_available,
)
from transformers.pipelines import DocumentQuestionAnsweringPipeline, pipeline
from transformers.pipelines.document_question_answering import apply_tesseract
from transformers.testing_utils import (
    is_pipeline_test,
    nested_simplify,
    require_detectron2,
    require_pytesseract,
    require_torch,
    require_torch_bf16,
    require_vision,
    slow,
)

from .test_pipelines_common import ANY


if is_torch_available():
    import torch

if is_vision_available():
    from PIL import Image

    from transformers.image_utils import load_image
else:

    class Image:
        @staticmethod
        def open(*args, **kwargs):
            pass

    def load_image(_):
        return None


# This is a pinned image from a specific revision of a document question answering space, hosted by HuggingFace,
# so we can expect it to be available.
INVOICE_URL = "https://huggingface.co/datasets/hf-internal-testing/transformers-synthetic-assets/resolve/main/images/invoice_docquery_a.png"


@is_pipeline_test
@require_torch
@require_vision
class DocumentQuestionAnsweringPipelineTests(unittest.TestCase):
    model_mapping = MODEL_FOR_DOCUMENT_QUESTION_ANSWERING_MAPPING

    @require_pytesseract
    @require_vision
    def get_test_pipeline(
        self,
        model,
        tokenizer=None,
        image_processor=None,
        feature_extractor=None,
        processor=None,
        dtype="float32",
    ):
        dqa_pipeline = DocumentQuestionAnsweringPipeline(
            model=model,
            tokenizer=tokenizer,
            feature_extractor=feature_extractor,
            image_processor=image_processor,
            processor=processor,
            dtype=dtype,
            max_new_tokens=20,
        )

        image = INVOICE_URL
        word_boxes = list(zip(*apply_tesseract(load_image(image), None, "")))
        question = "What is the placebo?"
        examples = [
            {
                "image": load_image(image),
                "question": question,
            },
            {
                "image": image,
                "question": question,
            },
            {
                "image": image,
                "question": question,
                "word_boxes": word_boxes,
            },
        ]
        return dqa_pipeline, examples

    def run_pipeline_test(self, dqa_pipeline, examples):
        outputs = dqa_pipeline(examples, top_k=2)
        self.assertEqual(
            outputs,
            [
                [
                    {"score": ANY(float), "answer": ANY(str), "start": ANY(int), "end": ANY(int)},
                    {"score": ANY(float), "answer": ANY(str), "start": ANY(int), "end": ANY(int)},
                ]
            ]
            * 3,
        )

    def test_layoutlm_word_boxes_across_spans(self):
        vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "what", "item", "##s", "total"]
        tokenizer = BertTokenizer(vocab={word: i for i, word in enumerate(vocab)})
        config = LayoutLMConfig(
            vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32
        )
        pipe = pipeline(
            "document-question-answering",
            model=LayoutLMForQuestionAnswering(config),
            tokenizer=tokenizer,
            image_processor=LayoutLMv2ImageProcessorPil(apply_ocr=False),
            device="cpu",
        )
        word_boxes = [("items", [1, 2, 3, 4]), ("total", [5, 6, 7, 8])]
        page = {"image": Image.new("RGB", (16, 16)), "question": "what", "word_boxes": word_boxes}
        spans = list(pipe.preprocess(page, max_seq_len=6, doc_stride=1))
        self.assertEqual([span["is_last"] for span in spans], [False, True])
        self.assertEqual(spans[0]["bbox"][0, 3:5].tolist(), [word_boxes[0][1], word_boxes[0][1]])
        self.assertEqual(spans[1]["bbox"][0, 3:5].tolist(), [word_boxes[0][1], word_boxes[1][1]])
        answer = pipe(page, max_seq_len=6, doc_stride=1)[0]
        words = [word for word, _ in word_boxes]
        self.assertEqual(answer["answer"], " ".join(words[answer["start"] : answer["end"] + 1]))

    @require_torch
    @require_detectron2
    @require_pytesseract
    def test_small_model_pt(self):
        dqa_pipeline = pipeline(
            "document-question-answering", model="hf-internal-testing/tiny-random-layoutlmv2-for-dqa-test"
        )
        image = INVOICE_URL
        question = "How many cats are there?"

        expected_output = [
            {"score": 0.0001, "answer": "oy 2312/2019", "start": 38, "end": 39},
            {"score": 0.0001, "answer": "oy 2312/2019 DUE", "start": 38, "end": 40},
        ]
        outputs = dqa_pipeline(image=image, question=question, top_k=2)
        self.assertEqual(nested_simplify(outputs, decimals=4), expected_output)

        outputs = dqa_pipeline({"image": image, "question": question}, top_k=2)
        self.assertEqual(nested_simplify(outputs, decimals=4), expected_output)

        # This image does not detect ANY text in it, meaning layoutlmv2 should fail.
        # Empty answer probably
        image = "./tests/fixtures/tests_samples/COCO/000000039769.png"
        outputs = dqa_pipeline(image=image, question=question, top_k=2)
        self.assertEqual(outputs, [])

        # We can optionally pass directly the words and bounding boxes
        image = "./tests/fixtures/tests_samples/COCO/000000039769.png"
        words = []
        boxes = []
        outputs = dqa_pipeline(image=image, question=question, words=words, boxes=boxes, top_k=2)
        self.assertEqual(outputs, [])

    @require_torch
    @require_torch_bf16
    @require_detectron2
    @require_pytesseract
    def test_small_model_pt_bf16(self):
        dqa_pipeline = pipeline(
            "document-question-answering",
            model="hf-internal-testing/tiny-random-layoutlmv2-for-dqa-test",
            dtype=torch.bfloat16,
        )
        image = INVOICE_URL
        question = "How many cats are there?"

        expected_output = [
            {"score": 0.0001, "answer": "oy 2312/2019", "start": 38, "end": 39},
            {"score": 0.0001, "answer": "oy 2312/2019 DUE", "start": 38, "end": 40},
        ]
        outputs = dqa_pipeline(image=image, question=question, top_k=2)
        self.assertEqual(nested_simplify(outputs, decimals=4), expected_output)

        outputs = dqa_pipeline({"image": image, "question": question}, top_k=2)
        self.assertEqual(nested_simplify(outputs, decimals=4), expected_output)

        # This image does not detect ANY text in it, meaning layoutlmv2 should fail.
        # Empty answer probably
        image = "./tests/fixtures/tests_samples/COCO/000000039769.png"
        outputs = dqa_pipeline(image=image, question=question, top_k=2)
        self.assertEqual(outputs, [])

        # We can optionally pass directly the words and bounding boxes
        image = "./tests/fixtures/tests_samples/COCO/000000039769.png"
        words = []
        boxes = []
        outputs = dqa_pipeline(image=image, question=question, words=words, boxes=boxes, top_k=2)
        self.assertEqual(outputs, [])

    @unittest.skip(reason="Enable this once hf-internal-testing/tiny-random-donut is implemented")
    @require_torch
    def test_small_model_pt_donut(self):
        dqa_pipeline = pipeline("document-question-answering", model="hf-internal-testing/tiny-random-donut")
        # dqa_pipeline = pipeline("document-question-answering", model="../tiny-random-donut")
        image = "https://huggingface.co/datasets/hf-internal-testing/transformers-synthetic-assets/resolve/main/images/invoicehome_template.png"
        question = "How many cats are there?"
        outputs = dqa_pipeline(image=image, question=question, top_k=2)
        self.assertEqual(
            nested_simplify(outputs, decimals=4), [{"score": 0.8799, "answer": "2"}, {"score": 0.296, "answer": "1"}]
        )

    @require_torch
    @require_vision
    def test_top_k_is_not_a_generation_parameter(self):
        # With a generative (Donut) model, `top_k` is still the number of answers, not the sampling parameter
        tokenizer = AutoTokenizer.from_pretrained("hf-internal-testing/tiny-random-bart")
        encoder = DonutSwinConfig(image_size=32, patch_size=4, embed_dim=8, depths=[1], num_heads=[1], window_size=2)
        decoder = BartConfig(
            vocab_size=len(tokenizer),
            d_model=8,
            encoder_layers=1,
            decoder_layers=1,
            encoder_attention_heads=1,
            decoder_attention_heads=1,
            encoder_ffn_dim=8,
            decoder_ffn_dim=8,
        )
        model = VisionEncoderDecoderModel(VisionEncoderDecoderConfig.from_encoder_decoder_configs(encoder, decoder))
        model.generation_config.decoder_start_token_id = tokenizer.bos_token_id
        dqa_pipeline = pipeline(
            "document-question-answering",
            model=model,
            tokenizer=tokenizer,
            image_processor=DonutImageProcessor(size={"height": 32, "width": 32}),
            top_k=2,
            max_new_tokens=3,
        )
        with patch.object(model, "generate", wraps=model.generate) as generate:
            _ = dqa_pipeline(image=Image.new("RGB", (32, 32)), question="What is this?")
        self.assertNotIn("top_k", generate.call_args.kwargs)
        self.assertEqual(generate.call_args.kwargs["max_new_tokens"], 3)
        self.assertEqual(dqa_pipeline._postprocess_params["top_k"], 2)

    @slow
    @require_torch
    @require_detectron2
    @require_pytesseract
    def test_large_model_pt(self):
        dqa_pipeline = pipeline(
            "document-question-answering",
            model="tiennvcs/layoutlmv2-base-uncased-finetuned-docvqa",
            revision="9977165",
        )
        image = INVOICE_URL
        question = "What is the invoice number?"

        outputs = dqa_pipeline(image=image, question=question, top_k=2)
        self.assertEqual(
            nested_simplify(outputs, decimals=4),
            [
                {"score": 0.9953, "answer": "SYN-2026-001", "start": 7, "end": 7},
                {"score": 0.0011, "answer": "Invoice No: SYN-2026-001", "start": 5, "end": 7},
            ],
        )

        outputs = dqa_pipeline({"image": image, "question": question}, top_k=2)
        self.assertEqual(
            nested_simplify(outputs, decimals=4),
            [
                {"score": 0.9953, "answer": "SYN-2026-001", "start": 7, "end": 7},
                {"score": 0.0011, "answer": "Invoice No: SYN-2026-001", "start": 5, "end": 7},
            ],
        )

        outputs = dqa_pipeline(
            [{"image": image, "question": question}, {"image": image, "question": question}], top_k=2
        )
        # two identical inputs, so this is the single-call result twice
        self.assertEqual(
            nested_simplify(outputs, decimals=4),
            [
                [
                    {"score": 0.9953, "answer": "SYN-2026-001", "start": 7, "end": 7},
                    {"score": 0.0011, "answer": "Invoice No: SYN-2026-001", "start": 5, "end": 7},
                ],
            ]
            * 2,
        )

    @slow
    @require_torch
    @require_detectron2
    @require_pytesseract
    def test_large_model_pt_chunk(self):
        dqa_pipeline = pipeline(
            "document-question-answering",
            model="tiennvcs/layoutlmv2-base-uncased-finetuned-docvqa",
            revision="9977165",
            max_seq_len=50,
        )
        image = INVOICE_URL
        question = "What is the invoice number?"

        outputs = dqa_pipeline(image=image, question=question, top_k=2)
        self.assertEqual(
            nested_simplify(outputs, decimals=4),
            [
                {"score": 0.9953, "answer": "SYN-2026-001", "start": 7, "end": 7},
                {"score": 0.9736, "answer": "SYN-2026-001", "start": 7, "end": 7},
            ],
        )

        outputs = dqa_pipeline({"image": image, "question": question}, top_k=2)
        self.assertEqual(
            nested_simplify(outputs, decimals=4),
            [
                {"score": 0.9953, "answer": "SYN-2026-001", "start": 7, "end": 7},
                {"score": 0.9736, "answer": "SYN-2026-001", "start": 7, "end": 7},
            ],
        )

        outputs = dqa_pipeline(
            [{"image": image, "question": question}, {"image": image, "question": question}], top_k=2
        )
        self.assertEqual(
            nested_simplify(outputs, decimals=4),
            [
                [
                    {"score": 0.9953, "answer": "SYN-2026-001", "start": 7, "end": 7},
                    {"score": 0.9736, "answer": "SYN-2026-001", "start": 7, "end": 7},
                ],
                [
                    {"score": 0.9953, "answer": "SYN-2026-001", "start": 7, "end": 7},
                    {"score": 0.9736, "answer": "SYN-2026-001", "start": 7, "end": 7},
                ],
            ],
        )

    @slow
    @require_torch
    @require_pytesseract
    @require_vision
    def test_large_model_pt_layoutlm(self):
        tokenizer = AutoTokenizer.from_pretrained(
            "impira/layoutlm-document-qa", revision="3dc6de3", add_prefix_space=True
        )
        dqa_pipeline = pipeline(
            "document-question-answering",
            model="impira/layoutlm-document-qa",
            tokenizer=tokenizer,
            revision="3dc6de3",
        )
        image = INVOICE_URL
        question = "What is the invoice number?"

        outputs = dqa_pipeline(image=image, question=question, top_k=2)
        self.assertEqual(
            nested_simplify(outputs, decimals=3),
            [
                {"score": 1.0, "answer": "SYN-2026-001", "start": 7, "end": 7},
                {"score": 0.0, "answer": "SYN-2026-001", "start": 7, "end": 7},
            ],
        )

        outputs = dqa_pipeline({"image": image, "question": question}, top_k=2)
        self.assertEqual(
            nested_simplify(outputs, decimals=3),
            [
                {"score": 1.0, "answer": "SYN-2026-001", "start": 7, "end": 7},
                {"score": 0.0, "answer": "SYN-2026-001", "start": 7, "end": 7},
            ],
        )

        outputs = dqa_pipeline(
            [{"image": image, "question": question}, {"image": image, "question": question}], top_k=2
        )
        self.assertEqual(
            nested_simplify(outputs, decimals=3),
            [
                [
                    {"score": 1.0, "answer": "SYN-2026-001", "start": 7, "end": 7},
                    {"score": 0.0, "answer": "SYN-2026-001", "start": 7, "end": 7},
                ],
                [
                    {"score": 1.0, "answer": "SYN-2026-001", "start": 7, "end": 7},
                    {"score": 0.0, "answer": "SYN-2026-001", "start": 7, "end": 7},
                ],
            ],
        )

        word_boxes = list(zip(*apply_tesseract(load_image(image), None, "")))

        # This model should also work if `image` is set to None
        outputs = dqa_pipeline({"image": None, "word_boxes": word_boxes, "question": question}, top_k=2)
        # the word_boxes path (image=None) is a different code path from the image one
        self.assertEqual(
            nested_simplify(outputs, decimals=3),
            [
                {"score": 1.0, "answer": "SYN-2026-001", "start": 7, "end": 7},
                {"score": 0.0, "answer": "SYN-2026-001", "start": 7, "end": 7},
            ],
        )

    @slow
    @require_torch
    @require_pytesseract
    @require_vision
    def test_large_model_pt_layoutlm_chunk(self):
        tokenizer = AutoTokenizer.from_pretrained(
            "impira/layoutlm-document-qa", revision="3dc6de3", add_prefix_space=True
        )
        dqa_pipeline = pipeline(
            "document-question-answering",
            model="impira/layoutlm-document-qa",
            tokenizer=tokenizer,
            revision="3dc6de3",
            max_seq_len=50,
        )
        image = INVOICE_URL
        question = "What is the invoice number?"

        outputs = dqa_pipeline(image=image, question=question, top_k=2)
        self.assertEqual(
            nested_simplify(outputs, decimals=4),
            [
                {"score": 0.9999, "answer": "SYN-2026-001", "start": 7, "end": 7},
                {"score": 0.0, "answer": "SYN-2026-001", "start": 7, "end": 7},
            ],
        )

        outputs = dqa_pipeline(
            [{"image": image, "question": question}, {"image": image, "question": question}], top_k=2
        )
        self.assertEqual(
            nested_simplify(outputs, decimals=4),
            [
                [
                    {"score": 0.9999, "answer": "SYN-2026-001", "start": 7, "end": 7},
                    {"score": 0.0, "answer": "SYN-2026-001", "start": 7, "end": 7},
                ],
                [
                    {"score": 0.9999, "answer": "SYN-2026-001", "start": 7, "end": 7},
                    {"score": 0.0, "answer": "SYN-2026-001", "start": 7, "end": 7},
                ],
            ],
        )

        word_boxes = list(zip(*apply_tesseract(load_image(image), None, "")))

        # This model should also work if `image` is set to None
        outputs = dqa_pipeline({"image": None, "word_boxes": word_boxes, "question": question}, top_k=2)
        self.assertEqual(
            nested_simplify(outputs, decimals=4),
            [
                {"score": 0.9999, "answer": "SYN-2026-001", "start": 7, "end": 7},
                {"score": 0.0, "answer": "SYN-2026-001", "start": 7, "end": 7},
            ],
        )

    @slow
    @require_torch
    def test_large_model_pt_donut(self):
        dqa_pipeline = pipeline(
            "document-question-answering",
            model="naver-clova-ix/donut-base-finetuned-docvqa",
            tokenizer=AutoTokenizer.from_pretrained("naver-clova-ix/donut-base-finetuned-docvqa"),
            image_processor="naver-clova-ix/donut-base-finetuned-docvqa",
        )

        image = INVOICE_URL
        question = "What is the invoice number?"
        outputs = dqa_pipeline(image=image, question=question, top_k=2)
        self.assertEqual(
            nested_simplify(outputs, decimals=4),
            [
                {"answer": "syn-2026-001"},
            ],
        )
