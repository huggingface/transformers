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

from numbers import Integral

from ...image_utils import ImageInput, make_flat_list_of_images
from ...processing_utils import ProcessorMixin
from ...tokenization_utils_base import BatchEncoding, PreTokenizedInput, TextInput
from ...utils import TensorType, auto_docstring, is_numpy_array, is_torch_tensor, to_py_obj


def _add_token_boxes(encoding, boxes, return_tensors):
    # tokenizer.pad can infer the tensor type from its inputs when return_tensors is unset.
    if return_tensors is None:
        if is_torch_tensor(encoding["input_ids"]):
            return_tensors = TensorType.PYTORCH
        elif is_numpy_array(encoding["input_ids"]):
            return_tensors = TensorType.NUMPY
    encoding["bbox"] = boxes
    encoding.convert_to_tensors(return_tensors)
    if return_tensors and encoding["input_ids"].shape[-1] == 0:
        encoding["bbox"] = encoding["bbox"].reshape((*encoding["input_ids"].shape, 4))
    return encoding


@auto_docstring
class LayoutLMProcessor(ProcessorMixin):
    def __init__(self, tokenizer, **kwargs):
        super().__init__(tokenizer, **kwargs)

    @auto_docstring
    def __call__(
        self,
        text: TextInput | PreTokenizedInput | list[TextInput] | list[PreTokenizedInput] | None = None,
        text_pair: TextInput | PreTokenizedInput | list[TextInput] | list[PreTokenizedInput] | None = None,
        *,
        images: ImageInput | None = None,
        boxes: list[list[int]] | list[list[list[int]]] | None = None,
        ocr_lang: str | None = None,
        tesseract_config: str | None = None,
        return_tensors: str | TensorType | None = None,
        **kwargs,
    ) -> BatchEncoding:
        r"""
        text (`str`, `list[str]` or `list[list[str]]`, *optional*):
            Document words when supplying boxes, or the question(s) when using OCR or passing document words in
            `text_pair`. Without images or boxes, text and text pairs are passed directly to the tokenizer.
        text_pair (`str`, `list[str]` or `list[list[str]]`, *optional*):
            For document question answering with precomputed boxes, the words of each document.
        images (`ImageInput`, *optional*):
            One document image or a batch. Tesseract extracts words and boxes when no boxes are provided.
        boxes (`list[list[int]]` or `list[list[list[int]]]`, *optional*):
            One normalized bounding box per document word, in (left, top, right, bottom) order on a 0–1000 scale.
        ocr_lang (`str`, *optional*):
            Tesseract language code to use when extracting words from images.
        tesseract_config (`str`, *optional*):
            Additional configuration flags for Tesseract.
        """
        if boxes is None and images is None:
            return self.tokenizer(text, text_pair=text_pair, return_tensors=return_tensors, **kwargs)

        if text_pair is not None and text is None:
            raise ValueError("Provide a question in text when supplying document words in text_pair.")

        questions = text if text_pair is not None else None
        words = text_pair if text_pair is not None else text
        pages = make_flat_list_of_images(images) if images is not None else None
        if boxes is None:
            if text_pair is not None:
                raise ValueError("Supply boxes for the words in text_pair, or omit text_pair to use OCR.")
            if not pages:
                raise ValueError("At least one document image is required for OCR.")
            from ...image_transforms import apply_tesseract

            questions = text
            words, boxes = [], []
            for image in pages:
                page_words, page_boxes = apply_tesseract(image, ocr_lang, tesseract_config)
                words.append(page_words)
                boxes.append(page_boxes)
        else:
            boxes = to_py_obj(boxes)

        if not isinstance(words, (list, tuple)):
            raise ValueError("Document words must be a pretokenized list of strings, or a batch of such lists.")
        is_batched = bool(words) and isinstance(words[0], (list, tuple))
        documents = words if is_batched else [words]
        document_boxes = boxes if is_batched else [boxes]
        if (
            not isinstance(document_boxes, (list, tuple))
            or len(documents) != len(document_boxes)
            or (pages is not None and len(pages) != len(documents))
        ):
            raise ValueError("The batch must contain the same number of documents, boxes and images (if supplied).")
        for page_words, page_boxes in zip(documents, document_boxes):
            if not isinstance(page_words, (list, tuple)) or not all(isinstance(word, str) for word in page_words):
                raise ValueError("Each document must be a pretokenized list of words.")
            if not isinstance(page_boxes, (list, tuple)) or len(page_words) != len(page_boxes):
                raise ValueError("Provide one bounding box for each document word.")
            for box in page_boxes:
                if (
                    not isinstance(box, (list, tuple))
                    or len(box) != 4
                    or not all(isinstance(x, Integral) for x in box)
                ):
                    raise ValueError("Each bounding box must contain four integer coordinates.")
                left, top, right, bottom = box
                if not (0 <= left <= right <= 1000 and 0 <= top <= bottom <= 1000):
                    raise ValueError(
                        "Expected normalized bounding boxes with 0 <= left <= right <= 1000 and 0 <= top <= bottom <= 1000."
                    )

        if questions is not None:
            questions = [questions] if isinstance(questions, str) else questions
            if (
                not isinstance(questions, (list, tuple))
                or len(questions) != len(documents)
                or not all(isinstance(question, str) for question in questions)
            ):
                raise ValueError("Provide one question string per document.")
            text = [question.split() for question in questions]
            text_pair = documents
        else:
            text = documents
            text_pair = None

        # Use explicit pairs even for a blank OCR page: the tokenizer's single-example path
        # interprets an empty second sequence as a missing second sequence.
        kwargs["is_split_into_words"] = True
        encoding = self.tokenizer(text, text_pair=text_pair, return_tensors=return_tensors, **kwargs)
        if not encoding.is_fast:
            raise ValueError("LayoutLM requires a fast tokenizer to align word-level boxes with tokens.")
        document_sequence = 1 if questions is not None else 0
        sample_mapping = encoding.get("overflow_to_sample_mapping", range(len(documents)))
        token_boxes = []
        for span, sample in zip(encoding.encodings, sample_mapping):
            span_boxes = []
            for token_id, sequence_id, word_id in zip(span.ids, span.sequence_ids, span.word_ids):
                if sequence_id == document_sequence:
                    span_boxes.append(document_boxes[sample][word_id])
                elif sequence_id is None and token_id == self.tokenizer.sep_token_id:
                    span_boxes.append([1000] * 4)
                else:
                    span_boxes.append([0] * 4)
            token_boxes.append(span_boxes)
        if not is_batched and return_tensors is None and not kwargs.get("return_overflowing_tokens"):
            # Match the tokenizer's single-example convention (return_length stays a list).
            encoding = BatchEncoding(
                {key: value[0] if isinstance(value[0], list) else value for key, value in encoding.items()},
                encoding.encodings,
            )
            token_boxes = token_boxes[0]
        return _add_token_boxes(encoding, token_boxes, return_tensors)

    def pad(
        self,
        encoded_inputs,
        padding=True,
        max_length=None,
        pad_to_multiple_of=None,
        padding_side=None,
        return_attention_mask=None,
        return_tensors=None,
        verbose=True,
    ):
        """Pad encoded inputs with the tokenizer, adding a zero bounding box for each padding token."""
        # Normalize the same two batch forms accepted by tokenizer.pad without modifying the input encodings.
        if isinstance(encoded_inputs, (list, tuple)) and encoded_inputs:
            if any("bbox" in item for item in encoded_inputs) and not all("bbox" in item for item in encoded_inputs):
                raise ValueError("Either every example in the batch must contain bbox, or none of them should.")
            encoded_inputs = {key: [item[key] for item in encoded_inputs] for key in encoded_inputs[0].keys()}
        features = dict(encoded_inputs)
        boxes = features.pop("bbox", None)
        ids = features.get("input_ids")
        padded = self.tokenizer.pad(
            features,
            padding=padding,
            max_length=max_length,
            pad_to_multiple_of=pad_to_multiple_of,
            padding_side=padding_side,
            return_attention_mask=return_attention_mask,
            return_tensors=return_tensors,
            verbose=verbose,
        )
        if boxes is None:
            return padded

        ids, boxes = to_py_obj(ids), to_py_obj(boxes)
        is_batched = bool(ids) and isinstance(ids[0], list)
        input_rows = ids if is_batched else [ids]
        box_rows = boxes if is_batched else [boxes]
        padded_rows = padded["input_ids"] if is_batched else [padded["input_ids"]]
        if len(box_rows) != len(input_rows) or any(len(b) != len(row) for b, row in zip(box_rows, input_rows)):
            raise ValueError("Each input token must have one bounding box before padding.")
        left_pad = (padding_side or self.tokenizer.padding_side) == "left"
        padded_boxes = []
        for row, row_boxes in zip(padded_rows, box_rows):
            extra = [[0, 0, 0, 0] for _ in range(len(row) - len(row_boxes))]
            padded_boxes.append(extra + row_boxes if left_pad else row_boxes + extra)
        if not isinstance(padded, BatchEncoding):
            padded = BatchEncoding(padded)
        return _add_token_boxes(padded, padded_boxes if is_batched else padded_boxes[0], return_tensors)

    @property
    def model_input_names(self):
        return [*self.tokenizer.model_input_names, "bbox"]


__all__ = ["LayoutLMProcessor"]
