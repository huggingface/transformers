# Copyright 2020 The HuggingFace Team. All rights reserved.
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

import gc
import itertools
import logging
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import datasets
from huggingface_hub import delete_repo, snapshot_download
from huggingface_hub.errors import HfHubHTTPError

from transformers import (
    AutomaticSpeechRecognitionPipeline,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DistilBertForSequenceClassification,
    ImageTextToTextPipeline,
    MaskGenerationPipeline,
    TextClassificationPipeline,
    TextGenerationPipeline,
    pipeline,
)
from transformers.pipelines import PIPELINE_REGISTRY, REMOVED_TASKS, check_task, get_task
from transformers.pipelines.base import Pipeline, _pad, pad_collate_fn
from transformers.testing_utils import (
    TOKEN,
    USER,
    CaptureLogger,
    RequestCounter,
    backend_empty_cache,
    is_pipeline_test,
    is_staging_test,
    nested_simplify,
    require_peft,
    require_torch,
    require_torch_accelerator,
    require_torch_multi_accelerator,
    slow,
    torch_device,
)
from transformers.utils import direct_transformers_import, is_torch_available
from transformers.utils import logging as transformers_logging
from transformers.utils.chat_template_utils import Chat


sys.path.append(str(Path(__file__).parent.parent.parent / "utils"))

from test_module.custom_pipeline import PairClassificationPipeline  # noqa E402


logger = logging.getLogger(__name__)


PATH_TO_TRANSFORMERS = os.path.join(Path(__file__).parent.parent.parent, "src/transformers")


# Dynamically import the Transformers module to grab the attribute classes of the processor form their names.
transformers_module = direct_transformers_import(PATH_TO_TRANSFORMERS)


class ANY:
    def __init__(self, *_types):
        self._types = _types

    def __eq__(self, other):
        return isinstance(other, self._types)

    def __repr__(self):
        return f"ANY({', '.join(_type.__name__ for _type in self._types)})"


@is_pipeline_test
class CommonPipelineTest(unittest.TestCase):
    @require_torch
    def test_pipeline_iteration(self):
        from torch.utils.data import Dataset

        class MyDataset(Dataset):
            data = [
                "This is a test",
                "This restaurant is great",
                "This restaurant is awful",
            ]

            def __len__(self):
                return 3

            def __getitem__(self, i):
                return self.data[i]

        text_classifier = pipeline(task="text-classification", model="hf-internal-testing/tiny-random-distilbert")
        dataset = MyDataset()
        for output in text_classifier(dataset):
            self.assertEqual(output, {"label": ANY(str), "score": ANY(float)})

    @require_torch
    def test_check_task_auto_inference(self):
        pipe = pipeline(model="hf-internal-testing/tiny-random-distilbert")

        self.assertIsInstance(pipe, TextClassificationPipeline)

    @require_torch
    def test_pipeline_batch_size_global(self):
        pipe = pipeline(model="hf-internal-testing/tiny-random-distilbert")
        self.assertEqual(pipe._batch_size, None)
        self.assertEqual(pipe._num_workers, None)

        pipe = pipeline(model="hf-internal-testing/tiny-random-distilbert", batch_size=2, num_workers=1)
        self.assertEqual(pipe._batch_size, 2)
        self.assertEqual(pipe._num_workers, 1)

    @require_torch
    def test_pipeline_pathlike(self):
        pipe = pipeline(model="hf-internal-testing/tiny-random-distilbert")
        with tempfile.TemporaryDirectory() as d:
            pipe.save_pretrained(d)
            path = Path(d)
            newpipe = pipeline(task="text-classification", model=path)
        self.assertIsInstance(newpipe, TextClassificationPipeline)

    @require_torch
    def test_pipeline_override(self):
        class MyPipeline(TextClassificationPipeline):
            pass

        text_classifier = pipeline(model="hf-internal-testing/tiny-random-distilbert", pipeline_class=MyPipeline)

        self.assertIsInstance(text_classifier, MyPipeline)

    @require_torch
    def test_pipeline_tokenizer_tuple_respects_use_fast_override(self):
        text_classifier = pipeline(
            task="text-classification",
            model="hf-internal-testing/tiny-random-bert",
            tokenizer=("hf-internal-testing/tiny-random-bert", {"use_fast": False}),
        )

        self.assertIsInstance(text_classifier, TextClassificationPipeline)
        self.assertEqual(type(text_classifier.tokenizer).__name__, "BertTokenizer")

    def test_check_task(self):
        task = get_task("openai-community/gpt2")
        self.assertEqual(task, "text-generation")

        with self.assertRaises(RuntimeError):
            # Wrong framework
            get_task("espnet/siddhana_slurp_entity_asr_train_asr_conformer_raw_en_word_valid.acc.ave_10best")

    def test_check_task_deprecated_tasks(self):
        """
        Some tasks were deprecated, such as image-to-text. Models which had this pipeline tag can still be loaded
        through different tasks (in this case, image-text-to-text). This test verifies that there is an adequate
        warning and that the loaded pipeline is the one expected.
        """
        with self.assertWarnsRegex(UserWarning, "image-to-text has been removed"):
            normalized_task, _, _ = check_task("image-to-text")
        self.assertEqual(normalized_task, "image-text-to-text")

    def test_check_task_removed_tasks(self):
        """
        Same as above, except some pipelines were removed. This test verifies that the correct error is raised.
        """
        for task in [*REMOVED_TASKS, "translation_en_to_fr"]:
            with self.subTest(task=task), self.assertRaisesRegex(KeyError, "has been removed from transformers"):
                check_task(task)

    @staticmethod
    def _mock_hub_pipeline_tag(pipeline_tag):
        model_info = mock.Mock(pipeline_tag=pipeline_tag, library_name="transformers")
        return mock.patch(
            "transformers.pipelines.hf_api", return_value=mock.Mock(model_info=lambda *a, **k: model_info)
        )

    def test_get_task_deprecated_hub_tag(self):
        """
        Ensures that when a model has a deprecated pipeline tag, the correct task is returned in `get_task`.
        """
        with self._mock_hub_pipeline_tag("image-to-text"):
            with self.assertWarnsRegex(UserWarning, "image-to-text has been removed"):
                task = get_task("some/model")
        self.assertEqual(task, "image-text-to-text")

    def test_get_task_removed_hub_tag(self):
        """
        Same as above, but with removed tags.
        """
        for task in REMOVED_TASKS:
            with self.subTest(task=task), self._mock_hub_pipeline_tag(task):
                with self.assertRaisesRegex(KeyError, f"The task {task} has been removed from transformers"):
                    get_task("some/model")

    @require_torch
    def test_pipeline_deprecated_task_is_redirected(self):
        """
        Ensures that loading a model with a deprecated pipeline tag redirects to the correct task.
        """
        model_id = "hf-internal-testing/tiny-random-LlavaForConditionalGeneration"

        # Task passed explicitly
        with self.assertWarnsRegex(UserWarning, "image-to-text has been removed"):
            pipe = pipeline("image-to-text", model=model_id)
        self.assertIsInstance(pipe, ImageTextToTextPipeline)
        self.assertEqual(pipe.task, "image-text-to-text")

        # Task inferred from the Hub `pipeline_tag`
        with self._mock_hub_pipeline_tag("image-to-text"):
            with self.assertWarnsRegex(UserWarning, "image-to-text has been removed"):
                pipe = pipeline(model=model_id)
        self.assertIsInstance(pipe, ImageTextToTextPipeline)
        self.assertEqual(pipe.task, "image-text-to-text")

    def test_pipeline_removed_task_raises(self):
        """
        Same as above, except with removed tasks (should raise).
        """
        # Raises before any default model would be downloaded
        with self.assertRaisesRegex(KeyError, "The task summarization has been removed from transformers"):
            pipeline("summarization")

        # Task inferred from the Hub `pipeline_tag`
        with self._mock_hub_pipeline_tag("question-answering"):
            with self.assertRaisesRegex(KeyError, "The task question-answering has been removed from transformers"):
                pipeline(model="hf-internal-testing/tiny-random-bert")

    @require_torch
    def test_iterator_data(self):
        def data(n: int):
            for _ in range(n):
                yield "This is a test"

        pipe = pipeline(model="hf-internal-testing/tiny-random-distilbert")

        results = []
        for out in pipe(data(10)):
            self.assertEqual(nested_simplify(out), {"label": "LABEL_0", "score": 0.504})
            results.append(out)
        self.assertEqual(len(results), 10)

        # When using multiple workers on streamable data it should still work
        # This will force using `num_workers=1` with a warning for now.
        results = []
        for out in pipe(data(10), num_workers=2):
            self.assertEqual(nested_simplify(out), {"label": "LABEL_0", "score": 0.504})
            results.append(out)
        self.assertEqual(len(results), 10)

    @require_torch
    def test_generator_input_not_materialized(self):
        # Regression test for #47116: passing a generator must stream lazily rather than be pulled into a
        # list up front, which OOMs on large/streaming inputs.
        produced = 0

        def data(n: int):
            nonlocal produced
            for _ in range(n):
                produced += 1
                yield "This is a test"

        pipe = pipeline(model="hf-internal-testing/tiny-random-distilbert")

        outputs = pipe(data(1000))
        # A generator input returns a lazy iterator, not a fully materialized list of outputs.
        self.assertNotIsInstance(outputs, list)
        # Detecting chat-style inputs only peeks at the first item, so at most one element is consumed up
        # front (the old code did `list(inputs)`, draining all 1000 here).
        self.assertLessEqual(produced, 1)
        # Pulling only the first few outputs must not drain the whole generator.
        first = list(itertools.islice(outputs, 3))
        self.assertEqual(len(first), 3)
        self.assertLess(produced, 1000)

    @require_torch
    def test_chat_input_as_generator(self):
        # A single chat can be passed as a generator of messages; it is a bounded conversation that gets
        # detected and wrapped as a `Chat` (one input), matching the list-of-messages behavior. Downstream
        # tokenization does not understand `Chat` for text-classification, so we short-circuit `run_single`
        # and only assert on what it receives.
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello!"},
        ]

        class _Stop(Exception):
            pass

        captured = {}

        def spy(self, inputs, *args, **kwargs):
            captured["inputs"] = inputs
            raise _Stop

        pipe = pipeline(model="hf-internal-testing/tiny-random-distilbert")
        with mock.patch.object(Pipeline, "run_single", spy), self.assertRaises(_Stop):
            pipe(m for m in messages)

        self.assertIsInstance(captured["inputs"], Chat)
        self.assertEqual(captured["inputs"].messages, messages)

    @require_torch
    def test_chats_as_generator_wrapped_lazily(self):
        # A generator of chats (each a list of messages) is wrapped as `Chat` per item and streamed lazily,
        # rather than being materialized to a list of `Chat` up front like the list-of-chats case.
        chats = [
            [{"role": "user", "content": "Hello!"}],
            [{"role": "user", "content": "Goodbye!"}],
        ]

        captured = {}

        def fake_get_iterator(self, inputs, *args, **kwargs):
            captured["inputs"] = inputs
            return iter([])

        pipe = pipeline(model="hf-internal-testing/tiny-random-distilbert")
        with mock.patch.object(Pipeline, "get_iterator", fake_get_iterator):
            list(pipe(c for c in chats))

        # `get_iterator` receives a still-unconsumed generator; draining it here yields one `Chat` per item.
        streamed = list(captured["inputs"])
        self.assertEqual(len(streamed), 2)
        self.assertTrue(all(isinstance(chat, Chat) for chat in streamed))
        self.assertEqual(streamed[0].messages, chats[0])

    @require_torch
    def test_unbatch_attentions_hidden_states(self):
        model = DistilBertForSequenceClassification.from_pretrained(
            "hf-internal-testing/tiny-random-distilbert", output_hidden_states=True, output_attentions=True
        )
        tokenizer = AutoTokenizer.from_pretrained("hf-internal-testing/tiny-random-distilbert")
        text_classifier = TextClassificationPipeline(model=model, tokenizer=tokenizer)

        # Used to throw an error because `hidden_states` are a tuple of tensors
        # instead of the expected tensor.
        outputs = text_classifier(["This is great !"] * 20, batch_size=32)
        self.assertEqual(len(outputs), 20)

    @require_torch
    def test_dtype_property(self):
        import torch

        model_id = "hf-internal-testing/tiny-random-distilbert"

        # If dtype is specified in the pipeline constructor, the property should return that type
        pipe = pipeline(model=model_id, dtype=torch.float16)
        self.assertEqual(pipe.dtype, torch.float16)

        # If the underlying model changes dtype, the property should return the new type
        pipe.model.to(torch.bfloat16)
        self.assertEqual(pipe.dtype, torch.bfloat16)

        # If dtype is NOT specified in the pipeline constructor, the property should just return
        # the dtype of the underlying model (default)
        pipe = pipeline(model=model_id)
        self.assertEqual(pipe.dtype, torch.float32)

        # If underlying model doesn't have dtype property, simply return None
        pipe.model = None
        self.assertIsNone(pipe.dtype)

    @require_torch
    def test_auto_model_pipeline_registration_from_local_dir(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            snapshot_download("hf-internal-testing/tiny-random-custom-architecture", local_dir=tmp_dir)
            pipe = pipeline("text-generation", tmp_dir, trust_remote_code=True)

            self.assertIsInstance(pipe, TextGenerationPipeline)  # Assert successful load

    @require_peft
    @require_torch
    def test_pipeline_from_local_with_embedded_adapter(self):
        """
        Test for issue #43746: Only overwrite the pretrained_model_name_or_path if needed with adapter.

        This test ensures that when a pipeline loads from a local directory that contains a base model
        with an embedded adapter (i.e., it has a config.json file), the path should NOT be overwritten
        with the base_model_name_or_path from the adapter config. The fix is applied in
        src/transformers/pipelines/__init__.py in the pipeline function.
        """
        peft_test_model = "peft-internal-testing/tiny-OPTForCausalLM-lora"
        transformers_test_model = "hf-internal-testing/tiny-random-OPTForCausalLM"

        # Create a temporary directory with a complete adapter model structure
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_dir = Path(tmp_dir)

            # Save the model and adapter locally
            from transformers import AutoConfig, AutoModel

            config = AutoConfig.from_pretrained(transformers_test_model)
            model = AutoModel.from_pretrained(transformers_test_model)
            adapter_model = AutoModel.from_pretrained(peft_test_model)
            config.save_pretrained(tmp_dir)
            model.save_pretrained(tmp_dir)
            adapter_model.save_pretrained(tmp_dir)

            # Overwrite the base_model_name_or_path to an invalid value that
            # would cause the pipeline load to fail later
            import json

            from transformers.utils import ADAPTER_CONFIG_NAME

            adapter_config_path = tmp_dir / ADAPTER_CONFIG_NAME
            with open(adapter_config_path, "r", encoding="utf-8") as handle:
                adapter_config = json.load(handle)
            adapter_config["base_model_name_or_path"] = "some/model/that/does/not/exist"
            with open(adapter_config_path, "w", encoding="utf-8") as handle:
                json.dump(adapter_config, handle)

            # Load from the saved path and make sure it actually loads despite
            # the invalid adapter config path
            pipeline("text-generation", tmp_dir)


@is_pipeline_test
@require_torch
class PipelineScikitCompatTest(unittest.TestCase):
    def test_pipeline_predict(self):
        data = ["This is a test"]

        text_classifier = pipeline(task="text-classification", model="hf-internal-testing/tiny-random-distilbert")

        expected_output = [{"label": ANY(str), "score": ANY(float)}]
        actual_output = text_classifier.predict(data)
        self.assertEqual(expected_output, actual_output)

    def test_pipeline_transform(self):
        data = ["This is a test"]

        text_classifier = pipeline(task="text-classification", model="hf-internal-testing/tiny-random-distilbert")

        expected_output = [{"label": ANY(str), "score": ANY(float)}]
        actual_output = text_classifier.transform(data)
        self.assertEqual(expected_output, actual_output)


@is_pipeline_test
class PipelinePadTest(unittest.TestCase):
    @require_torch
    def test_pipeline_padding(self):
        import torch

        items = [
            {
                "label": "label1",
                "input_ids": torch.LongTensor([[1, 23, 24, 2]]),
                "attention_mask": torch.LongTensor([[0, 1, 1, 0]]),
            },
            {
                "label": "label2",
                "input_ids": torch.LongTensor([[1, 23, 24, 43, 44, 2]]),
                "attention_mask": torch.LongTensor([[0, 1, 1, 1, 1, 0]]),
            },
        ]

        self.assertEqual(_pad(items, "label", 0, "right"), ["label1", "label2"])
        self.assertTrue(
            torch.allclose(
                _pad(items, "input_ids", 10, "right"),
                torch.LongTensor([[1, 23, 24, 2, 10, 10], [1, 23, 24, 43, 44, 2]]),
            )
        )
        self.assertTrue(
            torch.allclose(
                _pad(items, "input_ids", 10, "left"),
                torch.LongTensor([[10, 10, 1, 23, 24, 2], [1, 23, 24, 43, 44, 2]]),
            )
        )
        empty = [{"input_ids": torch.LongTensor([[]])}, {"input_ids": torch.LongTensor([[1, 2]])}]
        self.assertTrue(torch.equal(_pad(empty, "input_ids", 10, "left"), torch.LongTensor([[10, 10], [1, 2]])))
        self.assertTrue(
            torch.allclose(
                _pad(items, "attention_mask", 0, "right"), torch.LongTensor([[0, 1, 1, 0, 0, 0], [0, 1, 1, 1, 1, 0]])
            )
        )

    @require_torch
    def test_pipeline_multiaxis_position_ids(self):
        import torch

        for axes in (2, 3):
            for batch_size in (2, 3):
                for side in ("left", "right"):
                    items = [
                        {"position_ids": torch.arange(axes * (4 + i)).reshape(axes, 1, 4 + i) + i * 100}
                        for i in range(batch_size)
                    ]
                    actual = _pad(items, "position_ids", 0, side)
                    expected = torch.zeros((axes, batch_size, 3 + batch_size), dtype=torch.long)
                    for i, item in enumerate(items):
                        positions = item["position_ids"][:, 0]
                        length = positions.shape[-1]
                        if side == "left":
                            expected[:, i, -length:] = positions
                        else:
                            expected[:, i, :length] = positions
                    torch.testing.assert_close(actual, expected)

    @require_torch
    def test_pipeline_padding_text_left_and_audio_features_right(self):
        import torch

        tokenizer = mock.Mock(pad_token_id=0, padding_side="left", model_input_names=["input_ids", "attention_mask"])
        feature_extractor = mock.Mock(padding_value=0.0, padding_side="right", model_input_names=["input_features"])
        items = [
            {
                "input_ids": torch.LongTensor([[5]]),
                "attention_mask": torch.LongTensor([[1]]),
                "input_features": torch.ones(1, 1, 2),
                "input_features_mask": torch.LongTensor([[1]]),
            },
            {
                "input_ids": torch.LongTensor([[5, 6]]),
                "attention_mask": torch.LongTensor([[1, 1]]),
                "input_features": torch.ones(1, 2, 2),
                "input_features_mask": torch.LongTensor([[1, 1]]),
            },
        ]

        batch = pad_collate_fn(tokenizer, feature_extractor)(items)
        self.assertTrue(torch.equal(batch["input_ids"], torch.LongTensor([[0, 5], [5, 6]])))
        self.assertTrue(torch.equal(batch["attention_mask"], torch.LongTensor([[0, 1], [1, 1]])))
        self.assertTrue(torch.equal(batch["input_features"][:, :, 0], torch.tensor([[1.0, 0.0], [1.0, 1.0]])))
        self.assertTrue(torch.equal(batch["input_features_mask"], torch.LongTensor([[1, 0], [1, 1]])))

    @require_torch
    def test_pipeline_image_padding(self):
        import torch

        items = [
            {
                "label": "label1",
                "pixel_values": torch.zeros((1, 3, 10, 10)),
            },
            {
                "label": "label2",
                "pixel_values": torch.zeros((1, 3, 10, 10)),
            },
        ]

        self.assertEqual(_pad(items, "label", 0, "right"), ["label1", "label2"])
        self.assertTrue(
            torch.allclose(
                _pad(items, "pixel_values", 10, "right"),
                torch.zeros((2, 3, 10, 10)),
            )
        )

    @require_torch
    def test_pipeline_variable_image_padding(self):
        import torch

        tokenizer = mock.Mock(pad_token_id=0, padding_side="left", model_input_names=["input_ids"])
        image_processor = mock.Mock(
            padding_value=0,
            padding_side=None,
            model_input_names=["pixel_values", "pixel_attention_mask"],
        )

        for mask_shape in ((), (2, 2)):
            items = [
                {
                    "pixel_values": torch.full((1, n, 3, 2, 2), float(n)),
                    "pixel_attention_mask": torch.ones((1, n) + mask_shape, dtype=torch.bool),
                }
                for n in (1, 3)
            ]

            for reverse in (False, True):
                with self.subTest(mask_shape=mask_shape, reverse=reverse):
                    batch = pad_collate_fn(tokenizer, image_processor)(items[::-1] if reverse else items)

                    for key in ("pixel_values", "pixel_attention_mask"):
                        padded = torch.cat([items[0][key], torch.zeros_like(items[1][key][:, 1:])], dim=1)
                        expected = torch.cat([padded, items[1][key]], dim=0)
                        self.assertTrue(torch.equal(batch[key], expected.flip(0) if reverse else expected), key)

    @require_torch
    def test_pipeline_offset_mapping(self):
        import torch

        items = [
            {
                "offset_mappings": torch.zeros([1, 11, 2], dtype=torch.long),
            },
            {
                "offset_mappings": torch.zeros([1, 4, 2], dtype=torch.long),
            },
        ]

        self.assertTrue(
            torch.allclose(
                _pad(items, "offset_mappings", 0, "right"),
                torch.zeros((2, 11, 2), dtype=torch.long),
            ),
        )


@is_pipeline_test
class PipelineUtilsTest(unittest.TestCase):
    @require_torch
    def test_pipeline_dataset(self):
        from transformers.pipelines.pt_utils import PipelineDataset

        dummy_dataset = [0, 1, 2, 3]

        def add(number, extra=0):
            return number + extra

        dataset = PipelineDataset(dummy_dataset, add, {"extra": 2})
        self.assertEqual(len(dataset), 4)
        outputs = [dataset[i] for i in range(4)]
        self.assertEqual(outputs, [2, 3, 4, 5])

    @require_torch
    def test_pipeline_iterator(self):
        from transformers.pipelines.pt_utils import PipelineIterator

        dummy_dataset = [0, 1, 2, 3]

        def add(number, extra=0):
            return number + extra

        dataset = PipelineIterator(dummy_dataset, add, {"extra": 2})
        self.assertEqual(len(dataset), 4)

        outputs = list(dataset)
        self.assertEqual(outputs, [2, 3, 4, 5])

    @require_torch
    def test_pipeline_iterator_no_len(self):
        from transformers.pipelines.pt_utils import PipelineIterator

        def dummy_dataset():
            yield from range(4)

        def add(number, extra=0):
            return number + extra

        dataset = PipelineIterator(dummy_dataset(), add, {"extra": 2})
        with self.assertRaises(TypeError):
            len(dataset)

        outputs = list(dataset)
        self.assertEqual(outputs, [2, 3, 4, 5])

    @require_torch
    def test_pipeline_batch_unbatch_iterator(self):
        from transformers.pipelines.pt_utils import PipelineIterator

        dummy_dataset = [{"id": [0, 1, 2]}, {"id": [3]}]

        def add(number, extra=0):
            return {"id": [i + extra for i in number["id"]]}

        dataset = PipelineIterator(dummy_dataset, add, {"extra": 2}, loader_batch_size=3)

        outputs = list(dataset)
        self.assertEqual(outputs, [{"id": 2}, {"id": 3}, {"id": 4}, {"id": 5}])

    @require_torch
    def test_pipeline_batch_unbatch_iterator_tensors(self):
        import torch

        from transformers.pipelines.pt_utils import PipelineIterator

        dummy_dataset = [{"id": torch.LongTensor([[10, 20], [0, 1], [0, 2]])}, {"id": torch.LongTensor([[3]])}]

        def add(number, extra=0):
            return {"id": number["id"] + extra}

        dataset = PipelineIterator(dummy_dataset, add, {"extra": 2}, loader_batch_size=3)

        outputs = list(dataset)
        self.assertEqual(
            nested_simplify(outputs), [{"id": [[12, 22]]}, {"id": [[2, 3]]}, {"id": [[2, 4]]}, {"id": [[5]]}]
        )

    @require_torch
    def test_pipeline_batch_unbatch_iterator_len(self):
        # Regression test for https://github.com/huggingface/transformers/issues/51950
        from torch.utils.data import DataLoader

        from transformers.pipelines.pt_utils import PipelineIterator

        dataloader = DataLoader(list(range(10)), batch_size=3, collate_fn=lambda items: {"id": items})

        def add(number, extra=0):
            return {"id": [i + extra for i in number["id"]]}

        dataset = PipelineIterator(dataloader, add, {"extra": 2}, loader_batch_size=3)
        # The loader yields 4 batches, but the iterator unrolls them into 10 items
        self.assertEqual(len(dataset), 10)

        outputs = list(dataset)
        self.assertEqual(outputs, [{"id": i + 2} for i in range(10)])

    @require_torch
    def test_pipeline_pack_iterator_len_no_length_warning(self):
        # `len()` must not reach the `DataLoader`: torch then warns once the chunk dataset yields more items
        # (chunks) than its reported length (inputs). This happens at the default batch size of 1.
        import warnings

        from torch.utils.data import DataLoader

        from transformers.pipelines.pt_utils import PipelineChunkIterator, PipelinePackIterator

        def preprocess_chunk(n: int):
            yield {"id": n, "is_last": False}
            yield {"id": n, "is_last": True}

        dataset = PipelineChunkIterator([0, 1], preprocess_chunk, {})
        dataloader = DataLoader(dataset, batch_size=1, collate_fn=lambda items: items[0])
        packed = PipelinePackIterator(dataloader, lambda item: item, {}, loader_batch_size=1)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertEqual(len(packed), 2)
            outputs = list(packed)
        self.assertEqual(outputs, [[{"id": 0}, {"id": 0}], [{"id": 1}, {"id": 1}]])
        self.assertFalse(any("Length of IterableDataset" in str(w.message) for w in caught))

    @require_torch
    def test_pipeline_chunk_iterator(self):
        from transformers.pipelines.pt_utils import PipelineChunkIterator

        def preprocess_chunk(n: int):
            yield from range(n)

        dataset = [2, 3]

        dataset = PipelineChunkIterator(dataset, preprocess_chunk, {}, loader_batch_size=3)

        outputs = list(dataset)

        self.assertEqual(outputs, [0, 1, 0, 1, 2])

    @require_torch
    def test_pipeline_pack_iterator(self):
        from transformers.pipelines.pt_utils import PipelinePackIterator

        def pack(item):
            return {"id": item["id"] + 1, "is_last": item["is_last"]}

        dataset = [
            {"id": 0, "is_last": False},
            {"id": 1, "is_last": True},
            {"id": 0, "is_last": False},
            {"id": 1, "is_last": False},
            {"id": 2, "is_last": True},
        ]

        dataset = PipelinePackIterator(dataset, pack, {})

        outputs = list(dataset)
        self.assertEqual(
            outputs,
            [
                [
                    {"id": 1},
                    {"id": 2},
                ],
                [
                    {"id": 1},
                    {"id": 2},
                    {"id": 3},
                ],
            ],
        )

    @require_torch
    def test_pipeline_pack_unbatch_iterator(self):
        from transformers.pipelines.pt_utils import PipelinePackIterator

        dummy_dataset = [{"id": [0, 1, 2], "is_last": [False, True, False]}, {"id": [3], "is_last": [True]}]

        def add(number, extra=0):
            return {"id": [i + extra for i in number["id"]], "is_last": number["is_last"]}

        dataset = PipelinePackIterator(dummy_dataset, add, {"extra": 2}, loader_batch_size=3)

        outputs = list(dataset)
        self.assertEqual(outputs, [[{"id": 2}, {"id": 3}], [{"id": 4}, {"id": 5}]])

        # is_false Across batch
        dummy_dataset = [{"id": [0, 1, 2], "is_last": [False, False, False]}, {"id": [3], "is_last": [True]}]

        def add(number, extra=0):
            return {"id": [i + extra for i in number["id"]], "is_last": number["is_last"]}

        dataset = PipelinePackIterator(dummy_dataset, add, {"extra": 2}, loader_batch_size=3)

        outputs = list(dataset)
        self.assertEqual(outputs, [[{"id": 2}, {"id": 3}, {"id": 4}, {"id": 5}]])

    def test_pipeline_negative_device(self):
        # To avoid regressing, pipeline used to accept device=-1
        classifier = pipeline("text-generation", "hf-internal-testing/tiny-random-bert", device=-1)

        expected_output = [{"generated_text": ANY(str)}]
        actual_output = classifier("Test input.")
        self.assertEqual(expected_output, actual_output)

    @require_torch_accelerator
    def test_pipeline_no_device(self):
        # Test when no device is passed to pipeline
        import torch

        from transformers import AutoModelForCausalLM

        tokenizer = AutoTokenizer.from_pretrained("hf-internal-testing/tiny-random-bert")
        # Case 1: Model is manually moved to device
        model = AutoModelForCausalLM.from_pretrained("hf-internal-testing/tiny-random-bert", dtype=torch.float16).to(
            torch_device
        )
        model_device = model.device
        pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)
        self.assertEqual(pipe.model.device, model_device)
        # Case 2: Model is loaded by accelerate
        model = AutoModelForCausalLM.from_pretrained(
            "hf-internal-testing/tiny-random-bert", device_map=torch_device, dtype=torch.float16
        )
        model_device = model.device
        pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)
        self.assertEqual(pipe.model.device, model_device)
        # Case 3: device_map is passed to model and device is passed to pipeline
        model = AutoModelForCausalLM.from_pretrained(
            "hf-internal-testing/tiny-random-bert", device_map=torch_device, dtype=torch.float16
        )
        with self.assertRaises(ValueError):
            pipe = pipeline("text-generation", model=model, device="cpu", tokenizer=tokenizer)

    @require_torch_accelerator
    def test_pipeline_single_device_device_map(self):
        # A single-device `device_map` must not be overridden by the pipeline's fallback to device 0
        import torch

        pipe = pipeline("text-generation", model="hf-internal-testing/tiny-random-bert", device_map="cpu")
        self.assertEqual(pipe.model.device, torch.device("cpu"))

    @require_torch_multi_accelerator
    def test_pipeline_device_not_equal_model_device(self):
        # Test when device ids are different, pipeline should move the model to the passed device id
        import torch

        from transformers import AutoModelForCausalLM

        tokenizer = AutoTokenizer.from_pretrained("hf-internal-testing/tiny-random-bert")
        model_device = f"{torch_device}:1"
        model = AutoModelForCausalLM.from_pretrained("hf-internal-testing/tiny-random-bert", dtype=torch.float16).to(
            model_device
        )
        target_device = f"{torch_device}:0"
        self.assertNotEqual(model_device, target_device)
        pipe = pipeline("text-generation", model=model, device=target_device, tokenizer=tokenizer)
        self.assertEqual(pipe.model.device, torch.device(target_device))

    def test_supported_tasks_default_models(self):
        from transformers.pipelines import SUPPORTED_TASKS
        from transformers.pipelines.base import get_default_model_and_revision

        with mock.patch("transformers.pipelines.resolve_revision", side_effect=StopIteration) as mock_resolve:
            with self.assertRaises(StopIteration):
                pipeline("any-to-any")
        mock_resolve.assert_called_once()
        self.assertEqual(mock_resolve.call_args.args[:2], ("google/gemma-3n-E4B-it", "c1221e9"))

        for task, task_dict in SUPPORTED_TASKS.items():
            with self.subTest(task=task):
                default = get_default_model_and_revision(task_dict, None)
                self.assertIsInstance(default, tuple)
                model_id, revision = default
                self.assertIsInstance(model_id, str)
                self.assertIsInstance(revision, str)
                self.assertNotIn("tf", task_dict)

    @slow
    @require_torch
    def test_load_default_pipelines_pt(self):
        import torch

        from transformers.pipelines import SUPPORTED_TASKS

        set_seed_fn = lambda: torch.manual_seed(0)  # noqa: E731
        for task in SUPPORTED_TASKS:
            if task == "table-question-answering":
                # test table in separate test due to more dependencies
                continue

            self.check_default_pipeline(task, set_seed_fn, self.check_models_equal_pt)

            # clean-up as much as possible GPU memory occupied by PyTorch
            gc.collect()
            backend_empty_cache(torch_device)

    @slow
    @require_torch
    def test_load_default_pipelines_pt_table_qa(self):
        import torch

        set_seed_fn = lambda: torch.manual_seed(0)  # noqa: E731
        self.check_default_pipeline("table-question-answering", set_seed_fn, self.check_models_equal_pt)

        # clean-up as much as possible GPU memory occupied by PyTorch
        gc.collect()
        backend_empty_cache(torch_device)

    @slow
    @require_torch
    @require_torch_accelerator
    def test_pipeline_accelerator(self):
        pipe = pipeline("text-generation", device=torch_device)
        _ = pipe("Hello")

    @slow
    @require_torch
    @require_torch_accelerator
    def test_pipeline_accelerator_indexed(self):
        pipe = pipeline("text-generation", device=torch_device)
        _ = pipe("Hello")

    @slow
    @require_torch
    def test_bc_torch_device(self):
        import torch

        from transformers.pipelines import get_supported_tasks

        for task in get_supported_tasks():
            # Check that it works for all dtypes
            for dtype in ["float16", "bfloat16", "float32", "auto", torch.float16, torch.bfloat16, torch.float32]:
                pipe_torch_dtype = pipeline(task, torch_dtype=dtype)
                pipe_dtype = pipeline(task, dtype=dtype)
                # Make sure all parameters have the same dtype
                for (k1, v1), (k2, v2) in zip(
                    pipe_torch_dtype.model.named_parameters(), pipe_dtype.model.named_parameters()
                ):
                    self.assertEqual(k1, k2)
                    self.assertEqual(v1.dtype, v2.dtype)

                pipe_torch_dtype = pipeline(task, model_kwargs={"torch_dtype": dtype})
                pipe_dtype = pipeline(task, model_kwargs={"dtype": dtype})
                # Make sure all parameters have the same dtype
                for (k1, v1), (k2, v2) in zip(
                    pipe_torch_dtype.model.named_parameters(), pipe_dtype.model.named_parameters()
                ):
                    self.assertEqual(k1, k2)
                    self.assertEqual(v1.dtype, v2.dtype)

    def check_default_pipeline(self, task, set_seed_fn, check_models_equal_fn):
        from transformers.pipelines import SUPPORTED_TASKS, pipeline

        task_dict = SUPPORTED_TASKS[task]
        # test to compare pipeline to manually loading the respective model
        model = None
        relevant_auto_classes = task_dict["pt"]

        if len(relevant_auto_classes) == 0:
            # task has no default
            self.skipTest(f"{task} in pytorch has no default")

        # by default use first class
        auto_model_cls = relevant_auto_classes[0]

        # retrieve correct model ids
        model_id, revision = task_dict["default"]["model"]

        model_ids = [model_id]
        revisions = [revision]
        tasks = [task]

        # check for equality
        for model_id, revision, task in zip(model_ids, revisions, tasks):
            # load default model
            try:
                set_seed_fn()
                model = auto_model_cls.from_pretrained(model_id, revision=revision)
            except ValueError:
                # first auto class is possible not compatible with model, go to next model class
                auto_model_cls = relevant_auto_classes[1]
                set_seed_fn()
                model = auto_model_cls.from_pretrained(model_id, revision=revision)

            # load default pipeline
            set_seed_fn()
            default_pipeline = pipeline(task)

            # compare pipeline model with default model
            models_are_equal = check_models_equal_fn(default_pipeline.model, model)
            self.assertTrue(models_are_equal, f"{task} model doesn't match pipeline.")

    def check_models_equal_pt(self, model1, model2):
        models_are_equal = True
        for model1_p, model2_p in zip(model1.parameters(), model2.parameters()):
            if model1_p.data.ne(model2_p.data).sum() > 0:
                models_are_equal = False

        return models_are_equal


class CustomPipeline(Pipeline):
    def _sanitize_parameters(self, **kwargs):
        preprocess_kwargs = {}
        if "maybe_arg" in kwargs:
            preprocess_kwargs["maybe_arg"] = kwargs["maybe_arg"]
        return preprocess_kwargs, {}, {}

    def preprocess(self, text, maybe_arg=2):
        input_ids = self.tokenizer(text, return_tensors="pt")
        return input_ids

    def _forward(self, model_inputs):
        outputs = self.model(**model_inputs)
        return outputs

    def postprocess(self, model_outputs):
        return model_outputs["logits"].softmax(-1).numpy()


@is_pipeline_test
class CustomPipelineTest(unittest.TestCase):
    def test_warning_logs(self):
        transformers_logging.set_verbosity_debug()
        logger_ = transformers_logging.get_logger("transformers.pipelines.base")

        alias = "text-classification"
        # Get the original task, so we can restore it at the end.
        # (otherwise the subsequential tests in `TextClassificationPipelineTests` will fail)
        _, original_task, _ = PIPELINE_REGISTRY.check_task(alias)

        try:
            with CaptureLogger(logger_) as cm:
                PIPELINE_REGISTRY.register_pipeline(alias, PairClassificationPipeline)
            self.assertIn(f"{alias} is already registered", cm.out)
        finally:
            # restore
            PIPELINE_REGISTRY.supported_tasks[alias] = original_task

    def test_register_pipeline(self):
        PIPELINE_REGISTRY.register_pipeline(
            "custom-text-classification",
            pipeline_class=PairClassificationPipeline,
            pt_model=AutoModelForSequenceClassification if is_torch_available() else None,
            default={"model": ("hf-internal-testing/tiny-random-distilbert", "2ef615d")},
            type="text",
        )
        assert "custom-text-classification" in PIPELINE_REGISTRY.get_supported_tasks()

        _, task_def, _ = PIPELINE_REGISTRY.check_task("custom-text-classification")
        self.assertEqual(task_def["pt"], (AutoModelForSequenceClassification,) if is_torch_available() else ())
        self.assertEqual(task_def["type"], "text")
        self.assertEqual(task_def["impl"], PairClassificationPipeline)
        self.assertEqual(task_def["default"], {"model": ("hf-internal-testing/tiny-random-distilbert", "2ef615d")})

        # Clean registry for next tests.
        del PIPELINE_REGISTRY.supported_tasks["custom-text-classification"]

    @require_torch
    def test_dynamic_pipeline(self):
        PIPELINE_REGISTRY.register_pipeline(
            "pair-classification",
            pipeline_class=PairClassificationPipeline,
            pt_model=AutoModelForSequenceClassification if is_torch_available() else None,
        )

        classifier = pipeline("pair-classification", model="hf-internal-testing/tiny-random-bert")

        # Clean registry as we won't need the pipeline to be in it for the rest to work.
        del PIPELINE_REGISTRY.supported_tasks["pair-classification"]

        with tempfile.TemporaryDirectory() as tmp_dir:
            classifier.save_pretrained(tmp_dir)
            # checks
            self.assertDictEqual(
                classifier.model.config.custom_pipelines,
                {
                    "pair-classification": {
                        "impl": "custom_pipeline.PairClassificationPipeline",
                        "pt": ("AutoModelForSequenceClassification",) if is_torch_available() else (),
                    }
                },
            )
            # Fails if the user forget to pass along `trust_remote_code=True`
            with self.assertRaises(ValueError):
                _ = pipeline(model=tmp_dir)

            new_classifier = pipeline(model=tmp_dir, trust_remote_code=True)
            # Using trust_remote_code=False forces the traditional pipeline tag
            old_classifier = pipeline("text-classification", model=tmp_dir, trust_remote_code=False)
        # Can't make an isinstance check because the new_classifier is from the PairClassificationPipeline class of a
        # dynamic module
        self.assertEqual(new_classifier.__class__.__name__, "PairClassificationPipeline")
        self.assertEqual(new_classifier.task, "pair-classification")
        results = new_classifier("I hate you", second_text="I love you")
        self.assertDictEqual(
            nested_simplify(results),
            {"label": "LABEL_0", "score": 0.505, "logits": [-0.003, -0.024]},
        )

        self.assertEqual(old_classifier.__class__.__name__, "TextClassificationPipeline")
        self.assertEqual(old_classifier.task, "text-classification")
        results = old_classifier("I hate you", text_pair="I love you")
        self.assertListEqual(
            nested_simplify(results),
            [{"label": "LABEL_0", "score": 0.505}],
        )

    @require_torch
    def test_custom_decision_pipeline_keeps_its_model_class(self):
        # A repo declaring its own 'decision' task in 'custom_pipelines' gets the model classes it declares, not the
        # built-in decision model of its backbone
        from transformers import Qwen2Config, Qwen2ForCausalLM
        from transformers.models.auto.modeling_auto import MODEL_FOR_DECISION_MAPPING

        # We need a backbone whose config is a key in 'MODEL_FOR_DECISION_MAPPING'. We use Qwen 2 for its size.
        self.assertIn(Qwen2Config, MODEL_FOR_DECISION_MAPPING)
        builtin_class = MODEL_FOR_DECISION_MAPPING[Qwen2Config]

        config = Qwen2Config(
            vocab_size=99, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2
        )
        config.custom_pipelines = {
            "decision": {"impl": "custom_pipeline.CustomPipeline", "pt": ["AutoModelForCausalLM"]}
        }

        # Loading the built-in decision model builds a full-size default backbone: fail fast instead
        no_builtin_model = mock.patch.object(
            builtin_class, "from_pretrained", side_effect=AssertionError("loaded the built-in decision model")
        )

        with tempfile.TemporaryDirectory() as tmp_dir, no_builtin_model:
            Qwen2ForCausalLM(config).save_pretrained(tmp_dir)
            pipe = pipeline("decision", model=tmp_dir, pipeline_class=CustomPipeline)

        self.assertIsInstance(pipe.model, Qwen2ForCausalLM)
        self.assertEqual(pipe.task, "decision")

    @require_torch
    def test_cached_pipeline_has_minimum_calls_to_head(self):
        # Make sure we have cached the pipeline.
        _ = pipeline("text-classification", model="hf-internal-testing/tiny-random-bert")
        with RequestCounter() as counter:
            _ = pipeline("text-classification", model="hf-internal-testing/tiny-random-bert")
        self.assertEqual(counter["GET"], 0)
        self.assertEqual(counter["HEAD"], 1)
        self.assertEqual(counter.total_calls, 1)

    @require_torch
    def test_chunk_pipeline_batching_single_file(self):
        # Make sure we have cached the pipeline.
        pipe = pipeline(model="hf-internal-testing/tiny-random-Wav2Vec2ForCTC")
        ds = datasets.load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation").sort("id")
        audio = ds[40]["audio"]["array"]

        pipe = pipeline(model="hf-internal-testing/tiny-random-Wav2Vec2ForCTC")
        # For some reason scoping doesn't work if not using `self.`
        self.COUNT = 0
        forward = pipe.model.forward

        def new_forward(*args, **kwargs):
            self.COUNT += 1
            return forward(*args, **kwargs)

        pipe.model.forward = new_forward

        for out in pipe(audio, return_timestamps="char", chunk_length_s=3, stride_length_s=[1, 1], batch_size=1024):
            pass

        self.assertEqual(self.COUNT, 1)

    @require_torch
    def test_custom_code_with_string_tokenizer(self):
        # This test checks for an edge case - tokenizer loading used to fail when using a custom code model
        # with a separate tokenizer that was passed as a repo name rather than a tokenizer object.
        # See https://github.com/huggingface/transformers/issues/31669
        text_generator = pipeline(
            "text-generation",
            model="hf-internal-testing/tiny-random-custom-architecture",
            tokenizer="hf-internal-testing/tiny-random-custom-architecture",
            trust_remote_code=True,
        )

        self.assertIsInstance(text_generator, TextGenerationPipeline)  # Assert successful loading

    @require_torch
    def test_custom_code_with_string_feature_extractor(self):
        speech_recognizer = pipeline(
            "automatic-speech-recognition",
            model="hf-internal-testing/fake-custom-wav2vec2",
            feature_extractor="hf-internal-testing/fake-custom-wav2vec2",
            tokenizer="facebook/wav2vec2-base-960h",  # Test workaround - the pipeline requires a tokenizer
            trust_remote_code=True,
        )

        self.assertIsInstance(speech_recognizer, AutomaticSpeechRecognitionPipeline)  # Assert successful loading

    @require_torch
    def test_custom_code_with_string_preprocessor(self):
        mask_generator = pipeline(
            "mask-generation",
            model="hf-internal-testing/fake-custom-sam",
            processor="hf-internal-testing/fake-custom-sam",
            trust_remote_code=True,
        )

        self.assertIsInstance(mask_generator, MaskGenerationPipeline)  # Assert successful loading


@require_torch
@is_staging_test
class DynamicPipelineTester(unittest.TestCase):
    vocab_tokens = ["[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]", "I", "love", "hate", "you"]

    @classmethod
    def setUpClass(cls):
        cls._token = TOKEN

    @classmethod
    def tearDownClass(cls):
        try:
            delete_repo(token=cls._token, repo_id="test-dynamic-pipeline")
        except HfHubHTTPError:
            pass

    @unittest.skip("Broken, TODO @Yih-Dar")
    def test_push_to_hub_dynamic_pipeline(self):
        from transformers import BertConfig, BertForSequenceClassification, BertTokenizer

        PIPELINE_REGISTRY.register_pipeline(
            "pair-classification",
            pipeline_class=PairClassificationPipeline,
            pt_model=AutoModelForSequenceClassification,
        )

        config = BertConfig(
            vocab_size=99, hidden_size=32, num_hidden_layers=5, num_attention_heads=4, intermediate_size=37
        )
        model = BertForSequenceClassification(config).eval()

        with tempfile.TemporaryDirectory() as tmp_dir:
            vocab_file = os.path.join(tmp_dir, "vocab.txt")
            with open(vocab_file, "w", encoding="utf-8") as vocab_writer:
                vocab_writer.write("".join([x + "\n" for x in self.vocab_tokens]))
            tokenizer = BertTokenizer(vocab_file)

            classifier = pipeline("pair-classification", model=model, tokenizer=tokenizer)

            # Clean registry as we won't need the pipeline to be in it for the rest to work.
            del PIPELINE_REGISTRY.supported_tasks["pair-classification"]

            classifier.save_pretrained(tmp_dir)
            # checks if the configuration has been added after calling the save_pretrained method
            self.assertDictEqual(
                classifier.model.config.custom_pipelines,
                {
                    "pair-classification": {
                        "impl": "custom_pipeline.PairClassificationPipeline",
                        "pt": ("AutoModelForSequenceClassification",),
                    }
                },
            )
            # use push_to_hub method to push the pipeline
            classifier.push_to_hub(f"{USER}/test-dynamic-pipeline", token=self._token)

        # Fails if the user forget to pass along `trust_remote_code=True`
        with self.assertRaises(ValueError):
            _ = pipeline(model=f"{USER}/test-dynamic-pipeline")

        new_classifier = pipeline(model=f"{USER}/test-dynamic-pipeline", trust_remote_code=True)
        # Can't make an isinstance check because the new_classifier is from the PairClassificationPipeline class of a
        # dynamic module
        self.assertEqual(new_classifier.__class__.__name__, "PairClassificationPipeline")
        # check for tag exitence, tag needs to be added when we are calling a custom pipeline from the hub
        # useful for cases such as finetuning
        self.assertDictEqual(
            new_classifier.model.config.custom_pipelines,
            {
                "pair-classification": {
                    "impl": f"{USER}/test-dynamic-pipeline--custom_pipeline.PairClassificationPipeline",
                    "pt": ("AutoModelForSequenceClassification",),
                }
            },
        )
        # test if the pipeline still works after the model is finetuned
        # (we are actually testing if the pipeline still works from the final repo)
        # this is where the user/repo--module.class is used for
        new_classifier.model.push_to_hub(repo_name=f"{USER}/test-pipeline-for-a-finetuned-model", token=self._token)
        del new_classifier  # free up memory
        new_classifier = pipeline(model=f"{USER}/test-pipeline-for-a-finetuned-model", trust_remote_code=True)

        results = classifier("I hate you", second_text="I love you")
        new_results = new_classifier("I hate you", second_text="I love you")
        self.assertDictEqual(nested_simplify(results), nested_simplify(new_results))

        # Using trust_remote_code=False forces the traditional pipeline tag
        old_classifier = pipeline(
            "text-classification", model=f"{USER}/test-dynamic-pipeline", trust_remote_code=False
        )
        self.assertEqual(old_classifier.__class__.__name__, "TextClassificationPipeline")
        self.assertEqual(old_classifier.task, "text-classification")
        new_results = old_classifier("I hate you", text_pair="I love you")
        self.assertListEqual(
            nested_simplify([{"label": results["label"], "score": results["score"]}]), nested_simplify(new_results)
        )
