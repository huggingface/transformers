# Copyright 2018 the HuggingFace Inc. team.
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

"""
Trainer data-related tests: dataloaders, samplers, sharding, label smoothing,
batch size finder, pad/concatenate, collators, and eval loop container.
"""

import copy
import dataclasses
import tempfile
import unittest
import warnings

import datasets
import numpy as np
import torch
from torch import nn

from transformers import (
    BatchFeature,
    GPT2Config,
    GPT2LMHeadModel,
    Trainer,
    TrainingArguments,
)
from transformers.data.data_collator import default_data_collator as _default_data_collator
from transformers.modeling_outputs import SequenceClassifierOutput
from transformers.testing_utils import (
    TestCasePlus,
    backend_device_count,
    require_accelerate,
    require_torch,
    torch_device,
)
from transformers.tokenization_utils_base import BatchEncoding
from transformers.trainer_pt_utils import (
    BatchRebalanceSampler,
    DistributedLengthGroupedSampler,
    DistributedSamplerWithLoop,
    EvalLoopContainer,
    IterableDatasetShard,
    LabelSmoother,
    LengthGroupedSampler,
    ShardSampler,
    get_parameter_names,
    numpy_pad_and_concatenate,
    torch_pad_and_concatenate,
)
from transformers.trainer_utils import RemoveColumnsCollator, find_executable_batch_size

from .trainer_test_utils import (
    AlmostAccuracy,
    CustomDataloaderTrainer,
    DynamicShapesDataset,
    RegressionDataset,
    RegressionModel,
    RegressionModelConfig,
    RegressionPreTrainedModel,
    RegressionTrainingArguments,
    SampleIterableDataset,
    SequenceClassificationDataset,
    TrainerIntegrationCommon,
    TstLayer,
    get_regression_trainer,
)


class RandomIterableDataset(torch.utils.data.IterableDataset):
    # For testing, an iterable dataset of random length
    def __init__(self, p_stop=0.01, max_length=1000):
        self.p_stop = p_stop
        self.max_length = max_length
        self.generator = torch.Generator()

    def __iter__(self):
        count = 0
        stop = False
        while not stop and count < self.max_length:
            yield count
            count += 1
            number = torch.rand(1, generator=self.generator).item()
            stop = number < self.p_stop


# ---------------------------------------------------------------------------
# Dataloader tests
# ---------------------------------------------------------------------------


@require_torch
class TrainerDataloaderTest(TestCasePlus):
    """Tests for train/eval dataloaders, drop_last, persistent workers."""

    def test_train_and_eval_dataloaders(self):
        if torch_device == "cuda":
            n_gpu = max(1, backend_device_count(torch_device))
        else:
            # DP is deprecated by PyTorch, accelerators like XPU doesn't support DP
            n_gpu = 1

        tmp_dir = self.get_auto_remove_tmp_dir()
        trainer = get_regression_trainer(learning_rate=0.1, per_device_train_batch_size=16, output_dir=tmp_dir)
        self.assertEqual(trainer.get_train_dataloader().total_batch_size, 16 * n_gpu)
        trainer = get_regression_trainer(learning_rate=0.1, per_device_eval_batch_size=16, output_dir=tmp_dir)
        self.assertEqual(trainer.get_eval_dataloader().total_batch_size, 16 * n_gpu)

        # Check drop_last works
        trainer = get_regression_trainer(
            train_len=66,
            eval_len=74,
            learning_rate=0.1,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=32,
            output_dir=tmp_dir,
        )
        self.assertEqual(len(trainer.get_train_dataloader()), 66 // (16 * n_gpu) + 1)
        self.assertEqual(len(trainer.get_eval_dataloader()), 74 // (32 * n_gpu) + 1)

        trainer = get_regression_trainer(
            train_len=66,
            eval_len=74,
            learning_rate=0.1,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=32,
            dataloader_drop_last=True,
            output_dir=tmp_dir,
        )
        self.assertEqual(len(trainer.get_train_dataloader()), 66 // (16 * n_gpu))
        self.assertEqual(len(trainer.get_eval_dataloader()), 74 // (32 * n_gpu))

        # Check passing a new dataset for evaluation works
        new_eval_dataset = RegressionDataset(length=128)
        self.assertEqual(len(trainer.get_eval_dataloader(new_eval_dataset)), 128 // (32 * n_gpu))

    # tests that we do not require dataloader to have a .dataset attribute
    def test_dataloader_without_dataset(self):
        train_dataset = RegressionDataset(length=128)
        trainer = CustomDataloaderTrainer(
            model=RegressionModel(),
            train_dataset=train_dataset,
            eval_dataset=train_dataset,
            args=TrainingArguments(output_dir=self.get_auto_remove_tmp_dir()),
        )

        trainer.train()
        trainer.evaluate()

    def test_precomputed_lengths_survive_column_removal(self):
        lengths = [9, 11, 70, 15]
        dataset = datasets.Dataset.from_dict({"input_ids": [[1, 2]] * len(lengths), "effective_length": lengths})
        args = TrainingArguments(
            output_dir=self.get_auto_remove_tmp_dir(),
            train_sampling_strategy="group_by_length",
            length_column_name="effective_length",
            report_to="none",
        )
        model = GPT2LMHeadModel(GPT2Config(n_embd=8, n_layer=1, n_head=1))
        trainer = Trainer(model=model, args=args, train_dataset=dataset, eval_dataset=dataset)

        train_dataloader = trainer.get_train_dataloader()
        self.assertEqual(list(train_dataloader.batch_sampler.sampler.lengths), lengths)
        self.assertEqual(list(trainer.get_eval_dataloader().batch_sampler.sampler.lengths), lengths)
        # The length column is only for the sampler, the batches don't contain it.
        self.assertEqual(set(next(iter(train_dataloader))), {"input_ids"})

    def test_get_eval_dataloader_without_persistent_workers(self):
        train_dataset = RegressionDataset()
        config = GPT2Config(vocab_size=100, n_positions=128, n_embd=32, n_layer=3, n_head=4)
        tiny_gpt2 = GPT2LMHeadModel(config)
        args = TrainingArguments(self.get_auto_remove_tmp_dir(), dataloader_persistent_workers=False)

        # Single evaluation dataset
        eval_dataset = RegressionDataset()
        trainer = Trainer(tiny_gpt2, args, train_dataset=train_dataset, eval_dataset=eval_dataset)
        # Mocking the prepare method to avoid the dataloader changing with each call to get_eval_dataloader
        trainer.accelerator.prepare = lambda x: x

        default_dataloader = trainer.get_eval_dataloader()
        dataloader_with_dataset = trainer.get_eval_dataloader(eval_dataset)

        self.assertEqual(default_dataloader.dataset, eval_dataset)
        self.assertEqual(dataloader_with_dataset.dataset, eval_dataset)
        self.assertNotEqual(default_dataloader, dataloader_with_dataset)

        # Multiple evaluation datasets
        first_dataset = RegressionDataset()
        second_dataset = RegressionDataset()
        trainer = Trainer(
            tiny_gpt2,
            args,
            train_dataset=train_dataset,
            eval_dataset={"first": first_dataset, "second": second_dataset},
        )
        # Mocking the prepare method to avoid the dataloader changing with each call to get_eval_dataloader
        trainer.accelerator.prepare = lambda x: x

        first_dataloader = trainer.get_eval_dataloader("first")
        first_dataloader_repeated = trainer.get_eval_dataloader("first")
        second_dataloader = trainer.get_eval_dataloader("second")
        second_dataloader_repeated = trainer.get_eval_dataloader("second")

        self.assertEqual(first_dataset, first_dataloader.dataset)
        self.assertEqual(first_dataloader.dataset, first_dataloader_repeated.dataset)
        self.assertEqual(second_dataset, second_dataloader.dataset)
        self.assertEqual(second_dataloader.dataset, second_dataloader_repeated.dataset)
        self.assertNotEqual(first_dataloader, first_dataloader_repeated)
        self.assertNotEqual(second_dataloader, second_dataloader_repeated)

    def test_get_eval_dataloader_with_persistent_workers(self):
        train_dataset = RegressionDataset()
        config = GPT2Config(vocab_size=100, n_positions=128, n_embd=32, n_layer=3, n_head=4)
        tiny_gpt2 = GPT2LMHeadModel(config)
        args = TrainingArguments(
            self.get_auto_remove_tmp_dir(),
            dataloader_persistent_workers=True,
            dataloader_num_workers=2,
        )

        # Single evaluation dataset
        eval_dataset = RegressionDataset()
        trainer = Trainer(tiny_gpt2, args, train_dataset=train_dataset, eval_dataset=eval_dataset)
        # Mocking the prepare method to avoid the dataloader changing with each call to get_eval_dataloader
        trainer.accelerator.prepare = lambda x: x

        default_dataloader = trainer.get_eval_dataloader()
        dataloader_with_dataset = trainer.get_eval_dataloader(eval_dataset)

        self.assertEqual(default_dataloader.dataset, eval_dataset)
        self.assertEqual(dataloader_with_dataset.dataset, eval_dataset)
        self.assertEqual(default_dataloader, dataloader_with_dataset)

        # Multiple evaluation datasets
        first_dataset = RegressionDataset()
        second_dataset = RegressionDataset()
        trainer = Trainer(
            tiny_gpt2,
            args,
            train_dataset=train_dataset,
            eval_dataset={"first": first_dataset, "second": second_dataset},
        )
        # Mocking the prepare method to avoid the dataloader changing with each call to get_eval_dataloader
        trainer.accelerator.prepare = lambda x: x

        first_dataloader = trainer.get_eval_dataloader("first")
        first_dataloader_repeated = trainer.get_eval_dataloader("first")
        second_dataloader = trainer.get_eval_dataloader("second")
        second_dataloader_repeated = trainer.get_eval_dataloader("second")

        self.assertEqual(first_dataset, first_dataloader.dataset)
        self.assertEqual(first_dataloader.dataset, first_dataloader_repeated.dataset)
        self.assertEqual(second_dataset, second_dataloader.dataset)
        self.assertEqual(second_dataloader.dataset, second_dataloader_repeated.dataset)
        self.assertEqual(first_dataloader, first_dataloader_repeated)
        self.assertEqual(second_dataloader, second_dataloader_repeated)

    def _build_iterable_trainer(self, **args_kwargs):
        train_dataset = SampleIterableDataset()
        config = GPT2Config(vocab_size=100, n_positions=128, n_embd=32, n_layer=3, n_head=4)
        tiny_gpt2 = GPT2LMHeadModel(config)
        args = TrainingArguments(self.get_auto_remove_tmp_dir(), max_steps=2, **args_kwargs)
        trainer = Trainer(tiny_gpt2, args, train_dataset=train_dataset)
        # Avoid the accelerator wrapping the dataloader so we can inspect the raw DataLoader kwargs.
        trainer.accelerator.prepare = lambda x: x
        return trainer

    def test_prefetch_factor_applies_to_iterable_dataset(self):
        # `dataloader_prefetch_factor` used to be ignored for IterableDataset (see issue #43431 / PR #34925).
        trainer = self._build_iterable_trainer(dataloader_num_workers=2, dataloader_prefetch_factor=4)
        dataloader = trainer.get_train_dataloader()
        self.assertEqual(dataloader.prefetch_factor, 4)

    def test_multiprocessing_context_is_forwarded(self):
        trainer = self._build_iterable_trainer(dataloader_num_workers=2, dataloader_multiprocessing_context="spawn")
        dataloader = trainer.get_train_dataloader()
        # DataLoader turns the string into a multiprocessing context object.
        self.assertEqual(dataloader.multiprocessing_context._name, "spawn")

    def test_in_order_is_forwarded(self):
        trainer = self._build_iterable_trainer(dataloader_num_workers=2, dataloader_in_order=False)
        dataloader = trainer.get_train_dataloader()
        self.assertFalse(dataloader.in_order)


# ---------------------------------------------------------------------------
# Label smoothing tests
# ---------------------------------------------------------------------------


@require_torch
class TrainerLabelSmoothingTest(unittest.TestCase):
    """Tests for label smoothing and its interaction with multi-label classification."""

    def test_label_smoothing(self):
        epsilon = 0.1
        num_labels = 12
        random_logits = torch.randn(4, 5, num_labels)
        random_labels = torch.randint(0, num_labels, (4, 5))
        loss = nn.functional.cross_entropy(random_logits.view(-1, num_labels), random_labels.view(-1))
        model_output = SequenceClassifierOutput(logits=random_logits)
        label_smoothed_loss = LabelSmoother(0.1)(model_output, random_labels)
        log_probs = -nn.functional.log_softmax(random_logits, dim=-1)
        expected_loss = (1 - epsilon) * loss + epsilon * log_probs.mean()
        torch.testing.assert_close(label_smoothed_loss, expected_loss)

        # With a few -100 labels
        random_labels[0, 1] = -100
        random_labels[2, 1] = -100
        random_labels[2, 3] = -100

        loss = nn.functional.cross_entropy(random_logits.view(-1, num_labels), random_labels.view(-1))
        model_output = SequenceClassifierOutput(logits=random_logits)
        label_smoothed_loss = LabelSmoother(0.1)(model_output, random_labels)
        log_probs = -nn.functional.log_softmax(random_logits, dim=-1)
        # Mask the log probs with the -100 labels
        log_probs[0, 1] = 0.0
        log_probs[2, 1] = 0.0
        log_probs[2, 3] = 0.0
        expected_loss = (1 - epsilon) * loss + epsilon * log_probs.sum() / (num_labels * 17)
        torch.testing.assert_close(label_smoothed_loss, expected_loss)

    def test_label_smoothing_multi_label_trainer(self):
        """Test that Trainer supports label smoothing for multi-label classification without warning or disabling"""

        class MockConfig:
            problem_type = "multi_label_classification"

        class MockModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = MockConfig()
                self.linear = nn.Linear(10, 3)

            def forward(self, **kwargs):
                return {"logits": torch.randn(2, 3)}

        model = MockModel()

        training_args = TrainingArguments(
            output_dir="./test-trainer",
            label_smoothing_factor=0.1,
            per_device_train_batch_size=2,
            num_train_epochs=1,
        )

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            trainer = Trainer(model=model, args=training_args)

            self.assertFalse(any("Label smoothing" in str(warning.message) for warning in w))
            self.assertIsNotNone(trainer.label_smoother)
            self.assertEqual(trainer.label_smoother.epsilon, 0.1)

        # Regression targets cannot be smoothed: Trainer warns and disables label smoothing
        model.config.problem_type = "regression"
        with self.assertWarnsRegex(UserWarning, "Label smoothing is not compatible with regression"):
            trainer = Trainer(model=model, args=training_args)
        self.assertIsNone(trainer.label_smoother)

    def test_label_smoothing_multi_label_math(self):
        """Test mathematical properties and loss values for multi-label label smoothing"""
        epsilon = 0.1
        num_labels = 4
        smoother = LabelSmoother(epsilon=epsilon)

        # Batch of 3 samples with different numbers of active labels
        logits = torch.tensor(
            [
                [1.5, -0.5, 0.0, 2.0],
                [-1.0, -2.0, 3.0, -0.5],
                [0.5, 0.5, -0.5, -0.5],
            ]
        )
        labels = torch.tensor(
            [
                [1.0, 0.0, 0.0, 1.0],  # 2 active
                [0.0, 0.0, 1.0, 0.0],  # 1 active
                [0.0, 0.0, 0.0, 0.0],  # 0 active
            ]
        )

        # Verify mass-preserving formula: y_ls = y * (1 - eps) + (eps * sum(y)) / K
        active_counts = labels.sum(dim=-1, keepdim=True)
        expected_smoothed_labels = labels * (1.0 - epsilon) + (epsilon * active_counts) / num_labels

        # Total mass should be invariant: sum(y_ls) == sum(y)
        torch.testing.assert_close(expected_smoothed_labels.sum(dim=-1), labels.sum(dim=-1))

        # Expected BCE loss
        expected_loss = nn.functional.binary_cross_entropy_with_logits(
            logits, expected_smoothed_labels, reduction="mean"
        )
        actual_loss = smoother(SequenceClassifierOutput(logits=logits), labels)
        torch.testing.assert_close(actual_loss, expected_loss)

        # A label set to ignore_index = -100 is left out: the first row is smoothed over its 3 remaining labels
        labels_masked = labels.clone()
        labels_masked[0, 1] = -100.0
        actual_loss_masked = smoother(SequenceClassifierOutput(logits=logits), labels_masked)
        first_row_labels = torch.tensor([1.0, 0.0, 1.0]) * (1.0 - epsilon) + (epsilon * 2) / 3
        first_row_loss = nn.functional.binary_cross_entropy_with_logits(
            logits[0, [0, 2, 3]], first_row_labels, reduction="sum"
        )
        other_rows_loss = nn.functional.binary_cross_entropy_with_logits(
            logits[1:], expected_smoothed_labels[1:], reduction="sum"
        )
        torch.testing.assert_close(actual_loss_masked, (first_row_loss + other_rows_loss) / 11)

        # fp16 logits with many labels: the loss stays finite
        many_logits = torch.zeros(64, 20000, dtype=torch.float16)
        many_labels = torch.zeros(64, 20000)
        loss_fp16 = smoother(SequenceClassifierOutput(logits=many_logits), many_labels)
        self.assertTrue(torch.isfinite(loss_fp16))


# ---------------------------------------------------------------------------
# Sampler and sharding tests
# ---------------------------------------------------------------------------


@require_torch
class TrainerSamplerTest(unittest.TestCase):
    """Tests for length-grouped samplers, distributed samplers, iterable dataset sharding, and shard samplers."""

    def test_group_by_length(self):
        # Get some inputs of random lengths
        lengths = torch.randint(0, 25, (100,)).tolist()
        # Put one bigger than the others to check it ends up in first position
        lengths[32] = 50

        indices = list(LengthGroupedSampler(4, lengths=lengths))
        # The biggest element should be first
        self.assertEqual(lengths[indices[0]], 50)
        # The indices should be a permutation of range(100)
        self.assertEqual(sorted(indices), list(range(100)))

    def test_group_by_length_with_dict(self):
        # Get some inputs of random lengths
        data = []
        for _ in range(6):
            input_ids = torch.randint(0, 25, (100,)).tolist()
            data.append({"input_ids": input_ids})
        # Put one bigger than the others to check it ends up in first position
        data[3]["input_ids"] = torch.randint(0, 25, (105,)).tolist()

        indices = list(LengthGroupedSampler(4, dataset=data))
        # The biggest element should be first
        self.assertEqual(len(data[indices[0]]["input_ids"]), 105)
        # The indices should be a permutation of range(6)
        self.assertEqual(sorted(indices), list(range(6)))

    def test_group_by_length_with_batch_encoding(self):
        # Get some inputs of random lengths
        data = []
        for _ in range(6):
            input_ids = torch.randint(0, 25, (100,)).tolist()
            data.append(BatchEncoding({"input_ids": input_ids}))
        # Put one bigger than the others to check it ends up in first position
        data[3]["input_ids"] = torch.randint(0, 25, (105,)).tolist()

        indices = list(LengthGroupedSampler(4, dataset=data))
        # The biggest element should be first
        self.assertEqual(len(data[indices[0]]["input_ids"]), 105)
        # The indices should be a permutation of range(6)
        self.assertEqual(sorted(indices), list(range(6)))

    def test_eval_sampler_deterministic_with_group_by_length(self):
        eval_dataset = SequenceClassificationDataset()
        args = TrainingArguments(train_sampling_strategy="group_by_length")
        trainer = Trainer(model=RegressionModel(), args=args, eval_dataset=eval_dataset)
        order_1 = list(trainer._get_eval_sampler(eval_dataset))
        torch.rand(100)  # get random items from global generator to simulate random number operation between two evals
        order_2 = list(trainer._get_eval_sampler(eval_dataset))
        self.assertEqual(sorted(order_1), list(range(len(eval_dataset))))
        self.assertEqual(order_1, order_2)

    def test_distributed_length_grouped(self):
        # Get some inputs of random lengths
        lengths = torch.randint(0, 25, (100,)).tolist()
        # Put one bigger than the others to check it ends up in first position
        lengths[32] = 50

        indices_process_0 = list(DistributedLengthGroupedSampler(4, num_replicas=2, rank=0, lengths=lengths))
        indices_process_1 = list(DistributedLengthGroupedSampler(4, num_replicas=2, rank=1, lengths=lengths))
        # The biggest element should be first
        self.assertEqual(lengths[indices_process_0[0]], 50)
        # The indices should be a permutation of range(100)
        self.assertEqual(sorted(indices_process_0 + indices_process_1), list(range(100)))

    def test_distributed_sampler_with_loop(self):
        batch_size = 16
        for length in [23, 64, 123]:
            dataset = list(range(length))
            shard1 = DistributedSamplerWithLoop(dataset, batch_size, num_replicas=2, rank=0)
            shard2 = DistributedSamplerWithLoop(dataset, batch_size, num_replicas=2, rank=1)

            # Set seeds
            shard1.set_epoch(0)
            shard2.set_epoch(0)

            # Sample
            samples1 = list(shard1)
            samples2 = list(shard2)

            self.assertTrue(len(samples1) % batch_size == 0)
            self.assertTrue(len(samples2) % batch_size == 0)

            total = []
            for sample1, sample2 in zip(samples1, samples2):
                total += [sample1, sample2]

            self.assertEqual(set(total[:length]), set(dataset))
            self.assertEqual(set(total[length:]), set(total[: (len(total) - length)]))

    def check_iterable_dataset_shard(self, dataset, batch_size, drop_last, num_processes=2, epoch=0):
        # Set the seed for the base dataset to get the proper reference.
        dataset.generator.manual_seed(epoch)
        reference = list(dataset)

        shards = [
            IterableDatasetShard(
                dataset, batch_size=batch_size, drop_last=drop_last, num_processes=num_processes, process_index=i
            )
            for i in range(num_processes)
        ]
        for shard in shards:
            shard.set_epoch(epoch)
        shard_lists = [list(shard) for shard in shards]

        for shard in shard_lists:
            # All shards have a number of samples that is a round multiple of batch size
            self.assertTrue(len(shard) % batch_size == 0)
            # All shards have the same number of samples
            self.assertEqual(len(shard), len(shard_lists[0]))

        for shard in shards:
            # All shards know the total number of samples
            self.assertEqual(shard.num_examples, len(reference))

        observed = []
        for idx in range(0, len(shard_lists[0]), batch_size):
            for shard in shard_lists:
                observed += shard[idx : idx + batch_size]

        # If drop_last is False we loop through samples at the beginning to have a size that is a round multiple of
        # batch_size
        if not drop_last:
            while len(reference) < len(observed):
                reference += reference
        self.assertListEqual(observed, reference[: len(observed)])

        # Check equivalence between IterableDataset and ShardSampler
        dataset.generator.manual_seed(epoch)
        reference = list(dataset)

        sampler_shards = [
            ShardSampler(
                reference, batch_size=batch_size, drop_last=drop_last, num_processes=num_processes, process_index=i
            )
            for i in range(num_processes)
        ]
        for shard, sampler_shard in zip(shard_lists, sampler_shards):
            self.assertListEqual(shard, list(sampler_shard))

    def test_iterable_dataset_shard(self):
        dataset = RandomIterableDataset()

        self.check_iterable_dataset_shard(dataset, 4, drop_last=True, num_processes=2, epoch=0)
        self.check_iterable_dataset_shard(dataset, 4, drop_last=False, num_processes=2, epoch=0)

        self.check_iterable_dataset_shard(dataset, 4, drop_last=True, num_processes=3, epoch=42)
        self.check_iterable_dataset_shard(dataset, 4, drop_last=False, num_processes=3, epoch=42)

    def test_iterable_dataset_shard_with_length(self):
        sampler_shards = [
            IterableDatasetShard(list(range(100)), batch_size=4, drop_last=True, num_processes=2, process_index=i)
            for i in range(2)
        ]

        # Build expected shards: each process will have batches of size 4 until there is not enough elements to
        # form two full batches (so we stop at 96 = (100 // (4 * 2)) * 4)
        expected_shards = [[], []]
        current_shard = 0
        for i in range(0, 96, 4):
            expected_shards[current_shard].extend(list(range(i, i + 4)))
            current_shard = 1 - current_shard

        self.assertListEqual([list(shard) for shard in sampler_shards], expected_shards)
        self.assertListEqual([len(shard) for shard in sampler_shards], [len(shard) for shard in expected_shards])

        sampler_shards = [
            IterableDatasetShard(list(range(100)), batch_size=4, drop_last=False, num_processes=2, process_index=i)
            for i in range(2)
        ]
        # When drop_last=False, we get two last full batches by looping back to the beginning.
        expected_shards[0].extend(list(range(96, 100)))
        expected_shards[1].extend(list(range(0, 4)))

        self.assertListEqual([list(shard) for shard in sampler_shards], expected_shards)
        self.assertListEqual([len(shard) for shard in sampler_shards], [len(shard) for shard in expected_shards])

    def check_shard_sampler(self, dataset, batch_size, drop_last, num_processes=2):
        shards = [
            ShardSampler(
                dataset, batch_size=batch_size, drop_last=drop_last, num_processes=num_processes, process_index=i
            )
            for i in range(num_processes)
        ]
        shard_lists = [list(shard) for shard in shards]

        for shard in shard_lists:
            # All shards have a number of samples that is a round multiple of batch size
            self.assertTrue(len(shard) % batch_size == 0)
            # All shards have the same number of samples
            self.assertEqual(len(shard), len(shard_lists[0]))

        observed = []
        for idx in range(0, len(shard_lists[0]), batch_size):
            for shard in shard_lists:
                observed += shard[idx : idx + batch_size]

        # If drop_last is False we loop through samples at the beginning to have a size that is a round multiple of
        # batch_size
        reference = copy.copy(dataset)
        if not drop_last:
            while len(reference) < len(observed):
                reference += reference
        self.assertListEqual(observed, reference[: len(observed)])

    def test_shard_sampler(self):
        for n_elements in [64, 123]:
            dataset = list(range(n_elements))

            self.check_shard_sampler(dataset, 4, drop_last=True, num_processes=2)
            self.check_shard_sampler(dataset, 4, drop_last=False, num_processes=2)

            self.check_shard_sampler(dataset, 4, drop_last=True, num_processes=3)
            self.check_shard_sampler(dataset, 4, drop_last=False, num_processes=3)

    def test_batch_rebalance_basic(self):
        """Core invariants: full coverage with no overlap between ranks, exact per-global-batch
        sample counts, correct micro-batch count, and determinism for a fixed seed."""
        lengths = [
            100,
            500,
            200,
            800,
            300,
            1000,
            50,
            600,
            150,
            400,
            250,
            700,
            120,
            900,
            350,
            2000,
            450,
            550,
            80,
            300,
            650,
            750,
            180,
            1200,
        ]
        dp_size = 2
        grad_accum = 2
        effective_batch_size = 4  # one micro-batch-size sample per (rank, slot) group

        samplers = [
            BatchRebalanceSampler(
                lengths=lengths,
                effective_batch_size=effective_batch_size,
                dp_size=dp_size,
                grad_accum=grad_accum,
                rank=r,
            )
            for r in range(dp_size)
        ]
        all_batches = [list(s) for s in samplers]

        # Micro-batch count per rank and per-global-batch totals across ranks.
        num_global = len(all_batches[0]) // grad_accum
        self.assertEqual(len(all_batches[0]), num_global * grad_accum)
        all_indices = set()
        for gb in range(num_global):
            combined = set()
            for slot in range(grad_accum):
                for r in range(dp_size):
                    batch = all_batches[r][gb * grad_accum + slot]
                    self.assertEqual(len(combined & set(batch)), 0, f"Overlap in gb={gb}, slot={slot}")
                    combined.update(batch)
            self.assertEqual(len(combined), effective_batch_size, f"gb={gb}")
            all_indices.update(combined)
        self.assertEqual(all_indices, set(range(len(lengths))))

        # Same seed reproduces the same iteration.
        again = [
            list(
                BatchRebalanceSampler(
                    lengths=lengths,
                    effective_batch_size=effective_batch_size,
                    dp_size=dp_size,
                    grad_accum=grad_accum,
                    rank=r,
                )
            )
            for r in range(dp_size)
        ]
        self.assertEqual(all_batches, again)

    def test_batch_rebalance_converges_for_large_effective_batch_size(self):
        """
        Regression test for the rebalance iteration budget.

        With a large `effective_batch_size` and a small `dp_size * grad_accum` (K), the old
        fixed cap `K * 30` was smaller than the number of single-sample moves needed to
        converge, so the loop could hit the ceiling with a non-optimal spread. The budget is
        now `max(K * 30, effective_batch_size)`, which is O(n) and matches the worst-case
        move count. This test builds a heavily skewed batch (a few very long sequences plus
        many short ones) under exactly that regime (large n=246, small K=2) and asserts that:

          1. Every sample is still covered across all ranks combined (no data loss), and
          2. The rebalanced partition reaches the brute-force-optimal cost spread over all
             contiguous K=2 partitions — i.e. the algorithm actually ran to convergence
             instead of being truncated at the old `K * 30` cap (which stops at ~63 moves
             and never reaches the optimum at counts[0] == 6).
        """
        lengths = [100] * 240 + [8000, 6000, 5000, 4000, 3000, 2000]  # 246 samples
        dp_size = 2
        grad_accum = 1
        effective_batch_size = 246  # K = 2, so the old cap K * 30 = 60 < 246 = n

        # (1) Full coverage across ALL ranks combined — no samples dropped. Each rank only
        # yields its own group, so the union over ranks must equal the whole batch.
        all_indices = set()
        for rank in range(dp_size):
            sampler = BatchRebalanceSampler(
                lengths=lengths,
                effective_batch_size=effective_batch_size,
                dp_size=dp_size,
                grad_accum=grad_accum,
                rank=rank,
            )
            for batch in sampler:
                all_indices.update(batch)
        self.assertEqual(all_indices, set(range(len(lengths))))

        # (2) Convergence: the produced spread must equal the brute-force optimum over all
        # contiguous K=2 partitions. Under the old `K * 30` (=60) cap the loop truncated
        # around counts[0] == 63 (spread ~4.5e6); the optimum is counts[0] == 6 (spread
        # ~4.06e5), which only the larger budget reaches.
        sampler = BatchRebalanceSampler(
            lengths=lengths,
            effective_batch_size=effective_batch_size,
            dp_size=dp_size,
            grad_accum=grad_accum,
            rank=0,
        )
        indices = list(range(effective_batch_size))
        batch_lengths = [lengths[i] for i in indices]
        sorted_pairs = sorted(zip(indices, batch_lengths), key=lambda x: x[1], reverse=True)

        rebalanced_groups = sampler._assign(indices, batch_lengths)
        # `rank_mbs` is nested as [rank][slot] -> list of sample indices; rebuild each
        # micro-batch's cost from its indices -> lengths.
        rebalanced_costs = []
        for rank_slots in rebalanced_groups:
            for slot_indices in rank_slots:
                bs = len(slot_indices)
                max_len = max((lengths[i] for i in slot_indices), default=0)
                rebalanced_costs.append(sampler._cost(bs, max_len))
        rebalanced_spread = max(rebalanced_costs) - min(rebalanced_costs)

        n = effective_batch_size
        optimal_spread = float("inf")
        for c in range(1, n):
            g0 = sorted_pairs[:c]
            g1 = sorted_pairs[c:]
            spread = abs(sampler._group_cost(g0) - sampler._group_cost(g1))
            if spread < optimal_spread:
                optimal_spread = spread

        self.assertAlmostEqual(rebalanced_spread, optimal_spread, places=6)

    def test_batch_rebalance_drop_last(self):
        """Tail handling. With drop_last=True the trailing partial batch is dropped (default).
        With drop_last=False it is yielded: a remainder smaller than K (= dp_size * grad_accum)
        is padded up to K (not the full effective_batch_size, so duplication stays bounded), and
        a dataset smaller than K is wrapped around repeatedly until K indices are available."""
        # drop_last=True: trailing samples beyond the last full batch are dropped.
        s = BatchRebalanceSampler(
            lengths=list(range(100, 118)),  # 18 samples, eff_bs=16 -> remainder 2
            effective_batch_size=16,
            dp_size=1,
            grad_accum=1,
            shuffle=False,
            rank=0,
            drop_last=True,
        )
        covered = {i for batch in s for i in batch}
        self.assertEqual(covered, set(range(16)))
        self.assertEqual(s.num_global_batches, 1)

        # drop_last=False, remainder >= K: the tail is yielded as-is, nothing dropped.
        s = BatchRebalanceSampler(
            lengths=list(range(100, 118)),
            effective_batch_size=16,
            dp_size=1,
            grad_accum=1,
            shuffle=False,
            rank=0,
            drop_last=False,
        )
        covered = {i for batch in s for i in batch}
        self.assertEqual(covered, set(range(18)))
        self.assertEqual(s.num_global_batches, 2)

        # drop_last=False, remainder < K: padded up to K, not to effective_batch_size.
        # 20 samples, eff_bs=16, dp=4, ga=2 -> K=8, remainder=4 -> tail padded 4->8.
        dp_size, grad_accum = 4, 2
        K = dp_size * grad_accum
        total_yielded = 0
        covered = set()
        for rank in range(dp_size):
            s = BatchRebalanceSampler(
                lengths=list(range(100, 120)),
                effective_batch_size=16,
                dp_size=dp_size,
                grad_accum=grad_accum,
                shuffle=False,
                rank=rank,
                drop_last=False,
            )
            for batch in s:
                covered.update(batch)
                total_yielded += len(batch)
        self.assertTrue(set(range(20)) <= covered)
        # full batch (16) + padded tail (K=8) = 24, NOT 16 + eff_bs (16) = 32.
        self.assertEqual(total_yielded, 16 + K)

        # drop_last=False, dataset smaller than K: padding wraps the order around.
        total_yielded = 0
        micro_batch_sizes = []
        covered = set()
        for rank in range(dp_size):
            s = BatchRebalanceSampler(
                lengths=[100],
                effective_batch_size=8,
                dp_size=dp_size,
                grad_accum=grad_accum,  # K = 8 > len(dataset) = 1
                shuffle=False,
                rank=rank,
                drop_last=False,
            )
            for batch in s:
                micro_batch_sizes.append(len(batch))
                covered.update(batch)
                total_yielded += len(batch)
        self.assertEqual(total_yielded, K)
        self.assertEqual(len(micro_batch_sizes), dp_size * grad_accum)
        self.assertTrue(all(sz >= 1 for sz in micro_batch_sizes))
        self.assertEqual(covered, {0})

    def test_batch_rebalance_trainer_effective_batch_size_formula(self):
        """Regression for the effective_batch_size calculation in Trainer._get_train_sampler.

        The correct formula is `train_batch_size * grad_accum * world_size`, where
        `train_batch_size = per_device_train_batch_size * n_gpu` is the per-process batch (it
        already excludes world_size). This must cover both distributed cases:
          * DDP: world_size > 1, n_gpu == 1  -> train_batch_size == per_device
          * DP : world_size == 1, n_gpu > 1  -> train_batch_size == per_device * n_gpu

        Using `per_device_train_batch_size * grad_accum * world_size` (the previous fix) is
        correct for DDP but drops the n_gpu factor in the DP case. We simulate both setups by
        overriding args."""
        from unittest.mock import MagicMock

        def build(per_device_train_batch_size, n_gpu, world_size, grad_accum=2):
            n = 32
            fake_trainer = MagicMock()
            fake_trainer.args.train_sampling_strategy = "batch_rebalance"
            fake_trainer.args.world_size = world_size
            fake_trainer.args.process_index = 0
            fake_trainer.args.per_device_train_batch_size = per_device_train_batch_size
            # `train_batch_size` is a property = per_device_train_batch_size * max(1, n_gpu).
            fake_trainer.args.train_batch_size = per_device_train_batch_size * max(1, n_gpu)
            fake_trainer.args.gradient_accumulation_steps = grad_accum
            fake_trainer.args.length_column_name = "length"
            fake_trainer.args.dataloader_drop_last = True
            fake_trainer.processing_class = None
            fake_trainer.train_dataset = [{"input_ids": list(range((i % 5) + 1))} for i in range(n)]
            return fake_trainer

        # DDP: 2 processes, 1 GPU each. per_device=4 -> train_batch_size=4.
        # expected = train_batch_size(4) * grad_accum(2) * world_size(2) = 16.
        sampler = Trainer._get_train_sampler(build(per_device_train_batch_size=4, n_gpu=1, world_size=2))
        self.assertIsInstance(sampler, BatchRebalanceSampler)
        self.assertEqual(sampler.effective_batch_size, 16)

        # DP: 1 process, 4 GPUs. per_device=4 -> train_batch_size = 4*4 = 16.
        # expected = train_batch_size(16) * grad_accum(2) * world_size(1) = 32. The previous
        # formula used per_device directly and returned 8, dropping the n_gpu factor.
        sampler = Trainer._get_train_sampler(build(per_device_train_batch_size=4, n_gpu=4, world_size=1))
        self.assertEqual(sampler.effective_batch_size, 32)

    def test_batch_rebalance_with_batch_feature(self):
        lengths = [2, 5, 3, 4]
        dataset = [BatchFeature({"input_ids": [1] * n}) for n in lengths]
        args = TrainingArguments(train_sampling_strategy="batch_rebalance", report_to="none")
        trainer = Trainer(model=RegressionModel(), args=args, train_dataset=dataset)

        self.assertEqual(trainer._get_train_sampler().lengths, lengths)
        with self.assertRaisesRegex(ValueError, "input_ids"):
            trainer._get_train_sampler([BatchFeature({"other": [1]})])

    def test_batch_rebalance_order_follows_seed(self):
        dataset = [{"input_ids": [0] * (5 + i % 7)} for i in range(64)]

        def order(**kwargs):
            with tempfile.TemporaryDirectory() as tmp_dir:
                args = TrainingArguments(
                    tmp_dir,
                    train_sampling_strategy="batch_rebalance",
                    per_device_train_batch_size=4,
                    report_to="none",
                    **kwargs,
                )
                trainer = Trainer(model=RegressionModel(), args=args, train_dataset=dataset)
                return list(trainer._get_train_sampler())

        self.assertEqual(order(seed=1), order(seed=1))
        self.assertNotEqual(order(seed=1), order(seed=2))
        self.assertNotEqual(order(data_seed=1), order(data_seed=2))


# ---------------------------------------------------------------------------
# Batch size finder tests
# ---------------------------------------------------------------------------


@require_torch
class TrainerBatchSizeFinderTest(unittest.TestCase):
    """Tests for the auto batch size finder (find_executable_batch_size)."""

    @require_accelerate
    def test_executable_batch_size(self):
        batch_sizes = []

        @find_executable_batch_size(starting_batch_size=64, auto_find_batch_size=True)
        def mock_training_loop_function(batch_size):
            nonlocal batch_sizes
            batch_sizes.append(batch_size)
            if batch_size > 16:
                raise RuntimeError("CUDA out of memory.")

        mock_training_loop_function()
        self.assertEqual(batch_sizes, [64, 57, 51, 45, 40, 36, 32, 28, 25, 22, 19, 17, 15])

    @require_accelerate
    def test_executable_batch_size_no_search(self):
        batch_sizes = []

        @find_executable_batch_size(starting_batch_size=64, auto_find_batch_size=False)
        def mock_training_loop_function(batch_size):
            nonlocal batch_sizes
            batch_sizes.append(batch_size)

        mock_training_loop_function()
        self.assertEqual(batch_sizes, [64])

    @require_accelerate
    def test_executable_batch_size_with_error(self):
        @find_executable_batch_size(starting_batch_size=64, auto_find_batch_size=False)
        def mock_training_loop_function(batch_size):
            raise RuntimeError("CUDA out of memory.")

        with self.assertRaises(RuntimeError) as cm:
            mock_training_loop_function()
            self.assertEqual("CUDA out of memory", cm.args[0])


# ---------------------------------------------------------------------------
# Data utility tests (parameter names, pad/concat, collators, eval loop container)
# ---------------------------------------------------------------------------


@require_torch
class TrainerDataUtilsTest(unittest.TestCase):
    """Tests for get_parameter_names, pad_and_concatenate, RemoveColumnsCollator, and EvalLoopContainer."""

    def test_get_parameter_names(self):
        model = nn.Sequential(TstLayer(128), nn.ModuleList([TstLayer(128), TstLayer(128)]))
        # fmt: off
        self.assertEqual(
            get_parameter_names(model, [nn.LayerNorm]),
            ['0.linear1.weight', '0.linear1.bias', '0.linear2.weight', '0.linear2.bias', '0.bias', '1.0.linear1.weight', '1.0.linear1.bias', '1.0.linear2.weight', '1.0.linear2.bias', '1.0.bias', '1.1.linear1.weight', '1.1.linear1.bias', '1.1.linear2.weight', '1.1.linear2.bias', '1.1.bias']
        )
        # fmt: on

    def test_get_parameter_names_rmsnorm(self):
        class RMSNorm(nn.Module):
            def __init__(self, hidden_size):
                super().__init__()
                self.weight = nn.Parameter(torch.ones(hidden_size))
                self.bias = nn.Parameter(torch.zeros(hidden_size))

        class ModelWithRMSNorm(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(128, 128)
                self.rmsnorm = RMSNorm(128)
                self.bias = nn.Parameter(torch.zeros(128))

        model = ModelWithRMSNorm()
        # Test both type-based and name-based filtering
        decay_parameters = get_parameter_names(model, [], ["bias", "rmsnorm"])

        # Parameters that should be in weight decay
        self.assertIn("linear.weight", decay_parameters)

        # Parameters that should NOT be in weight decay
        self.assertNotIn("linear.bias", decay_parameters)
        self.assertNotIn("rmsnorm.weight", decay_parameters)
        self.assertNotIn("rmsnorm.bias", decay_parameters)
        self.assertNotIn("bias", decay_parameters)

    def test_pad_and_concatenate_with_1d(self):
        """Tests whether pad_and_concatenate works with scalars."""
        array1 = 1.0
        array2 = 2.0
        result = numpy_pad_and_concatenate(array1, array2)
        self.assertTrue(np.array_equal(np.array([1.0, 2.0]), result))

        tensor1 = torch.tensor(1.0)
        tensor2 = torch.tensor(2.0)
        result = torch_pad_and_concatenate(tensor1, tensor2)
        self.assertTrue(torch.equal(result, torch.Tensor([1.0, 2.0])))

    def test_remove_columns_collator(self):
        class MockLogger:
            def __init__(self) -> None:
                self.called = 0

            def info(self, msg):
                self.called += 1
                self.last_msg = msg

        data_batch = [
            {"col1": 1, "col2": 2, "col3": 3},
            {"col1": 1, "col2": 2, "col3": 3},
        ]
        logger = MockLogger()
        remove_columns_collator = RemoveColumnsCollator(
            _default_data_collator, ["col1", "col2"], logger, "model", "training"
        )

        self.assertNotIn("col3", remove_columns_collator(data_batch))
        # check that the logging message is printed out only once
        remove_columns_collator(data_batch)
        remove_columns_collator(data_batch)
        self.assertEqual(logger.called, 1)
        self.assertIn("col3", logger.last_msg)

    def test_eval_loop_container(self):
        batch_1 = [
            torch.ones([8, 5]),
            {"loss": torch.tensor(1.0)},
            (torch.ones([8, 2, 3]), torch.ones([8, 2])),
        ]
        batch_2 = [
            torch.ones([4, 5]),
            {"loss": torch.tensor(2.0)},
            (torch.ones([4, 2, 3]), torch.ones([4, 6])),
        ]

        concat_container = EvalLoopContainer(do_nested_concat=True, padding_index=-100)
        concat_container.add(batch_1)
        concat_container.add(batch_2)
        concat_container.to_cpu_and_numpy()
        arrays = concat_container.get_arrays()

        # Test two nested batches concatenation
        self.assertIsInstance(arrays, list)
        self.assertEqual(len(arrays), 3)
        self.assertIsInstance(arrays[0], np.ndarray)
        self.assertEqual(arrays[0].shape, (12, 5))
        self.assertIsInstance(arrays[1], dict)
        self.assertIsInstance(arrays[1]["loss"], np.ndarray)
        self.assertEqual(arrays[1]["loss"].shape, (2,))
        self.assertTrue(np.allclose(arrays[1]["loss"], np.array([1.0, 2.0])))
        self.assertIsInstance(arrays[2], tuple)
        self.assertEqual(len(arrays[2]), 2)
        self.assertEqual(arrays[2][0].shape, (12, 2, 3))
        self.assertEqual(arrays[2][1].shape, (12, 6))
        # check that first batch padded with padding index -100 after concatenation
        self.assertEqual(arrays[2][1][0][2], -100)

        # Test two batches with no concatenation
        list_container = EvalLoopContainer(do_nested_concat=False)
        list_container.add(batch_1)
        list_container.add(batch_2)
        list_container.to_cpu_and_numpy()
        arrays = list_container.get_arrays()

        self.assertEqual(len(arrays), 2)
        self.assertIsInstance(arrays, list)
        np_batch_1, np_batch_2 = arrays

        self.assertIsInstance(np_batch_1, list)
        self.assertEqual(len(np_batch_1), 3)
        self.assertIsInstance(np_batch_1[0], np.ndarray)
        self.assertIsInstance(np_batch_1[1], dict)
        self.assertIsInstance(np_batch_1[2], tuple)
        self.assertEqual(np_batch_1[0].shape, (8, 5))
        self.assertEqual(np_batch_1[1]["loss"].shape, ())
        self.assertEqual(np_batch_1[2][0].shape, (8, 2, 3))
        self.assertEqual(np_batch_1[2][1].shape, (8, 2))

        self.assertIsInstance(np_batch_2, list)
        self.assertEqual(len(np_batch_2), 3)
        self.assertIsInstance(np_batch_2[0], np.ndarray)
        self.assertIsInstance(np_batch_2[1], dict)
        self.assertIsInstance(np_batch_2[2], tuple)
        self.assertEqual(np_batch_2[0].shape, (4, 5))
        self.assertEqual(np_batch_2[1]["loss"].shape, ())
        self.assertEqual(np_batch_2[2][0].shape, (4, 2, 3))
        self.assertEqual(np_batch_2[2][1].shape, (4, 6))

        # Test no batches
        none_arr = EvalLoopContainer(do_nested_concat=True, padding_index=-100).get_arrays()
        self.assertIsNone(none_arr)

        none_arr = EvalLoopContainer(do_nested_concat=False).get_arrays()
        self.assertIsNone(none_arr)

        # Test one batch
        concat_container = EvalLoopContainer(do_nested_concat=True, padding_index=-100)
        concat_container.add(batch_1)
        arrays = concat_container.get_arrays()
        self.assertIsInstance(arrays, list)
        self.assertEqual(len(arrays), 3)
        self.assertIsInstance(arrays[0], np.ndarray)
        self.assertEqual(arrays[0].shape, (8, 5))
        self.assertIsInstance(arrays[1], dict)
        self.assertIsInstance(arrays[1]["loss"], np.ndarray)
        self.assertEqual(arrays[1]["loss"].shape, ())
        self.assertTrue(np.allclose(arrays[1]["loss"], np.array([1.0])))
        self.assertIsInstance(arrays[2], tuple)
        self.assertEqual(len(arrays[2]), 2)
        self.assertEqual(arrays[2][0].shape, (8, 2, 3))
        self.assertEqual(arrays[2][1].shape, (8, 2))

    def test_prepare_input_dataclass(self):
        @dataclasses.dataclass
        class SimpleData:
            input_ids: torch.Tensor
            attention_mask: torch.Tensor

        @dataclasses.dataclass(frozen=True)
        class FrozenData:
            input_ids: torch.Tensor

        @dataclasses.dataclass
        class NestedData:
            simple: SimpleData
            tensors: list[torch.Tensor]

        @dataclasses.dataclass
        class PostInitData:
            input_ids: torch.Tensor
            cached: torch.Tensor = dataclasses.field(init=False)

            def __post_init__(self):
                self.cached = self.input_ids * 2

        @dataclasses.dataclass(frozen=True)
        class FrozenInitVarData:
            input_ids: torch.Tensor
            pad_val: dataclasses.InitVar[int]
            cached: torch.Tensor = dataclasses.field(init=False)

            def __post_init__(self, pad_val: int):
                object.__setattr__(self, "cached", self.input_ids + pad_val)

        with tempfile.TemporaryDirectory() as tmp_dir:
            args = TrainingArguments(output_dir=tmp_dir, use_cpu=True, report_to=[])
            trainer = Trainer(model=nn.Linear(1, 1), args=args)

            # 1. Standard mutable dataclass
            data = SimpleData(input_ids=torch.tensor([1, 2]), attention_mask=torch.tensor([1, 1]))
            prepared = trainer._prepare_input(data)
            self.assertIsInstance(prepared, SimpleData)
            self.assertEqual(prepared.input_ids.device, trainer.args.device)
            self.assertEqual(prepared.attention_mask.device, trainer.args.device)

            # 2. Frozen dataclass
            frozen = FrozenData(input_ids=torch.tensor([3, 4]))
            prep_frozen = trainer._prepare_input(frozen)
            self.assertIsInstance(prep_frozen, FrozenData)
            self.assertEqual(prep_frozen.input_ids.device, trainer.args.device)

            # 3. Nested dataclass
            nested = NestedData(simple=data, tensors=[torch.tensor([5, 6])])
            prep_nested = trainer._prepare_input(nested)
            self.assertIsInstance(prep_nested, NestedData)
            self.assertIsInstance(prep_nested.simple, SimpleData)
            self.assertEqual(prep_nested.simple.input_ids.device, trainer.args.device)
            self.assertEqual(prep_nested.tensors[0].device, trainer.args.device)

            # 4. Dataclass with init=False field
            post_init = PostInitData(input_ids=torch.tensor([7, 8]))
            prep_post_init = trainer._prepare_input(post_init)
            self.assertIsInstance(prep_post_init, PostInitData)
            self.assertEqual(prep_post_init.input_ids.device, trainer.args.device)
            self.assertEqual(prep_post_init.cached.device, trainer.args.device)

            # 5. Nested inside a batch dictionary
            batch = {"data": data, "labels": torch.tensor([1])}
            prep_batch = trainer._prepare_inputs(batch)
            self.assertIsInstance(prep_batch["data"], SimpleData)
            self.assertEqual(prep_batch["data"].input_ids.device, trainer.args.device)

            # 6. Top-level dataclass passed to _prepare_inputs
            prep_top_level = trainer._prepare_inputs(data)
            self.assertIsInstance(prep_top_level, SimpleData)
            self.assertEqual(prep_top_level.input_ids.device, trainer.args.device)

            # 7. Frozen dataclass with required InitVar and init=False field
            frozen_init_var = FrozenInitVarData(input_ids=torch.tensor([9, 10]), pad_val=3)
            prep_frozen_init_var = trainer._prepare_input(frozen_init_var)
            self.assertIsInstance(prep_frozen_init_var, FrozenInitVarData)
            self.assertEqual(prep_frozen_init_var.input_ids.device, trainer.args.device)
            self.assertEqual(prep_frozen_init_var.cached.device, trainer.args.device)
            self.assertTrue(torch.equal(prep_frozen_init_var.cached, torch.tensor([12, 13])))


# ---------------------------------------------------------------------------
# Dynamic shapes and iterable dataset tests
# ---------------------------------------------------------------------------


@require_torch
class TrainerDynamicShapesAndIterableTest(TestCasePlus, TrainerIntegrationCommon):
    def setUp(self):
        super().setUp()
        args = TrainingArguments("..")
        self.n_epochs = args.num_train_epochs
        self.batch_size = args.train_batch_size

    def test_dynamic_shapes(self):
        eval_dataset = DynamicShapesDataset(batch_size=self.batch_size)
        model = RegressionModel(a=2, b=1)
        with tempfile.TemporaryDirectory() as tmp_dir:
            args = TrainingArguments(tmp_dir)
            trainer = Trainer(model, args, eval_dataset=eval_dataset)

            # Check evaluation can run to completion
            _ = trainer.evaluate()

            # Check predictions
            preds = trainer.predict(eval_dataset)
            for expected, seen in zip(eval_dataset.ys, preds.label_ids):
                self.assertTrue(np.array_equal(expected, seen[: expected.shape[0]]))
                self.assertTrue(np.all(seen[expected.shape[0] :] == -100))

            for expected, seen in zip(eval_dataset.xs, preds.predictions):
                self.assertTrue(np.array_equal(2 * expected + 1, seen[: expected.shape[0]]))
                self.assertTrue(np.all(seen[expected.shape[0] :] == -100))

        # Same tests with eval accumulation
        with tempfile.TemporaryDirectory() as tmp_dir:
            args = TrainingArguments(tmp_dir, eval_accumulation_steps=2)
            trainer = Trainer(model, args, eval_dataset=eval_dataset)

            # Check evaluation can run to completion
            _ = trainer.evaluate()

            # Check predictions
            preds = trainer.predict(eval_dataset)
            for expected, seen in zip(eval_dataset.ys, preds.label_ids):
                self.assertTrue(np.array_equal(expected, seen[: expected.shape[0]]))
                self.assertTrue(np.all(seen[expected.shape[0] :] == -100))

            for expected, seen in zip(eval_dataset.xs, preds.predictions):
                self.assertTrue(np.array_equal(2 * expected + 1, seen[: expected.shape[0]]))
                self.assertTrue(np.all(seen[expected.shape[0] :] == -100))

    def test_training_iterable_dataset(self):
        config = RegressionModelConfig()
        model = RegressionPreTrainedModel(config)
        # Adding one column not used by the model should have no impact
        train_dataset = SampleIterableDataset(label_names=["labels", "extra"])

        with tempfile.TemporaryDirectory() as tmp_dir:
            args = RegressionTrainingArguments(output_dir=tmp_dir, max_steps=4)
            trainer = Trainer(model=model, args=args, train_dataset=train_dataset)
            trainer.train()
            self.assertEqual(trainer.state.global_step, 4)

            loader = trainer.get_train_dataloader()
            self.assertIsInstance(loader, torch.utils.data.DataLoader)
            self.assertIsInstance(loader.sampler, torch.utils.data.dataloader._InfiniteConstantSampler)

    def test_evaluation_iterable_dataset(self):
        config = RegressionModelConfig(a=1.5, b=2.5)
        model = RegressionPreTrainedModel(config)
        # RegressionPreTrainedModel accepts **kwargs but doesn't actually use num_items_in_batch,
        # so disable the loss scaling that assumes the model handles token-level averaging.
        model.accepts_loss_kwargs = False
        # Adding one column not used by the model should have no impact
        eval_dataset = SampleIterableDataset(label_names=["labels", "extra"])

        with tempfile.TemporaryDirectory() as tmp_dir:
            args = RegressionTrainingArguments(output_dir=tmp_dir)
            trainer = Trainer(model=model, args=args, eval_dataset=eval_dataset, compute_metrics=AlmostAccuracy())
            results = trainer.evaluate()
            x, y = trainer.eval_dataset.dataset.x, trainer.eval_dataset.dataset.ys[0]
            pred = 1.5 * x + 2.5
            expected_loss = ((pred - y) ** 2).mean()
            self.assertAlmostEqual(results["eval_loss"], expected_loss, places=6)
            expected_acc = AlmostAccuracy()((pred, y))["accuracy"]
            self.assertAlmostEqual(results["eval_accuracy"], expected_acc)

            # With a number of elements not a round multiple of the batch size
            eval_dataset = SampleIterableDataset(length=66)
            results = trainer.evaluate(eval_dataset)

            x, y = eval_dataset.dataset.x, eval_dataset.dataset.ys[0]
            pred = 1.5 * x + 2.5
            expected_loss = ((pred - y) ** 2).mean()
            self.assertAlmostEqual(results["eval_loss"], expected_loss, places=6)
            expected_acc = AlmostAccuracy()((pred, y))["accuracy"]
            self.assertAlmostEqual(results["eval_accuracy"], expected_acc)

    def test_predict_iterable_dataset(self):
        config = RegressionModelConfig(a=1.5, b=2.5)
        model = RegressionPreTrainedModel(config)
        eval_dataset = SampleIterableDataset()

        with tempfile.TemporaryDirectory() as tmp_dir:
            args = RegressionTrainingArguments(output_dir=tmp_dir)
            trainer = Trainer(model=model, args=args, eval_dataset=eval_dataset, compute_metrics=AlmostAccuracy())
            preds = trainer.predict(trainer.eval_dataset).predictions
            x = eval_dataset.dataset.x
            self.assertTrue(np.allclose(preds, 1.5 * x + 2.5))

            # With a number of elements not a round multiple of the batch size
            # Adding one column not used by the model should have no impact
            test_dataset = SampleIterableDataset(length=66, label_names=["labels", "extra"])
            preds = trainer.predict(test_dataset).predictions
            x = test_dataset.dataset.x
            self.assertTrue(np.allclose(preds, 1.5 * x + 2.5))
