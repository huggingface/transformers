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

"""Check context-parallel prediction restrictions and loss-only evaluation."""

import argparse
import math

import pytest
import torch

from transformers import AutoModelForCausalLM, Qwen3Config, Trainer, TrainingArguments, default_data_collator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--expected_cp_size", type=int, required=True)
    parser.add_argument("--use_cpu", action="store_true")
    options = parser.parse_args()
    rows, sequence_length, vocab_size = 8, 128, 1024
    input_ids = torch.randint(vocab_size, (rows, sequence_length), generator=torch.Generator().manual_seed(0))
    labeled_dataset = [{"input_ids": tokens, "labels": tokens} for tokens in input_ids]
    unlabeled_dataset = [{"input_ids": tokens} for tokens in input_ids]
    torch.manual_seed(42)
    model = AutoModelForCausalLM.from_config(
        Qwen3Config(
            vocab_size=vocab_size,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=sequence_length,
            attn_implementation="sdpa",
        ),
        dtype=torch.float32 if options.use_cpu else torch.bfloat16,
    )
    lengths = []

    def observe_length(module, args, kwargs):
        lengths.append(kwargs["input_ids"].shape[1])

    handle = model.register_forward_pre_hook(observe_length, with_kwargs=True)
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=options.output_dir,
            max_steps=1,
            learning_rate=0.0,
            per_device_train_batch_size=1,
            per_device_eval_batch_size=2,
            use_cpu=options.use_cpu,
            bf16=not options.use_cpu,
            save_strategy="no",
            report_to=[],
            disable_tqdm=True,
        ),
        train_dataset=labeled_dataset,
        data_collator=default_data_collator,
    )
    assert trainer.get_cp_size() == options.expected_cp_size
    # FSDP2 prepares the model together with the optimizer before evaluation.
    trainer.train()
    assert math.isfinite(trainer.evaluate(labeled_dataset)["eval_loss"])

    for dataset in (labeled_dataset, unlabeled_dataset):
        if options.expected_cp_size > 1:
            lengths.clear()
            with pytest.raises(ValueError, match="Returning predictions with context parallelism"):
                trainer.predict(dataset)
            assert lengths == []
        else:
            output = trainer.predict(dataset)
            assert output.predictions.shape == (rows, sequence_length, vocab_size)
            if dataset is labeled_dataset:
                assert output.label_ids.shape == (rows, sequence_length)
            else:
                assert output.label_ids is None

    trainer.compute_metrics = lambda prediction: {"rows": len(prediction.predictions)}
    if options.expected_cp_size > 1:
        lengths.clear()
        with pytest.raises(ValueError, match="Returning predictions with context parallelism"):
            trainer.evaluate(labeled_dataset)
        assert lengths == []
    else:
        assert trainer.evaluate(labeled_dataset)["eval_rows"] == rows

    trainer.args.prediction_loss_only = True
    for dataset in (labeled_dataset, unlabeled_dataset):
        lengths.clear()
        output = trainer.predict(dataset)
        assert output.predictions is None
        assert output.label_ids is None
        assert set(lengths) == {sequence_length // options.expected_cp_size}
        if dataset is labeled_dataset:
            assert math.isfinite(output.metrics["test_loss"])

    handle.remove()
    trainer.end()


if __name__ == "__main__":
    main()
