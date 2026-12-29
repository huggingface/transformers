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

"""
Worker script: `Trainer` saves a checkpoint of a model sharded at load time by `DistributedConfig` and resumes from
it, restoring each rank's own optimizer moments and the model weights, then trains one more step.

Launched via ``torchrun`` from ``test_trainer_distributed_transformers.py``.
"""

import argparse
import os
from datetime import timedelta

import torch
import torch.distributed as dist
from datasets import Dataset
from safetensors.torch import load_file
from torch.distributed.tensor import DTensor

from transformers import AutoModelForCausalLM, Trainer, TrainerCallback, TrainingArguments
from transformers.distributed import DistributedConfig
from transformers.distributed.utils import get_distributed_backend
from transformers.testing_utils import torch_device
from transformers.trainer import OPTIMIZER_NAME
from transformers.utils import SAFE_WEIGHTS_NAME


def to_local(tensor):
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def to_full(tensor):
    return tensor.full_tensor() if isinstance(tensor, DTensor) else tensor


class ResumeChecker(TrainerCallback):
    def __init__(self, saved_moments, saved_params):
        self.saved_moments = saved_moments
        self.saved_params = saved_params
        self.trainer = None

    def on_train_begin(self, args, state, control, **kwargs):
        optimizer_state = self.trainer.optimizer.state_dict()["state"]
        # A checkpoint saved with another layout gives its weights, and the optimizer starts from scratch.
        assert len(optimizer_state) == len(self.saved_moments)
        for param_id, moments in self.saved_moments.items():
            for key, saved in moments.items():
                loaded = to_local(optimizer_state[param_id][key])
                assert torch.equal(loaded, to_local(saved)), f"optimizer moment {key} of param {param_id} not restored"
        for name, param in self.trainer.model.named_parameters():
            full = to_full(param.data)
            torch.testing.assert_close(full, self.saved_params[name], rtol=0, atol=0)
        assert self.trainer.lr_scheduler.state_dict()["last_epoch"] == state.global_step


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--parallelism", choices=["fsdp", "tp"], required=True)
    parser.add_argument("--resume_parallelism", choices=["fsdp", "tp"], default=None)
    script_args = parser.parse_args()
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    if torch_device != "cpu":
        torch.accelerator.set_device_index(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(backend=get_distributed_backend(torch_device), timeout=timedelta(seconds=60))
    try:
        resume_and_check(script_args, rank, world_size)
    finally:
        dist.destroy_process_group()


def resume_and_check(script_args, rank, world_size):
    model_name = "trl-internal-testing/tiny-Qwen3ForCausalLM"
    distributed_config = DistributedConfig(**{f"{script_args.parallelism}_size": world_size})
    input_ids = [[1, 2, 3, 4, 5, 6, 7, 8]] * 4

    def make_dataset():
        return Dataset.from_dict({"input_ids": input_ids, "labels": input_ids})

    common_args = {
        "output_dir": script_args.output_dir,
        "learning_rate": 0.1,
        "lr_scheduler_type": "constant",
        "per_device_train_batch_size": 1,
        "save_strategy": "steps",
        "save_steps": 1,
    }

    model = AutoModelForCausalLM.from_pretrained(model_name, distributed_config=distributed_config)
    args = TrainingArguments(max_steps=1, **common_args)
    trainer = Trainer(model=model, args=args, train_dataset=make_dataset())
    assert trainer.is_distributed_loading_by_transformers
    trainer.train()
    checkpoint_dir = os.path.join(script_args.output_dir, "checkpoint-1")
    assert trainer.state.global_step == 1

    saved_moments = trainer.optimizer.state_dict()["state"]
    resume_parallelism = script_args.resume_parallelism or script_args.parallelism
    if resume_parallelism != script_args.parallelism:
        saved_moments = {}
        distributed_config = DistributedConfig(**{f"{resume_parallelism}_size": world_size})
    saved_params = {name: to_full(param.data).clone() for name, param in trainer.model.named_parameters()}
    dist.barrier()
    if rank == 0:
        for i in range(world_size):
            assert os.path.isfile(os.path.join(checkpoint_dir, f"rank{i}-of-{world_size}-{OPTIMIZER_NAME}"))
        assert not os.path.exists(os.path.join(checkpoint_dir, OPTIMIZER_NAME))
        # The checkpoint holds the full weights, while each rank holds its shard.
        checkpoint_weights = load_file(os.path.join(checkpoint_dir, SAFE_WEIGHTS_NAME))
        for name, param in trainer.model.named_parameters():
            torch.testing.assert_close(checkpoint_weights[name], saved_params[name].cpu(), rtol=0, atol=0)
    dist.barrier()

    # Resume in a fresh model and Trainer, and train one more step.
    resumed_model = AutoModelForCausalLM.from_pretrained(model_name, distributed_config=distributed_config)
    resumed_args = TrainingArguments(max_steps=2, **common_args)
    checker = ResumeChecker(saved_moments, saved_params)
    resumed_trainer = Trainer(
        model=resumed_model,
        args=resumed_args,
        train_dataset=make_dataset(),
        callbacks=[checker],
    )
    checker.trainer = resumed_trainer
    assert resumed_trainer.is_distributed_loading_by_transformers
    resumed_trainer.train(resume_from_checkpoint=checkpoint_dir)
    assert resumed_trainer.state.global_step == 2

    for name, param in resumed_trainer.model.named_parameters():
        full = to_full(param.data)
        assert not torch.equal(full, saved_params[name]), f"{name} has not changed after the resumed step"
    dist.barrier()
    if rank == 0:
        for i in range(world_size):
            file = os.path.join(script_args.output_dir, "checkpoint-2", f"rank{i}-of-{world_size}-{OPTIMIZER_NAME}")
            assert os.path.isfile(file)
    dist.barrier()


if __name__ == "__main__":
    main()
