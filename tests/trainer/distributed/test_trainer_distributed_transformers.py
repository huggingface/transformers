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
Trainer tests for models sharded at load time by transformers' `DistributedConfig`.
"""

import json
import os
import tempfile

import torch
from parameterized import parameterized

from transformers.testing_utils import (
    TestCasePlus,
    execute_subprocess_async,
    get_torch_dist_unique_port,
    require_peft,
    require_torch_greater_or_equal,
    require_torch_multi_accelerator,
)
from transformers.utils import is_torch_greater_or_equal

from .test_trainer_distributed import SCRIPTS_DIR


@require_torch_greater_or_equal("2.7")
@require_torch_multi_accelerator
class TestTrainerDistributedConfig(TestCasePlus):
    def get_torchrun_cmd(self, script, script_args=None, nproc_per_node=2):
        cmd = [
            "torchrun",
            f"--nproc_per_node={nproc_per_node}",
            "--nnodes=1",
            f"--master_port={get_torch_dist_unique_port()}",
        ]
        cmd.append(os.path.join(SCRIPTS_DIR, script))
        return cmd + (script_args or [])

    @require_peft
    def test_peft_save_fsdp(self):
        """Save and reload an adapter whose weights are sharded with FSDP."""
        cmd = self.get_torchrun_cmd(
            "peft_save_distributed_config.py",
            ["--output_dir", self.get_auto_remove_tmp_dir(), "--parallelism", "fsdp"],
        )
        execute_subprocess_async(cmd, env=self.get_env())

    @require_peft
    def test_peft_save_tp(self):
        """Save and reload an adapter whose weights are tensor-parallel DTensors."""
        cmd = self.get_torchrun_cmd(
            "peft_save_distributed_config.py", ["--output_dir", self.get_auto_remove_tmp_dir(), "--parallelism", "tp"]
        )
        execute_subprocess_async(cmd, env=self.get_env())

    @require_peft
    def test_peft_save_trained_bias(self):
        """Same with sharded base-model parameters trained next to the adapter (the attention biases, `bias="lora_only"`)."""
        cmd = self.get_torchrun_cmd(
            "peft_save_distributed_config.py",
            [
                "--output_dir",
                self.get_auto_remove_tmp_dir(),
                "--model",
                "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
                "--bias",
                "lora_only",
                "--parallelism",
                "fsdp",
            ],
        )
        execute_subprocess_async(cmd, env=self.get_env())

    @parameterized.expand([("fsdp", 1), ("hsdp", 2)])
    def test_grad_accumulation_reduces_on_last_micro_batch(self, _, dp_replicate_size):
        """Gradients of a model sharded at load time are only reduced on the last micro-batch."""
        script_args = ["--output_dir", self.get_auto_remove_tmp_dir(), "--dp_replicate_size", str(dp_replicate_size)]
        execute_subprocess_async(
            self.get_torchrun_cmd("grad_accum_distributed_config.py", script_args), env=self.get_env()
        )

    @parameterized.expand(
        [
            ("sp", 2, 1, 1, 1, True),
            ("sp_grad_accumulation", 2, 1, 1, 2, True),
            ("fsdp_sp", 2, 2, 1, 2, True),
            ("tp_sp", 2, 1, 2, 1, True),
            ("sp_tokens_not_averaged_across_devices", 2, 1, 1, 1, False),
        ]
    )
    def test_sequence_parallel(self, _, sp_size, fsdp_size, tp_size, gradient_accumulation_steps, average_tokens):
        """A model split over sp and tp groups takes the same steps as a single device on the same samples."""
        if not is_torch_greater_or_equal("2.10" if fsdp_size > 1 else "2.9"):
            self.skipTest("Sequence parallelism requires torch>=2.9, and torch>=2.10 with FSDP2")
        with tempfile.TemporaryDirectory() as tmp_dir:

            def run(name, *, sp_size=1, fsdp_size=1, tp_size=1, grad_accum=1):
                metrics_file = os.path.join(tmp_dir, f"{name}.json")
                script_args = [
                    "--output_dir",
                    os.path.join(tmp_dir, name),
                    "--metrics_file",
                    metrics_file,
                    "--sp_size",
                    str(sp_size),
                    "--fsdp_size",
                    str(fsdp_size),
                    "--tp_size",
                    str(tp_size),
                    "--gradient_accumulation_steps",
                    str(grad_accum),
                ] + ([] if average_tokens else ["--no_average_tokens_across_devices"])
                cmd = self.get_torchrun_cmd(
                    "sp_distributed_config.py", script_args, nproc_per_node=sp_size * fsdp_size * tp_size
                )
                execute_subprocess_async(cmd, env=self.get_env())
                with open(metrics_file, encoding="utf-8") as f:
                    return json.load(f)

            # Each DP group processes a distinct batch, so a single device accumulates `fsdp_size`x more micro-batches
            # to cover the same samples per step. Run via torchrun (1 proc) to avoid DataParallel across GPUs.
            single_device = run("single_device", grad_accum=gradient_accumulation_steps * fsdp_size)
            sequence_parallel = run(
                "sequence_parallel",
                sp_size=sp_size,
                fsdp_size=fsdp_size,
                tp_size=tp_size,
                grad_accum=gradient_accumulation_steps,
            )

        for key in ("losses", "grad_norms", "eval_loss"):
            torch.testing.assert_close(
                torch.tensor(sequence_parallel[key]),
                torch.tensor(single_device[key]),
                rtol=1e-5,
                atol=1e-6,
                msg=f"{key} mismatch",
            )
        assert sequence_parallel["num_input_tokens_seen"] == single_device["num_input_tokens_seen"]

    def test_train_after_evaluate(self):
        """Training after an evaluation updates every parameter of a model sharded at load time."""
        script_args = ["--output_dir", self.get_auto_remove_tmp_dir()]
        execute_subprocess_async(
            self.get_torchrun_cmd("eval_before_train_distributed_config.py", script_args), env=self.get_env()
        )
