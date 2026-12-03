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
"""Sequence parallel tester mixin for model tests."""

import copy
import math
from abc import ABC, abstractmethod

from parameterized import parameterized

from transformers import is_torch_available
from transformers.testing_utils import SINGLE_PROCESS_DEVICES, is_sequence_parallel_test, torch_device
from transformers.utils import is_torch_greater_or_equal

from .distributed_testing_utils import _deterministic_init_model_dir, run_distributed
from .test_fsdp_mixin import _get_available_fsdp_workers


if is_torch_available():
    import torch
    import torch.distributed as dist
    from torch.distributed.tensor import DTensor

    from transformers.distributed import DistributedConfig


# Set to None to run the sequence parallel tests for every causal language model.
SEQUENCE_PARALLEL_TEST_MODEL_TYPES = {
    "gemma3_text",
    "glm4_moe",
    "llama",
    "mistral",
    "phi3",
    "qwen3",
    "qwen3_moe",
}


def _make_batch(vocab_size: int, case: str, num_dp: int = 1):
    """
    Build one of three deterministic batches (2 rows per DP rank) that exercise every SP code path:

      - "unpacked": 8 tokens -> splits evenly as [4 | 4] across 2 ranks.
      - "packed":   8 tokens with a 5-token doc spanning both ranks + a 3-token doc restarting mid-rank-1.
      - "padded":   7 tokens (odd length forces SP to auto-pad to 8) + 2D `attention_mask`
                    with right-padding on row 0 and left-padding on row 1 (masked labels = -100).
    """
    seq_len = 7 if case == "padded" else 8
    batch_size = 2 * num_dp
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len), generator=torch.Generator().manual_seed(0))
    inputs = {"input_ids": input_ids}
    labels = input_ids.clone()

    if case == "packed":
        # Two packed documents per row: [0, 1, 2, 3 | 4, 0, 1, 2]
        inputs["position_ids"] = torch.tensor([[0, 1, 2, 3, 4, 0, 1, 2]] * batch_size)
    elif case == "padded":
        attention_mask = torch.tensor(
            [
                [1, 1, 1, 1, 0, 0, 0],  # right-padded
                [0, 0, 1, 1, 1, 1, 1],  # left-padded
            ]
        ).repeat(num_dp, 1)
        inputs["attention_mask"] = attention_mask
        labels = labels.masked_fill(attention_mask == 0, -100)

    return inputs, labels


def _dp_slice(model_sp, distributed_config, inputs, labels=None):
    """Return this rank's data-parallel row slice and local inputs/labels."""
    mesh_manager = model_sp._mesh_manager
    dp_rank = 0
    if distributed_config.dp_replicate_size > 1:
        dp_rank = mesh_manager.get_mesh("dp_replicate").get_local_rank() * distributed_config.fsdp_size
    if distributed_config.fsdp_size > 1:
        dp_rank += mesh_manager.get_mesh("fsdp").get_local_rank()
    rows = slice(2 * dp_rank, 2 * (dp_rank + 1))
    local_inputs = {k: v[rows] for k, v in inputs.items()}
    local_labels = None if labels is None else labels[rows]
    return rows, local_inputs, local_labels


def _test_sp_forward_impl(rank, config, model_class, atol, rtol, case, distributed_config=None):
    """Concatenating every rank's logit slice (trimmed of any SP padding) matches the unsharded logits."""
    with _deterministic_init_model_dir(rank, config, torch.float32, model_class) as model_dir:
        distributed_config = distributed_config or DistributedConfig(sp_size=dist.get_world_size())
        num_dp = distributed_config.fsdp_size * distributed_config.dp_replicate_size
        sp_size = distributed_config.sp_size
        model_sp = model_class.from_pretrained(model_dir, distributed_config=distributed_config)
        model_ref = model_class.from_pretrained(model_dir)
        sp_mesh = model_sp._mesh_manager.get_mesh("sp")
        inputs, _ = _make_batch(config.get_text_config().vocab_size, case, num_dp=num_dp)
        rows, local_inputs, _ = _dp_slice(model_sp, distributed_config, inputs)

        with torch.no_grad():
            logits = model_ref(**inputs, use_cache=False).logits[rows]
            logits_sp = model_sp(**local_inputs).logits
            if isinstance(logits_sp, DTensor):
                logits_sp = logits_sp.full_tensor()
            logits_sp = logits_sp.contiguous()

        # Each rank outputs its slice of the (possibly auto-padded) sequence; stitch all slices and trim padding.
        seq_len = inputs["input_ids"].shape[1]
        assert logits_sp.shape[1] == math.ceil(seq_len / sp_size)
        gathered = [torch.empty_like(logits_sp) for _ in range(sp_size)]
        dist.all_gather(gathered, logits_sp, group=sp_mesh.get_group())
        full_logits_sp = torch.cat(gathered, dim=1)[:, :seq_len]
        torch.testing.assert_close(full_logits_sp, logits, atol=atol, rtol=rtol, msg="SP and non-SP logits differ")
        dist.barrier()


def _test_sp_backward_impl(rank, config, model_class, atol, rtol, case, distributed_config=None):
    """Every rank reports the loss of the whole sequences, and the gradients averaged over the sp ranks match."""
    with _deterministic_init_model_dir(rank, config, torch.float32, model_class) as model_dir:
        distributed_config = distributed_config or DistributedConfig(sp_size=dist.get_world_size())
        num_dp = distributed_config.fsdp_size * distributed_config.dp_replicate_size
        model_sp = model_class.from_pretrained(model_dir, distributed_config=distributed_config)
        model_ref = model_class.from_pretrained(model_dir)
        inputs, labels = _make_batch(config.get_text_config().vocab_size, case, num_dp=num_dp)
        _, local_inputs, local_labels = _dp_slice(model_sp, distributed_config, inputs, labels)

        loss = model_ref(**inputs, labels=labels, use_cache=False).loss
        loss.backward()
        loss_sp = model_sp(**local_inputs, labels=local_labels).loss
        loss_sp.backward()

        loss_sp = loss_sp.detach().clone()
        for dim in ("dp_replicate", "fsdp"):
            if getattr(distributed_config, f"{dim}_size") > 1:
                dist.all_reduce(loss_sp, group=model_sp._mesh_manager.get_mesh(dim).get_group())
        loss_sp /= num_dp
        torch.testing.assert_close(loss_sp, loss, atol=atol, rtol=rtol, msg="SP and non-SP losses differ")

        # FSDP2 shards the model over the sp ranks too, and averages their gradients into the one of the whole
        # sequences: a parameter a slice does not reach (an expert no token of it is routed to) contributes nothing
        for (name, param), (_, param_sp) in zip(
            model_ref.named_parameters(), model_sp.named_parameters(), strict=True
        ):
            grad = torch.zeros_like(param) if param.grad is None else param.grad
            if param_sp.grad is None:
                grad_sp = torch.zeros_like(grad)
            elif isinstance(param_sp.grad, DTensor):
                grad_sp = param_sp.grad.full_tensor()
            else:
                grad_sp = param_sp.grad
            torch.testing.assert_close(grad_sp, grad, atol=atol, rtol=rtol, msg=f"{name} differs")
        dist.barrier()


class SequenceParallelTesterMixin(ABC):
    """
    Mixin for sequence parallel tests. Add to model test classes alongside ModelTesterMixin.

    The model_tester (e.g., CausalLMModelTester) already provides `get_config()` and `causal_lm_class`; every test
    loads that tiny model on `sequence_parallel_size` CPU ranks, each holding a slice of every sequence, and compares
    it with the same weights on the whole sequences.
    """

    sequence_parallel_size: int = 2
    sequence_parallel_atol: float = 1e-5
    sequence_parallel_rtol: float = 1e-5

    @property
    @abstractmethod
    def model_tester(self):
        """The model tester instance (e.g., CausalLMModelTester)."""
        ...

    def _skip_if_sp_not_supported(self):
        if not is_torch_greater_or_equal("2.9"):
            self.skipTest("Sequence parallelism requires torch>=2.9")
        if torch._C._get_accelerator().type == "mps":
            self.skipTest("The device mesh is built on the default accelerator, which MPS cannot back")
        if torch_device in SINGLE_PROCESS_DEVICES:
            self.skipTest(f"Distributed tests spawn one process per device, which {torch_device!r} doesn't allow")
        if _get_available_fsdp_workers() < self.sequence_parallel_size:
            self.skipTest(f"Need at least {self.sequence_parallel_size} workers")
        config = self.model_tester.get_config()
        if getattr(config, "base_model_sp_plan", None) is None:
            self.skipTest("Model does not have a sequence parallel plan (base_model_sp_plan)")
        if (
            SEQUENCE_PARALLEL_TEST_MODEL_TYPES is not None
            and config.model_type not in SEQUENCE_PARALLEL_TEST_MODEL_TYPES
        ):
            self.skipTest(
                f"Sequence parallel tests are not enabled for model_type={config.model_type!r} "
                f"(enabled: {sorted(SEQUENCE_PARALLEL_TEST_MODEL_TYPES)}). "
                "Set SEQUENCE_PARALLEL_TEST_MODEL_TYPES = None to run all tests."
            )

    def _get_sp_config(self):
        config = copy.deepcopy(self.model_tester.get_config())
        # the auxiliary load-balancing loss of the MoE models does not sum over the tokens of a sequence
        if hasattr(config.get_text_config(), "output_router_logits"):
            config.get_text_config().output_router_logits = False
        return config

    def _run_sp_test(self, test_impl, case):
        self._skip_if_sp_not_supported()
        config, model_class = self._get_sp_config(), self.model_tester.causal_lm_class
        run_distributed(world_size=self.sequence_parallel_size, backend="gloo")(test_impl)(
            config, model_class, self.sequence_parallel_atol, self.sequence_parallel_rtol, case
        )

    @parameterized.expand(["unpacked", "packed", "padded"])
    @is_sequence_parallel_test
    def test_sp_forward(self, case):
        self._run_sp_test(_test_sp_forward_impl, case)

    @parameterized.expand(["unpacked", "packed", "padded"])
    @is_sequence_parallel_test
    def test_sp_backward(self, case):
        self._run_sp_test(_test_sp_backward_impl, case)
