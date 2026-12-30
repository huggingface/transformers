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

"""FSDP tester mixin for model tests."""

import json
import logging
import os
import sys
import tempfile
import time
import traceback
from abc import ABC, abstractmethod
from collections import defaultdict
from contextlib import contextmanager

from parameterized import parameterized

from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, is_torch_available
from transformers.testing_utils import (
    SINGLE_PROCESS_DEVICES,
    backend_device_count,
    backend_empty_cache,
    backend_torch_accelerator_module,
    init_test_logger,
    is_fsdp_test,
    require_torch_greater_or_equal,
    torch_device,
)
from transformers.trainer_utils import set_seed

from .distributed_testing_utils import (
    _get_distributed_backend,
    _get_distributed_device_type,
    _get_rank_device,
    _set_rank_device,
    _start_rank_processes,
)


logger = logging.getLogger("transformers.training_test")


if is_torch_available():
    import torch
    import torch.distributed as dist
    from torch.distributed.tensor import Replicate, Shard
    from torch.nn.parallel import DistributedDataParallel as DDP

    from transformers.distributed import DistributedConfig
    from transformers.distributed.checkpoint import load_optimizer_distributed, save_optimizer_distributed
    from transformers.distributed.fsdp import _resolve_tied_embed_lm_head_plan, is_fsdp_managed_module
    from transformers.distributed.utils import gather_full_state_dict


# =============================================================================
# Constants
# =============================================================================

BATCH_SIZE = 2
SEQ_LEN = 64
NUM_STEPS = 20
LR = 3e-4
SEED = 42
DDP_FSDP_RTOL = 1e-5
DDP_FSDP_ATOL = 1e-5
BF16_GRAD_RTOL = 2e-2

# Set to None to run distributed FSDP tests for every model with a plan.
FSDP_DISTRIBUTED_TEST_MODEL_TYPES = {
    "cohere2_moe",
    # Keeps its router weight in float32 (`_keep_in_fp32_modules_strict`)
    "ernie4_5_moe",
    "llama",
    "mistral",
    "mixtral",
    "qwen3",
    "qwen3_moe",
}


# =============================================================================
# Distributed helpers (top-level for pickling to the rank processes)
# =============================================================================


def _get_available_fsdp_workers():
    if _get_distributed_device_type() == "cpu":
        return os.cpu_count() or 1
    return backend_device_count(_get_distributed_device_type())


def _set_determinism(seed):
    torch.use_deterministic_algorithms(True)
    if _get_distributed_device_type() == "cuda" and torch.cuda.is_available():
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    set_seed(seed)


@contextmanager
def _distributed_tmpdir(rank):
    if rank == 0:
        tmpdir_obj = tempfile.TemporaryDirectory()
        tmpdir_list = [tmpdir_obj.name]
    else:
        tmpdir_obj = None
        tmpdir_list = [None]
    dist.broadcast_object_list(tmpdir_list, src=0)
    try:
        yield tmpdir_list[0]
    finally:
        if rank == 0 and tmpdir_obj is not None:
            tmpdir_obj.cleanup()


@contextmanager
def _deterministic_init_model_dir(rank, config, dtype):
    with _distributed_tmpdir(rank) as model_dir:
        if rank == 0:
            set_seed(SEED)
            model = AutoModelForCausalLM.from_config(config).to(dtype)
            model.save_pretrained(model_dir)
            del model
        dist.barrier()
        yield model_dir


def _fsdp_global_wrapper(
    rank, test_name, func, func_args, func_kwargs, world_size, store_host, store_port, results_file
):
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["MASTER_ADDR"] = store_host
    os.environ["MASTER_PORT"] = str(store_port)

    _set_determinism(SEED)
    # some backends, e.g. tpu, require the rank to be set before initializing the process group
    _set_rank_device(rank)
    rendezvous_store = dist.TCPStore(store_host, store_port, world_size=None, is_master=False)
    dist.init_process_group(
        backend=_get_distributed_backend(), store=rendezvous_store, rank=rank, world_size=world_size
    )

    if rank == 0:
        start_time = time.perf_counter()
        print(f"[FSDP] Starting test: {test_name}", flush=True)

    error = None
    try:
        func(rank, *func_args, **func_kwargs)
    except Exception as e:
        error = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"

    error_flag = torch.tensor([1 if error else 0], device=_get_rank_device(rank))
    dist.all_reduce(error_flag, op=dist.ReduceOp.MAX)
    any_failed = error_flag.item() > 0

    if rank == 0:
        elapsed = time.perf_counter() - start_time
        status = "FAIL" if any_failed else "PASS"
        output_stream = sys.stderr if any_failed else sys.stdout
        print(f"[FSDP] {status} test: {test_name} ({elapsed:.1f}s)", file=output_stream, flush=True)
        with open(results_file, "w", encoding="utf-8") as f:
            json.dump({"error": error or ("Failed on another rank" if any_failed else None)}, f)

    backend_empty_cache(_get_distributed_device_type())
    dist.barrier()
    dist.destroy_process_group()


# =============================================================================
# Training helpers (top-level for pickling)
# =============================================================================


def _build_repeated_training_batches(config, device, num_steps):
    """Create one deterministic batch and reuse it across steps."""
    generator = torch.Generator(device=device)
    generator.manual_seed(SEED)
    input_ids = torch.randint(0, config.vocab_size, (BATCH_SIZE, SEQ_LEN), device=device, generator=generator)
    labels = input_ids.clone()
    return [(input_ids, labels)] * num_steps


def _run_training_steps(model, optimizer, batches, *, track_grad_norms=True):
    """Forward/backward/step over batches. Returns (losses, grad_norms)."""
    losses, grad_norms = [], []
    for input_ids, labels in batches:
        optimizer.zero_grad()
        loss = model(input_ids=input_ids, labels=labels, use_cache=False).loss
        loss.backward()
        if track_grad_norms:
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float("inf"))
            grad_norms.append(grad_norm.item())
        optimizer.step()
        losses.append(loss.detach().item())
    return losses, grad_norms


def _save_training_state(model, optimizer, training_state_dir):
    """Save optimizer (canonical DCP path) plus per-rank RNG for resume."""
    save_optimizer_distributed(model, optimizer, os.path.join(training_state_dir, "optim"))
    rng = {"cpu": torch.get_rng_state()}
    accelerator_module = backend_torch_accelerator_module(_get_distributed_device_type())
    if accelerator_module is not None and hasattr(accelerator_module, "get_rng_state"):
        accel_rng = accelerator_module.get_rng_state()
        if accel_rng is not None:
            rng["accel"] = accel_rng
    torch.save(rng, os.path.join(training_state_dir, f"rng_rank{dist.get_rank()}.pt"))


def _load_training_state(model, optimizer, training_state_dir):
    """Inverse of `_save_training_state`."""
    load_optimizer_distributed(model, optimizer, os.path.join(training_state_dir, "optim"))
    rng = torch.load(os.path.join(training_state_dir, f"rng_rank{dist.get_rank()}.pt"), weights_only=False)
    torch.set_rng_state(rng["cpu"])
    if "accel" in rng:
        accelerator_module = backend_torch_accelerator_module(_get_distributed_device_type())
        if accelerator_module is not None and hasattr(accelerator_module, "set_rng_state"):
            accelerator_module.set_rng_state(rng["accel"])


def _checkpoint_and_resume(pre_model, pre_optimizer, dtype, distributed_config, lr):
    """Save model+optimizer, scramble RNG, reload and restore training state."""
    rank = dist.get_rank()
    with _distributed_tmpdir(rank) as tmpdir:
        model_dir = os.path.join(tmpdir, "model")
        training_state_dir = os.path.join(tmpdir, "training_state")

        pre_model.save_pretrained(model_dir, is_main_process=(rank == 0))
        _save_training_state(pre_model, pre_optimizer, training_state_dir)
        dist.barrier()

        # Intentionally scramble RNG to prove checkpoint restore works
        _set_determinism(SEED + 1234)
        resumed_model = AutoModelForCausalLM.from_pretrained(
            model_dir, torch_dtype=dtype, distributed_config=distributed_config
        )
        resumed_model.train()
        resumed_optimizer = torch.optim.Adam(resumed_model.parameters(), lr=lr)
        _load_training_state(resumed_model, resumed_optimizer, training_state_dir)
        dist.barrier()
        return resumed_model, resumed_optimizer


def train_ddp(rank, batches, lr, device, dtype, init_model_dir):
    _set_determinism(SEED)
    model = AutoModelForCausalLM.from_pretrained(init_model_dir, torch_dtype=dtype).to(device)
    # MoE/conditional-routing variants may not use all params on every step, and DDP would otherwise fail.
    ddp_kwargs = {"find_unused_parameters": True}
    if device.type != "cpu":
        ddp_kwargs["device_ids"] = [rank]
    ddp_model = DDP(model, **ddp_kwargs)
    ddp_model.train()
    optimizer = torch.optim.Adam(ddp_model.parameters(), lr=lr)

    losses, grad_norms = _run_training_steps(ddp_model, optimizer, batches)
    if dist.get_rank() != 0:
        state_dict = {}
    else:
        # Only rank 0 returns data to match gather_full_state_dict semantics.
        state_dict = {k: v.clone().detach().cpu() for k, v in ddp_model.module.state_dict().items()}

    del optimizer, ddp_model, model
    backend_empty_cache(_get_distributed_device_type())
    dist.barrier()

    return losses, grad_norms, state_dict


def train_fsdp2(
    rank,
    batches,
    lr,
    dtype,
    init_model_dir,
    checkpoint_step,
):
    distributed_config = DistributedConfig(fsdp_size=dist.get_world_size())

    # Phase 1: Pre-checkpoint run
    _set_determinism(SEED)
    pre_ckpt_model = AutoModelForCausalLM.from_pretrained(
        init_model_dir, torch_dtype=dtype, distributed_config=distributed_config
    )
    pre_ckpt_model.train()
    pre_ckpt_optimizer = torch.optim.Adam(pre_ckpt_model.parameters(), lr=lr)
    pre_ckpt_losses, pre_ckpt_grad_norms = _run_training_steps(
        pre_ckpt_model, pre_ckpt_optimizer, batches[:checkpoint_step]
    )

    # Phase 2: Save checkpoint, then load into a fresh model
    resumed_model, resumed_optimizer = _checkpoint_and_resume(
        pre_ckpt_model, pre_ckpt_optimizer, dtype, distributed_config, lr
    )

    # Phase 3: Post-checkpoint run
    post_ckpt_losses, post_ckpt_grad_norms = _run_training_steps(
        resumed_model, resumed_optimizer, batches[checkpoint_step:]
    )

    return (
        pre_ckpt_losses + post_ckpt_losses,
        pre_ckpt_grad_norms + post_ckpt_grad_norms,
        gather_full_state_dict(resumed_model),
    )


# =============================================================================
# Distributed test implementations (top-level for pickling to the rank processes)
# =============================================================================


def _test_fsdp2_save_load_impl(rank, config_class, config_dict, dp_replicate_size=1):
    """Save FSDP2 model via save_pretrained, load via from_pretrained, compare state dicts."""
    init_test_logger()

    config = config_class.from_dict(config_dict)
    distributed_config = DistributedConfig(
        dp_replicate_size=dp_replicate_size, fsdp_size=dist.get_world_size() // dp_replicate_size
    )

    with _deterministic_init_model_dir(rank, config, torch.float32) as init_dir:
        _set_determinism(SEED)
        model = AutoModelForCausalLM.from_pretrained(init_dir, distributed_config=distributed_config)
        dist.barrier()

        state_dict_before = gather_full_state_dict(model)

        with _distributed_tmpdir(rank) as tmpdir:
            model.save_pretrained(tmpdir, is_main_process=(rank == 0))
            dist.barrier()
            new_model = AutoModelForCausalLM.from_pretrained(tmpdir, distributed_config=distributed_config)
            dist.barrier()

        state_dict_after = gather_full_state_dict(new_model)
        for key in state_dict_before:
            assert key in state_dict_after, f"After save/load: Key {key} missing after load"
            torch.testing.assert_close(
                state_dict_before[key],
                state_dict_after[key],
                rtol=0,
                atol=0,
                msg=f"After save/load: Weight mismatch for {key}",
            )

        if rank == 0:
            logger.debug(f"FSDP2 save/load test passed: all {len(state_dict_before)} parameters match exactly.")


def _test_fsdp2_bf16_training_impl(rank, config_class, config_dict):
    """Train in bfloat16 with the model sharded at load time, float32-kept parameters included."""
    init_test_logger()

    config = config_class.from_dict(config_dict)
    distributed_config = DistributedConfig(fsdp_size=dist.get_world_size())

    with _deterministic_init_model_dir(rank, config, torch.bfloat16) as init_dir:
        _set_determinism(SEED)
        model = AutoModelForCausalLM.from_pretrained(
            init_dir, torch_dtype=torch.bfloat16, distributed_config=distributed_config
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
        batches = _build_repeated_training_batches(config, _get_rank_device(rank), num_steps=2)
        losses, _ = _run_training_steps(model, optimizer, batches, track_grad_norms=False)
        assert all(torch.isfinite(torch.tensor(losses))), f"Non-finite losses: {losses}"


def _test_fsdp2_save_load_dcp_impl(rank, config_class, config_dict, dp_replicate_size=1):
    """Save FSDP2 model via save_pretrained(distributed_checkpoint=True), reload, compare state dicts."""
    init_test_logger()

    config = config_class.from_dict(config_dict)
    distributed_config = DistributedConfig(
        dp_replicate_size=dp_replicate_size, fsdp_size=dist.get_world_size() // dp_replicate_size
    )

    with _deterministic_init_model_dir(rank, config, torch.float32) as init_dir:
        _set_determinism(SEED)
        model = AutoModelForCausalLM.from_pretrained(init_dir, distributed_config=distributed_config)
        dist.barrier()

        state_dict_before = gather_full_state_dict(model)

        with _distributed_tmpdir(rank) as tmpdir:
            model.save_pretrained(tmpdir, is_main_process=(rank == 0), distributed_checkpoint=True)
            dist.barrier()
            new_model = AutoModelForCausalLM.from_pretrained(tmpdir, distributed_config=distributed_config)
            dist.barrier()

        state_dict_after = gather_full_state_dict(new_model)
        for key in state_dict_before:
            assert key in state_dict_after, f"After DCP save/load: Key {key} missing after load"
            torch.testing.assert_close(
                state_dict_before[key],
                state_dict_after[key],
                rtol=0,
                atol=0,
                msg=f"After DCP save/load: Weight mismatch for {key}",
            )

        if rank == 0:
            logger.debug(f"FSDP2 DCP save/load test passed: all {len(state_dict_before)} parameters match exactly.")


def _test_fsdp2_sharding_structure_impl(rank, config_class, config_dict, tie_word_embeddings):
    """Verify that apply_fully_sharded_data_parallel wraps exactly the right modules."""
    init_test_logger()

    config = config_class.from_dict(config_dict)
    config.tie_word_embeddings = tie_word_embeddings
    distributed_config = DistributedConfig(fsdp_size=dist.get_world_size())

    with _deterministic_init_model_dir(rank, config, torch.float32) as init_dir:
        _set_determinism(SEED)
        model = AutoModelForCausalLM.from_pretrained(init_dir, distributed_config=distributed_config)
        dist.barrier()

        fsdp_plan = _resolve_tied_embed_lm_head_plan(model._fsdp_plan, model)
        expected_targets = {""} | model._expand_parallel_plan(fsdp_plan).keys()
        actual_targets = {name for name, module in model.named_modules() if type(module).__name__.startswith("FSDP")}

        if rank == 0:
            logger.debug(f"  Weights tied: {tie_word_embeddings}")
            logger.debug(f"  Expected FSDP targets: {sorted(expected_targets)}")
            logger.debug(f"  Actual FSDP targets:   {sorted(actual_targets)}")

        missing = expected_targets - actual_targets
        extra = actual_targets - expected_targets
        assert not missing and not extra, (
            f"FSDP target mismatch.\n"
            f"  Missing (expected but not wrapped): {sorted(missing)}\n"
            f"  Extra (wrapped but not expected):   {sorted(extra)}"
        )

        if rank == 0:
            logger.debug(f"  FSDP sharding structure OK ({len(actual_targets)} targets)")


def _test_fsdp2_plan_vs_ddp_impl(rank, config_class, config_dict, tie_word_embeddings, dtype=None):
    """Validate DDP-vs-FSDP2 trace matching using the model's declared FSDP plan."""
    init_test_logger()

    if dtype is None:
        dtype = torch.float32

    device = _get_rank_device(rank)
    config = config_class.from_dict(config_dict)
    config.tie_word_embeddings = tie_word_embeddings

    checkpoint_step = NUM_STEPS // 2
    batches = _build_repeated_training_batches(config, device, NUM_STEPS)

    with _deterministic_init_model_dir(rank, config, dtype) as init_model_dir:
        ddp_losses, ddp_grad_norms, ddp_state_dict = train_ddp(rank, batches, LR, device, dtype, init_model_dir)
        fsdp_losses, fsdp_grad_norms, fsdp_state_dict = train_fsdp2(
            rank,
            batches,
            LR,
            dtype,
            init_model_dir=init_model_dir,
            checkpoint_step=checkpoint_step,
        )

    for step in range(len(ddp_losses)):
        torch.testing.assert_close(
            torch.tensor(ddp_losses[step]),
            torch.tensor(fsdp_losses[step]),
            rtol=DDP_FSDP_RTOL,
            atol=DDP_FSDP_ATOL,
            msg=f"Loss mismatch at step {step}: DDP={ddp_losses[step]}, FSDP2={fsdp_losses[step]}",
        )
        torch.testing.assert_close(
            torch.tensor(ddp_grad_norms[step]),
            torch.tensor(fsdp_grad_norms[step]),
            rtol=DDP_FSDP_RTOL,
            atol=DDP_FSDP_ATOL,
            msg=f"Grad norm mismatch at step {step}: DDP={ddp_grad_norms[step]}, FSDP2={fsdp_grad_norms[step]}",
        )

    for key in ddp_state_dict:
        assert key in fsdp_state_dict, f"Key {key} missing from FSDP2 state dict"
        torch.testing.assert_close(
            ddp_state_dict[key],
            fsdp_state_dict[key],
            rtol=DDP_FSDP_RTOL,
            atol=DDP_FSDP_ATOL,
            msg=f"Weight mismatch for {key}: DDP vs FSDP2",
        )

    if rank == 0:
        logger.debug("DDP and FSDP2 comparison checks passed.")


def _grad_norm_across_meshes(model):
    """Total gradient norm of parameters living on different device meshes (what the Trainer does)."""
    from torch.distributed.tensor import DTensor
    from torch.nn.utils import get_total_norm

    grads_by_mesh = defaultdict(list)
    for param in model.parameters():
        if param.grad is not None:
            grads_by_mesh[param.grad.device_mesh if isinstance(param.grad, DTensor) else None].append(param.grad)
    norms = [get_total_norm(grads) for grads in grads_by_mesh.values()]
    norms = [n.full_tensor() if isinstance(n, DTensor) else n for n in norms]
    return torch.linalg.vector_norm(torch.stack(norms))


def _test_fsdp2_expert_parallel_2d_vs_ddp_impl(rank, config_class, config_dict, dtype=None):
    """
    DDP vs a 2-D (fsdp, tp) mesh with expert parallelism on `tp`. DDP sees the whole batch on every rank; each `fsdp`
    rank of the 2-D run sees its own slice of it, so FSDP2's reduction over `fsdp` is exercised. Losses, gradient norms
    and final weights have to match step by step.
    """
    init_test_logger()

    if dtype is None:
        dtype = torch.float32

    device = _get_rank_device(rank)
    config = config_class.from_dict(config_dict)
    world_size = dist.get_world_size()
    dp = world_size // 2
    generator = torch.Generator(device=device)
    generator.manual_seed(SEED)
    input_ids = torch.randint(0, config.vocab_size, (dp * BATCH_SIZE, SEQ_LEN), device=device, generator=generator)
    batches = [(input_ids, input_ids.clone())] * NUM_STEPS

    with _deterministic_init_model_dir(rank, config, dtype) as init_model_dir:
        ddp_losses, ddp_grad_norms, ddp_state_dict = train_ddp(rank, batches, LR, device, dtype, init_model_dir)

        _set_determinism(SEED)
        model = AutoModelForCausalLM.from_pretrained(
            init_model_dir,
            torch_dtype=dtype,
            distributed_config=DistributedConfig(tp_size=2, fsdp_size=dp, ep_size=2),
        )
        assert model.tp_size == 2 and model.fsdp_size == dp
        assert model._device_mesh.mesh_dim_names == ("pp", "fsdp", "tp")
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=LR, foreach=False)
        dp_rank = model._device_mesh["fsdp"].get_local_rank()
        dp_group = model._device_mesh["fsdp"].get_group()
        losses, grad_norms = [], []
        for ids, labels in batches:
            rows = slice(dp_rank * BATCH_SIZE, (dp_rank + 1) * BATCH_SIZE)
            optimizer.zero_grad()
            loss = model(input_ids=ids[rows], labels=labels[rows], use_cache=False).loss
            loss.backward()
            grad_norms.append(_grad_norm_across_meshes(model).item())
            optimizer.step()
            loss = loss.detach()
            dist.all_reduce(loss, group=dp_group)
            losses.append(loss.item() / dp)
        state_dict = gather_full_state_dict(model)

    for step in range(len(ddp_losses)):
        torch.testing.assert_close(
            torch.tensor(ddp_losses[step]),
            torch.tensor(losses[step]),
            rtol=DDP_FSDP_RTOL,
            atol=DDP_FSDP_ATOL,
            msg=f"Loss mismatch at step {step}: DDP={ddp_losses[step]}, FSDP2+EP={losses[step]}",
        )
        torch.testing.assert_close(
            torch.tensor(ddp_grad_norms[step]),
            torch.tensor(grad_norms[step]),
            rtol=DDP_FSDP_RTOL,
            atol=DDP_FSDP_ATOL,
            msg=f"Grad norm mismatch at step {step}: DDP={ddp_grad_norms[step]}, FSDP2+EP={grad_norms[step]}",
        )

    for key in ddp_state_dict:
        assert key in state_dict, f"Key {key} missing from FSDP2+EP state dict"
        torch.testing.assert_close(
            ddp_state_dict[key],
            state_dict[key],
            rtol=DDP_FSDP_RTOL,
            atol=DDP_FSDP_ATOL,
            msg=f"Weight mismatch for {key}: DDP vs FSDP2+EP",
        )

    if rank == 0:
        logger.debug("DDP and FSDP2+EP (2-D mesh) comparison checks passed.")


def _test_fsdp2_expert_parallel_bf16_grads_impl(rank, config_class, config_dict):
    """
    Token dispatch in bfloat16 with `fsdp_size=world_size, ep_size=2`: after one backward, the loss and every gradient
    match the whole batch on one device.
    """
    init_test_logger()

    dtype = torch.bfloat16
    device = _get_rank_device(rank)
    config = config_class.from_dict(config_dict)
    world_size = dist.get_world_size()
    generator = torch.Generator(device=device)
    generator.manual_seed(SEED)
    input_ids = torch.randint(
        0, config.vocab_size, (world_size * BATCH_SIZE, SEQ_LEN), device=device, generator=generator
    )

    with _deterministic_init_model_dir(rank, config, dtype) as init_model_dir:
        reference = AutoModelForCausalLM.from_pretrained(init_model_dir, torch_dtype=dtype).to(device)
        reference.train()
        reference_loss = reference(input_ids=input_ids, labels=input_ids, use_cache=False).loss
        reference_loss.backward()
        expected = {name: param.grad.float() for name, param in reference.named_parameters() if param.grad is not None}
        del reference

        model = AutoModelForCausalLM.from_pretrained(
            init_model_dir,
            torch_dtype=dtype,
            distributed_config=DistributedConfig(fsdp_size=world_size, ep_size=2),
        )
        model.train()
        dp_rank = model._device_mesh["fsdp"].get_local_rank()
        dp_group = model._device_mesh["fsdp"].get_group()
        rows = slice(dp_rank * BATCH_SIZE, (dp_rank + 1) * BATCH_SIZE)
        loss = model(input_ids=input_ids[rows], labels=input_ids[rows], use_cache=False).loss
        loss.backward()
        actual = {
            name: param.grad.full_tensor().float()
            for name, param in model.named_parameters()
            if param.grad is not None
        }
        loss = loss.detach()
        dist.all_reduce(loss, group=dp_group)
        loss = loss / world_size

    torch.testing.assert_close(
        loss.float(),
        reference_loss.detach().float(),
        rtol=BF16_GRAD_RTOL,
        atol=0.0,
        msg=f"Loss mismatch: one device={reference_loss.item()}, FSDP2+EP={loss.item()}",
    )
    for name, grad in expected.items():
        torch.testing.assert_close(
            actual[name].norm(),
            grad.norm(),
            rtol=BF16_GRAD_RTOL,
            atol=0.0,
            msg=f"Gradient norm mismatch for {name}: one device={grad.norm()}, FSDP2+EP={actual[name].norm()}",
        )

    if rank == 0:
        logger.debug("FSDP2+EP (bf16) gradient checks passed.")


def _test_hsdp_grad_accumulation_vs_single_device_impl(rank, config_class, config_dict, dp_replicate_size, ep_size=1):
    """
    HSDP on a (dp_replicate, fsdp) mesh with gradient accumulation vs one device on the whole batch. Each HSDP rank
    sees its own slice of every micro-batch, and the all-reduce across replicas only runs on the last micro-batch.
    Losses and gradient norms have to match step by step.
    """
    init_test_logger()

    dtype = torch.float32
    grad_accum_steps = 2
    num_optimizer_steps = 4
    device = _get_rank_device(rank)
    config = config_class.from_dict(config_dict)
    world_size = dist.get_world_size()
    generator = torch.Generator(device=device)
    generator.manual_seed(SEED)
    micro_batches = [
        torch.randint(0, config.vocab_size, (world_size * BATCH_SIZE, SEQ_LEN), device=device, generator=generator)
        for _ in range(num_optimizer_steps * grad_accum_steps)
    ]

    def train(model, rows):
        optimizer = torch.optim.Adam(model.parameters(), lr=LR, foreach=False)
        losses, grad_norms = [], []
        for step in range(num_optimizer_steps):
            optimizer.zero_grad()
            step_loss = 0.0
            for micro_step in range(grad_accum_steps):
                if is_fsdp_managed_module(model):
                    model.set_requires_all_reduce(micro_step == grad_accum_steps - 1)
                input_ids = micro_batches[step * grad_accum_steps + micro_step][rows]
                loss = model(input_ids=input_ids, labels=input_ids, use_cache=False).loss / grad_accum_steps
                loss.backward()
                step_loss += loss.detach()
            grad_norms.append(_grad_norm_across_meshes(model).item())
            optimizer.step()
            if is_fsdp_managed_module(model):
                dist.all_reduce(step_loss)
                step_loss = step_loss / world_size
            losses.append(float(step_loss))
        return losses, grad_norms

    with _deterministic_init_model_dir(rank, config, dtype) as init_model_dir:
        _set_determinism(SEED)
        reference = AutoModelForCausalLM.from_pretrained(init_model_dir, torch_dtype=dtype).to(device)
        reference.train()
        ref_losses, ref_grad_norms = train(reference, slice(None))
        del reference

        _set_determinism(SEED)
        model = AutoModelForCausalLM.from_pretrained(
            init_model_dir,
            torch_dtype=dtype,
            distributed_config=DistributedConfig(
                dp_replicate_size=dp_replicate_size, fsdp_size=world_size // dp_replicate_size, ep_size=ep_size
            ),
        )
        model.train()
        param = next(model.parameters())
        assert param.device_mesh.mesh_dim_names == ("dp_replicate", "fsdp")
        assert param.placements == (Replicate(), Shard(0))
        replicate_rank = model._mesh_manager.get_mesh("dp_replicate").get_local_rank()
        fsdp_rank = model._mesh_manager.get_mesh("fsdp").get_local_rank()
        dp_rank = replicate_rank * model.fsdp_size + fsdp_rank
        losses, grad_norms = train(model, slice(dp_rank * BATCH_SIZE, (dp_rank + 1) * BATCH_SIZE))

    for step in range(num_optimizer_steps):
        torch.testing.assert_close(
            torch.tensor(ref_losses[step]),
            torch.tensor(losses[step]),
            rtol=DDP_FSDP_RTOL,
            atol=DDP_FSDP_ATOL,
            msg=f"Loss mismatch at step {step}: one device={ref_losses[step]}, HSDP={losses[step]}",
        )
        torch.testing.assert_close(
            torch.tensor(ref_grad_norms[step]),
            torch.tensor(grad_norms[step]),
            rtol=DDP_FSDP_RTOL,
            atol=DDP_FSDP_ATOL,
            msg=f"Grad norm mismatch at step {step}: one device={ref_grad_norms[step]}, HSDP={grad_norms[step]}",
        )


# =============================================================================
# Mixin class
# =============================================================================


def _test_fsdp2_load_with_empty_shards_impl(rank, config_class, config_dict):
    """A single expert sharded over every rank leaves the other ranks an empty local shard, which has to load."""
    init_test_logger()

    config = config_class.from_dict(config_dict)
    config.num_experts = 1
    config.num_experts_per_tok = 1
    with _deterministic_init_model_dir(rank, config, torch.float32) as init_dir:
        reference = AutoModelForCausalLM.from_pretrained(init_dir).state_dict()
        model = AutoModelForCausalLM.from_pretrained(
            init_dir, distributed_config=DistributedConfig(fsdp_size=dist.get_world_size())
        )
        state_dict = gather_full_state_dict(model)

    if rank == 0:
        for key, value in reference.items():
            torch.testing.assert_close(state_dict[key], value, rtol=0, atol=0, msg=f"Weight mismatch for {key}")


class FSDPTesterMixin(ABC):
    fsdp_nproc_per_node: int = 2
    # TODO(3outeille): do we put the CONSTANTS in the mixin class ?

    @property
    @abstractmethod
    def model_tester(self):
        """The model tester instance (e.g., CausalLMModelTester)."""
        ...

    def _skip_if_insufficient_devices(self, world_size):
        available_workers = _get_available_fsdp_workers()
        if available_workers < world_size:
            self.skipTest(f"Need at least {world_size} FSDP workers, have {available_workers}")

    def _skip_if_mps(self):
        if torch._C._get_accelerator().type == "mps":
            self.skipTest("FSDP distributed tests are not supported when the default accelerator is MPS")

    def _skip_if_single_process_device(self):
        if torch_device in SINGLE_PROCESS_DEVICES:
            self.skipTest(f"Distributed tests spawn one process per device, which {torch_device!r} doesn't allow")

    def _has_fsdp_plan(self) -> bool:
        config = self.model_tester.get_config()
        return hasattr(config, "base_model_fsdp_plan") and config.base_model_fsdp_plan is not None

    def _skip_if_fsdp_distributed_not_enabled(self):
        if not self._has_fsdp_plan():
            self.skipTest("Model does not have an FSDP plan (base_model_fsdp_plan)")

        config = self.model_tester.get_config()
        # Only top-N models are tested, set FSDP_DISTRIBUTED_TEST_MODEL_TYPES = None to run all tests.
        if (
            FSDP_DISTRIBUTED_TEST_MODEL_TYPES is not None
            and config.model_type not in FSDP_DISTRIBUTED_TEST_MODEL_TYPES
        ):
            self.skipTest(
                f"FSDP distributed tests are not enabled for model_type={config.model_type!r} "
                f"(enabled: {sorted(FSDP_DISTRIBUTED_TEST_MODEL_TYPES)}). Set FSDP_DISTRIBUTED_TEST_MODEL_TYPES = None to run all tests."
            )

    def _get_tiny_config(self):
        """Get config class and serialized dict for passing to spawned processes."""
        config = self.model_tester.get_config()
        config.vocab_size = 256
        config.hidden_size = 64
        config.intermediate_size = 128
        if hasattr(config, "ffn_config"):
            if hasattr(config.ffn_config, "ffn_hidden_size"):
                config.ffn_config.ffn_hidden_size = config.hidden_size
            if hasattr(config.ffn_config, "hidden_size"):
                config.ffn_config.hidden_size = config.intermediate_size
        if hasattr(config, "num_attention_heads"):
            config.num_attention_heads = 4
        if hasattr(config, "num_key_value_heads"):
            config.num_key_value_heads = 4
        if hasattr(config, "moe_intermediate_size"):
            config.moe_intermediate_size = 32
        if hasattr(config, "vocab_size_per_layer_input"):
            config.vocab_size_per_layer_input = config.vocab_size
        return type(config), config.to_diff_dict()

    def _run_fsdp2_distributed_test(self, test_name, test_impl, *test_args, world_size=None, **test_kwargs):
        world_size = world_size or self.fsdp_nproc_per_node
        self._skip_if_mps()
        self._skip_if_single_process_device()
        self._skip_if_insufficient_devices(world_size)
        self._skip_if_fsdp_distributed_not_enabled()

        config_class, config_dict = self._get_tiny_config()
        func_args = (config_class, config_dict, *test_args)

        results_file = tempfile.mktemp(suffix=".json")
        # Keep the rendezvous server alive while ranks start so another xdist worker cannot claim its port.
        rendezvous_store = dist.TCPStore("localhost", 0, world_size=None, is_master=True, wait_for_workers=False)

        try:
            _start_rank_processes(
                _fsdp_global_wrapper,
                args=(
                    test_name,
                    test_impl,
                    func_args,
                    test_kwargs,
                    world_size,
                    rendezvous_store.host,
                    rendezvous_store.port,
                    results_file,
                ),
                nprocs=world_size,
            )

            with open(results_file, encoding="utf-8") as f:
                result = json.load(f)
        finally:
            del rendezvous_store
            if os.path.exists(results_file):
                os.unlink(results_file)

        if result["error"] is not None:
            self.fail(f"FSDP test '{test_name}' failed:\n{result['error']}")

    @is_fsdp_test
    def test_fsdp_plan_declared(self):
        """The model exposes a non-empty `_fsdp_plan` derived from config + class-level overrides."""
        if not self._has_fsdp_plan():
            self.skipTest("Model does not have an FSDP plan (base_model_fsdp_plan)")

        config = self.model_tester.get_config()
        auto_classes = [AutoModelForCausalLM, AutoModelForSeq2SeqLM]  # TODO(3outeille): why AutoModelForSeq2SeqLM ?
        for auto_cls in auto_classes:
            try:
                with torch.device("meta"):
                    model = auto_cls.from_config(config)
                    break
            except Exception:
                continue
        else:
            self.skipTest(f"Cannot instantiate model with any Auto class for config {type(config).__name__}")
        self.assertTrue(model._fsdp_plan, f"No _fsdp_plan declared for {type(model).__name__}")

    @parameterized.expand(["untied", "tied"])
    @require_torch_greater_or_equal("2.7")
    @is_fsdp_test
    def test_fsdp2_sharding_structure(self, label):
        self._run_fsdp2_distributed_test(
            f"test_fsdp2_sharding_structure_{label}",
            _test_fsdp2_sharding_structure_impl,
            label == "tied",
        )

    @require_torch_greater_or_equal("2.7")
    @is_fsdp_test
    def test_fsdp2_save_load(self):
        self._run_fsdp2_distributed_test("test_fsdp2_save_load", _test_fsdp2_save_load_impl)

    @require_torch_greater_or_equal("2.7")
    @is_fsdp_test
    def test_fsdp2_load_with_empty_shards(self):
        if getattr(self.model_tester.get_config(), "num_experts", None) is None:
            self.skipTest("Model has no experts")
        self._run_fsdp2_distributed_test("test_fsdp2_load_with_empty_shards", _test_fsdp2_load_with_empty_shards_impl)

    @require_torch_greater_or_equal("2.7")
    @is_fsdp_test
    def test_fsdp2_bf16_training(self):
        self._run_fsdp2_distributed_test("test_fsdp2_bf16_training", _test_fsdp2_bf16_training_impl)

    @require_torch_greater_or_equal("2.7")
    @is_fsdp_test
    def test_fsdp2_save_load_dcp(self):
        self._run_fsdp2_distributed_test("test_fsdp2_save_load_dcp", _test_fsdp2_save_load_dcp_impl)

    @require_torch_greater_or_equal("2.7")
    @is_fsdp_test
    def test_hsdp_save_load(self):
        self._run_fsdp2_distributed_test(
            "test_hsdp_save_load", _test_fsdp2_save_load_impl, world_size=4, dp_replicate_size=2
        )

    @require_torch_greater_or_equal("2.7")
    @is_fsdp_test
    def test_hsdp_save_load_dcp(self):
        self._run_fsdp2_distributed_test(
            "test_hsdp_save_load_dcp", _test_fsdp2_save_load_dcp_impl, world_size=4, dp_replicate_size=2
        )

    @parameterized.expand([("replicate_and_shard", 4, 1), ("replicate_only", 2, 1), ("expert_parallel", 8, 2)])
    @require_torch_greater_or_equal("2.7")
    @is_fsdp_test
    def test_hsdp_grad_accumulation_vs_single_device(self, label, world_size, ep_size):
        config = self.model_tester.get_config()
        if ep_size > 1 and "ep_dispatch_experts" not in (getattr(config, "base_model_ep_plan", None) or {}).values():
            self.skipTest("Model does not have a token-dispatch expert parallel plan")
        self._run_fsdp2_distributed_test(
            f"test_hsdp_grad_accumulation_vs_single_device_{label}",
            _test_hsdp_grad_accumulation_vs_single_device_impl,
            2,
            ep_size,
            world_size=world_size,
        )

    @parameterized.expand(["untied", "tied"])
    @require_torch_greater_or_equal("2.7")
    @is_fsdp_test
    def test_fsdp2_plan_vs_ddp(self, label):
        self._run_fsdp2_distributed_test(
            f"test_fsdp2_plan_vs_ddp_{label}",
            _test_fsdp2_plan_vs_ddp_impl,
            label == "tied",
        )

    @is_fsdp_test
    def test_fsdp2_expert_parallel_2d_vs_ddp(self):
        """
        Training on a 2-D (fsdp, tp) mesh with expert parallelism, each fsdp rank on its own slice of the batch,
        traces DDP on the whole batch step by step.
        """
        config = self.model_tester.get_config()
        if getattr(config, "base_model_ep_plan", None) is None:
            self.skipTest("Model does not have an expert parallel plan (base_model_ep_plan)")
        self._run_fsdp2_distributed_test(
            "fsdp2_expert_parallel_2d_vs_ddp", _test_fsdp2_expert_parallel_2d_vs_ddp_impl, world_size=4
        )

    @parameterized.expand([("experts_sharded", 4), ("experts_not_sharded", 2)])
    @is_fsdp_test
    def test_fsdp2_expert_parallel_bf16_grads(self, _, world_size):
        """
        The loss and the gradients match one device, with experts sharded (4 ranks)
        or not sharded (2 ranks, `efsdp_size == 1`).
        """
        config = self.model_tester.get_config()
        if "ep_dispatch_experts" not in (getattr(config, "base_model_ep_plan", None) or {}).values():
            self.skipTest("Model does not have a token-dispatch expert parallel plan")
        self._run_fsdp2_distributed_test(
            "fsdp2_expert_parallel_bf16_grads", _test_fsdp2_expert_parallel_bf16_grads_impl, world_size=world_size
        )
