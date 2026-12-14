# Copyright 2026 The HuggingFace Inc. team.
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
"""Packed-sequence version of the selective scan of Mamba2 layers (state space duality, SSD)."""

from collections.abc import Callable

import torch
from packaging import version
from torch import nn
from torch.nn import functional as F

from ...cache_utils import Cache
from ...generation.continuous_batching import PagedAttentionCache
from ...utils import is_flash_linear_attention_available
from .utils import P, R, supports_packed_inference


def packed_ssd_scan_forward(
    module: nn.Module,
    hidden_states: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    dt: torch.Tensor,
    cache: Cache | PagedAttentionCache | None,
    **kwargs,
) -> torch.Tensor:
    """Packed-sequence version of `mamba2_scan_forward`, with the same signature. The sequences are packed as a batch
    of one: `hidden_states` of shape [1, num_tokens, num_heads * head_dim], `B` and `C` of shape
    [1, num_tokens, n_groups * ssm_state_size] and `dt` of shape [1, num_tokens, num_heads]. For caching, this function
    accepts either no cache, or a PagedAttentionCache with cache indices.

    The scan runs on `flash-linear-attention` kernels. Per head, the Mamba2 recurrence is
        S <- exp(dt * A) * S + dt * x B^T,    y = S C + D * x
    with a state S of shape [head_dim, ssm_state_size]. This is a simple GLA (a decay per head) with keys B, queries C
    and values dt * x, which runs packed sequences from their own initial states. In decode batches, it is a Gated
    DeltaNet 2 step with no erase gate, which updates the states in place in the paged cache."""
    # 0.5.1 is the first version with the Gated DeltaNet 2 recurrent kernel used for decode batches
    if not is_flash_linear_attention_available(min_version="0.5.1"):
        raise ImportError(
            "The Mamba2 scan needs `flash-linear-attention>=0.5.1` for packed sequences: "
            "`pip install -U flash-linear-attention`"
        )
    num_tokens = hidden_states.shape[1]
    num_heads, head_dim = module.num_heads, module.head_dim
    n_groups, state_size = module.n_groups, module.ssm_state_size
    x = hidden_states[0].view(num_tokens, num_heads, head_dim)
    B = B[0].view(num_tokens, n_groups, state_size)
    C = C[0].view(num_tokens, n_groups, state_size)

    # Discretize: the time step is softplus-ed and clamped, and the decay is exp(dt * A) with A < 0
    dt = F.softplus(dt[0].float() + module.dt_bias.float()).clamp(*module.time_step_limit)  # [num_tokens, num_heads]
    log_decay = dt * -torch.exp(module.A_log.float())

    # The recurrent states of all blocks, of shape [num_blocks, num_heads, head_dim, ssm_state_size], and this
    # allocator's read and write indices set in the kwargs
    recurrent_state = None
    if cache is not None:
        recurrent_state = cache.get_recurrent_state(module.layer_idx, state_idx=0, kwargs=kwargs)

    if isinstance(cache, PagedAttentionCache) and kwargs.get("max_length_q") == 1:
        y = paged_ssd_decode(x, B, C, dt, log_decay, recurrent_state, kwargs["read_index"], kwargs["write_index"])
    else:
        import fla
        from fla.ops.common.chunk_h import chunk_fwd_h
        from fla.ops.common.chunk_o import chunk_fwd_o
        from fla.ops.utils import chunk_local_cumsum, prepare_chunk_indices
        from fla.ops.utils.constant import RCP_LN2

        # [scratch] The version of the module imported, not of the package metadata found first (an overlay can ship
        # flash-linear-attention 0.6.0's metadata without its kernels). 0.6.1: the kernels take gates pre-scaled by
        # 1 / ln(2), the output kernel grouped queries and keys
        if version.parse(fla.__version__) < version.parse("0.6.1"):
            raise ImportError(f"The packed Mamba2 scan needs `flash-linear-attention>=0.6.1`, got {fla.__version__}")

        # [scratch] The steps of fla's `chunk_simple_gla`, whose output kernel takes the queries C and keys B grouped
        # (n_groups heads for num_heads value heads): only the state kernel needs the keys repeated over the heads of
        # their group. For an 8,192-token prompt of Granite-4.0-H-Small on an H100: 1.41 -> 1.00 ms a layer, same
        # outputs, and 256 MiB less at the peak
        cu_seqlens, chunk_size = kwargs["cu_seq_lens_q"], 64
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
        # The kernels decay with exp2: the cumulated log decays are scaled by 1 / ln(2)
        g = chunk_local_cumsum(
            log_decay[None], chunk_size=chunk_size, scale=RCP_LN2, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices
        )
        value = x * dt[..., None].to(x.dtype)
        initial_state = recurrent_state[kwargs["read_index"]] if cache is not None else None
        # The keys repeated over the heads are freed once the chunk states are computed
        states, final_state = chunk_fwd_h(
            k=B.repeat_interleave(num_heads // n_groups, dim=1, output_size=num_heads)[None],
            v=value[None],
            g=g,
            h0=initial_state,
            output_final_state=cache is not None,
            state_v_first=True,  # [head_dim, ssm_state_size], as Mamba2 keeps its states
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
        )
        # The kernels index contiguous [tokens, heads, dim] inputs
        y = chunk_fwd_o(
            q=C.contiguous()[None],
            k=B.contiguous()[None],
            v=value[None],
            h=states,
            g=g,
            scale=1.0,
            state_v_first=True,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
        )[0]
        # The chunk states go before the final states are cast and written: 2 MiB per sequence on Granite-4.0-H-Small,
        # which a prefill step with many requests adds to its peak
        del states
        if cache is not None:
            recurrent_state.index_copy_(0, kwargs["write_index"].long(), final_state.to(recurrent_state.dtype))

    # D skip connection. [scratch] On CUDA, compiled on its own: eager, it is five full-size kernels (1.06 vs 0.33 ms a
    # layer for an 8,192-token prompt of Granite-4.0-H-Small on an H100), and varlen steps run eager
    y = (compiled_ssd_d_skip if x.is_cuda else ssd_d_skip)(y, x, module.D)
    return y.reshape(1, num_tokens, num_heads * head_dim)


def ssd_d_skip(y: torch.Tensor, x: torch.Tensor, D: torch.Tensor) -> torch.Tensor:
    """The D skip connection of the Mamba2 scan, `y + D * x` per head, in fp32 and cast to the dtype of `x`."""
    return (y.float() + x.float() * D.float()[:, None]).to(x.dtype)


compiled_ssd_d_skip = torch.compile(ssd_d_skip, dynamic=True)


@torch.compile(dynamic=True)
def compiled_gated_norm(norm: nn.Module, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """A gated RMSNorm module applied as one compiled region."""
    return norm(hidden_states, gate)


def gated_norm_forward(norm: nn.Module, hidden_states: torch.Tensor, gate: torch.Tensor, **kwargs) -> torch.Tensor:
    """[scratch] The gated RMSNorm after a Mamba2 scan, `norm(hidden_states, gate)`. On packed CUDA inputs in
    evaluation, it runs compiled: eager, it is eight full-size fp32 kernels (1.82 vs 0.32 ms a layer for an 8,192-token
    prompt of Granite-4.0-H-Small on an H100), and varlen steps run eager."""
    if hidden_states.is_cuda and kwargs.get("cu_seq_lens_q") is not None and not torch.is_grad_enabled():
        return compiled_gated_norm(norm, hidden_states, gate)
    return norm(hidden_states, gate)


def paged_ssd_decode(
    x: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    dt: torch.Tensor,
    log_decay: torch.Tensor,
    recurrent_state: torch.Tensor,
    read_index: torch.Tensor,
    write_index: torch.Tensor,
) -> torch.Tensor:
    """Mamba2 step for decode batches, where each sequence has a single token, without the D skip connection. Each
    state is read and written in place in the paged cache by the recurrent kernel of Gated DeltaNet 2, with keys B,
    queries C, values x, the decay `log_decay` and the write gate `dt` broadcast over the key or value dimension, and no
    erase gate."""
    # [scratch] On CUDA, one Triton kernel runs the Mamba2 step on the states in place, without the broadcast gates
    if x.is_cuda:
        from ._triton_decode import ssd_decode_inplace

        return ssd_decode_inplace(x, B, C, dt, log_decay, recurrent_state, read_index, write_index)

    from fla.ops.gdn2.fused_recurrent import fused_recurrent_gdn2_fwd

    num_sequences, num_heads, head_dim = x.shape
    state_size = B.shape[-1]
    # Sequence i reads its state at state_idx[i, num_accepted_tokens - 1] and writes it at state_idx[i, t] after its
    # t-th token. With a single token per sequence, rows (write index, read index) and `num_accepted_tokens = 2`
    # make each sequence read its state at state_idx[i, 1] (its read index) and write at state_idx[i, 0] (write index)
    state_indices = torch.stack([write_index, read_index], dim=1)
    y, _ = fused_recurrent_gdn2_fwd(
        q=C[:, None].contiguous(),
        k=B[:, None].contiguous(),
        v=x[:, None].contiguous(),
        g=log_decay[:, None, :, None].expand(-1, -1, -1, state_size).contiguous(),
        b=log_decay.new_zeros(num_sequences, 1, num_heads, state_size),
        w=dt[:, None, :, None].expand(-1, -1, -1, head_dim).contiguous(),
        initial_state=recurrent_state,
        inplace_final_state=True,
        state_v_first=True,  # [head_dim, ssm_state_size], as Mamba2 keeps its states
        scale=1.0,
        ssm_state_indices=state_indices,
        num_accepted_tokens=torch.full_like(write_index, 2),
    )
    return y[:, 0]


def supports_packed_inference_ssd_scan(func: Callable[P, R]) -> Callable[P, R]:
    """Decorator for `mamba2_scan_forward`. In eval mode, if `cu_seq_lens_q` is in the kwargs, the call is re-routed
    to `packed_ssd_scan_forward`. Otherwise, the decorated function is called as is."""
    return supports_packed_inference(packed_ssd_scan_forward)(func)
