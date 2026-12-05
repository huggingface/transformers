# Copyright 2026 The HuggingFace Inc. team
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

"""Optional fused Philox4x32-10 implementation for CUDA."""

import torch
import triton
import triton.language as tl


@triton.jit
def _philox_uniform_kernel(
    seeds_ptr,
    counters_ptr,
    output_ptr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = row < N

    seed = tl.load(seeds_ptr + row, mask=valid, other=0).to(tl.uint64)

    counter = tl.load(counters_ptr + row, mask=valid, other=0).to(tl.uint64)

    c0 = counter.to(tl.uint32)
    c1 = (counter >> 32).to(tl.uint32)
    c2 = tl.full((BLOCK,), 0, tl.uint32)
    c3 = tl.full((BLOCK,), 0, tl.uint32)

    k0 = seed.to(tl.uint32)
    k1 = (seed >> 32).to(tl.uint32)

    m0 = tl.full((BLOCK,), 0xD2511F53, tl.uint32)
    m1 = tl.full((BLOCK,), 0xCD9E8D57, tl.uint32)
    w0 = tl.full((BLOCK,), 0x9E3779B9, tl.uint32)
    w1 = tl.full((BLOCK,), 0xBB67AE85, tl.uint32)

    for _ in tl.static_range(10):
        hi0 = tl.umulhi(c0, m0)
        lo0 = (c0 * m0).to(tl.uint32)

        hi1 = tl.umulhi(c2, m1)
        lo1 = (c2 * m1).to(tl.uint32)

        c0, c1, c2, c3 = (
            hi1 ^ c1 ^ k0,
            lo1,
            hi0 ^ c3 ^ k1,
            lo0,
        )

        k0 = (k0 + w0).to(tl.uint32)
        k1 = (k1 + w1).to(tl.uint32)

    upper = (c0 >> 5).to(tl.uint64)
    lower = (c1 >> 6).to(tl.uint64)

    mantissa = (upper << 26) | lower

    uniform = mantissa.to(tl.float64) * 1.1102230246251565e-16

    tl.store(output_ptr + row, uniform, mask=valid)


def fused_uniform(
    seeds: torch.Tensor,
    counters: torch.Tensor,
) -> torch.Tensor:
    """Generate the same 53-bit uniforms as the PyTorch reference."""
    seeds = seeds.contiguous()
    counters = counters.contiguous()

    n = seeds.numel()

    output = torch.empty(
        n,
        dtype=torch.float64,
        device=seeds.device,
    )

    if n:
        block = 128

        _philox_uniform_kernel[(triton.cdiv(n, block),)](
            seeds,
            counters,
            output,
            N=n,
            BLOCK=block,
            num_warps=4,
        )

    return output
