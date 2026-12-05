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

"""Stateless reference sampling for continuous batching."""

import torch

from ...utils import is_triton_available


_MASK32 = 0xFFFFFFFF
_MASK16 = 0xFFFF

# Philox4x32 constants.
_PHILOX_M0 = 0xD2511F53
_PHILOX_M1 = 0xCD9E8D57
_PHILOX_W0 = 0x9E3779B9
_PHILOX_W1 = 0xBB67AE85


def _normalize_sampling_seed(seed: int) -> int:
    """Validate and normalize a seed to its signed int64 representation."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("The sampling seed must be an integer.")

    if not -(2**63) <= seed <= 2**64 - 1:
        raise ValueError("The sampling seed must fit in a 64-bit bit pattern.")

    return (seed + 2**63) % 2**64 - 2**63


def _mulhilo32(
    value: torch.Tensor,
    multiplier: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Multiply two uint32 values using safe int64 intermediates."""
    value_lo = value & _MASK16
    value_hi = value >> 16

    multiplier_lo = multiplier & _MASK16
    multiplier_hi = multiplier >> 16

    low_product = value_lo * multiplier_lo
    middle_product = value_hi * multiplier_lo + value_lo * multiplier_hi
    high_product = value_hi * multiplier_hi

    low_wide = low_product + ((middle_product & _MASK16) << 16)

    low = low_wide & _MASK32
    high = high_product + (middle_product >> 16) + (low_wide >> 32)

    return high & _MASK32, low


def _philox4x32(
    seeds: torch.Tensor,
    counters: torch.Tensor,
) -> torch.Tensor:
    """Return Philox4x32-10 words for int64 seed/counter tensors.

    The two halves of each seed form the Philox key. The two
    halves of each logical counter form the first two counter
    words. The remaining counter words are zero.

    Seeds are interpreted as 64-bit bit patterns. Counters must
    be non-negative logical sampling positions.
    """
    c0 = counters & _MASK32
    c1 = (counters >> 32) & _MASK32
    c2 = torch.zeros_like(counters)
    c3 = torch.zeros_like(counters)

    k0 = seeds & _MASK32
    k1 = (seeds >> 32) & _MASK32

    for _ in range(10):
        hi0, lo0 = _mulhilo32(c0, _PHILOX_M0)
        hi1, lo1 = _mulhilo32(c2, _PHILOX_M1)

        c0, c1, c2, c3 = (
            hi1 ^ c1 ^ k0,
            lo1,
            hi0 ^ c3 ^ k1,
            lo0,
        )

        k0 = (k0 + _PHILOX_W0) & _MASK32
        k1 = (k1 + _PHILOX_W1) & _MASK32

    return torch.stack((c0, c1, c2, c3), dim=-1)


def _request_uniform(
    seeds: torch.Tensor,
    counters: torch.Tensor,
) -> torch.Tensor:
    """Generate one 53-bit uniform value in [0, 1) per request."""
    words = _philox4x32(seeds, counters)

    upper = words[..., 0] >> 5
    lower = words[..., 1] >> 6

    mantissa = (upper << 26) | lower

    return mantissa.to(torch.float64) * (2.0**-53)


def _sample_from_uniform(
    probs: torch.Tensor,
    uniforms: torch.Tensor,
) -> torch.Tensor:
    """Sample each categorical row using a supplied uniform value.

    Probabilities must be finite and non-negative, with at least
    one positive entry per row. Uniforms must be in [0, 1).
    """
    cdf = probs.cumsum(dim=-1, dtype=torch.float64)
    total = cdf[..., -1]

    threshold = uniforms.to(torch.float64) * total

    # Protect against rounding to the upper endpoint and ensure
    # that trailing zero-probability entries cannot be selected.
    threshold = torch.minimum(
        threshold,
        torch.nextafter(total, torch.zeros_like(total)),
    )

    return torch.searchsorted(
        cdf.contiguous(),
        threshold.unsqueeze(-1).contiguous(),
        right=True,
    )


def _use_fused_philox(seeds: torch.Tensor) -> bool:
    """Select the optional NVIDIA CUDA implementation."""
    return (
        seeds.is_cuda
        and seeds.ndim == 1
        and torch.version.cuda is not None
        and not torch.compiler.is_compiling()
        and is_triton_available("3.6.0")
        and torch.cuda.get_device_capability(seeds.device) >= (7, 5)
    )


def _sampling_uniform(
    seeds: torch.Tensor,
    counters: torch.Tensor,
) -> torch.Tensor:
    if _use_fused_philox(seeds):
        # Import lazily: CPU and unsupported devices do not need Triton.
        from ._sampling_triton import fused_uniform

        return fused_uniform(seeds, counters)

    return _request_uniform(seeds, counters)


def sample_request_local(
    probs: torch.Tensor,
    seeds: torch.Tensor,
    counters: torch.Tensor,
) -> torch.Tensor:
    """Sample one token per row using request-local random streams.

    Args:
        probs: A [batch_size, vocab_size] probability tensor.
            Each row must have finite non-negative weights
            and a strictly positive total.
        seeds: A [batch_size] int64 tensor of request seeds.
        counters: A [batch_size] int64 tensor of non-negative
            logical sampling positions.

    All inputs must be on the same device.

    Returns:
        A [batch_size, 1] int64 tensor containing sampled tokens.

    This function does not mutate the inputs, advance counters,
    or consume PyTorch's global random state. The caller owns
    the sampling-counter lifecycle.
    """
    uniforms = _sampling_uniform(seeds, counters)
    return _sample_from_uniform(probs, uniforms)
