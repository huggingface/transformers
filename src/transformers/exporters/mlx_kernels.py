# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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
"""MLX kernels for what models compute in Python loops. Each is an op of ours (`transformers_mlx::<name>`) that a patch
of the model's function emits during an MLX export, and the MLX runtime runs as one kernel on its GPU (CUDA's or
Metal's) or as MLX ops on its CPU: the torch op, its patch and its MLX version, together."""

from __future__ import annotations

import functools

from ..utils.import_utils import is_mlx_available, is_torch_available
from .utils import register_patch


if is_torch_available():
    import torch

if is_mlx_available():
    import mlx.core as mx


# ── Gated delta rule (Qwen3.5, Qwen3-Next, OLMo-Hybrid) ───────────────────────

if is_torch_available():
    torch.library.define(
        "transformers_mlx::gated_delta_rule",
        "(Tensor query, Tensor key, Tensor value, Tensor decay, Tensor beta, Tensor state) -> (Tensor, Tensor)",
    )

    @torch.library.impl("transformers_mlx::gated_delta_rule", "CompositeExplicitAutograd")
    def _gated_delta_rule(query, key, value, decay, beta, state):
        """The gated delta rule over the tokens, per head: the state decays by `exp(decay)`, takes in
        `key ⊗ (value - key · state) * beta`, and gives `query · state`. Float32, `[batch, heads, tokens, dim]` (no
        last dim for `decay` and `beta`), state `[batch, heads, key dim, value dim]`."""
        outputs = []
        for step in range(query.shape[2]):
            state = state * decay[:, :, step].exp()[..., None, None]
            key_t = key[:, :, step]
            delta = (value[:, :, step] - (state * key_t[..., :, None]).sum(-2)) * beta[:, :, step][..., None]
            state = state + key_t[..., :, None] * delta[..., None, :]
            outputs.append((state * query[:, :, step][..., :, None]).sum(-2))
        return torch.stack(outputs, dim=2), state

    @torch.library.register_fake("transformers_mlx::gated_delta_rule")
    def _(query, key, value, decay, beta, state):
        return value.new_empty(value.shape), state.new_empty(state.shape)


@register_patch(
    "mlx",
    "transformers.models.lara_mini.modeling_lara_mini.torch_recurrent_gated_delta_rule",
    "transformers.models.olmo_hybrid.modeling_olmo_hybrid.torch_recurrent_gated_delta_rule",
    "transformers.models.qwen3_5.modeling_qwen3_5.torch_recurrent_gated_delta_rule",
    "transformers.models.qwen3_5_moe.modeling_qwen3_5_moe.torch_recurrent_gated_delta_rule",
    "transformers.models.qwen3_next.modeling_qwen3_next.torch_recurrent_gated_delta_rule",
    "transformers.models.qwen4_exp.modeling_qwen4_exp.torch_recurrent_gated_delta_rule",
)
def _patch_gated_delta_rule(_original):
    """A decode step's gated delta rule (these models' decode graphs take one token, which runs the per-token rule) as
    `transformers_mlx::gated_delta_rule`, after the heads are matched and the queries and keys normalized as the
    model's own function does. A prompt keeps the chunked rule."""

    def patch(
        query,
        key,
        value,
        g,
        beta,
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=False,
        **kwargs,
    ):
        dtype = query.dtype
        batch_size, _, num_k_heads, k_head_dim = key.shape
        num_v_heads, v_head_dim = value.shape[-2:]
        if num_k_heads != num_v_heads:
            query = query.repeat_interleave(num_v_heads // num_k_heads, dim=2)
            key = key.repeat_interleave(num_v_heads // num_k_heads, dim=2)
        query, key, value, beta, g = [
            x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
            for x in (query, key, value, beta, g)
        ]
        if use_qk_l2norm_in_kernel:
            query = query * torch.rsqrt((query * query).sum(dim=-1, keepdim=True) + 1e-6)
            key = key * torch.rsqrt((key * key).sum(dim=-1, keepdim=True) + 1e-6)
        query = query * query.shape[-1] ** -0.5
        if initial_state is None:
            state = value.new_zeros(batch_size, num_v_heads, k_head_dim, v_head_dim)
        else:
            state = initial_state.to(torch.float32)
        output, state = torch.ops.transformers_mlx.gated_delta_rule(query, key, value, g, beta, state)
        output = output.transpose(1, 2).to(dtype, memory_format=torch.contiguous_format)
        return output, state if output_final_state else None

    return patch


# One thread per (batch, head, value column), which updates its column of the state on its own over the tokens
_GATED_DELTA_SOURCE = """
    {index}
    const int tokens = query_shape[2], rows = query_shape[0] * query_shape[1];
    if (idx >= rows * DV) return;
    const int row = idx / DV, column = idx % DV;
    float s[DK];
    for (int i = 0; i < DK; ++i) s[i] = state[(row * DK + i) * DV + column];
    for (int t = 0; t < tokens; ++t) {{
        const int step = row * tokens + t;
        const float d = {exp}(decay[step]), b = beta[step];
        float memory = 0.0f;
        for (int i = 0; i < DK; ++i) {{ s[i] *= d; memory += s[i] * key[step * DK + i]; }}
        const float delta = (value[step * DV + column] - memory) * b;
        float o = 0.0f;
        for (int i = 0; i < DK; ++i) {{ s[i] += key[step * DK + i] * delta; o += s[i] * query[step * DK + i]; }}
        output[step * DV + column] = o;
    }}
    for (int i = 0; i < DK; ++i) new_state[(row * DK + i) * DV + column] = s[i];
"""


@functools.cache
def _gated_delta_kernel():
    """The gated delta rule as one kernel on MLX's GPU, CUDA's or Metal's; `None` on its CPU."""
    names = {
        "input_names": ["query", "key", "value", "decay", "beta", "state"],
        "output_names": ["output", "new_state"],
    }
    if mx.cuda.is_available():
        index, exp = "const int idx = cooperative_groups::this_grid().thread_rank();", "expf"
        return mx.fast.cuda_kernel(
            "gated_delta_rule", **names, source=_GATED_DELTA_SOURCE.format(index=index, exp=exp)
        )
    if mx.metal.is_available():
        index, exp = "const int idx = thread_position_in_grid.x;", "metal::exp"
        return mx.fast.metal_kernel(
            "gated_delta_rule", **names, source=_GATED_DELTA_SOURCE.format(index=index, exp=exp)
        )
    return None


def gated_delta_rule(query, key, value, decay, beta, state):
    """`transformers_mlx::gated_delta_rule` (`exporter_mlx`): one kernel on the GPU, a loop over the tokens on the CPU."""
    if (kernel := _gated_delta_kernel()) is not None:
        batch, heads, _, key_dim = query.shape
        threads = batch * heads * value.shape[-1]
        return tuple(
            kernel(
                inputs=[query, key, value, decay, beta, state],
                template=[("DK", key_dim), ("DV", value.shape[-1])],
                grid=(threads, 1, 1),
                threadgroup=(min(128, threads), 1, 1),
                output_shapes=[value.shape, state.shape],
                output_dtypes=[mx.float32, mx.float32],
            )
        )
    outputs = []
    for step in range(query.shape[2]):
        state = state * mx.exp(decay[:, :, step])[..., None, None]
        key_t = key[:, :, step]
        delta = (value[:, :, step] - (state * key_t[..., :, None]).sum(axis=-2)) * beta[:, :, step][..., None]
        state = state + key_t[..., :, None] * delta[..., None, :]
        outputs.append((state * query[:, :, step][..., :, None]).sum(axis=-2))
    return mx.stack(outputs, axis=2), state


# ── Decode attention (every model, one query token) ───────────────────────────
# MLX's fused attention takes no mask on CUDA, so a static cache's step (masked: its slots past the filled length)
# would run as matmuls, a softmax and the mask's select. One block per (batch, query head): its warps (Metal: SIMD
# groups) split the cache positions, skip the masked ones before reading them, keep an online softmax each, and merge
# them at the end. `MASK`: 0 none, 1 boolean, 2 additive.
_DECODE_ATTENTION_SOURCE = """
    constexpr int PER = D / 32;
    const int group = {group}, warp = {thread} / 32, lane = {thread} % 32;
    const int q_heads = q_shape[1], kv_heads = k_shape[1], length = k_shape[2];
    const int b = group / q_heads, kv_head = (group % q_heads) / (q_heads / kv_heads);
    const int mask_row = MASK ? (mask_shape[0] == 1 ? 0 : b) * length : 0;
    const int kv_offset = (b * kv_heads + kv_head) * length * D;
    float query[PER], acc[PER];
    for (int i = 0; i < PER; ++i) {{
        query[i] = static_cast<float>(q[group * D + lane + 32 * i]) * scale[0];
        acc[i] = 0.0f;
    }}
    float m = -{inf}, l = 0.0f;
    for (int j = warp; j < length; j += W) {{
        if (MASK == 1 && !mask[mask_row + j]) continue;
        float s = 0.0f;
        for (int i = 0; i < PER; ++i) s += query[i] * static_cast<float>(k[kv_offset + j * D + lane + 32 * i]);
        {reduce}
        if (MASK == 2) s += static_cast<float>(mask[mask_row + j]);
        if (s == -{inf}) continue;
        const float m_new = {max}(m, s), correction = {exp}(m - m_new), p = {exp}(s - m_new);
        l = l * correction + p;
        for (int i = 0; i < PER; ++i) acc[i] = acc[i] * correction + p * static_cast<float>(v[kv_offset + j * D + lane + 32 * i]);
        m = m_new;
    }}
    {shared} float max_of[W], sum_of[W], acc_of[W][D];
    if (lane == 0) {{ max_of[warp] = m; sum_of[warp] = l; }}
    for (int i = 0; i < PER; ++i) acc_of[warp][lane + 32 * i] = acc[i];
    {barrier};
    if (warp == 0) {{
        float top = -{inf}, total = 0.0f, result[PER];
        for (int w = 0; w < W; ++w) top = {max}(top, max_of[w]);
        for (int i = 0; i < PER; ++i) result[i] = 0.0f;
        for (int w = 0; w < W; ++w) {{
            const float c = max_of[w] == -{inf} ? 0.0f : {exp}(max_of[w] - top);
            total += sum_of[w] * c;
            for (int i = 0; i < PER; ++i) result[i] += acc_of[w][lane + 32 * i] * c;
        }}
        for (int i = 0; i < PER; ++i) out[group * D + lane + 32 * i] = static_cast<T>(result[i] / total);
    }}
"""


@functools.cache
def _decode_attention_kernel():
    """The decode attention as one kernel on MLX's GPU, CUDA's or Metal's; `None` on its CPU."""
    names = {"input_names": ["q", "k", "v", "mask", "scale"], "output_names": ["out"]}
    if mx.cuda.is_available():
        source = _DECODE_ATTENTION_SOURCE.format(
            group="static_cast<int>(blockIdx.x)",
            thread="static_cast<int>(threadIdx.x)",
            reduce="for (int offset = 16; offset > 0; offset /= 2) s += __shfl_xor_sync(0xffffffff, s, offset);",
            shared="__shared__",
            barrier="__syncthreads()",
            inf="INFINITY",
            max="fmaxf",
            exp="expf",
        )
        return mx.fast.cuda_kernel("decode_attention", **names, source=source)
    if mx.metal.is_available():
        source = _DECODE_ATTENTION_SOURCE.format(
            group="static_cast<int>(threadgroup_position_in_grid.x)",
            thread="static_cast<int>(thread_position_in_threadgroup.x)",
            reduce="s = simd_sum(s);",
            shared="threadgroup",
            barrier="threadgroup_barrier(mem_flags::mem_threadgroup)",
            inf="metal::numeric_limits<float>::infinity()",
            max="metal::max",
            exp="metal::exp",
        )
        return mx.fast.metal_kernel("decode_attention", **names, source=source)
    return None


def decode_attention(q, k, v, mask, scale):
    """One query token's attention over a `[batch, kv heads, positions, head dim]` cache, as one kernel, with a boolean
    or additive `[batch or 1, 1, 1, positions]` mask; `None` where it doesn't apply (MLX's CPU, other shapes)."""
    kernel = _decode_attention_kernel()
    batch, q_heads, q_len, head_dim = q.shape
    applies = (
        kernel is not None
        and q_len == 1
        and k.ndim == 4
        and q_heads % k.shape[1] == 0
        and head_dim % 32 == 0
        and head_dim <= 256
        and (mask is None or (mask.ndim == 4 and mask.shape[1:3] == (1, 1) and mask.shape[-1] == k.shape[2]))
    )
    if not applies:
        return None
    warps = 32 if head_dim <= 128 else 16
    kind = 0 if mask is None else 1 if mask.dtype == mx.bool_ else 2
    mask = mx.zeros((1, 1), dtype=mx.bool_) if mask is None else mask.reshape(mask.shape[0], -1)
    return kernel(
        inputs=[q, k, v, mask, mx.array([scale], dtype=mx.float32)],
        template=[("T", q.dtype), ("D", head_dim), ("W", warps), ("MASK", kind)],
        grid=(batch * q_heads * 32 * warps, 1, 1),
        threadgroup=(32 * warps, 1, 1),
        output_shapes=[q.shape],
        output_dtypes=[q.dtype],
    )[0]


# ── Head norm + rotary (Qwen3, Gemma3, OLMo2: queries and keys normalized per head) ─
# The per-head RMS norm and the rotary embedding after it in one pass: one warp (Metal: SIMD group) per (batch,
# token, head), which holds the head's values, reduces their squares, scales them, rotates them at the token's
# position (the pairs `i` and `i + D / 2` sit in the same lane) and writes them in attention's `[batch, heads,
# tokens, D]` order.
_NORM_ROPE_SOURCE = """
    constexpr int PER = D / 32, HALF = PER / 2;
    const int index = {index}, row = index / 32, lane = index % 32;
    const int batch = x_shape[0], tokens = x_shape[1], heads = x_shape[2];
    if (row >= batch * tokens * heads) return;
    const int b = row / (tokens * heads), t = (row / heads) % tokens, h = row % heads;
    float value[PER], squares = 0.0f;
    for (int i = 0; i < PER; ++i) {{
        value[i] = static_cast<float>(x[row * D + lane + 32 * i]);
        squares += value[i] * value[i];
    }}
    {reduce}
    const float inv_rms = {rsqrt}(squares / D + params[0]);
    for (int i = 0; i < PER; ++i) value[i] *= inv_rms * static_cast<float>(weight[lane + 32 * i]);
    const float position = static_cast<float>(positions[b * tokens + t]);
    const int out_row = ((b * heads + h) * tokens + t) * D;
    for (int i = 0; i < HALF; ++i) {{
        const float angle = position * inv_freq[lane + 32 * i];
        const float c = {cos}(angle), s = {sin}(angle), first = value[i], second = value[i + HALF];
        out[out_row + lane + 32 * i] = static_cast<U>((first * c - second * s) * params[1]);
        out[out_row + lane + 32 * (i + HALF)] = static_cast<U>((second * c + first * s) * params[1]);
    }}
"""


@functools.cache
def _norm_rope_kernel():
    """The head norm and rotary as one kernel on MLX's GPU, CUDA's or Metal's; `None` on its CPU."""
    names = {"input_names": ["x", "weight", "inv_freq", "positions", "params"], "output_names": ["out"]}
    if mx.cuda.is_available():
        source = _NORM_ROPE_SOURCE.format(
            index="static_cast<int>(cooperative_groups::this_grid().thread_rank())",
            reduce="for (int offset = 16; offset > 0; offset /= 2) squares += __shfl_xor_sync(0xffffffff, squares, offset);",
            rsqrt="rsqrtf",
            cos="cosf",
            sin="sinf",
        )
        return mx.fast.cuda_kernel("norm_rope", **names, source=source)
    if mx.metal.is_available():
        source = _NORM_ROPE_SOURCE.format(
            index="static_cast<int>(thread_position_in_grid.x)",
            reduce="squares = simd_sum(squares);",
            rsqrt="metal::rsqrt",
            cos="metal::precise::cos",
            sin="metal::precise::sin",
        )
        return mx.fast.metal_kernel("norm_rope", **names, source=source)
    return None


def norm_rope(x, weight, eps, dtype, positions, inv_freq, scaling, base=None):
    """`rope(rms_norm(x).transpose(0, 2, 1, 3))` for `x` of `[batch, tokens, heads, D]` and `[batch, tokens]`
    positions, which `mlx_fusions` writes in place of a head norm and the rotary after it: one kernel on the GPU."""
    from .mlx_ops import rms_norm, rope

    kernel = _norm_rope_kernel()
    batch, tokens, heads, head_dim = x.shape
    if kernel is None or head_dim % 64 or head_dim > 256 or positions.ndim != 2:
        return rope(rms_norm(x, weight, eps, dtype).transpose(0, 2, 1, 3), positions, inv_freq, scaling, base)
    rows = batch * tokens * heads
    return kernel(
        inputs=[x, weight, inv_freq.astype(mx.float32), positions, mx.array([eps, scaling], dtype=mx.float32)],
        template=[("T", x.dtype), ("U", dtype), ("D", head_dim)],
        grid=(rows * 32, 1, 1),
        threadgroup=(min(128, rows * 32), 1, 1),
        output_shapes=[(batch, heads, tokens, head_dim)],
        output_dtypes=[dtype],
    )[0]
