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
"""MLX versions of what models compute in Python loops or as many small ops. Each is an op of ours
(`transformers_mlx::<name>`) that a patch of the model's function emits during an MLX export, and that the MLX runtime
runs as one kernel of ours on its GPU (CUDA's or Metal's), or as the few MLX ops computing it: the torch op, its patch
and its MLX version, together."""

from __future__ import annotations

import functools

from ..utils.import_utils import is_mlx_available, is_torch_available
from .utils import register_patch


if is_torch_available():
    import torch

if is_mlx_available():
    import mlx.core as mx


# What each kernel's source names, in CUDA and in Metal: the thread's index in the grid (`index`), its block's and its
# index in the block (`group`, `thread`), a sum of `partial` over its warp (Metal: SIMD group), 8 values of `source`
# into `values` (`load8`), and the math functions
_CUDA = {
    "index": "static_cast<int>(cooperative_groups::this_grid().thread_rank())",
    "group": "static_cast<int>(blockIdx.x)",
    "thread": "static_cast<int>(threadIdx.x)",
    "warp_sum": "for (int offset = 16; offset > 0; offset /= 2) partial += __shfl_xor_sync(0xffffffff, partial, offset);",
    # 8 values from `source` as floats, in 16-byte loads (`source` 16-byte aligned), as MLX's own gemv reads them
    "load8": (
        "alignas(16) T raw[8]; "
        "for (int c = 0; c < int(sizeof(T)) / 2; ++c) reinterpret_cast<uint4*>(raw)[c] = "
        "reinterpret_cast<const uint4*>(source)[c]; "
        "for (int q = 0; q < 8; ++q) values[q] = static_cast<float>(raw[q]);"
    ),
    "shared": "__shared__",
    "barrier": "__syncthreads()",
    "inf": "INFINITY",
    "max": "fmaxf",
    "exp": "expf",
    "rsqrt": "rsqrtf",
    "cos": "cosf",
    "sin": "sinf",
}
_METAL = {
    "index": "static_cast<int>(thread_position_in_grid.x)",
    "group": "static_cast<int>(threadgroup_position_in_grid.x)",
    "thread": "static_cast<int>(thread_position_in_threadgroup.x)",
    "warp_sum": "partial = simd_sum(partial);",
    "load8": "for (int q = 0; q < 8; ++q) values[q] = static_cast<float>(source[q]);",
    "shared": "threadgroup",
    "barrier": "threadgroup_barrier(mem_flags::mem_threadgroup)",
    "inf": "metal::numeric_limits<float>::infinity()",
    "max": "metal::max",
    "exp": "metal::exp",
    "rsqrt": "metal::rsqrt",
    "cos": "metal::precise::cos",
    "sin": "metal::precise::sin",
}


@functools.cache
def _kernel(name: str, source: str, inputs: tuple[str, ...], outputs: tuple[str, ...]):
    """`source` as a kernel on MLX's GPU, CUDA's or Metal's; `None` on its CPU."""
    if mx.cuda.is_available():
        build, names = mx.fast.cuda_kernel, _CUDA
    elif mx.metal.is_available():
        build, names = mx.fast.metal_kernel, _METAL
    else:
        return None
    return build(name, input_names=list(inputs), output_names=list(outputs), source=source.format(**names))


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
    const int idx = {index};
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


def gated_delta_rule(query, key, value, decay, beta, state):
    """`transformers_mlx::gated_delta_rule` (`exporter_mlx`): one kernel on the GPU, a loop over the tokens on the CPU."""
    kernel = _kernel(
        "gated_delta_rule",
        _GATED_DELTA_SOURCE,
        ("query", "key", "value", "decay", "beta", "state"),
        ("output", "new_state"),
    )
    if kernel is not None:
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


# ── Mixture of experts (OLMoE, Mixtral, Qwen MoE, Granite MoE) ────────────────

if is_torch_available():
    torch.library.define(
        "transformers_mlx::moe_experts",
        "(Tensor hidden, Tensor top_k_index, Tensor top_k_weights, Tensor gate_up, Tensor down) -> Tensor",
    )

    @torch.library.impl("transformers_mlx::moe_experts", "CompositeExplicitAutograd")
    def _moe_experts(hidden, top_k_index, top_k_weights, gate_up, down):
        """Each token through its top-k experts, `down(silu(gate) * up)` with `gate|up = gate_up(token)`, summed by
        its routing weights. `hidden` `[tokens, dim]`, `gate_up` `[experts, 2 * inner, dim]`, `down` `[experts, dim,
        inner]`."""
        out = torch.zeros(hidden.shape, dtype=torch.float32, device=hidden.device)
        for expert in top_k_index.unique().tolist():
            token, slot = (top_k_index == expert).nonzero(as_tuple=True)
            gate, up = (hidden[token] @ gate_up[expert].T).chunk(2, dim=-1)
            routed = (torch.nn.functional.silu(gate) * up) @ down[expert].T
            out.index_add_(0, token, routed.float() * top_k_weights[token, slot, None].float())
        return out.to(hidden.dtype)

    @torch.library.register_fake("transformers_mlx::moe_experts")
    def _(hidden, top_k_index, top_k_weights, gate_up, down):
        return hidden.new_empty(hidden.shape)


@register_patch("mlx", "transformers.integrations.moe.ExpertsInterface.get_interface")
def _patch_experts_interface(original):
    """The `grouped_mm` and `batched_mm` experts forwards as `transformers_mlx::moe_experts`, for the experts it
    covers (gated SiLU, no bias, `[experts, out, in]` weights): their sort, histogram and scatter of the tokens by
    expert become MLX's gathered matmuls. Other experts keep their forward."""
    from ..activations import SiLUActivation
    from ..integrations.moe import _default_apply_gate, batched_mm_experts_forward, grouped_mm_experts_forward

    def get_interface(self, experts_implementation, default):
        forward = original(self, experts_implementation, default)
        if forward not in (grouped_mm_experts_forward, batched_mm_experts_forward):
            return forward

        def experts_forward(experts, hidden_states, top_k_index, top_k_weights):
            covered = (
                experts.has_gate
                and not (experts.has_bias or experts.is_transposed or experts.has_post_expert_norm)
                and type(experts)._apply_gate is _default_apply_gate
                and isinstance(experts.act_fn, (SiLUActivation, torch.nn.SiLU))
            )
            if not covered:
                return forward(experts, hidden_states, top_k_index, top_k_weights)
            return torch.ops.transformers_mlx.moe_experts(
                hidden_states, top_k_index, top_k_weights, experts.gate_up_proj, experts.down_proj
            )

        return experts_forward

    return get_interface


# A decode step's experts in two kernels, as finegrained-kernels' batched MoE runs them: each routed pair (a token and
# one of its experts) reads only its expert's rows. `moe_gate_up`: one warp (Metal: SIMD group) per pair and inner
# column, which reduces the column's gate and up rows against the token over the hidden size and writes
# `silu(gate) * up`. `moe_down`: one warp per token and output column, which reduces the down row of each of the
# token's experts against that pair's inner values and sums them by the routing weights.
_MOE_GATE_UP_SOURCE = """
    const int index = {index}, warp = index / 32, lane = index % 32;
    const int pairs = indices_shape[0] * indices_shape[1];
    if (warp >= pairs * I) return;
    const int pair = warp / I, column = warp % I, token = pair / indices_shape[1];
    const int expert = indices[pair];
    const int gate_row = (expert * 2 * I + column) * H, up_row = (expert * 2 * I + I + column) * H;
    float partial = 0.0f, up = 0.0f, x[8], g[8], u[8];
    // Each lane reads 8 values a step, the warp 256
    for (int i = lane * 8; i < H; i += 256) {{
        {{ auto source = hidden + token * H + i; float* values = x; {load8} }}
        {{ auto source = gate_up + gate_row + i; float* values = g; {load8} }}
        {{ auto source = gate_up + up_row + i; float* values = u; {load8} }}
        for (int q = 0; q < 8; ++q) {{ partial += x[q] * g[q]; up += x[q] * u[q]; }}
    }}
    {warp_sum}
    const float gate = partial;
    partial = up;
    {warp_sum}
    if (lane == 0) out[pair * I + column] = static_cast<T>(gate / (1.0f + {exp}(-gate)) * partial);
"""

_MOE_DOWN_SOURCE = """
    const int index = {index}, warp = index / 32, lane = index % 32;
    const int tokens = indices_shape[0], top_k = indices_shape[1];
    if (warp >= tokens * H) return;
    const int token = warp / H, column = warp % H;
    float total = 0.0f;
    for (int k = 0; k < top_k; ++k) {{
        const int pair = token * top_k + k, row = (indices[pair] * H + column) * I;
        float partial = 0.0f, h[8], d[8];
        for (int i = lane * 8; i < I; i += 256) {{
            {{ auto source = inner + pair * I + i; float* values = h; {load8} }}
            {{ auto source = down + row + i; float* values = d; {load8} }}
            for (int q = 0; q < 8; ++q) partial += h[q] * d[q];
        }}
        {warp_sum}
        total += partial * static_cast<float>(weights[pair]);
    }}
    if (lane == 0) out[token * H + column] = static_cast<T>(total);
"""


# The most routed pairs the two kernels run, where they beat the grouped GEMM of the pairs sorted by expert
_BATCHED_MOE_PAIRS = 512


def moe_experts(hidden, top_k_index, top_k_weights, gate_up, down):
    """`transformers_mlx::moe_experts` (`exporter_mlx`): up to `_BATCHED_MOE_PAIRS` routed pairs in our two kernels on the GPU;
    many (a prompt), or MLX's CPU, as mlx-lm's `SwitchGLU` runs them, two `gather_mm` over the pairs sorted by expert."""
    tokens, top_k = top_k_index.shape
    inner, dim = down.shape[2], hidden.shape[-1]
    indices = top_k_index
    gate_up_kernel = _kernel("moe_gate_up", _MOE_GATE_UP_SOURCE, ("hidden", "indices", "gate_up"), ("out",))
    # The kernels read 8 values a lane at a time, from rows that start 16-byte aligned
    if gate_up_kernel is not None and indices.size <= _BATCHED_MOE_PAIRS and dim % 8 == 0 and inner % 8 == 0:
        down_kernel = _kernel("moe_down", _MOE_DOWN_SOURCE, ("inner", "indices", "weights", "down"), ("out",))
        template = [("T", hidden.dtype), ("H", dim), ("I", inner)]
        threads = indices.size * inner * 32
        routed = gate_up_kernel(
            inputs=[hidden, indices, gate_up],
            template=template,
            grid=(threads, 1, 1),
            threadgroup=(min(256, threads), 1, 1),
            output_shapes=[(indices.size, inner)],
            output_dtypes=[hidden.dtype],
        )[0]
        threads = tokens * dim * 32
        return down_kernel(
            # The indices and weights as they come: the kernels cast them as they read them
            inputs=[routed, indices, top_k_weights, down],
            template=template,
            grid=(threads, 1, 1),
            threadgroup=(min(256, threads), 1, 1),
            output_shapes=[(tokens, dim)],
            output_dtypes=[hidden.dtype],
        )[0]
    return _switch_glu(
        hidden,
        top_k_index,
        top_k_weights,
        lambda x, indices, many: mx.gather_mm(x, gate_up.swapaxes(-1, -2), rhs_indices=indices, sorted_indices=many),
        lambda x, indices, many: mx.gather_mm(x, down.swapaxes(-1, -2), rhs_indices=indices, sorted_indices=many),
    )


# The two kernels on weights quantized in MLX's affine format: each lane reads one packed 32-bit word a step (`32 / BITS`
# values of one group), and a group's values dequantize as `scale * q + bias`, so a word's dot product is
# `scale * sum(x * q) + bias * sum(x)`.
_MOE_GATE_UP_AFFINE_SOURCE = """
    constexpr int V = 32 / BITS, WORDS = H / V, GROUPS = H / G;
    constexpr unsigned int MASK = (1u << BITS) - 1u;
    const int index = {index}, warp = index / 32, lane = index % 32;
    const int pairs = indices_shape[0] * indices_shape[1];
    if (warp >= pairs * I) return;
    const int pair = warp / I, column = warp % I, token = pair / indices_shape[1];
    const int gate_row = int(indices[pair]) * 2 * I + column, up_row = gate_row + I;
    float partial = 0.0f, up = 0.0f;
    for (int word = lane; word < WORDS; word += 32) {{
        const int start = word * V, group = start / G;
        const unsigned int packed_gate = gate_up[gate_row * WORDS + word], packed_up = gate_up[up_row * WORDS + word];
        float gate_dot = 0.0f, up_dot = 0.0f, sum = 0.0f;
        for (int j = 0; j < V; ++j) {{
            const float x = static_cast<float>(hidden[token * H + start + j]);
            gate_dot += x * static_cast<float>((packed_gate >> (BITS * j)) & MASK);
            up_dot += x * static_cast<float>((packed_up >> (BITS * j)) & MASK);
            sum += x;
        }}
        partial += static_cast<float>(scales[gate_row * GROUPS + group]) * gate_dot
            + static_cast<float>(biases[gate_row * GROUPS + group]) * sum;
        up += static_cast<float>(scales[up_row * GROUPS + group]) * up_dot
            + static_cast<float>(biases[up_row * GROUPS + group]) * sum;
    }}
    {warp_sum}
    const float gate = partial;
    partial = up;
    {warp_sum}
    if (lane == 0) out[pair * I + column] = static_cast<T>(gate / (1.0f + {exp}(-gate)) * partial);
"""

_MOE_DOWN_AFFINE_SOURCE = """
    constexpr int V = 32 / BITS, WORDS = I / V, GROUPS = I / G;
    constexpr unsigned int MASK = (1u << BITS) - 1u;
    const int index = {index}, warp = index / 32, lane = index % 32;
    const int tokens = indices_shape[0], top_k = indices_shape[1];
    if (warp >= tokens * H) return;
    const int token = warp / H, column = warp % H;
    float total = 0.0f;
    for (int k = 0; k < top_k; ++k) {{
        const int pair = token * top_k + k, row = int(indices[pair]) * H + column;
        float partial = 0.0f;
        for (int word = lane; word < WORDS; word += 32) {{
            const int start = word * V, group = start / G;
            const unsigned int packed = down[row * WORDS + word];
            float dot = 0.0f, sum = 0.0f;
            for (int j = 0; j < V; ++j) {{
                const float h = static_cast<float>(inner[pair * I + start + j]);
                dot += h * static_cast<float>((packed >> (BITS * j)) & MASK);
                sum += h;
            }}
            partial += static_cast<float>(scales[row * GROUPS + group]) * dot + static_cast<float>(biases[row * GROUPS + group]) * sum;
        }}
        {warp_sum}
        total += partial * static_cast<float>(weights[pair]);
    }}
    if (lane == 0) out[token * H + column] = static_cast<T>(total);
"""


# Fewer on quantized weights: `gather_qmm` dequantizes each group once for all the pairs reading it
_BATCHED_QUANTIZED_MOE_PAIRS = 32


def quantized_moe_experts(
    hidden,
    top_k_index,
    top_k_weights,
    gate_up,
    gate_up_scales,
    gate_up_biases,
    down,
    down_scales,
    down_biases,
    **format,
):
    """`moe_experts` on weights `MLXQuantizer` quantized (`format`: their `group_size`, `bits` and `mode`): up to
    `_BATCHED_QUANTIZED_MOE_PAIRS` routed pairs in our two kernels on the GPU for the affine format at 2, 4 or 8 bits, two
    `gather_qmm` otherwise."""
    group_size, bits = format["group_size"], format["bits"]
    inner, dim = down_scales.shape[-1] * group_size, hidden.shape[-1]
    kernels = format["mode"] == "affine" and bits in (2, 4, 8) and group_size % (32 // bits) == 0
    gate_up_kernel = kernels and _kernel(
        "moe_gate_up_affine",
        _MOE_GATE_UP_AFFINE_SOURCE,
        ("hidden", "indices", "gate_up", "scales", "biases"),
        ("out",),
    )
    if gate_up_kernel and top_k_index.size <= _BATCHED_QUANTIZED_MOE_PAIRS:
        down_kernel = _kernel(
            "moe_down_affine",
            _MOE_DOWN_AFFINE_SOURCE,
            ("inner", "indices", "weights", "down", "scales", "biases"),
            ("out",),
        )
        template = [("T", hidden.dtype), ("H", dim), ("I", inner), ("BITS", bits), ("G", group_size)]
        threads = top_k_index.size * inner * 32
        routed = gate_up_kernel(
            inputs=[hidden, top_k_index, gate_up, gate_up_scales, gate_up_biases],
            template=template,
            grid=(threads, 1, 1),
            threadgroup=(min(256, threads), 1, 1),
            output_shapes=[(top_k_index.size, inner)],
            output_dtypes=[hidden.dtype],
        )[0]
        threads = top_k_index.shape[0] * dim * 32
        return down_kernel(
            inputs=[routed, top_k_index, top_k_weights, down, down_scales, down_biases],
            template=template,
            grid=(threads, 1, 1),
            threadgroup=(min(256, threads), 1, 1),
            output_shapes=[(top_k_index.shape[0], dim)],
            output_dtypes=[hidden.dtype],
        )[0]

    def project(weight, scales, biases):
        return lambda x, indices, many: mx.gather_qmm(
            x, weight, scales, biases, rhs_indices=indices, transpose=True, sorted_indices=many, **format
        )

    return _switch_glu(
        hidden,
        top_k_index,
        top_k_weights,
        project(gate_up, gate_up_scales, gate_up_biases),
        project(down, down_scales, down_biases),
    )


def _switch_glu(hidden, top_k_index, top_k_weights, gate_up, down):
    """The routed pairs through `down(silu(gate) * up)`, as mlx-lm's `SwitchGLU` runs them: `gate_up(x, indices,
    sorted)` and `down(...)` the gathered matmuls of each pair's expert, the pairs sorted by expert when there are many,
    summed by the routing weights."""
    tokens, top_k = top_k_index.shape
    x = hidden[:, None, None, :]
    indices = top_k_index.astype(mx.uint32)
    many = indices.size >= 64
    if many:
        flat = indices.flatten()
        order = mx.argsort(flat)
        x, indices = x.flatten(0, -3)[order // top_k], flat[order]
    gate, up = mx.split(gate_up(x, indices, many), 2, -1)
    routed = down(gate * mx.sigmoid(gate) * up, indices, many)
    if many:
        routed = routed[mx.argsort(order)].reshape(tokens, top_k, 1, -1)
    weights = top_k_weights.astype(mx.float32)[..., None]
    return (routed.squeeze(-2).astype(mx.float32) * weights).sum(axis=1).astype(hidden.dtype)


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
        float partial = 0.0f;
        for (int i = 0; i < PER; ++i) partial += query[i] * static_cast<float>(k[kv_offset + j * D + lane + 32 * i]);
        {warp_sum}
        float s = partial;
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


def decode_attention(q, k, v, mask, scale):
    """One query token's attention over a `[batch, kv heads, positions, head dim]` cache, as one kernel, with a boolean
    or additive `[batch or 1, 1, 1, positions]` mask; `None` where it doesn't apply (MLX's CPU, other shapes)."""
    kernel = _kernel("decode_attention", _DECODE_ATTENTION_SOURCE, ("q", "k", "v", "mask", "scale"), ("out",))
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
    float value[PER], partial = 0.0f;
    for (int i = 0; i < PER; ++i) {{
        value[i] = static_cast<float>(x[row * D + lane + 32 * i]);
        partial += value[i] * value[i];
    }}
    {warp_sum}
    const float inv_rms = {rsqrt}(partial / D + params[0]);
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


def norm_rope(x, weight, eps, dtype, positions, inv_freq, scaling, base=None):
    """`rope(rms_norm(x).transpose(0, 2, 1, 3))` for `x` of `[batch, tokens, heads, D]` and `[batch, tokens]`
    positions, which `mlx_fusions` writes in place of a head norm and the rotary after it: one kernel on the GPU."""
    from .mlx_ops import rms_norm, rope

    kernel = _kernel("norm_rope", _NORM_ROPE_SOURCE, ("x", "weight", "inv_freq", "positions", "params"), ("out",))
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
