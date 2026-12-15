# Copyright 2025 The HuggingFace Team. All rights reserved.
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

import os
from collections.abc import Callable
from dataclasses import dataclass

from ..utils import get_current_accelerator, is_torch_available, logging
from ..utils.import_utils import is_kernels_available
from .hub_kernels import _MISSING_KERNELS_MESSAGE, lazy_load_kernel


if is_torch_available():
    import torch
    from torch import nn

from ..core_model_loading import ConversionOps, _IdentityOp
from ..quantizers.quantizers_utils import get_module_from_name, on_device, should_convert_module


logger = logging.get_logger(__name__)

FP4_VALUES = [
    +0.0,
    +0.5,
    +1.0,
    +1.5,
    +2.0,
    +3.0,
    +4.0,
    +6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
]


class Mxfp4Quantize(ConversionOps):
    def __init__(self, hf_quantizer):
        self.hf_quantizer = hf_quantizer

    def convert(
        self,
        input_dict: dict[str, torch.Tensor],
        model: torch.nn.Module | None = None,
        missing_keys: list[str] | None = None,
        full_layer_name: str | None = None,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        _, value = tuple(input_dict.items())[0]
        value = value[0] if isinstance(value, list) else value

        module, _ = get_module_from_name(model, full_layer_name)

        with torch.device(value.device):
            if isinstance(module, Mxfp4GptOssExperts):
                triton_weight_tensor, weight_scale = quantize_to_mxfp4(value.transpose(-1, -2), triton_kernels_hub)
                PrecisionConfig, FlexCtx, InFlexData = (
                    triton_kernels_hub.matmul_ogs.PrecisionConfig,
                    triton_kernels_hub.matmul_ogs.FlexCtx,
                    triton_kernels_hub.matmul_ogs.InFlexData,
                )
                triton_weight_tensor, weight_scale = swizzle_mxfp4(
                    triton_weight_tensor, weight_scale, triton_kernels_hub
                )

                proj = "gate_up_proj" if "gate_up_proj" in full_layer_name else "down_proj"

                if proj in module._parameters:
                    # Remove the nn.Parameter registration so we can attach the Triton tensor
                    del module._parameters[proj]

                setattr(module, proj, triton_weight_tensor)
                setattr(
                    module,
                    f"{proj}_precision_config",
                    PrecisionConfig(weight_scale=weight_scale, flex_ctx=FlexCtx(rhs_data=InFlexData())),
                )

                missing_keys.discard(f"{full_layer_name}")
                module._is_hf_initialized = True

                return {}


class Mxfp4Dequantize(ConversionOps):
    def __init__(self, hf_quantizer):
        self.hf_quantizer = hf_quantizer

    def convert(
        self,
        input_dict: dict[str, torch.Tensor],
        model: torch.nn.Module | None = None,
        full_layer_name: str | None = None,
        missing_keys: list[str] | None = None,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        param_data = {}
        proj = "gate_up_proj" if "gate_up_proj" in full_layer_name else "down_proj"
        if f"{proj}_blocks" in input_dict.keys():
            if isinstance(input_dict[f"{proj}_blocks"], list):
                param_data[f"{proj}_blocks"] = input_dict[f"{proj}_blocks"][0]
            else:
                param_data[f"{proj}_blocks"] = input_dict[f"{proj}_blocks"]
        if f"{proj}_scales" in input_dict.keys():
            if isinstance(input_dict[f"{proj}_scales"], list):
                param_data[f"{proj}_scales"] = input_dict[f"{proj}_scales"][0]
            else:
                param_data[f"{proj}_scales"] = input_dict[f"{proj}_scales"]

        # Here we are dequantizing the weights, to the dtype of the parameter they load into
        module, tensor_name = get_module_from_name(model, full_layer_name)
        dtype = getattr(module, tensor_name).dtype
        dequantized = dequantize_convertops(param_data[f"{proj}_blocks"], param_data[f"{proj}_scales"], dtype)
        return {full_layer_name: dequantized}

    @property
    def reverse_op(self) -> "ConversionOps":
        return _IdentityOp()


class Mxfp4Deserialize(ConversionOps):
    def __init__(self, hf_quantizer):
        self.hf_quantizer = hf_quantizer

    def convert(
        self,
        input_dict: dict[str, torch.Tensor],
        model: torch.nn.Module | None = None,
        full_layer_name: str | None = None,
        missing_keys: list[str] | None = None,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        param_data = {}
        proj = "gate_up_proj" if "gate_up_proj" in full_layer_name else "down_proj"

        if f"{proj}_blocks" in input_dict.keys():
            if isinstance(input_dict[f"{proj}_blocks"], list):
                param_data[f"{proj}_blocks"] = input_dict[f"{proj}_blocks"][0]
            else:
                param_data[f"{proj}_blocks"] = input_dict[f"{proj}_blocks"]
        if f"{proj}_scales" in input_dict.keys():
            if isinstance(input_dict[f"{proj}_scales"], list):
                param_data[f"{proj}_scales"] = input_dict[f"{proj}_scales"][0]
            else:
                param_data[f"{proj}_scales"] = input_dict[f"{proj}_scales"]

        # Eagerly set tensors on the module and perform swizzle
        module, _ = get_module_from_name(model, full_layer_name)
        swizzle_mxfp4_convertops(
            param_data[f"{proj}_blocks"],
            param_data[f"{proj}_scales"],
            module,
            proj,
            param_data[f"{proj}_blocks"].device,
            triton_kernels_hub,
        )
        missing_keys.discard(f"{full_layer_name}")
        module._is_hf_initialized = True
        # We return an empty mapping since the module was updated in-place. This prevents
        # the loader from trying to materialize the original meta-parameter names again.
        # We don't use set_param_for_module since it expects mainly a torch.nn.Parameter or a safetensors pointer
        return {}

    @property
    def reverse_op(self) -> ConversionOps:
        return Mxfp4ReverseDeserialize(self.hf_quantizer)


class Mxfp4ReverseDeserialize(ConversionOps):
    def __init__(self, hf_quantizer):
        self.hf_quantizer = hf_quantizer

    def convert(
        self,
        input_dict: dict[str, torch.Tensor],
        model: torch.nn.Module | None = None,
        full_layer_name: str | None = None,
        missing_keys: list[str] | None = None,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        module, _ = get_module_from_name(model, full_layer_name)
        name = full_layer_name.removesuffix("_blocks")
        proj = name.rsplit(".", 1)[-1]
        weight, scales = getattr(module, proj), getattr(module, f"{proj}_precision_config").weight_scale
        scales = scales.storage.layout.unswizzle_data(scales.storage.data).transpose(-1, -2)
        blocks = weight.storage.layout.unswizzle_data(weight.storage.data).transpose(-1, -2)
        return {f"{name}_blocks": blocks.reshape(*scales.shape, -1), f"{name}_scales": scales}


# Copied from GPT_OSS repo and vllm
def quantize_to_mxfp4(w, triton_kernels_hub):
    downcast_to_mxfp_torch = triton_kernels_hub.numerics_details.mxfp.downcast_to_mxfp_torch
    w, w_scale = downcast_to_mxfp_torch(w.to(torch.bfloat16), torch.uint8, axis=1)
    return w, w_scale


def swizzle_mxfp4(w, w_scale, triton_kernels_hub):
    """
    Changes the layout of the tensors depending on the hardware
    """
    FP4, convert_layout, wrap_torch_tensor = (
        triton_kernels_hub.tensor.FP4,
        triton_kernels_hub.tensor.convert_layout,
        triton_kernels_hub.tensor.wrap_torch_tensor,
    )
    layout = triton_kernels_hub.tensor_details.layout

    value_layout, value_layout_opts = layout.make_default_matmul_mxfp4_w_layout(mx_axis=1)
    w = convert_layout(wrap_torch_tensor(w, dtype=FP4), value_layout, **value_layout_opts)
    # The scales in the swizzled layout of the hardware too, as vLLM does: the matmul reads them faster. On Blackwell
    # that layout needs the persistent kernel without epilogue subtiles
    scale_layout, scale_layout_opts = layout.make_default_matmul_mxfp4_w_scale_layout(mx_axis=1, num_warps=8)
    if w_scale.device.type == "cuda" and torch.cuda.get_device_capability(w_scale.device)[0] == 10:
        constraints = {"is_persistent": True, "epilogue_subtile": 1}
        triton_kernels_hub.matmul_ogs_details.opt_flags.update_opt_flags_constraints(constraints)
    # [scratch] SM120 (RTX PRO 6000): the Blackwell scale layout does not compile past 256 tokens (job
    # 6b06fba1d91f621b93083065), the strided one does. The default 128 x 256 x 256 tiles (and 128-wide K blocks) spill
    # ~1,250 registers with the fused swiglu: gpt-oss-20b's MoE block took 386 ms at 8,192 tokens, 8.3 ms with 64-wide K
    # blocks in 2 stages, 1.2 ms at 8 tokens either way (job 6b070768d91f621b93085a28)
    elif w_scale.device.type == "cuda" and torch.cuda.get_device_capability(w_scale.device)[0] == 12:
        scale_layout, scale_layout_opts = layout.StridedLayout, {}
        constraints = {"block_k": 64, "num_stages": 2}
        triton_kernels_hub.matmul_ogs_details.opt_flags.update_opt_flags_constraints(constraints)
    # [scratch] Ampere / Ada: the default prefill tiles (128 x 256 x 128) took ~350 ms a layer on an A100
    # [scratch] Hopper: no split-K, as vLLM constrains it (PROTO_MXFP4_SM90_SPLITK1=0 for the heuristic's choice)
    elif (
        w_scale.device.type == "cuda"
        and torch.cuda.get_device_capability(w_scale.device)[0] == 9
        and os.environ.get("PROTO_MXFP4_SM90_SPLITK1", "1") == "1"
    ):
        triton_kernels_hub.matmul_ogs_details.opt_flags.update_opt_flags_constraints({"split_k": 1})
    elif w_scale.device.type == "cuda" and torch.cuda.get_device_capability(w_scale.device)[0] < 9:
        constraints = {"block_k": 64, "num_stages": 2}
        triton_kernels_hub.matmul_ogs_details.opt_flags.update_opt_flags_constraints(constraints)
    w_scale = convert_layout(wrap_torch_tensor(w_scale), scale_layout, **scale_layout_opts)
    return w, w_scale


# Mostly copied from GPT_OSS repo
# TODO: Add absolute link when the repo is public
def _convert_moe_packed_tensors(
    blocks,
    scales,
    *,
    dtype: torch.dtype = torch.bfloat16,
    rows_per_chunk: int = 32768 * 1024,  # TODO these values are not here by mistake ;)
) -> torch.Tensor:
    """
    Convert the mxfp4 weights again, dequantizing and makes them compatible with the forward
    pass of GPT_OSS.
    """
    import math

    blocks = blocks.to(torch.uint8)
    scales = scales.to(torch.int32) - 127  # TODO that's because 128=2**7

    assert blocks.shape[:-1] == scales.shape, f"{blocks.shape[:-1]=} does not match {scales.shape=}"

    lut = torch.tensor(FP4_VALUES, dtype=dtype, device=blocks.device)

    *prefix_shape, G, B = blocks.shape
    rows_total = math.prod(prefix_shape) * G

    blocks = blocks.reshape(rows_total, B)
    scales = scales.reshape(rows_total, 1)

    out = torch.empty(rows_total, B * 2, dtype=dtype, device=blocks.device)

    for r0 in range(0, rows_total, rows_per_chunk):
        r1 = min(r0 + rows_per_chunk, rows_total)

        blk = blocks[r0:r1]
        exp = scales[r0:r1]
        sub = out[r0:r1]

        # With device_map="auto", tensors sitting on a non-current accelerator device are not
        # ordered after their async H2D copy, so the compute below may read garbage and emit
        # out-of-bounds `lut` indices (illegal memory access on CUDA, indexing abort on XPU).
        # Aligning the active device with the tensor's device orders it correctly (no-op on CPU).
        with on_device(blk.device):
            # This vector is only used to index into `lut`, but is huge in GPU memory so we delete it immediately
            idx_lo = (blk & 0x0F).to(torch.int)
            sub[:, 0::2] = lut[idx_lo]
            del idx_lo

            # This vector is only used to index into `lut`, but is huge in GPU memory so we delete it immediately
            idx_hi = (blk >> 4).to(torch.int)
            sub[:, 1::2] = lut[idx_hi]
            del idx_hi

            # Perform op
            torch.ldexp(sub, exp, out=sub)
        del blk, exp, sub

    out = out.reshape(*prefix_shape, G, B * 2).view(*prefix_shape, G * B * 2)

    return out.transpose(1, 2).contiguous()


def convert_moe_packed_tensors(
    blocks,
    scales,
    *,
    dtype: torch.dtype = torch.bfloat16,
    rows_per_chunk: int = 32768 * 1024,  # TODO these values are not here by mistake ;)
) -> torch.Tensor:
    """
    Convert the mxfp4 weights again, dequantizing and makes them compatible with the forward
    pass of GPT_OSS.
    """
    # Since the intermediate ops require A LOT of memory, in very constrained device_map="auto" settings
    # it may OOM, hence this wrapper and move back to cpu if needed
    # torch statistics are not accurate enough to estimate if we will have enough memory due to fragmentation and
    # in-place operation on non-contiguous tensors (may sometimes require more temporary copies)
    try:
        return _convert_moe_packed_tensors(blocks, scales, dtype=dtype, rows_per_chunk=rows_per_chunk)
    # In the case of OOM due to very tight device_map, we convert and return on cpu - it will then be put back on correct
    # device with the accelerate dispatch (doing it right away may still lead to OOM, but more memory is available later)
    except torch.OutOfMemoryError:
        blocks = blocks.to("cpu")
        scales = scales.to("cpu")
        return _convert_moe_packed_tensors(blocks, scales, dtype=dtype, rows_per_chunk=rows_per_chunk)


class Mxfp4GptOssExperts(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.num_experts = config.num_local_experts
        self.intermediate_size = config.intermediate_size
        self.hidden_size = config.hidden_size

        # The packed FP4 bytes, two values per byte. They are declared 3-D like the scales, so expert parallelism
        # shards the checkpoint's blocks and scales the same way.
        self.gate_up_proj = nn.Parameter(
            torch.zeros(self.num_experts, 2 * self.intermediate_size, self.hidden_size // 2, dtype=torch.uint8),
            requires_grad=False,
        )

        self.gate_up_proj_bias = nn.Parameter(
            torch.zeros(self.num_experts, 2 * self.intermediate_size, dtype=torch.float32), requires_grad=False
        )

        self.down_proj = nn.Parameter(
            torch.zeros(self.num_experts, self.hidden_size, self.intermediate_size // 2, dtype=torch.uint8),
            requires_grad=False,
        )

        self.down_proj_bias = nn.Parameter(
            torch.zeros(self.num_experts, self.hidden_size, dtype=torch.float32), requires_grad=False
        )
        self.alpha = 1.702
        self.limit = getattr(config, "swiglu_limit", 7.0)
        self.gate_up_proj_precision_config = None
        self.down_proj_precision_config = None
        self.limit = getattr(config, "swiglu_limit", 7.0)
        self._proto_trtllm = None  # [scratch] TRT-LLM tensors on Blackwell, see `_proto_trtllm_mxfp4`
        self._proto_marlin = None  # [scratch] Marlin tensors on Ampere, Ada and SM120, see `_proto_marlin_mxfp4`

    def forward(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        """Run the routes to this module's experts, the ids in `[0, num_experts)`. Expert parallelism marks other
        ranks' routes with ids outside that range, and they are skipped."""
        with on_device(hidden_states.device):
            routing_data, gather_idx, scatter_idx = routing_from_top_k(top_k_index, top_k_weights, self.num_experts)
        return self.forward_routed(hidden_states, routing_data, gather_idx, scatter_idx)

    def forward_routed(self, hidden_states: torch.Tensor, routing_data, gather_idx, scatter_idx) -> torch.Tensor:
        FnSpecs, FusedActivation, matmul_ogs = (
            triton_kernels_hub.matmul_ogs.FnSpecs,
            triton_kernels_hub.matmul_ogs.FusedActivation,
            triton_kernels_hub.matmul_ogs.matmul_ogs,
        )
        swiglu_fn = triton_kernels_hub.swiglu.swiglu_fn

        with on_device(hidden_states.device):
            act = FusedActivation(FnSpecs("swiglu", swiglu_fn, ("alpha", "limit")), (self.alpha, self.limit), 2)

            intermediate_cache1 = matmul_ogs(
                hidden_states,
                self.gate_up_proj,
                self.gate_up_proj_bias.to(torch.float32),
                routing_data,
                gather_indx=gather_idx,
                precision_config=self.gate_up_proj_precision_config,
                gammas=None,
                fused_activation=act,
            )

            intermediate_cache3 = matmul_ogs(
                intermediate_cache1,
                self.down_proj,
                self.down_proj_bias.to(torch.float32),
                routing_data,
                scatter_indx=scatter_idx,
                precision_config=self.down_proj_precision_config,
                gammas=routing_data.gate_scal,
            )
        return intermediate_cache3


# Adapted from GPT_OSS repo
# TODO: Add absolute link when the repo is public
def routing_from_top_k(top_k_index, top_k_weights, num_experts):
    """Build the Triton routing metadata of `num_experts` experts from selected routes. Ids outside
    `[0, num_experts)` are skipped."""
    GatherIndx, RoutingData, ScatterIndx, compute_expt_data_torch = (
        triton_kernels_hub.routing.GatherIndx,
        triton_kernels_hub.routing.RoutingData,
        triton_kernels_hub.routing.ScatterIndx,
        triton_kernels_hub.routing.compute_expt_data_torch,
    )
    replace_value = -1
    num_tokens, num_top_k = top_k_index.shape

    expt_indx, sort_indices = torch.sort(top_k_index.to(torch.int32), dim=1)
    expt_scal = torch.gather(top_k_weights, 1, sort_indices).reshape(-1)
    # out-of-range ids fall outside the histogram's bins, so only this module's experts are counted
    hist = torch.histc(expt_indx, bins=num_experts, min=0, max=num_experts - 1)

    expt_indx = expt_indx.view(-1)
    local = (expt_indx >= 0) & (expt_indx < num_experts)
    # the skipped routes sort after every expert's
    topk_indx = torch.argsort(torch.where(local, expt_indx, num_experts), stable=True).to(torch.int32)
    gate_indx = torch.argsort(topk_indx).to(torch.int32)
    gate_indx = torch.where(local, gate_indx, replace_value)
    gate_scal = expt_scal[topk_indx]
    topk_indx = torch.where(gate_indx[topk_indx] == replace_value, replace_value, topk_indx)

    gather_indx = GatherIndx(src_indx=topk_indx.int(), dst_indx=gate_indx.int())
    scatter_indx = ScatterIndx(src_indx=gate_indx.int(), dst_indx=topk_indx.int())
    expt_data = compute_expt_data_torch(hist, num_experts, num_tokens * num_top_k)
    return RoutingData(gate_scal, hist, num_experts, num_top_k, expt_data), gather_indx, scatter_indx


class Mxfp4GptOssMLP(nn.Module):
    def __init__(self, router, experts):
        super().__init__()
        self.router = router
        self.experts = experts

    def forward(self, hidden_states):
        # Triton has no CPU backend, and MegaBlocks is faster on XPU
        if hidden_states.device.type in ("cpu", "xpu"):
            return megablocks_moe_forward(self, hidden_states)
        batch_size = hidden_states.shape[0]
        hidden_states = hidden_states.reshape(-1, self.router.hidden_dim)
        if getattr(self.experts, "_is_hooked", False):
            # the expert-parallel forward brings the experts the routes they own
            router_logits, router_scores, router_indices = self.router(hidden_states)
            routed_out = self.experts(hidden_states, router_indices, router_scores)
        else:
            router_logits = nn.functional.linear(hidden_states, self.router.weight, self.router.bias)
            routed_out = self._routed(hidden_states, router_logits)
        routed_out = routed_out.reshape(batch_size, -1, self.router.hidden_dim)
        return routed_out, router_logits

    @torch.compiler.disable  # [scratch] triton_kernels' routing and matmul_ogs do not trace under dynamo
    def _routed(self, hidden_states, router_logits):
        if self.experts._proto_trtllm is not None:  # [scratch] Blackwell: TRT-LLM's routed MoE
            from ._proto_trtllm_mxfp4 import trtllm_gpt_oss_experts

            top_k_logits, top_k_index = torch.topk(router_logits, self.router.top_k, dim=-1)
            top_k_weights = torch.softmax(top_k_logits.float(), dim=-1).to(torch.bfloat16)
            return trtllm_gpt_oss_experts(
                self.experts._proto_trtllm, hidden_states, top_k_index.to(torch.int32), top_k_weights
            )
        if self.experts._proto_marlin is not None:  # [scratch] Ampere, Ada, SM120: vLLM's Marlin MoE
            from ._proto_marlin_mxfp4 import marlin_gpt_oss_experts

            top_k_logits, top_k_index = torch.topk(router_logits, self.router.top_k, dim=-1)
            top_k_weights = torch.softmax(top_k_logits.float(), dim=-1)
            return marlin_gpt_oss_experts(self.experts._proto_marlin, hidden_states, top_k_index, top_k_weights)
        with on_device(router_logits.device):
            routing_data, gather_idx, scatter_idx = triton_kernels_hub.routing.routing(router_logits, self.router.top_k)
        return self.experts.forward_routed(hidden_states, routing_data, gather_idx, scatter_idx)


@dataclass(frozen=True)
class MegaBlocks:
    """Entry points exposed by the `kernels-community/megablocks` kernel."""

    cpu_moe_forward: Callable
    moe_forward: Callable


# Cache the loaded kernel but not failures, like `_FINEGRAINED_FP8` in `finegrained_fp8.py`.
_MEGABLOCKS: MegaBlocks | None = None


@torch._dynamo.allow_in_graph
def _load_megablocks_kernel() -> None:
    """
    Load the MegaBlocks kernel once into the `_MEGABLOCKS` module global.

    `@allow_in_graph` makes `torch.compile` treat the hub download + dynamic import as a single opaque node.
    It must return `None`: an `@allow_in_graph` fx node's return has to be proxyable.

    Raises `ImportError` if the `kernels` package is missing, hub kernels are disabled, or the kernel or
    required symbols cannot be found.
    """
    global _MEGABLOCKS
    if _MEGABLOCKS is not None:
        return

    if not is_kernels_available():
        raise ImportError(f"megablocks kernel unavailable: {_MISSING_KERNELS_MESSAGE}")

    kernel = lazy_load_kernel("megablocks")
    if kernel is None:
        raise ImportError(
            "Failed to load the megablocks kernel, which MXFP4 needs on CPU and XPU. Check that hub kernels are "
            "enabled (`USE_HUB_KERNELS`) and that `kernels-community/megablocks` has a build matching the current torch."
        )

    layers = getattr(kernel, "layers", None)
    cpu_layer = getattr(layers, "CPUMegaBlocksMoeMLP", None)
    layer = getattr(layers, "MegaBlocksMoeMLP", None)
    missing = [
        name
        for name, attr in [("layers.CPUMegaBlocksMoeMLP", cpu_layer), ("layers.MegaBlocksMoeMLP", layer)]
        if attr is None
    ]
    if missing:
        raise ImportError(f"megablocks kernel is missing required symbols: {', '.join(missing)}.")

    _MEGABLOCKS = MegaBlocks(cpu_moe_forward=cpu_layer.forward, moe_forward=layer.forward)


def load_megablocks_kernel() -> MegaBlocks:
    _load_megablocks_kernel()
    return _MEGABLOCKS


def megablocks_moe_forward(module, hidden_states):
    """Run an MXFP4 MoE layer with the MegaBlocks kernel: `CPUMegaBlocksMoeMLP` on CPU, `MegaBlocksMoeMLP` on XPU."""
    megablocks = load_megablocks_kernel()
    forward = megablocks.cpu_moe_forward if hidden_states.device.type == "cpu" else megablocks.moe_forward
    return forward(module, hidden_states)


def dequantize_convertops(blocks, scales, dtype):
    dequantized = convert_moe_packed_tensors(blocks, scales, dtype=dtype)
    return torch.nn.Parameter(dequantized)


def swizzle_mxfp4_convertops(blocks, scales, module, proj, target_device, triton_kernels_hub):
    """
    This transforms the weights obtained using `convert_gpt_oss.py` to load them into `Mxfp4GptOssExperts`.
    """
    PrecisionConfig, FlexCtx, InFlexData = (
        triton_kernels_hub.matmul_ogs.PrecisionConfig,
        triton_kernels_hub.matmul_ogs.FlexCtx,
        triton_kernels_hub.matmul_ogs.InFlexData,
    )

    local_experts = blocks.size(0)
    if (
        getattr(target_device, "type", target_device) == "cpu"
        and (accelerator := get_current_accelerator()) is not None
    ):
        target_device = accelerator.type

    blocks = blocks.to(target_device).contiguous()
    scales = scales.to(target_device).contiguous()

    if proj == "gate_up_proj":
        blocks = blocks.reshape(local_experts, module.intermediate_size * 2, -1)
    else:
        blocks = blocks.reshape(local_experts, -1, module.intermediate_size // 2)

    with on_device(target_device):
        triton_weight_tensor, weight_scale = swizzle_mxfp4(
            blocks.transpose(-2, -1), scales.transpose(-2, -1), triton_kernels_hub
        )
    # need to overwrite the shapes for the kernels
    if proj == "gate_up_proj":
        triton_weight_tensor.shape = torch.Size([local_experts, module.hidden_size, module.intermediate_size * 2])
    else:
        triton_weight_tensor.shape = torch.Size([local_experts, module.intermediate_size, module.hidden_size])

    # triton_weight_tensor is what needs to be passed in oai kernels. It stores the data, the shapes and any more objects. It's like a subtensor
    # Since the Experts module registers gate_up_proj and down_proj as nn.Parameters, we need to remove them so we can attach the Triton tensor
    if proj in module._parameters:
        # Remove the nn.Parameter registration so we can attach the Triton tensor
        del module._parameters[proj]
    setattr(module, proj, triton_weight_tensor)
    setattr(
        module,
        f"{proj}_precision_config",
        PrecisionConfig(weight_scale=weight_scale, flex_ctx=FlexCtx(rhs_data=InFlexData())),
    )


def replace_with_mxfp4_linear(model, quantization_config=None, modules_to_not_convert: list[str] | None = None):
    """
    Public method that replaces the expert layers of the given model with mxfp4 quantized layers.

    Args:
        model (`torch.nn.Module`):
            The model to convert, can be any `torch.nn.Module` instance.
        quantization_config (`Mxfp4Config`, defaults to `None`):
            The quantization config object that contains the quantization parameters.
        modules_to_not_convert (`list`, *optional*, defaults to `None`):
            A list of modules to not convert. If a module name is in the list (e.g. `lm_head`), it will not be
            converted.
    """
    if quantization_config.dequantize:
        return model

    from ..models.gpt_oss.modeling_gpt_oss import GptOssMLP
    from .hub_kernels import get_kernel

    global triton_kernels_hub
    triton_kernels_hub = get_kernel("kernels-community/gpt-oss-triton-kernels", version=1)

    has_been_replaced = False
    for module_name, module in list(model.named_modules()):
        if isinstance(module, GptOssMLP) and should_convert_module(f"{module_name}.experts", modules_to_not_convert):
            with torch.device("meta"):
                model.set_submodule(module_name, Mxfp4GptOssMLP(module.router, Mxfp4GptOssExperts(model.config)))
            has_been_replaced = True

    if not has_been_replaced:
        logger.warning(
            "You are loading your model using mixed-precision FP4 quantization but no linear modules were found in your model."
            " Please double check your model architecture, or submit an issue on github if you think this is"
            " a bug."
        )

    return model
