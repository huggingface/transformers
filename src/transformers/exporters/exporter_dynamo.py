# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
# Modifications Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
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

"""Dynamo exporter.

Wraps `torch.export.export(strict=False)` with helpers that make Transformers
models exportable. The export pipeline uses five sections, in execution order:

1. **Model signature patch** (`patch_forward_signature`): replaces `model.forward`
   with a flat explicit signature derived from `sample_inputs` so `torch.export` does
   not expand `**kwargs` into a `combined_args` bundle that mismatches `dynamic_shapes`.
   This is the entry contract `torch.export` reads before tracing.
2. **Model patches** (`_PATCHES["dynamo"]` via `apply_patches("dynamo")`): reversible
   class-attribute swaps applied during tracing to replace non-exportable model patterns
   (data-dependent loops, in-place ops, mask checks) with export-safe equivalents.
   Modeling code itself is not updated because these patches are too model-specific.
3. **Pytree registration** (`register_cache_pytrees_for_model`): flatten/unflatten
   hooks (via `torch.utils._pytree.register_pytree_node`) for Cache subclasses and
   custom containers so `torch.export` can trace through them.
4. **Dynamic shapes** (`get_auto_dynamic_shapes`): automatic `Dim.AUTO` inference
   for all tensor and cache inputs when `DynamoConfig.dynamic=True`.
5. **Model state cleanup** (`reset_model_state`): non-Cache stateful module attributes
   (`_STATEFUL_CACHE_ATTRS`) are saved on entry, set to `None` during the trace, and
   restored on exit — so a previous eager forward doesn't leak into the trace and any
   FakeTensors the trace planted are discarded before the next eager forward.
"""

from __future__ import annotations

import copy
import functools
import inspect
import sys
import types
from collections.abc import Mapping, MutableMapping
from contextlib import contextmanager
from typing import Any

from ..utils import logging
from ..utils.import_utils import is_detectron2_available, is_torch_available, torch_compilable_check
from .base import HfExporter
from .configs import DynamoConfig, ExportFormat
from .metadata import ExportMetadata, build_export_metadata
from .utils import apply_patches, import_dotted_path, patch_attributes, prepare_for_export, register_patch


if is_torch_available():
    import torch
    from torch._subclasses.fake_tensor import is_fake
    from torch.export import ExportedProgram
    from torch.fx.experimental.symbolic_shapes import statically_known_true

    from ..cache_utils import Cache, DynamicLayer, StaticLayer
    from ..modeling_utils import PreTrainedModel


logger = logging.get_logger(__file__)


class DynamoExporter(HfExporter):
    """Exporter that converts a [`PreTrainedModel`] to an `ExportedProgram`.

    Example:

    ```python
    >>> from transformers.exporters.exporter_dynamo import DynamoExporter, DynamoConfig

    >>> exporter = DynamoExporter()
    >>> exported = exporter.export(model, inputs, config=DynamoConfig(dynamic=True))
    >>> outputs = exported(**inputs)
    >>> exported.save_pretrained("exported")  # `model.pt2`, its metadata and the model config
    ```
    """

    export_format = ExportFormat.DYNAMO
    config_class = DynamoConfig
    program_suffix = ".pt2"
    # `torch.export.load` unpickles the program
    requires_trust_remote_code = True

    required_packages = ["torch"]
    min_versions = {"torch": "2.11.0"}
    tested_versions = {"torch": "2.13.0"}

    def export_program(
        self,
        model: PreTrainedModel,
        sample_inputs: MutableMapping[str, Any],
        config: DynamoConfig,
    ) -> tuple[ExportedProgram, ExportMetadata]:
        if config.quantizer is not None:
            config.quantizer.validate_environment(config.export_format)

        model, sample_inputs, output_flags = prepare_for_export(model, sample_inputs)

        dynamic_shapes = config.dynamic_shapes
        if config.dynamic and dynamic_shapes is None:
            logger.warning_once(
                "`dynamic=True` with no explicit `dynamic_shapes` marks every input axis `Dim.AUTO`, so "
                "torch.export resolves symbolic shapes for all of them — including axes that are actually "
                "fixed (batch, a size-1 decode step, num_heads/head_dim). Passing explicit `dynamic_shapes` "
                "that mark only the axes which vary bypasses that symbolic-shape resolution and exports "
                "significantly faster."
            )
            dynamic_shapes = get_auto_dynamic_shapes(sample_inputs)

        register_cache_pytrees_for_model(model)

        with (
            torch.no_grad(),
            apply_patches("dynamo"),
            reset_model_state(model),
            patch_model_config(model, output_flags),
            patch_forward_signature(model, sample_inputs, output_flags),
        ):
            exported_program: ExportedProgram = torch.export.export(
                model,
                args=(),
                kwargs=copy.deepcopy(dict(sample_inputs)),
                strict=config.strict,
                dynamic_shapes=dynamic_shapes,
                prefer_deferred_runtime_asserts_over_guards=config.prefer_deferred_runtime_asserts_over_guards,
            )

        quantizer = config.quantizer
        if quantizer is not None and quantizer.quantizes_fx_graph:
            quantized = quantizer.quantize(exported_program.module(), sample_inputs, config.export_format)
            # FX quantizers return a `GraphModule`, and the backends take an `ExportedProgram`: export it again.
            # Never strict: Dynamo refuses to trace an exported `GraphModule`, and there is no Python left to check.
            exported_program = torch.export.export(
                quantized,
                args=(),
                kwargs=copy.deepcopy(dict(sample_inputs)),
                dynamic_shapes=dynamic_shapes,
                prefer_deferred_runtime_asserts_over_guards=config.prefer_deferred_runtime_asserts_over_guards,
            )

        metadata = build_export_metadata(model, sample_inputs, exported_program, self.required_packages)
        return exported_program, metadata

    @classmethod
    def save_program(cls, program: ExportedProgram, path) -> None:
        torch.export.save(program, str(path))

    @classmethod
    def load_program(cls, path) -> ExportedProgram:
        return torch.export.load(str(path))


# ── Stage 1: Model signature patch ──────────────────────────────────────────
# Replaces `model.forward` with a flat explicit signature derived from the
# inputs dict so `torch.export` does not expand `**kwargs` into a large bundle.
# `patch_model_config` applies the output flags to `model.config` for the trace.


@contextmanager
def patch_model_config(model: PreTrainedModel, output_flags: dict[str, Any]):
    """Reversibly tweak `model.config` for the trace:

    - Applies `output_flags` (popped from inputs by `prepare_for_export`) onto
      `model.config.<flag>` so the model picks them up via its usual `<flag> if <flag> is
      not None else self.config.<flag>` fallback.

    Originals are restored on exit. Flags whose value is `None`, or that the config doesn't
    declare, are silently skipped — useful for submodels that don't accept every parent flag.
    """
    config_patches = []
    for flag, value in output_flags.items():
        if value is None or not hasattr(model, "config") or not hasattr(model.config, flag):
            continue
        config_patches.append((model.config, flag, lambda _original, v=value: v))
    with patch_attributes(config_patches):
        yield


@contextmanager
def patch_forward_signature(model: PreTrainedModel, inputs: dict[str, Any], output_flags: dict[str, Any]):
    """Temporarily replace `model.forward` with a flat explicit signature derived from `inputs`, passing the
    `output_flags` the config doesn't declare (`patch_model_config` applies the rest, e.g. `logits_to_keep`) as fixed
    values.

    `torch.export` infers the exported function signature from `model.forward.__signature__`.
    Most transformers models use `**kwargs: Unpack[TransformersKwargs]`, which causes
    `torch.export` to expand the signature into a large `combined_args` bundle that
    mismatches the `dynamic_shapes` dict. This patch replaces the forward with a
    minimal signature containing only the keys present in `inputs`.
    """
    original_forward = model.forward
    config = getattr(model, "config", None)
    fixed = {flag: value for flag, value in output_flags.items() if value is not None and not hasattr(config, flag)}

    def _flat_forward(**kwargs):
        return original_forward(**kwargs, **fixed)

    _flat_forward.__signature__ = inspect.Signature(
        [inspect.Parameter(k, inspect.Parameter.POSITIONAL_OR_KEYWORD, default=None) for k in inputs]
    )

    try:
        model.forward = _flat_forward
        yield
    finally:
        model.forward = original_forward


# ── Stage 2: Model patches ────────────────────────────────────────────────────
# Reversible class-attribute swaps applied during `torch.export` tracing via
# `apply_patches("dynamo")`. Each replaces a non-exportable model pattern
# (data-dependent control flow, in-place ops on views, etc.) with an
# export-safe equivalent on the owning class — every live instance sees the
# replacement until the context exits. Modeling code itself is not updated
# because these patches are too model-specific; we do strive to keep modeling
# code compliant where reasonable.
#
# Each `@register_patch("dynamo", *dotted_paths)` decorator targets one or
# more `Class.method` paths and wraps a `factory(original) -> replacement`.
# Multiple paths share the same factory when the same method shape needs to be
# swapped across several classes (e.g. `_reshaped_vision_attention_forward`
# applied to every chunked-vision attention class — see the long list below).


@register_patch(
    "dynamo",
    "transformers.cache_utils.DynamicSlidingWindowLayer.update",
    "transformers.cache_utils.DynamicSlidingWindowLayer.get_mask_sizes",
    "transformers.cache_utils.DynamicSlidingWindowLayer.get_seq_length",
    "transformers.cache_utils.StaticSlidingWindowLayer.update",
    "transformers.cache_utils.StaticSlidingWindowLayer.get_mask_sizes",
    "transformers.cache_utils.StaticSlidingWindowLayer.get_seq_length",
)
def _patch_sliding_window_layer(original):
    """Trace sliding-window cache layers as full ones (`DynamicLayer`, `StaticLayer`); the sliding mask still applies
    the window.

    A trace bakes in the sliding layer's Python token counter and its cut to the window, so the exported decode breaks
    past the window. Temporary: it goes once huggingface/transformers#49542 keeps sliding-window decode on one graph.
    """
    full_layer = StaticLayer if original.__qualname__.startswith("StaticSlidingWindowLayer") else DynamicLayer
    return getattr(full_layer, original.__name__)


@register_patch("dynamo", "transformers.models.nllb_moe.modeling_nllb_moe.NllbMoeTop2Router._cast_classifier")
def _patch_classifier_cast(_original):
    """Disable classifier dtype cast in nllb-moe (not traceable)."""
    return lambda self, *args, **kwargs: None


@register_patch(
    "dynamo",
    # Canonical definition + the public re-export.
    "transformers.utils.import_utils.is_kernels_available",
    "transformers.utils.is_kernels_available",
    # Local `from ...utils import is_kernels_available` rebinds in modeling modules
    # — each one needs its own override since the name is looked up there.
    "transformers.modeling_utils.is_kernels_available",
    "transformers.models.sam3_video.modeling_sam3_video.is_kernels_available",
    "transformers.models.mra.modeling_mra.is_kernels_available",
    "transformers.models.rwkv.modeling_rwkv.is_kernels_available",
    "transformers.models.yoso.modeling_yoso.is_kernels_available",
)
def _patch_is_kernels_available(_original):
    """Force-disable the optional ``kernels`` library during export — its kernels
    call into native code that ``torch.export`` cannot trace, and the pure-PyTorch
    fallbacks in each model are always traceable."""
    return lambda *args, **kwargs: False


# --- Chunked vision/audio attention ─────────────────────────────────────────
# Sub-encoders that pack multiple variable-length sequences into one flat tensor
# with `cu_seqlens` markers fall back to `split → per-segment SDPA → cat` in the
# unpatched forward, which is a Python loop that `torch.export` can't trace.
# `_reshaped_vision_attention_forward` replaces that loop with a reshape into a
# per-segment batch followed by a single SDPA call. It handles the layout
# differences across encoders (combined `qkv` vs separate `q/k/v` vs separate
# `q_proj/k_proj/v_proj`, asymmetric `q_dim/kv_dim` split, `(cos, sin)` vs single
# rotary tensor vs none, `.proj` vs `.out_proj`, NaViT `(1, T, D)` packing,
# tuple vs single return). The `returns_tuple` flag is bound once per class at
# install time by inspecting the original `forward`'s source.
#
# NOTE: this whole stack of patches becomes unnecessary once transformers adopts a
# proper varlen-attention op (e.g. PyTorch's `torch._nested.scaled_dot_product_attention`
# or a Flex-Attention varlen kernel) — the modeling forwards can then express the
# segmented attention directly with `cu_seqlens` and trace through `torch.export`
# without this reshape-into-batch workaround. Drop this section when that lands.


def _reshaped_vision_attention_forward(
    self,
    hidden_states: torch.Tensor,
    cu_seqlens: torch.Tensor,
    rotary_pos_emb: torch.Tensor | None = None,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    returns_tuple: bool = False,
    uneven_segments: bool = False,
    **kwargs,
):
    """Export-safe chunked vision/audio attention: reshape segments into a batch dim (or, for uneven segments such as
    window attention's, mask attention to each segment), apply rotary if provided, run one SDPA call, project, and
    re-emit in the original layout."""

    # Normalise NaViT-style `(1, T, D)` packing (minicpmv4_6) to the flat `(T, D)` layout
    # the rest of this wrapper assumes. The leading dim is always 1 — multi-image batches
    # are packed along the sequence dim.
    needs_batch_restore = hidden_states.ndim == 3
    if needs_batch_restore:
        hidden_states = hidden_states.squeeze(0)

    seq_length = hidden_states.shape[0]
    torch_compilable_check(
        seq_length != 0,
        "Chunked vision attention received an empty input.",
    )
    num_segments = cu_seqlens.shape[0] - 1
    # The reshape-into-batch below needs equal-length segments.
    if not uneven_segments:
        segment_lengths = cu_seqlens[1:] - cu_seqlens[:-1]
        torch_compilable_check(
            (segment_lengths == segment_lengths[0]).all(),
            "Chunked vision attention requires uniform segment lengths during export. "
            "Ensure all images have the same resolution (use do_resize=True in the processor) "
            "or pad inputs to a common size.",
        )

    if hasattr(self, "qkv"):
        # Grouped-query attention (q_dim != kv_dim, e.g. Exaone4.5) splits asymmetrically;
        # uniform reshape into (seq, 3, num_heads, -1) only works when Q, K, V share the head count.
        if hasattr(self, "q_dim") and hasattr(self, "kv_dim") and self.q_dim != self.kv_dim:
            query_states, key_states, value_states = self.qkv(hidden_states).split(
                [self.q_dim, self.kv_dim, self.kv_dim], dim=-1
            )
            query_states = query_states.view(seq_length, self.num_heads, self.head_dim)
            key_states = key_states.view(seq_length, self.num_key_value_heads, self.head_dim)
            value_states = value_states.view(seq_length, self.num_key_value_heads, self.head_dim)
        else:
            query_states, key_states, value_states = (
                self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).transpose(0, 1).unbind(0)
            )
    else:
        q_proj = getattr(self, "q_proj", getattr(self, "q", None))
        k_proj = getattr(self, "k_proj", getattr(self, "k", None))
        v_proj = getattr(self, "v_proj", getattr(self, "v", None))
        num_key_value_heads = getattr(self, "num_key_value_heads", self.num_heads)
        query_states = q_proj(hidden_states).view(seq_length, self.num_heads, self.head_dim)
        key_states = k_proj(hidden_states).view(seq_length, num_key_value_heads, self.head_dim)
        value_states = v_proj(hidden_states).view(seq_length, num_key_value_heads, self.head_dim)
        # qk-norm encoders (lfm3_vl) normalize the heads before rotary
        if hasattr(self, "q_norm"):
            query_states, key_states = self.q_norm(query_states), self.k_norm(key_states)

    if position_embeddings is not None:
        # Each vision encoder ships its own ``apply_rotary_pos_emb_vision`` in its modeling file
        # (Qwen2-VL's takes (q, k, cos, sin), Qwen2.5/3-Omni's takes (x, rotary_emb), etc.). Look
        # it up on the model's own module so this patch stays signature-agnostic across the
        # ~19 attention classes it's installed on.
        apply_rotary_pos_emb_vision = sys.modules[type(self).__module__].apply_rotary_pos_emb_vision
        if isinstance(position_embeddings, (tuple, list)):
            # (cos, sin) tuple convention — most VL encoders.
            cos, sin = position_embeddings
            query_states, key_states = apply_rotary_pos_emb_vision(query_states, key_states, cos, sin)
        else:
            # Single `rotary_pos_emb` tensor convention — Qwen2.5/3 Omni vision applies rotary per-states.
            query_states = apply_rotary_pos_emb_vision(query_states.unsqueeze(0), position_embeddings).squeeze(0)
            key_states = apply_rotary_pos_emb_vision(key_states.unsqueeze(0), position_embeddings).squeeze(0)

    attention_mask = None
    if uneven_segments:
        # One sequence, each token attending to its own segment
        positions = torch.arange(seq_length, device=hidden_states.device)
        segment_ids = (positions[:, None] >= cu_seqlens[None, 1:]).sum(-1)
        attention_mask = segment_ids[:, None] == segment_ids[None, :]
        num_segments, seg_len = 1, seq_length
    else:
        seg_len = seq_length // num_segments

    # (seq, heads, dim) → (n_seg, seg_len, heads, dim) → (n_seg, heads, seg_len, dim)
    def _to_batched(t):
        return t.unflatten(0, (num_segments, seg_len)).transpose(1, 2)

    query_states = _to_batched(query_states)
    key_states = _to_batched(key_states)
    value_states = _to_batched(value_states)

    torch_compilable_check(query_states.shape[0] != 0, "Reshaped chunked-vision attention got zero batch.")
    torch_compilable_check(query_states.shape[2] != 0, "Reshaped chunked-vision attention got zero seq.")
    attn_output = torch.nn.functional.scaled_dot_product_attention(
        query_states,
        key_states,
        value_states,
        attn_mask=attention_mask,
        is_causal=False,
        scale=getattr(self, "scaling", getattr(self, "scale", None)),
        dropout_p=0.0 if not self.training else self.attention_dropout,
        enable_gqa=getattr(self, "num_key_value_heads", self.num_heads) != self.num_heads,
    )

    # (n_seg, heads, seg_len, dim) → (n_seg, seg_len, heads, dim) → (seq, heads*dim).
    attn_output = attn_output.transpose(1, 2).reshape(seq_length, -1)
    out_proj = next(getattr(self, name) for name in ("proj", "out_proj", "o_proj") if hasattr(self, name))
    attn_output = out_proj(attn_output)

    if needs_batch_restore:
        attn_output = attn_output.unsqueeze(0)

    return (attn_output, None) if returns_tuple else attn_output


@register_patch(
    "dynamo",
    # Combined `qkv` + `(cos, sin)` rotary + `.proj`
    "transformers.models.qwen2_vl.modeling_qwen2_vl.VisionAttention.forward",
    "transformers.models.qwen2_5_vl.modeling_qwen2_5_vl.Qwen2_5_VLVisionAttention.forward",
    "transformers.models.llava_onevision1_5.modeling_llava_onevision1_5.LlavaOnevision15VisionAttention.forward",
    "transformers.models.qwen3_vl.modeling_qwen3_vl.Qwen3VLVisionAttention.forward",
    "transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe.Qwen3VLMoeVisionAttention.forward",
    "transformers.models.qwen3_5.modeling_qwen3_5.Qwen3_5VisionAttention.forward",
    "transformers.models.qwen3_5_moe.modeling_qwen3_5_moe.Qwen3_5MoeVisionAttention.forward",
    "transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe.Qwen3OmniMoeVisionAttention.forward",
    "transformers.models.glm4v.modeling_glm4v.Glm4vVisionAttention.forward",
    "transformers.models.glm4v_moe.modeling_glm4v_moe.Glm4vMoeVisionAttention.forward",
    "transformers.models.glm_ocr.modeling_glm_ocr.GlmOcrVisionAttention.forward",
    "transformers.models.dots3_note.modeling_dots3_note.Dots3NoteVisionAttention.forward",
    "transformers.models.ernie4_5_vl_moe.modeling_ernie4_5_vl_moe.Ernie4_5_VLMoeVisionAttention.forward",
    "transformers.models.glm5_next.modeling_glm5_next.Glm5NextVisionAttention.forward",
    # Combined `qkv` + optional `(cos, sin)` rotary + `.proj`
    "transformers.models.cohere_compass.modeling_cohere_compass.CohereCompassVisionAttention.forward",
    "transformers.models.glm_image.modeling_glm_image.GlmImageVisionAttention.forward",
    # Asymmetric `qkv` split + `(cos, sin)` rotary + `.proj`
    "transformers.models.exaone4_5.modeling_exaone4_5.Exaone4_5_VisionAttention.forward",
    # Separate `.q` / `.k` / `.v` + single rotary tensor + `.proj`
    "transformers.models.qwen2_5_omni.modeling_qwen2_5_omni.Qwen2_5OmniVisionAttention.forward",
    # Separate `q_proj`/`k_proj`/`v_proj` + `(cos, sin)` rotary + `.proj` (single return)
    "transformers.models.kimi_k25.modeling_kimi_k25.Kimi_K25VisionAttention.forward",
    "transformers.models.muse_glimmer.modeling_muse_glimmer.MuseGlimmerVisionAttention.forward",
    "transformers.models.muse_spark.modeling_muse_spark.MuseSparkVisionAttention.forward",
    # Separate `_proj` + `(cos, sin)` rotary + `.out_proj` (tuple return)
    "transformers.models.lfm3_vl.modeling_lfm3_vl.Lfm3VlVisionAttention.forward",
    "transformers.models.video_llama_3.modeling_video_llama_3.VideoLlama3VisionAttention.forward",
    "transformers.models.ovis2_5.modeling_ovis2_5.Ovis2_5VisionAttention.forward",
    "transformers.models.paddleocr_vl.modeling_paddleocr_vl.PaddleOCRVisionAttention.forward",
    "transformers.models.minimax_m3_vl.modeling_minimax_m3_vl.MiniMaxM3VLVisionAttention.forward",
    "transformers.models.inkling2.modeling_inkling2.Inkling2VisionAttention.forward",
    # NaViT (1, T, D) + separate `_proj` + `.out_proj` (tuple return)
    "transformers.models.minicpm_ocr.modeling_minicpm_ocr.MiniCPMOcrVisionAttention.forward",
    "transformers.models.minicpmv4_6.modeling_minicpmv4_6.MiniCPMV4_6VisionAttention.forward",
    "transformers.models.minicpmv4_7.modeling_minicpmv4_7.MiniCPMV4_7VisionAttention.forward",
    # Separate `_proj` + `.o_proj`, no rotary (tuple return)
    "transformers.models.hunyuan_vl.modeling_hunyuan_vl.HunYuanVLVisionAttention.forward",
    "transformers.models.hy_v4_vl.modeling_hy_v4_vl.HYV4VLVisionAttention.forward",
    # Separate `_proj` + `.out_proj`, no rotary (single return)
    "transformers.models.cosmos3_edge.modeling_cosmos3_edge.Cosmos3EdgeVisionAttention.forward",
    # Audio attention: separate `_proj` + `.out_proj`, no rotary
    "transformers.models.qwen2_5_omni.modeling_qwen2_5_omni.Qwen2_5OmniAudioAttention.forward",
    "transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe.Qwen3OmniMoeAudioAttention.forward",
    "transformers.models.qwen3_asr.modeling_qwen3_asr.Qwen3ASRAudioAttention.forward",
)
def _patch_chunked_vision_attention(original):
    """Bind `returns_tuple` and `uneven_segments` (window attention) once per class by inspecting the sources."""
    src = inspect.getsource(original)
    returns_tuple = "return attn_output, attn_weight" in src or "return attn_output, None" in src
    uneven_segments = "cu_window_seqlens" in inspect.getsource(inspect.getmodule(original))

    def forward(self, *args, **kwargs):
        return _reshaped_vision_attention_forward(
            self, *args, returns_tuple=returns_tuple, uneven_segments=uneven_segments, **kwargs
        )

    return forward


@register_patch(
    "dynamo",
    "transformers.models.olmo_hybrid.modeling_olmo_hybrid.torch_chunk_gated_delta_rule",
    "transformers.models.qwen3_5.modeling_qwen3_5.torch_chunk_gated_delta_rule",
    "transformers.models.qwen3_5_moe.modeling_qwen3_5_moe.torch_chunk_gated_delta_rule",
    "transformers.models.qwen3_next.modeling_qwen3_next.torch_chunk_gated_delta_rule",
    "transformers.models.qwen4_exp.modeling_qwen4_exp.torch_chunk_gated_delta_rule",
)
def _patch_chunk_gated_delta_rule(_original):
    """The chunked gated delta rule for any number of chunks: a trace unrolls its loop over chunks for the traced
    sequence's chunk count, so the loop runs as a `scan`, and its triangular solve, unrolled for every position of a
    chunk, as a block inversion."""

    def patch(
        query,
        key,
        value,
        g,
        beta,
        chunk_size=64,
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=False,
        **kwargs,
    ):
        initial_dtype = query.dtype
        batch_size, sequence_length, num_k_heads, k_head_dim = key.shape
        num_v_heads, v_head_dim = value.shape[-2:]
        if num_k_heads != num_v_heads:
            query = query.repeat_interleave(num_v_heads // num_k_heads, dim=2)
            key = key.repeat_interleave(num_v_heads // num_k_heads, dim=2)
        query, key, value, beta, decay = [
            x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
            for x in (query, key, value, beta, g)
        ]
        if use_qk_l2norm_in_kernel:
            query = query * torch.rsqrt((query * query).sum(dim=-1, keepdim=True) + 1e-6)
            key = key * torch.rsqrt((key * key).sum(dim=-1, keepdim=True) + 1e-6)
        query = query * query.shape[-1] ** -0.5

        # Padded to a whole number of chunks, at least two (a trace guards a dynamic size against 1), written as a
        # product so the chunked reshape is provably exact. Padded by two chunks then cut: a pad of
        # `padded - sequence_length` is 0 on a whole number of chunks, which a trace specializes on.
        num_chunks = torch.sym_max(2, (sequence_length + chunk_size - 1) // chunk_size)
        padded = num_chunks * chunk_size
        query, key, value = (
            torch.nn.functional.pad(x, (0, 0, 0, 2 * chunk_size))[:, :, :padded] for x in (query, key, value)
        )
        beta, decay = (torch.nn.functional.pad(x, (0, 2 * chunk_size))[:, :, :padded] for x in (beta, decay))
        v_beta = value * beta.unsqueeze(-1)
        k_beta = key * beta.unsqueeze(-1)
        query, key, k_beta, v_beta = [
            x.reshape(batch_size, num_v_heads, num_chunks, chunk_size, x.shape[-1])
            for x in (query, key, k_beta, v_beta)
        ]
        decay = decay.reshape(batch_size, num_v_heads, num_chunks, chunk_size)

        strictly_upper_mask = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device).triu(1)
        cum_decay = decay.cumsum(dim=3)
        pairwise_decay = cum_decay.unsqueeze(4) - cum_decay.unsqueeze(3)
        # Zeroed after the exponential rather than set to `-inf` before it: TensorRT's int8 refuses a non-finite constant
        pairwise_decay = pairwise_decay.masked_fill(strictly_upper_mask, 0).exp().masked_fill(strictly_upper_mask, 0)
        ut_system = (k_beta @ key.transpose(-1, -2)) * pairwise_decay
        intra_chunk_attn = (query @ key.transpose(-1, -2)) * pairwise_decay
        decayed_k_beta = k_beta * cum_decay.exp().unsqueeze(-1)

        inverse = _unit_lower_triangular_inverse(ut_system)
        new_values, k_cumdecay = inverse @ v_beta, inverse @ decayed_k_beta

        if initial_state is None:
            state = new_values.new_zeros(batch_size, num_v_heads, k_head_dim, v_head_dim)
        else:
            state = initial_state.to(new_values)
        query = query * cum_decay.exp().unsqueeze(-1)
        key = key * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
        chunk_decay = cum_decay[..., -1].exp()[..., None, None]

        def chunk_step(state, chunk):
            query, key, new_values, k_cumdecay, intra_chunk_attn, chunk_decay = chunk
            v_new = new_values - torch.bmm(k_cumdecay, state)
            output = torch.bmm(query, state) + torch.bmm(intra_chunk_attn, v_new)
            return state * chunk_decay + torch.bmm(key.transpose(-1, -2), v_new), output

        # Batch and heads flattened into one dim: the loop body runs `bmm`, whereas a batched `matmul` decomposes on
        # its inputs' symbolic sizes, which backends retracing the body (ONNX's decompositions, ExecuTorch's passes)
        # fail on.
        chunks = [
            x.movedim(2, 0).flatten(1, 2) for x in (query, key, new_values, k_cumdecay, intra_chunk_attn, chunk_decay)
        ]
        state, core_attn_out = _scan(chunk_step, state.flatten(0, 1), chunks)
        state = state.unflatten(0, (batch_size, num_v_heads))
        core_attn_out = core_attn_out.unflatten(1, (batch_size, num_v_heads)).movedim(0, 2)
        core_attn_out = core_attn_out.reshape(batch_size, num_v_heads, -1, v_head_dim)
        # A gather, as a slice keeps every position on a whole number of chunks, which a trace specializes on
        positions = torch.arange(sequence_length, device=core_attn_out.device)
        core_attn_out = core_attn_out.index_select(2, positions)
        core_attn_out = core_attn_out.transpose(1, 2).to(initial_dtype, memory_format=torch.contiguous_format)
        return core_attn_out, state if output_final_state else None

    return patch


def _unit_lower_triangular_inverse(matrix):
    """The inverse of the unit lower triangular matrix holding `matrix`'s strictly lower triangle, its size a power of
    two, by doubling inverted diagonal blocks: `[[A, 0], [C, B]]` inverts to `[[A^-1, 0], [-B^-1 C A^-1, B^-1]]`."""
    size = matrix.shape[-1]
    # Batch dims flattened, and every shape read off a tensor rather than built from a symbolic size
    flat = matrix.reshape(-1, size, size)
    # The inverted diagonal blocks, `[batch, size // block, block, block]`
    blocks = torch.ones_like(flat[:, :, :1]).unsqueeze(-1)
    block = 1
    while block < size:
        pairs = size // (2 * block)
        inverses = blocks.reshape(-1, pairs, 2, block, block)
        upper_inverse, lower_inverse = inverses[:, :, 0], inverses[:, :, 1]
        # Each pair's own `2 * block` square of `matrix` (masking the others out: OV has no `diagonal`), then its
        # lower-left block
        grid = flat.reshape(-1, pairs, 2 * block, pairs, 2 * block)
        own = torch.eye(pairs, dtype=matrix.dtype, device=matrix.device)[:, None, :, None]
        corner = (grid * own).sum(dim=-2)[..., block:, :block]
        corner = -lower_inverse @ corner @ upper_inverse
        top = torch.cat([upper_inverse, torch.zeros_like(upper_inverse)], dim=-1)
        bottom = torch.cat([corner, lower_inverse], dim=-1)
        blocks = torch.cat([top, bottom], dim=-2)
        block *= 2
    return blocks.reshape_as(matrix)


@register_patch(
    "dynamo",
    "transformers.models.falcon_mamba.modeling_falcon_mamba.mamba_selective_scan",
    "transformers.models.jamba.modeling_jamba.mamba_selective_scan",
    "transformers.models.mamba.modeling_mamba.mamba_selective_scan",
    "transformers.models.zamba.modeling_zamba.mamba_selective_scan",
)
def _patch_mamba_selective_scan(_original):
    """Mamba's recurrence for any sequence length: a trace unrolls its loop over positions for the traced length, so
    the loop runs as a `scan`."""

    def patch(
        hidden_states,
        dt,
        A,
        B,
        C,
        D=None,
        z=None,
        delta_bias=None,
        delta_softplus=False,
        return_last_state=False,
        **kwargs,
    ):
        batch_size, intermediate_size, _ = hidden_states.shape
        input_dtype = hidden_states.dtype
        if delta_bias is not None:
            dt = dt + delta_bias.to(dt.dtype)[..., None]
        if delta_softplus:
            dt = torch.nn.functional.softplus(dt)

        discrete_A = torch.exp(A[None, :, None, :] * dt[:, :, :, None])
        deltaB_u = dt[:, :, :, None] * B.transpose(1, 2)[:, None, :, :].float() * hidden_states[:, :, :, None].float()

        def step(ssm_state, position):
            discrete_A, deltaB_u, C = position
            ssm_state = discrete_A * ssm_state + deltaB_u
            return ssm_state, torch.bmm(ssm_state.to(input_dtype), C.unsqueeze(-1)).squeeze(-1)

        # Positions on the leading dim, as `scan` iterates it
        positions = [x.movedim(2, 0).contiguous() for x in (discrete_A, deltaB_u, C)]
        ssm_state = deltaB_u.new_zeros(batch_size, intermediate_size, A.shape[-1])
        ssm_state, scan_output = _scan(step, ssm_state, positions)
        scan_output = scan_output.permute(1, 2, 0)

        if D is not None:
            scan_output = scan_output + hidden_states * D[None, :, None]
        if z is not None:
            scan_output = scan_output * torch.nn.functional.silu(z)
        return (scan_output, ssm_state) if return_last_state else scan_output

    return patch


@register_patch(
    "dynamo",
    "transformers.models.bamba.modeling_bamba.mamba2_chunk_scan",
    "transformers.models.falcon_h1.modeling_falcon_h1.mamba2_chunk_scan",
    "transformers.models.granitemoehybrid.modeling_granitemoehybrid.mamba2_chunk_scan",
    "transformers.models.mamba2.modeling_mamba2.mamba2_chunk_scan",
    "transformers.models.nemotron_h.modeling_nemotron_h.mamba2_chunk_scan",
    "transformers.models.zamba2.modeling_zamba2.mamba2_chunk_scan",
)
def _patch_mamba2_chunk_scan(original):
    """Mamba2's chunked scan for any sequence length: its padding branches on the traced length, and a trace on a
    single chunk specializes the chunk axis to 1, so it runs on inputs zero-padded to at least two whole chunks."""

    def patch(
        hidden_states,
        dt,
        A,
        B,
        C,
        chunk_size,
        D=None,
        dt_bias=None,
        initial_states=None,
        dt_softplus=False,
        dt_limit=(0.0, float("inf")),
        return_final_states=False,
        **kwargs,
    ):
        if dt_bias is not None:
            dt = dt + dt_bias.to(dt.dtype)
        if dt_softplus:
            dt = torch.nn.functional.softplus(dt)
        dt = torch.clamp(dt, min=dt_limit[0], max=dt_limit[1])
        # Zero steps (`dt = 0`) through one chunk past the last, which leave the outputs and final state unchanged
        sequence_length = hidden_states.shape[1]
        pad_size = (-sequence_length) % chunk_size + chunk_size
        hidden_states, dt, B, C = (
            torch.nn.functional.pad(x, (0, 0) * (x.dim() - 2) + (0, pad_size)) for x in (hidden_states, dt, B, C)
        )
        outputs = original(
            hidden_states,
            dt,
            A,
            B,
            C,
            chunk_size,
            D=D,
            initial_states=initial_states,
            return_final_states=return_final_states,
            **kwargs,
        )
        if return_final_states:
            return outputs[0][:, :sequence_length], outputs[1]
        return outputs[:, :sequence_length]

    return patch


def _scan(combine_fn, init, xs):
    """`torch`'s `scan` of `combine_fn` over the leading dim of `xs`, which a backend that can't lower it patches.

    The `scan` operator itself, not `torch`'s `scan` wrapper: the wrapper traces the loop body with dynamo, whose cache
    hands a later export the body an earlier one traced, sizes baked in.
    """
    from torch._higher_order_ops.scan import scan_op

    def flat_combine_fn(carry, *chunk):
        carry, output = combine_fn(carry, list(chunk))
        return [carry, output]

    return scan_op(flat_combine_fn, [init], list(xs), additional_inputs=())


# ── Stage 3: Pytree registration ─────────────────────────────────────────────
# torch.export needs pytree flatten/unflatten for Cache objects and other
# custom types. The generic flattener serialises any object to a JSON-native
# context (bools, ints, strings, dicts, lists) while collecting tensors into
# a flat list — the inverse reconstructs the original object.
#
# To register a new type: it should be handled automatically by the generic
# flattener. If not, add a branch in _flatten_to_context / _unflatten_from_context.


def _class_to_path(cls: type) -> str:
    return f"{cls.__module__}:{cls.__qualname__}"


@functools.cache
def _path_to_class(path: str) -> type:
    # Cached: a runner rebuilds its outputs (a cache's classes among them) on every call.
    return import_dotted_path(path.replace(":", "."))


def _maybe_sym_constant(sym: Any) -> Any:
    """The concrete value a ``Sym*`` has already specialized to, or ``None`` if it's still dynamic.
    Each ``Sym*`` type has its own accessor (``maybe_as_bool``/``maybe_as_float``/``maybe_as_int``);
    there is no generic one."""
    node = sym.node
    if isinstance(sym, torch.SymBool):
        return node.maybe_as_bool()
    if isinstance(sym, torch.SymFloat):
        return node.maybe_as_float()
    return node.maybe_as_int()


# A cache layer's ints that are sizes of its tensors, as `(tensor attribute, axis)`. Saved as that size rather than as
# a number, they don't pin an export to the capacity, batch or past length it was traced with: the export reads them
# from the tensors it gets. A value that isn't that size (a sliding window past its length) stays a number.
_CACHE_SIZE_FIELDS = {"max_cache_len": ("keys", -2), "batch_size": ("keys", 0), "cumulative_length": ("keys", -2)}


def _size_field(obj: Any, field: str, value: Any) -> dict | None:
    """The context of `obj.<field>` if it is the size of one of `obj`'s tensors (`_CACHE_SIZE_FIELDS`)."""
    tensor_name, axis = _CACHE_SIZE_FIELDS.get(field, (None, None))
    tensor = getattr(obj, tensor_name, None) if tensor_name else None
    if not isinstance(value, (int, torch.SymInt)) or isinstance(value, bool) or not isinstance(tensor, torch.Tensor):
        return None
    if tensor.dim() == 0 or not statically_known_true(value == tensor.shape[axis]):
        return None
    return {"_t": "dim", "of": tensor_name, "axis": axis}


# A cache layer's int counters that mirror one of its tensor counters: `StaticSlidingWindowLayer`'s, when its window is
# larger than the cache (`_is_croppable`) so never fills. Saved as that tensor's value: a sliding layer traces as a full
# one (`_patch_sliding_window_layer`), which never reads the int
_CACHE_MIRROR_FIELDS = {"cumulative_length_int": "cumulative_length"}


def _mirror_field(obj: Any, field: str, value: Any) -> dict | None:
    """The context of `obj.<field>` if it mirrors one of `obj`'s tensor counters (`_CACHE_MIRROR_FIELDS`)."""
    if field not in _CACHE_MIRROR_FIELDS or not getattr(obj, "_is_croppable", False):
        return None
    return {"_t": "mirror", "of": _CACHE_MIRROR_FIELDS[field]}


def _flatten_to_context(obj: Any, tensors: list) -> Any:
    """Single-pass: recursively build a JSON-native context while collecting tensors into `tensors`."""
    # --- Pure Python / JSON-native (exact type check — subclasses fall through to stateful objects) ---
    if obj is None or type(obj) in (bool, int, float, str):
        return obj
    if type(obj) is list:
        return [_flatten_to_context(i, tensors) for i in obj]
    if type(obj) is dict:
        if all(type(k) is str for k in obj):
            return {k: _flatten_to_context(v, tensors) for k, v in obj.items()}
        # As pairs: JSON keys are strings, so a saved program would read `EncoderDecoderCache.is_updated`'s int keys
        # back as strings, and its input spec would no longer match the cache it is called with.
        return {"_t": "items", "v": [[k, _flatten_to_context(v, tensors)] for k, v in obj.items()]}

    # --- Torch objects ---
    if isinstance(obj, torch.Tensor):
        idx = len(tensors)
        tensors.append(obj)
        return {"_t": "tensor", "i": idx}
    if isinstance(obj, torch.Size):
        return {"_t": "size", "v": list(obj)}
    if isinstance(obj, torch.device):
        return {"_t": "device", "s": str(obj)}
    if isinstance(obj, torch.dtype):
        return {"_t": "dtype", "n": str(obj).removeprefix("torch.")}
    if isinstance(obj, torch.layout):
        return {"_t": "layout", "n": str(obj).removeprefix("torch.")}
    if isinstance(obj, (torch.SymInt, torch.SymFloat, torch.SymBool)):
        # A Sym* that has already specialized to a concrete constant is not a genuine dynamic
        # graph output — bake it as a plain scalar instead of a leaf. Leaving it as a leaf makes
        # flatten non-deterministic: the same field can be a constant-valued SymInt at one trace
        # point (the dynamo out_spec capture) and an already-materialized python scalar at another
        # (the aot-decomposition retrace), so the leaf count flips and `treespec.unflatten` fails
        # with an off-by-one. deepseek_v4 hits this via two sibling cache layers
        # (DeepseekV4HCACache / DeepseekV4CSACache) sharing a `cumulative_length` counter that one
        # path leaves as a constant SymInt and the other as a python int.
        const = _maybe_sym_constant(obj)
        if const is not None:
            return const
        idx = len(tensors)
        tensors.append(obj)
        return {"_t": "sym", "i": idx}

    # --- Python types ---
    if isinstance(obj, type):
        return {"_t": "type", "p": _class_to_path(obj)}

    # --- Generic Python objects (by structural category) ---
    cls = type(obj)
    if isinstance(obj, dict):  # dict subclasses (OrderedDict, etc.)
        return {
            "_t": "map",
            "p": _class_to_path(cls),
            "v": {k: _flatten_to_context(v, tensors) for k, v in obj.items()},
        }
    if isinstance(obj, (tuple, list, set, frozenset)):  # sequences/sets incl. NamedTuple
        return {
            "_t": "seq",
            "p": _class_to_path(cls),
            "v": [_flatten_to_context(i, tensors) for i in obj],
        }
    if isinstance(obj, types.MethodType):
        # A bound method can't be flattened into pytree context. Models shouldn't bind methods onto
        # objects they return at forward time (e.g. recurrent_gemma binds `get_seq_length`/
        # `get_mask_sizes` onto its `DynamicCache`) — that pattern isn't exportable; such a model is
        # skipped until the binding is refactored away (e.g. into a `Cache` subclass).
        raise TypeError("Cannot flatten a bound method for pytree context")
    if hasattr(obj, "__dict__"):
        attributes = dict(vars(obj))
        # Sliding-layer step counters would pin the graph to the traced step (see `_patch_sliding_window_layer`): saved
        # as 0 whatever the step, so every call's spec matches, unless one mirrors a tensor counter (`_mirror_field`)
        pinned = {}
        if "sliding_window" in attributes and not isinstance(attributes.get("cumulative_length", 0), torch.Tensor):
            pinned["cumulative_length"] = 0
        if "cumulative_length_int" in attributes and _mirror_field(obj, "cumulative_length_int", None) is None:
            pinned["cumulative_length_int"] = 0
        state = {
            k: pinned[k]
            if k in pinned
            else _size_field(obj, k, v) or _mirror_field(obj, k, v) or _flatten_to_context(v, tensors)
            for k, v in attributes.items()
        }
        return {"_t": "obj", "p": _class_to_path(cls), "s": state}

    raise TypeError(f"Cannot flatten {type(obj).__name__} for pytree context")


_JSON_SCALARS = (type(None), bool, int, float, str)


def _unflatten_from_context(ctx: Any, tensors: list) -> Any:
    """Reconstruct an object from its JSON-native context, substituting tensor index markers. A scalar child is
    taken as is, without a call: a runner rebuilds a whole cache on every call."""
    # --- Pure Python / JSON-native ---
    if type(ctx) in _JSON_SCALARS:
        return ctx
    if type(ctx) is list:
        return [i if type(i) in _JSON_SCALARS else _unflatten_from_context(i, tensors) for i in ctx]
    if type(ctx) is dict and "_t" not in ctx:
        return {k: v if type(v) in _JSON_SCALARS else _unflatten_from_context(v, tensors) for k, v in ctx.items()}

    # --- Torch objects ---
    t = ctx["_t"]
    if t == "tensor":
        return tensors[ctx["i"]]
    if t == "layout":
        return getattr(torch, ctx["n"])
    if t == "dtype":
        return getattr(torch, ctx["n"])
    if t == "device":
        return torch.device(ctx["s"])
    if t == "size":
        return torch.Size(ctx["v"])
    if t == "sym":
        return tensors[ctx["i"]]

    if t == "items":
        return {k: _unflatten_from_context(v, tensors) for k, v in ctx["v"]}

    # --- Python types ---
    if t == "type":
        return _path_to_class(ctx["p"])

    # --- Generic Python objects ---
    if t == "map":
        cls = _path_to_class(ctx["p"])
        return cls({k: _unflatten_from_context(v, tensors) for k, v in ctx["v"].items()})
    if t == "seq":
        cls = _path_to_class(ctx["p"])
        items = [_unflatten_from_context(i, tensors) for i in ctx["v"]]
        try:
            return cls(items)  # tuple, list subclass, set, frozenset, etc.
        except TypeError:
            return cls(*items)  # NamedTuple (requires positional args)
    if t == "obj":
        cls = _path_to_class(ctx["p"])
        instance = cls.__new__(cls)
        derived = {k: v for k, v in ctx["s"].items() if isinstance(v, dict) and v.get("_t") in ("dim", "mirror")}
        # In the saved order (a placeholder until the tensor it's read from is set): the order is part of the spec
        for k, v in ctx["s"].items():
            if k in derived:
                instance.__dict__[k] = None
            else:
                instance.__dict__[k] = v if type(v) in _JSON_SCALARS else _unflatten_from_context(v, tensors)
        for k, v in derived.items():
            source = instance.__dict__[v["of"]]
            # Some unflatten placeholder leaves only to describe the structure (ExecuTorch's emitter)
            if not isinstance(source, torch.Tensor):
                continue
            if v["_t"] == "dim":
                instance.__dict__[k] = source.shape[v["axis"]]
            else:
                # Traced, the value can't be read; the window never fills, which is all the int decides there
                instance.__dict__[k] = 0 if is_fake(source) else int(source)
        return instance

    raise TypeError(f"Unknown tag {t!r} in pytree context")


def _pytree_flatten(obj: Any) -> tuple[list, Any]:
    tensors: list = []
    context = _flatten_to_context(obj, tensors)
    return tensors, context


def _pytree_leaves(obj: Any, leaves: list) -> list:
    """`obj`'s leaves in `_flatten_to_context`'s order, without building its context: what a runner flattening its
    inputs on every call (`torch.fx._pytree.tree_flatten_spec`) reads from a cache. The fields that context saves
    otherwise (sizes, pinned counters) are ints, which hold no leaves."""
    if isinstance(obj, torch.Tensor):
        leaves.append(obj)
    elif isinstance(obj, (torch.SymInt, torch.SymFloat, torch.SymBool)):
        if _maybe_sym_constant(obj) is None:
            leaves.append(obj)
    elif isinstance(obj, dict):
        for value in obj.values():
            _pytree_leaves(value, leaves)
    elif isinstance(obj, (tuple, list, set, frozenset)):
        for item in obj:
            _pytree_leaves(item, leaves)
    elif hasattr(obj, "__dict__") and not isinstance(obj, type):
        for value in vars(obj).values():
            _pytree_leaves(value, leaves)
    return leaves


def _pytree_flatten_spec(obj: Any, spec) -> list:
    leaves = _pytree_leaves(obj, [])
    if len(leaves) != spec.num_children:
        raise ValueError(f"{type(obj).__name__} has {len(leaves)} leaves, its spec {spec.num_children}.")
    return leaves


def _pytree_flatten_with_keys(obj: Any):
    leaves, context = _pytree_flatten(obj)
    return [(torch.utils._pytree.SequenceKey(i), leaf) for i, leaf in enumerate(leaves)], context


def _pytree_unflatten(values, context: Any) -> Any:
    return _unflatten_from_context(context, list(values))


def register_pytree_node(object_cls: type):
    """Register a single class (e.g. a `Cache` subclass like `StaticCache`) as a torch.export pytree
    node, so `torch.export.load` can unflatten it as a graph input without needing the original model."""
    try:
        torch.utils._pytree.register_pytree_node(
            object_cls,
            _pytree_flatten,
            _pytree_unflatten,
            serialized_type_name=_class_to_path(object_cls),
            flatten_with_keys_fn=_pytree_flatten_with_keys,
        )
        # Runners flatten their inputs against the program's spec on every call: the leaves only
        torch.fx._pytree.register_pytree_flatten_spec(object_cls, _pytree_flatten_spec)
    except ValueError as e:
        if "already registered as pytree node" not in str(e):
            raise


def _iter_subclasses(cls: type):
    for subclass in cls.__subclasses__():
        yield subclass
        yield from _iter_subclasses(subclass)


def is_cache_class(cls: type) -> bool:
    """Whether ``cls`` is a cache type — a [`Cache`] subclass, or a model-specific class following
    the ``*Cache`` naming convention (e.g. ``xLSTMCache``, ``MimiConv1dPaddingCache``)."""
    return issubclass(cls, Cache) or cls.__name__.endswith("Cache")


def is_cache_object(value: Any) -> bool:
    """Whether ``value`` is a cache, by the same rule [`register_cache_pytrees_for_model`] uses to
    decide what to register as a pytree node."""
    return is_cache_class(type(value))


def register_cache_pytrees_for_model(model: PreTrainedModel):
    """Register all relevant cache types as pytree nodes for torch.export."""
    # All transformers Cache subclasses
    for cache_type in _iter_subclasses(Cache):
        register_pytree_node(cache_type)

    # Model-specific cache classes (e.g. custom per-model caches not inheriting from Cache)
    for _, obj in inspect.getmembers(inspect.getmodule(model)):
        if inspect.isclass(obj) and obj.__module__ == model.__class__.__module__ and is_cache_class(obj):
            register_pytree_node(obj)

    # detectron2 ImageList (used by layoutlmv2)
    if is_detectron2_available() and isinstance(model, PreTrainedModel) and model.config.model_type == "layoutlmv2":
        from detectron2.structures.image_list import ImageList

        register_pytree_node(ImageList)


# ── Stage 4: Dynamic shapes ─────────────────────────────────────────────────
# Automatic `Dim.AUTO` inference for all tensor and cache inputs when
# `DynamoConfig.dynamic` is True and no explicit `dynamic_shapes` are provided.


def _auto_dynamic_shape(tensor: torch.Tensor) -> dict[int, torch.export.Dim]:
    """Generate a dynamic shape with all dimensions set to Dim.AUTO for a given tensor."""
    return dict.fromkeys(range(tensor.dim()), torch.export.Dim.AUTO)


def get_auto_dynamic_shapes(inputs: Any) -> Any:
    """Recursively build dynamic shapes for any input value.

    - Tensors → per-dimension Dim.AUTO spec.
    - Scalars / None → None (no dynamic dims).
    - Registered pytree nodes (ModelOutput, Cache, …) → list of one spec per child of the
      registered flatten, recursed, matching the ``TreeSpec(list, …)`` torch.export compares against.
    - Lists / tuples → same container type, recursed element-wise.
    - Dicts and other mappings (a processor's `BatchFeature`) → recursed dict of specs.
    - Other objects with ``__dict__`` → flat list of leaf specs.
    - Everything else → None.
    """
    if isinstance(inputs, torch.Tensor):
        return _auto_dynamic_shape(inputs)
    if inputs is None or isinstance(inputs, (int, float, bool, str)):
        return None
    if type(inputs) in (list, tuple, set, frozenset):
        return type(inputs)(get_auto_dynamic_shapes(v) for v in inputs)
    if type(inputs) is dict:
        return {k: get_auto_dynamic_shapes(v) for k, v in inputs.items()}
    if (node := torch.utils._pytree.SUPPORTED_NODES.get(type(inputs))) is not None:
        # Registered pytree node (a `ModelOutput`, a `Cache` subclass, ...). Mirror one level of its
        # registered flatten and recurse, so a field holding a container keeps that container in the
        # spec. A `Cache` is registered with a flatten that collapses to tensors, so it still yields a
        # flat list; a `ModelOutput` yields one child per field, which is what `torch.export` compares
        # against -- flattening it to tensors hands over a flat spec where nested children are expected.
        children, _ = node.flatten_fn(inputs)
        return [get_auto_dynamic_shapes(child) for child in children]
    if isinstance(inputs, Mapping):
        # A processor's `BatchFeature`, which `torch.export` takes as the dict of its items
        return {k: get_auto_dynamic_shapes(v) for k, v in inputs.items()}
    if hasattr(inputs, "__dict__"):
        leaves, _ = _pytree_flatten(inputs)
        return get_auto_dynamic_shapes(leaves)
    return None


# ── Stage 5: Model state cleanup ────────────────────────────────────────────
# `torch.export` traces forward with FakeTensors, which can leave non-Cache stateful
# tensor attributes as FakeTensors after tracing — a follow-up eager forward then
# hits shape/dtype mismatches when it reuses the stale state. We also want stale
# eager-mode state cleared on entry so it doesn't leak into the trace.
# `reset_model_state` brackets the `torch.export.export` call: it saves every
# attribute in `_STATEFUL_CACHE_ATTRS` on every submodule, sets them to `None` for
# the trace, and restores the originals on exit (finally semantics).
#
# To register a new stateful attribute: append its name to `_STATEFUL_CACHE_ATTRS`.

_STATEFUL_CACHE_ATTRS = (
    "cached_rotary_positional_embedding",  # wav2vec2_bert, seamless_m4t, clvp
    "cached_sequence_length",  # wav2vec2_bert, seamless_m4t, clvp
)


@contextmanager
def reset_model_state(model: torch.nn.Module):
    """Save each `_STATEFUL_CACHE_ATTRS` value, null it for the trace, restore on exit.

    FakeTensors that `torch.export` plants into these attributes during the trace are
    discarded by the restore.
    """
    originals = [
        (module, attr, getattr(module, attr))
        for module in model.modules()
        for attr in _STATEFUL_CACHE_ATTRS
        if hasattr(module, attr)
    ]
    for module, attr, _ in originals:
        setattr(module, attr, None)
    try:
        yield
    finally:
        for module, attr, original in originals:
            setattr(module, attr, original)
