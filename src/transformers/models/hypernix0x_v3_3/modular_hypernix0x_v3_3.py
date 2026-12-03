# Copyright 2026 The HyperNix Authors and The HuggingFace Inc. team. All rights reserved.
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
"""HyperNix0xV3-3: HyperNix0xV3-2 with a compact KV cache. Window keys/values and chunk summaries older than the
newest `kv_recent` tokens are stored with TurboQuant (a fixed random rotation, then a Lloyd-Max codebook for the
rotated coordinates' known law, one fp16 norm per vector; optionally a 1-bit QJL residual sketch for unbiased scores),
summaries no query head can choose again are dropped, and the model decodes one token at a time."""

import functools
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from huggingface_hub.dataclasses import strict

from ...cache_utils import Cache
from ...generation import GenerationMixin
from ...modeling_outputs import MoeCausalLMOutputWithPast
from ...modeling_utils import slice_logits_to_keep
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring, can_return_tuple
from ...utils.generic import merge_with_config_defaults
from ...utils.output_capturing import capture_outputs
from ..hypernix0x_v3_2.configuration_hypernix0x_v3_2 import HyperNix0xV32Config
from ..hypernix0x_v3_2.modeling_hypernix0x_v3_2 import (
    HyperNix0xV32DecoderLayer,
    HyperNix0xV32ForCausalLM,
    HyperNix0xV32GatedLayer,
    HyperNix0xV32KeelState,
    HyperNix0xV32Model,
    HyperNix0xV32ModelOutputWithPast,
    HyperNix0xV32PreTrainedModel,
    HyperNix0xV32RMSNorm,
    HyperNix0xV32RotaryEmbedding,
    HyperNix0xV32SparseMoeBlock,
    HyperNix0xV32TidepoolAttention,
    apply_rotary,
)


@auto_docstring(checkpoint="ray0rf1re/hyperNix.4-nano-v3-3-hf")
@strict
class HyperNix0xV33Config(HyperNix0xV32Config):
    r"""
    window_size (`int`, *optional*, defaults to 256):
        Every query attends exactly to the last `window_size` tokens, itself included.
    chunk_size (`int`, *optional*, defaults to 64):
        Tokens before the window are seen as one salience-pooled summary per chunk of `chunk_size` tokens.
    max_summaries (`int`, *optional*, defaults to 0):
        Keep only the most salient summaries, this many per head. `0` keeps every summary.
    num_slots (`int`, *optional*, defaults to 16):
        Latent slots of each layer's Keel state.
    slot_dim (`int`, *optional*):
        Width of a Keel slot. Defaults to `max(16, hidden_size // 2)`.
    num_experts (`int`, *optional*, defaults to 0):
        Routed SwiGLU experts per layer; `0` gives every layer one dense SwiGLU feed-forward.
    num_experts_per_tok (`int`, *optional*, defaults to 2):
        Experts each token is routed to.
    router_aux_loss_coef (`float`, *optional*, defaults to 0.01):
        Weight of the load-balancing loss added to the language-modelling loss in training.
    hidden_dropout (`float`, *optional*, defaults to 0.0):
        Dropout on attention weights and on every residual update.
    num_prelude_layers (`int`, *optional*, defaults to 2):
        Layers run once before the loop.
    num_core_layers (`int`, *optional*, defaults to 2):
        Layers run `num_loops` times with shared weights.
    num_loops (`int`, *optional*, defaults to 3):
        Passes through the core.
    num_coda_layers (`int`, *optional*, defaults to 2):
        Layers run once after the loop.
    max_loops (`int`, *optional*):
        Most passes `forward(loops=...)` accepts (loop embeddings kept). Defaults to `2 * num_loops`.
    loop_exit_threshold (`float`, *optional*, defaults to 0.0):
        At inference, a token stops looping once a pass changes its hidden state by less than this fraction.
        `0` always runs every pass.
    layer_drop (`float`, *optional*, defaults to 0.1):
        In training, the chance of dropping a core or coda layer's update, rising linearly with depth to this.
    early_exit_weight (`float`, *optional*, defaults to 0.1):
        Weight of the next-token loss on the hidden state after each pass but the last.
    skip_cost (`float`, *optional*, defaults to 0.001):
        Weight of the mean skip-gate value in the training loss: depth costs something.
    skip_threshold (`float`, *optional*, defaults to 0.0):
        At inference, a skip gate below this is 0, and a layer whose gates are all 0 is not run.
    tool_layer (`bool`, *optional*, defaults to `True`):
        Whether to add the gated tool-calling layer after the coda.
    tool_token_ids (`list[int]`, *optional*):
        `[start, end]` token ids of a tool call. With them the tool gate is taught to be 1 inside calls.
    tool_threshold (`float`, *optional*, defaults to 0.5):
        At inference, a tool gate below this is 0, and the tool layer is skipped when every gate is.
    tool_gate_weight (`float`, *optional*, defaults to 0.1):
        Weight of the tool gate's loss.
    kv_bits (`float`, *optional*, defaults to 3.0):
        Bits per coordinate of cached keys and values older than `kv_recent` tokens (1 to 8; fractional widths give
        each KV head's outlier channels one bit more). `0` keeps the cache lossless.
    kv_key_quant (`str`, *optional*, defaults to `"mse"`):
        `"mse"`, or `"prod"` to spend one bit of the keys' budget on a QJL sketch that makes attention scores
        unbiased.
    kv_recent (`int`, *optional*, defaults to 32):
        The newest tokens of each layer's window, kept exactly.
    kv_qat (`float`, *optional*, defaults to 0.25):
        The chance a training step reads its keys and values through the quantizer (straight-through).
    kv_seed (`int`, *optional*, defaults to 0):
        Seed of the quantizer's fixed rotations and projections.

    Example:

    ```python
    >>> from transformers import HyperNix0xV33Config, HyperNix0xV33ForCausalLM

    >>> configuration = HyperNix0xV33Config()
    >>> model = HyperNix0xV33ForCausalLM(configuration)
    >>> configuration = model.config
    ```"""

    model_type = "hypernix0x_v3_3"

    use_cache: bool = True
    kv_bits: float | int = 3.0
    kv_key_quant: str = "mse"
    kv_recent: int = 32
    kv_qat: float | int = 0.25
    kv_seed: int = 0

    def validate_architecture(self):
        """Part of `@strict`-powered validation. Validates the architecture of the config."""
        super().validate_architecture()
        if self.kv_bits and not 1 <= self.kv_bits <= 8:
            raise ValueError("kv_bits is 0 (lossless) or between 1 and 8")
        if self.kv_key_quant not in ("mse", "prod"):
            raise ValueError("kv_key_quant is 'mse' or 'prod'")
        if self.kv_recent < 0 or not 0 <= self.kv_qat <= 1:
            raise ValueError("kv_recent must be at least 0 and kv_qat a probability")


# ---------------------------------------------------------------------------------------------------------------------
# TurboQuant
# ---------------------------------------------------------------------------------------------------------------------


@functools.cache
def lloyd_max_codebook(dim: int, bits: int) -> tuple[float, ...]:
    """The `2**bits` optimal scalar centroids for one coordinate of a uniformly random unit vector in `R^dim`."""
    if bits == 0:
        return (0.0,)
    levels = 2**bits
    span = min(1.0, 12.0 / math.sqrt(dim))  # the density is negligible beyond ~12 standard deviations
    grid = torch.linspace(-span, span, 200_003, dtype=torch.float64)[1:-1]
    if dim >= 3:
        log_density = 0.5 * (dim - 3) * torch.log1p(-grid * grid)
    elif dim == 2:
        log_density = -0.5 * torch.log1p(-grid * grid)
    else:
        log_density = torch.zeros_like(grid)
    density = torch.exp(log_density - log_density.max())
    cdf = torch.cumsum(density, 0)
    cdf = cdf / cdf[-1]
    quantiles = (torch.arange(levels, dtype=torch.float64) + 0.5) / levels
    centroids = grid[torch.searchsorted(cdf, quantiles).clamp_max(grid.numel() - 1)]
    for _ in range(300):
        cells = torch.searchsorted((centroids[1:] + centroids[:-1]) / 2, grid)
        mass = torch.bincount(cells, weights=density, minlength=levels)
        moment = torch.bincount(cells, weights=density * grid, minlength=levels)
        new = torch.where(mass > 0, moment / mass.clamp_min(1e-12), centroids)
        new = (new - new.flip(0)) / 2  # the law is symmetric, so is the codebook
        done = torch.allclose(new, centroids, rtol=0, atol=1e-12)
        centroids = new
        if done:
            break
    return tuple(float(v) for v in centroids)


@functools.cache
def haar_rotation(dim: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    q, r = torch.linalg.qr(torch.randn(dim, dim, generator=generator, dtype=torch.float64))
    diagonal = torch.diagonal(r)
    return (q * torch.where(diagonal < 0, -1.0, 1.0)).to(torch.float32)


@functools.cache
def gaussian_projection(dim: int, seed: int) -> torch.Tensor:
    return torch.randn(dim, dim, generator=torch.Generator().manual_seed(seed), dtype=torch.float32)


def pack_bits(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack integer codes `(..., n)` in `[0, 2**bits)` into `(..., bits * ceil(n / 8))` uint8 bit planes."""
    if bits == 0:
        return codes.new_zeros(*codes.shape[:-1], 0, dtype=torch.uint8)
    padded = F.pad(codes.to(torch.int32), (0, (-codes.shape[-1]) % 8))
    padded = padded.reshape(*padded.shape[:-1], -1, 8)
    places = 2 ** torch.arange(8, dtype=torch.int32, device=codes.device)
    return torch.cat([(((padded >> i) & 1) * places).sum(-1).to(torch.uint8) for i in range(bits)], dim=-1)


def unpack_bits(packed: torch.Tensor, bits: int, n: int) -> torch.Tensor:
    if bits == 0:
        return torch.zeros(*packed.shape[:-1], n, dtype=torch.long, device=packed.device)
    per = packed.shape[-1] // bits
    shifts = torch.arange(8, dtype=torch.int32, device=packed.device)
    out = torch.zeros(*packed.shape[:-1], per * 8, dtype=torch.long, device=packed.device)
    for i in range(bits):
        plane = packed[..., i * per : (i + 1) * per].to(torch.int32)
        out |= ((plane[..., None] >> shifts) & 1).reshape(*plane.shape[:-1], per * 8).long() << i
    return out[..., :n]


class HyperNix0xV33TurboQuant:
    """TurboQuant for `dim`-dimensional vectors: `"mse"`, or `"prod"` (`bits - 1` MSE bits and a 1-bit QJL sketch of
    the residual, so inner products with the dequantized vector are unbiased)."""

    def __init__(self, dim: int, bits: int, kind: str = "mse", seed: int = 0):
        self.dim, self.bits, self.kind = dim, bits, kind
        self.mse_bits = bits - 1 if kind == "prod" else bits
        self.centroids = torch.tensor(lloyd_max_codebook(dim, self.mse_bits), dtype=torch.float32)
        self.bounds = (self.centroids[1:] + self.centroids[:-1]) / 2
        self.rotation = haar_rotation(dim, 2 * seed + 1)
        self.projection = gaussian_projection(dim, 2 * seed + 2) if kind == "prod" else None

    def bytes_per_vector(self) -> int:
        n8 = (self.dim + 7) // 8
        return self.mse_bits * n8 + 2 + ((n8 + 2) if self.kind == "prod" else 0)

    def quantize(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        x = x.float()
        rotation = self.rotation.to(x.device)
        norm = x.norm(dim=-1)
        unit = x / norm.clamp_min(1e-12)[..., None]
        codes = torch.bucketize(unit @ rotation.T, self.bounds.to(x.device))
        out = {"codes": pack_bits(codes, self.mse_bits), "norm": norm.clamp_max(65_000.0).to(torch.float16)}
        if self.projection is not None:
            residual = unit - self.centroids.to(x.device)[codes] @ rotation
            out["signs"] = pack_bits((residual @ self.projection.to(x.device).T >= 0).long(), 1)
            out["gamma"] = residual.norm(dim=-1).to(torch.float16)
        return out

    def dequantize(self, q: dict[str, torch.Tensor]) -> torch.Tensor:
        device = q["norm"].device
        unit = self.centroids.to(device)[unpack_bits(q["codes"], self.mse_bits, self.dim)] @ self.rotation.to(device)
        if self.projection is not None:
            signs = unpack_bits(q["signs"], 1, self.dim).float() * 2 - 1
            scale = math.sqrt(math.pi / 2) / self.dim
            unit = unit + scale * q["gamma"].float()[..., None] * (signs @ self.projection.to(device))
        return unit * q["norm"].float()[..., None]


class HyperNix0xV33KVQuantizer:
    """Quantizes `(batch, kv_heads, n, head_dim)` vectors; fractional bits give outlier channels one bit more."""

    def __init__(self, dim: int, bits: float, kind: str = "mse", seed: int = 0):
        low, high = math.floor(bits), math.ceil(bits)
        self.dim = dim
        self.n_high = min(round((bits - low) * dim), dim - 1) if high > low else 0
        self.high = HyperNix0xV33TurboQuant(self.n_high, high, kind, seed) if self.n_high else None
        self.low = HyperNix0xV33TurboQuant(dim - self.n_high, low, kind, seed + 7919)

    def channels(self, x: torch.Tensor) -> torch.Tensor | None:
        """Channel order per KV head, largest mean magnitude (the outliers) first."""
        if not self.n_high:
            return None
        return x.detach().float().abs().mean(dim=(0, 2)).argsort(dim=-1, descending=True)

    def quantize(self, x: torch.Tensor, order: torch.Tensor | None) -> list[dict[str, torch.Tensor]]:
        if order is None:
            return [self.low.quantize(x)]
        permuted = x.gather(-1, order[None, :, None, :].expand(*x.shape[:-1], self.dim))
        return [self.high.quantize(permuted[..., : self.n_high]), self.low.quantize(permuted[..., self.n_high :])]

    def dequantize(self, parts: list[dict[str, torch.Tensor]], order: torch.Tensor | None) -> torch.Tensor:
        if order is None:
            return self.low.dequantize(parts[0])
        permuted = torch.cat([self.high.dequantize(parts[0]), self.low.dequantize(parts[1])], dim=-1)
        index = order[None, :, None, :].expand(*permuted.shape[:-1], self.dim)
        return torch.empty_like(permuted).scatter_(-1, index, permuted)

    def fake(self, x: torch.Tensor) -> torch.Tensor:
        """Quantized forward, identity backward."""
        order = self.channels(x)
        return x + (self.dequantize(self.quantize(x.detach(), order), order).to(x.dtype) - x).detach()


class HyperNix0xV33PackedStore:
    """A growable `(batch, kv_heads, n, head_dim)` store, quantized (or raw when `quantizer` is None)."""

    def __init__(self, quantizer: HyperNix0xV33KVQuantizer | None):
        self.quantizer = quantizer
        self.order = None
        self.raw = None
        self.parts = []
        self.dtype = torch.float32

    def __len__(self) -> int:
        if self.quantizer is None:
            return 0 if self.raw is None else self.raw.shape[2]
        return self.parts[0]["norm"].shape[2] if self.parts else 0

    def append(self, x: torch.Tensor) -> None:
        if x.shape[2] == 0:
            return
        self.dtype = x.dtype
        if self.quantizer is None:
            self.raw = x.detach() if self.raw is None else torch.cat([self.raw, x.detach()], 2)
            return
        if self.order is None and not self.parts:
            self.order = self.quantizer.channels(x)
        new = self.quantizer.quantize(x.detach(), self.order)
        if self.parts:
            # The quantizer sets each tensor's dtype (codes uint8, norms float16): keep it, whatever the old parts hold
            new = [
                {k: torch.cat([old[k].to(part[k].dtype), part[k]], 2) for k in part}
                for old, part in zip(self.parts, new)
            ]
        self.parts = new

    def read(self) -> torch.Tensor | None:
        if self.quantizer is None:
            return self.raw
        return self.quantizer.dequantize(self.parts, self.order).to(self.dtype) if self.parts else None

    def apply(self, fn) -> None:
        """Apply `fn` to every stored tensor (entries on dim 2, batch on dim 0)."""
        if self.quantizer is None:
            self.raw = None if self.raw is None else fn(self.raw)
        else:
            self.parts = [{k: fn(v) for k, v in part.items()} for part in self.parts]

    def nbytes(self) -> int:
        if self.quantizer is None:
            return 0 if self.raw is None else self.raw.numel() * self.raw.element_size()
        return sum(v.numel() * v.element_size() for part in self.parts for v in part.values())


def take_entries(t: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Entries `index` along dim 2: `(n,)` shared, or `(batch, kv_heads, n)` per head."""
    if index.dim() == 1:
        return t.index_select(2, index)
    return t.gather(2, index.reshape(*index.shape, *([1] * (t.dim() - 3))).expand(*index.shape, *t.shape[3:]))


# ---------------------------------------------------------------------------------------------------------------------
# The cache
# ---------------------------------------------------------------------------------------------------------------------


class HyperNix0xV33LayerCache:
    """One layer's (one pass's) Tidepool window, chunk in progress and summaries, and Keel state."""

    def __init__(self, key_quantizer, value_quantizer):
        self.quantized = key_quantizer is not None
        self.key_old = HyperNix0xV33PackedStore(key_quantizer)
        self.value_old = HyperNix0xV33PackedStore(value_quantizer)
        self.key_new = self.value_new = None
        self.buffer_key = self.buffer_value = None
        self.next_chunk = 0
        self.summary_key = HyperNix0xV33PackedStore(key_quantizer)
        self.summary_value = HyperNix0xV33PackedStore(value_quantizer)
        self.summary_lse = self.summary_chunk = self.summary_alive = None
        self.keel_state = self.keel_keys = self.keel_values = self.keel_log_persist = None
        self.end = 0  # tokens Tidepool has seen
        self.keel_end = 0  # tokens Keel has seen

    def window_len(self) -> int:
        return len(self.key_old) + (0 if self.key_new is None else self.key_new.shape[2])

    def window(self):
        keys = [t for t in (self.key_old.read(), self.key_new) if t is not None]
        values = [t for t in (self.value_old.read(), self.value_new) if t is not None]
        return (torch.cat(keys, 2), torch.cat(values, 2)) if keys else (None, None)

    def push_window(self, key, value, keep, recent):
        self.key_new = key.detach() if self.key_new is None else torch.cat([self.key_new, key.detach()], 2)
        self.value_new = value.detach() if self.value_new is None else torch.cat([self.value_new, value.detach()], 2)
        drop = max(0, self.window_len() - keep)
        old = len(self.key_old)
        if drop and old:
            gone = min(drop, old)
            rest = torch.arange(gone, old, device=key.device)
            self.key_old.apply(lambda t: take_entries(t, rest))
            self.value_old.apply(lambda t: take_entries(t, rest))
            drop -= gone
        if drop:
            self.key_new, self.value_new = self.key_new[:, :, drop:], self.value_new[:, :, drop:]
        aged = self.key_new.shape[2] - recent
        if self.quantized and aged > 0:
            self.key_old.append(self.key_new[:, :, :aged])
            self.value_old.append(self.value_new[:, :, :aged])
            self.key_new, self.value_new = self.key_new[:, :, aged:], self.value_new[:, :, aged:]

    def summaries(self):
        if self.summary_lse is None:
            return None
        return (
            self.summary_key.read(),
            self.summary_value.read(),
            self.summary_lse,
            self.summary_chunk,
            self.summary_alive,
        )

    def push_summaries(self, key, value, lse, chunk):
        if key.shape[2] == 0:
            return
        self.summary_key.append(key)
        self.summary_value.append(value)
        alive = torch.ones_like(chunk, dtype=torch.bool)
        if self.summary_lse is None:
            self.summary_lse, self.summary_chunk, self.summary_alive = lse.detach().float(), chunk, alive
        else:
            self.summary_lse = torch.cat([self.summary_lse, lse.detach().float()], 2)
            self.summary_chunk = torch.cat([self.summary_chunk, chunk], 2)
            self.summary_alive = torch.cat([self.summary_alive, alive], 2)

    def evict(self, keep):
        """Keep summaries where `keep` (batch, kv_heads, n) is true; the rest can never be chosen again."""
        keep = keep & self.summary_alive
        width = int(keep.sum(-1).max())
        if width == keep.shape[-1]:
            self.summary_alive = keep
            return
        order = torch.sort((~keep).to(torch.int8), dim=-1, stable=True).indices[..., :width]
        self.summary_key.apply(lambda t: take_entries(t, order))
        self.summary_value.apply(lambda t: take_entries(t, order))
        self.summary_lse = self.summary_lse.gather(-1, order)
        self.summary_chunk = self.summary_chunk.gather(-1, order)
        self.summary_alive = keep.gather(-1, order)

    def tensors(self):
        return [
            "key_new",
            "value_new",
            "buffer_key",
            "buffer_value",
            "summary_lse",
            "summary_chunk",
            "summary_alive",
            "keel_state",
            "keel_keys",
            "keel_values",
            "keel_log_persist",
        ]

    def select_batch(self, index: torch.Tensor) -> None:
        for name in self.tensors():
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, value.index_select(0, index.to(value.device)))
        for store in (self.key_old, self.value_old, self.summary_key, self.summary_value):
            store.apply(lambda t: t.index_select(0, index.to(t.device)))

    def nbytes(self) -> int:
        total = sum(s.nbytes() for s in (self.key_old, self.value_old, self.summary_key, self.summary_value))
        for name in self.tensors():
            value = getattr(self, name)
            if value is not None:
                total += value.numel() * value.element_size()
        return total


class HyperNix0xV33Cache(Cache):
    """What a HyperNix0xV3-3 model keeps to continue a batch of sequences: per layer and per pass of the looped core,
    its compact Tidepool window and summaries and its Keel state, plus the skip gates' running sums.

    Made by the model's first forward with `use_cache=True` (as `generate` does); pass it back as `cache`."""

    def __init__(self, config: HyperNix0xV33Config, loops: int):
        super().__init__(layers=[])
        self.config = config
        self.loops = loops
        self.seen = 0
        if config.kv_bits:
            dim = config.head_dim
            self.key_quantizer = HyperNix0xV33KVQuantizer(dim, config.kv_bits, config.kv_key_quant, config.kv_seed)
            self.value_quantizer = HyperNix0xV33KVQuantizer(dim, config.kv_bits, "mse", config.kv_seed + 1)
        else:
            self.key_quantizer = self.value_quantizer = None
        self.layer_caches = {}
        self.gate_sums = {}

    def layer(self, name: str) -> HyperNix0xV33LayerCache:
        if name not in self.layer_caches:
            self.layer_caches[name] = HyperNix0xV33LayerCache(self.key_quantizer, self.value_quantizer)
        return self.layer_caches[name]

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.seen

    def get_max_length(self, layer_idx: int | None = None) -> int:
        return -1

    @property
    def is_compileable(self) -> bool:
        return False

    @property
    def is_croppable(self) -> bool:
        return False

    def reorder_cache(self, beam_idx: torch.LongTensor):
        self.batch_select_indices(beam_idx)

    def batch_select_indices(self, indices: torch.Tensor):
        for layer_cache in self.layer_caches.values():
            layer_cache.select_batch(indices)
        self.gate_sums = {k: v.index_select(0, indices.to(v.device)) for k, v in self.gate_sums.items()}

    def nbytes(self) -> int:
        return sum(c.nbytes() for c in self.layer_caches.values()) + sum(
            t.numel() * t.element_size() for t in self.gate_sums.values()
        )

    def stats(self) -> dict:
        """Bytes held, against a cache of every token (in the model's dtype) at the same depth."""
        first = next((c.key_new for c in self.layer_caches.values() if c.key_new is not None), None)
        batch, width = (1, 2) if first is None else (first.shape[0], first.element_size())
        config = self.config
        full = len(self.layer_caches) * self.seen * batch * 2 * config.num_key_value_heads * config.head_dim * width
        held = self.nbytes()
        return {
            "tokens": self.seen,
            "bytes": held,
            "full_kv_bytes": full,
            "compression": round(full / held, 2) if held else 0.0,
        }


# ---------------------------------------------------------------------------------------------------------------------
# Layers that continue from the cache
# ---------------------------------------------------------------------------------------------------------------------


class HyperNix0xV33RMSNorm(HyperNix0xV32RMSNorm):
    pass


class HyperNix0xV33RotaryEmbedding(HyperNix0xV32RotaryEmbedding):
    pass


class HyperNix0xV33SparseMoeBlock(HyperNix0xV32SparseMoeBlock):
    pass


class HyperNix0xV33TidepoolAttention(HyperNix0xV32TidepoolAttention):
    """Tidepool attention that continues from a `HyperNix0xV33LayerCache`; without one (and outside cache-aware
    training) it computes exactly what HyperNix0xV3's does."""

    def __init__(self, config: HyperNix0xV33Config, layer_idx: int = 0):
        super().__init__(config, layer_idx)
        self.fake_quant = False
        self.quantizers = None

    def _quantizers(self):
        if self.quantizers is None:
            config = self.config
            if not config.kv_bits:
                self.quantizers = (None, None)
            else:
                self.quantizers = (
                    HyperNix0xV33KVQuantizer(config.head_dim, config.kv_bits, config.kv_key_quant, config.kv_seed),
                    HyperNix0xV33KVQuantizer(config.head_dim, config.kv_bits, "mse", config.kv_seed + 1),
                )
        return self.quantizers

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        layer_cache: HyperNix0xV33LayerCache | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        config = self.config
        batch, seq_len, _ = hidden_states.shape
        heads, kv_heads, dim = self.num_heads, self.num_kv_heads, self.head_dim
        group, window, chunk = heads // kv_heads, config.window_size, config.chunk_size
        device = hidden_states.device
        pos = kwargs["position_ids"][0]
        query = self.q_proj(hidden_states).view(batch, seq_len, heads, dim).transpose(1, 2)
        key = self.k_proj(hidden_states).view(batch, seq_len, kv_heads, dim).transpose(1, 2)
        value = self.v_proj(hidden_states).view(batch, seq_len, kv_heads, dim).transpose(1, 2)
        cos, sin = position_embeddings
        query_rot, key_rot = apply_rotary(query, cos, sin), apply_rotary(key, cos, sin)
        key_quantizer, value_quantizer = self._quantizers()
        fake = self.training and self.fake_quant and key_quantizer is not None
        key_local = key_quantizer.fake(key_rot) if fake else key_rot
        value_local = value_quantizer.fake(value) if fake else value
        scale = 1.0 / math.sqrt(dim)

        # The exact band: the cached window, then this call's tokens.
        start = layer_cache.end if layer_cache is not None else 0
        key_pos, keys, values = pos, key_local, value_local
        if layer_cache is not None and layer_cache.window_len():
            past_keys, past_values = layer_cache.window()
            n_past = past_keys.shape[2]
            keys = torch.cat([past_keys.to(key_local.dtype), key_local], 2)
            values = torch.cat([past_values.to(value_local.dtype), value_local], 2)
            key_pos = torch.cat([torch.arange(start - n_past, start, device=device), pos])
        local = torch.einsum("bhtd,bhsd->bhts", query_rot, keys.repeat_interleave(group, dim=1)) * scale
        local_mask = (key_pos[None, :] <= pos[:, None]) & (key_pos[None, :] > pos[:, None] - window)
        local = local.masked_fill(~local_mask, float("-inf"))

        # Summaries: the stored ones, then chunks this call completes.
        buffer_key, buffer_value, first = key, value, 0
        if layer_cache is not None:
            if layer_cache.buffer_key is not None:
                buffer_key = torch.cat([layer_cache.buffer_key, key], 2)
                buffer_value = torch.cat([layer_cache.buffer_value, value], 2)
            first = layer_cache.next_chunk
        n_new = buffer_key.shape[2] // chunk
        key_new, value_new, lse_new = self.summaries(
            buffer_key[:, :, : n_new * chunk], buffer_value[:, :, : n_new * chunk]
        )
        if fake and n_new:
            key_new, value_new = key_quantizer.fake(key_new), value_quantizer.fake(value_new)
        chunk_new = torch.arange(first, first + n_new, device=device).expand(batch, kv_heads, n_new)
        alive_new = torch.ones_like(chunk_new, dtype=torch.bool)
        stored = layer_cache.summaries() if layer_cache is not None else None
        if stored is not None:
            key_old, value_old, lse_old, chunk_old, alive_old = stored
            summary_key = torch.cat([key_old.to(key_new.dtype), key_new], 2)
            summary_value = torch.cat([value_old.to(value_new.dtype), value_new], 2)
            summary_lse = torch.cat([lse_old.to(lse_new.dtype), lse_new], 2)
            summary_chunk, summary_alive = torch.cat([chunk_old, chunk_new], 2), torch.cat([alive_old, alive_new], 2)
        else:
            summary_key, summary_value, summary_lse = key_new, value_new, lse_new
            summary_chunk, summary_alive = chunk_new, alive_new
        n = summary_key.shape[2]
        keep = None
        value_rep = values.repeat_interleave(group, dim=1)
        if n:
            alive = summary_alive.repeat_interleave(group, dim=1)
            bias = summary_lse.repeat_interleave(group, dim=1) * self.gamma.view(1, heads, 1).to(summary_lse.dtype)
            bias = bias.masked_fill(~alive, float("-inf"))
            far = torch.einsum("bhtd,bhnd->bhtn", query, summary_key.repeat_interleave(group, dim=1)) * scale
            far = far + bias[:, :, None, :]
            chunk_end = (summary_chunk.repeat_interleave(group, dim=1) + 1) * chunk - 1
            visible = (chunk_end[:, :, None, :] <= (pos[None, None, :, None] - window)) & alive[:, :, None, :]
            if config.max_summaries and first + n_new > config.max_summaries:
                top = bias.topk(min(config.max_summaries, n), dim=-1).indices
                keep = torch.zeros(batch, heads, n, dtype=torch.bool, device=device).scatter_(-1, top, True) & alive
                visible = visible & keep[:, :, None, :]
            far = far.masked_fill(~visible, float("-inf"))
            weights = self.dropout(torch.softmax(torch.cat([local, far], -1).float(), -1).to(hidden_states.dtype))
            attn_output = torch.einsum("bhts,bhsd->bhtd", weights[..., : values.shape[2]], value_rep) + torch.einsum(
                "bhtn,bhnd->bhtd", weights[..., values.shape[2] :], summary_value.repeat_interleave(group, dim=1)
            )
        else:
            weights = self.dropout(torch.softmax(local.float(), -1).to(hidden_states.dtype))
            attn_output = torch.einsum("bhts,bhsd->bhtd", weights, value_rep)

        if layer_cache is not None:
            layer_cache.push_window(key_rot, value, keep=window - 1, recent=config.kv_recent)
            layer_cache.buffer_key = buffer_key[:, :, n_new * chunk :].detach()
            layer_cache.buffer_value = buffer_value[:, :, n_new * chunk :].detach()
            layer_cache.next_chunk = first + n_new
            layer_cache.push_summaries(key_new, value_new, lse_new, chunk_new)
            if keep is not None:
                layer_cache.evict(keep.view(batch, kv_heads, group, n).any(2))
            layer_cache.end = start + seq_len
        return self.o_proj(attn_output.transpose(1, 2).reshape(batch, seq_len, heads * dim))


class HyperNix0xV33KeelState(HyperNix0xV32KeelState):
    def forward(self, hidden_states: torch.Tensor, layer_cache: HyperNix0xV33LayerCache | None = None) -> torch.Tensor:
        if layer_cache is None:  # the whole sequence at once: the same chunks, reads and writes
            layer_cache = HyperNix0xV33LayerCache(None, None)
        batch, seq_len, _ = hidden_states.shape
        slot, chunk = self.config.slot_dim, self.config.chunk_size
        state = layer_cache.keel_state
        if state is None:
            state = self.init_slots.to(hidden_states.dtype).expand(batch, -1, -1)
        scale = 1.0 / math.sqrt(slot)
        queries = self.read_q(hidden_states)
        write_keys, write_values = self.write_k(hidden_states), self.write_v(hidden_states)
        log_persist = F.logsigmoid(self.persist(hidden_states)).squeeze(-1)
        outputs, t, pos = [], 0, layer_cache.keel_end
        while t < seq_len:
            n = min(chunk - pos % chunk, seq_len - t)
            attn = torch.softmax((queries[:, t : t + n] @ self.read_k(state).transpose(1, 2)) * scale, -1)
            outputs.append(attn @ self.read_v(state))
            pieces = (write_keys[:, t : t + n], write_values[:, t : t + n], log_persist[:, t : t + n])
            if layer_cache.keel_keys is None:
                layer_cache.keel_keys, layer_cache.keel_values, layer_cache.keel_log_persist = pieces
            else:
                layer_cache.keel_keys = torch.cat([layer_cache.keel_keys, pieces[0]], 1)
                layer_cache.keel_values = torch.cat([layer_cache.keel_values, pieces[1]], 1)
                layer_cache.keel_log_persist = torch.cat([layer_cache.keel_log_persist, pieces[2]], 1)
            t, pos = t + n, pos + n
            if pos % chunk == 0:  # the chunk is complete: the slots write
                logits = (self.write_q(state) @ layer_cache.keel_keys.transpose(1, 2)) * scale
                logits = logits + layer_cache.keel_log_persist[:, None, :]
                write = torch.softmax(logits, -1) @ layer_cache.keel_values
                keep = torch.sigmoid(self.gate(torch.cat([state, write], -1)))
                state = self.norm(keep * state + (1 - keep) * write)
                layer_cache.keel_keys = layer_cache.keel_values = layer_cache.keel_log_persist = None
        layer_cache.keel_state, layer_cache.keel_end = state, pos
        return self.read_o(torch.cat(outputs, dim=1))


class HyperNix0xV33DecoderLayer(HyperNix0xV32DecoderLayer):
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        position_ids: torch.Tensor,
        layer_cache: HyperNix0xV33LayerCache | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        attn = self.self_attn(
            self.tidepool_norm(hidden_states), position_embeddings, layer_cache, position_ids=position_ids
        )
        hidden_states = hidden_states + self.tidepool_gate * self.dropout(attn)
        keel = self.keel(self.keel_norm(hidden_states), layer_cache)
        hidden_states = hidden_states + self.keel_gate * self.dropout(keel)
        return hidden_states + self.dropout(self.mlp(self.mlp_norm(hidden_states)))


class HyperNix0xV33GatedLayer(HyperNix0xV32GatedLayer):
    def forward(
        self,
        hidden_states: torch.Tensor,
        gate: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        position_ids: torch.Tensor,
        layer_cache: HyperNix0xV33LayerCache | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        updated = self.layer(hidden_states, position_embeddings, position_ids, layer_cache, **kwargs)
        return hidden_states + gate * (updated - hidden_states)


@auto_docstring
@dataclass
class HyperNix0xV33ModelOutputWithPast(HyperNix0xV32ModelOutputWithPast):
    pass


@auto_docstring
class HyperNix0xV33PreTrainedModel(HyperNix0xV32PreTrainedModel):
    pass


@auto_docstring
class HyperNix0xV33Model(HyperNix0xV32Model):
    def _run(
        self, gated, hidden_states, position_embeddings, position_ids, drop_p, gates, cache=None, name="", **kwargs
    ):
        if cache is None:
            gate = self._gate(gated, hidden_states, drop_p, gates)
            if not self.training and self.config.skip_threshold > 0 and not bool(gate.any()):
                return hidden_states  # every gate is 0: the layer would change nothing
            return gated(hidden_states, gate, position_embeddings, position_ids, None, **kwargs)
        # Decoding through the cache: the gate's running mean continues, and the layer always runs (with a zeroed
        # update where its gate is 0) so later tokens find their keys.
        gate, cache.gate_sums[name] = gated.gate(hidden_states, cache.gate_sums.get(name), cache.seen)
        if self.config.skip_threshold > 0:
            gate = gate * (gate >= self.config.skip_threshold).to(gate.dtype)
        return gated(hidden_states, gate, position_embeddings, position_ids, cache.layer(name), **kwargs)

    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: HyperNix0xV33Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        loops: int | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> HyperNix0xV33ModelOutputWithPast:
        r"""
        loops (`int`, *optional*):
            Passes through the core for this call, from 1 to `config.max_loops`. Defaults to `config.num_loops`.
            A cache is made for one number of passes.
        """
        config = self.config
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if attention_mask is not None and attention_mask.dim() == 2 and not bool(attention_mask.all()):
            raise ValueError(
                "HyperNix0xV3-3 does not support padded batches: its chunk summaries would pool padding. "
                "Run sequences of different lengths separately."
            )
        if self.training:
            cache = None
            fake = bool(config.kv_bits and config.kv_qat > 0 and float(torch.rand(())) < config.kv_qat)
            for module in self.modules():
                if isinstance(module, HyperNix0xV33TidepoolAttention):
                    module.fake_quant = fake
        elif use_cache and cache is None:
            cache = HyperNix0xV33Cache(config, loops or config.num_loops)
        if cache is not None and loops is not None and loops != cache.loops:
            raise ValueError(f"This cache was made for {cache.loops} loops")
        loops = cache.loops if cache is not None else (loops or config.num_loops)
        if not 1 <= loops <= config.max_loops:
            raise ValueError(f"loops must be between 1 and {config.max_loops}")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        start = cache.seen if cache is not None else 0
        if position_ids is None or cache is not None:
            position_ids = torch.arange(start, start + inputs_embeds.shape[1], device=inputs_embeds.device)[None]
        position_embeddings = self.rotary_emb(inputs_embeds, position_ids)
        depth = config.effective_depth(loops)
        gates, exits = [], []
        layer = 0

        def drop_for(index):
            return config.layer_drop * index / max(1, depth - 1) if self.training else 0.0

        hidden_states = inputs_embeds
        for i, gated in enumerate(self.prelude):
            hidden_states = self._run(
                gated, hidden_states, position_embeddings, position_ids, 0.0, gates, cache, f"prelude.{i}", **kwargs
            )
            layer += 1
        injected = self.inject_norm(hidden_states) * self.inject_scale
        exiting = not self.training and config.loop_exit_threshold > 0
        running = None
        for i in range(loops):
            begin = hidden_states
            looped = hidden_states + injected + self.loop_embed.weight[i]
            before = looped
            for j, gated in enumerate(self.core):
                looped = self._run(
                    gated,
                    looped,
                    position_embeddings,
                    position_ids,
                    drop_for(layer),
                    gates,
                    cache,
                    f"core.{i}.{j}",
                    **kwargs,
                )
                layer += 1
            hidden_states = looped if running is None else begin + running * (looped - begin)
            if self.training and i < loops - 1 and config.early_exit_weight > 0:
                exits.append(hidden_states)
            if exiting and i < loops - 1:
                change = (looped - before).norm(dim=-1, keepdim=True) / looped.norm(dim=-1, keepdim=True).clamp_min(
                    1e-6
                )
                go = (change >= config.loop_exit_threshold).to(hidden_states.dtype)
                running = go if running is None else running * go
                # With a cache every pass still runs (later tokens need its keys); stopped tokens stay frozen.
                if cache is None and not bool(running.any()):
                    break
        for i, gated in enumerate(self.coda):
            hidden_states = self._run(
                gated,
                hidden_states,
                position_embeddings,
                position_ids,
                drop_for(layer),
                gates,
                cache,
                f"coda.{i}",
                **kwargs,
            )
            layer += 1
        tool = None
        if self.tool_layer is not None:
            tool = torch.sigmoid(self.tool_gate(hidden_states))
            applied = tool if self.training else tool * (tool >= config.tool_threshold).to(tool.dtype)
            if self.training or cache is not None or bool(applied.any()):
                layer_cache = cache.layer("tool") if cache is not None else None
                updated = self.tool_layer(hidden_states, position_embeddings, position_ids, layer_cache, **kwargs)
                hidden_states = hidden_states + applied * (updated - hidden_states)
        if cache is not None:
            cache.seen = start + inputs_embeds.shape[1]
        return HyperNix0xV33ModelOutputWithPast(
            last_hidden_state=self.norm(hidden_states),
            cache=cache,
            exit_hidden_states=tuple(exits) or None,
            skip_gates=tuple(gates) or None,
            tool_gate=tool,
        )


@auto_docstring
class HyperNix0xV33ForCausalLM(HyperNix0xV32ForCausalLM):
    def prepare_inputs_for_generation(self, input_ids, next_sequence_length=None, cache=None, **kwargs):
        # With a cache, only the tokens it has not seen; without one, the whole sequence.
        if isinstance(cache, HyperNix0xV33Cache) and cache.seen:
            next_sequence_length = input_ids.shape[1] - cache.seen
        else:
            next_sequence_length = None
        return GenerationMixin.prepare_inputs_for_generation(
            self,
            input_ids,
            next_sequence_length=next_sequence_length,
            cache=cache,
            **kwargs,
        )

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: HyperNix0xV33Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        loops: int | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> MoeCausalLMOutputWithPast:
        r"""
        loops (`int`, *optional*):
            Passes through the core for this call, from 1 to `config.max_loops`. Defaults to `config.num_loops`.
            A cache is made for one number of passes.

        Example:

        ```python
        >>> from transformers import AutoTokenizer, HyperNix0xV33ForCausalLM

        >>> model = HyperNix0xV33ForCausalLM.from_pretrained("ray0rf1re/hyperNix.4-nano-v3-3-hf")
        >>> tokenizer = AutoTokenizer.from_pretrained("ray0rf1re/hyperNix.4-nano-v3-3-hf")
        >>> inputs = tokenizer("The tide pool", return_tensors="pt")
        >>> out = model.generate(inputs.input_ids, max_new_tokens=20, return_dict_in_generate=True)
        >>> out.cache.stats()["compression"]  # how much smaller than an every-token cache
        ```"""
        training_loss = self.training and labels is not None
        if training_loss and self.config.num_experts:
            kwargs["output_router_logits"] = True
        outputs: HyperNix0xV33ModelOutputWithPast = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            loops=loops,
            **kwargs,
        )
        hidden_states = slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep)
        logits = self.lm_head(hidden_states)
        loss = aux_loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)
            if training_loss:
                aux_loss = self.auxiliary_loss(outputs, labels, input_ids)
                loss = loss + aux_loss.to(loss.device)
        return MoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=aux_loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            router_logits=outputs.router_logits,
        )


__all__ = [
    "HyperNix0xV33Config",
    "HyperNix0xV33PreTrainedModel",
    "HyperNix0xV33Model",
    "HyperNix0xV33ForCausalLM",
    "HyperNix0xV33Cache",
]
