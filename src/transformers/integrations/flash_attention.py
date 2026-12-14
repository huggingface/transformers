from functools import lru_cache

import torch

from ..modeling_flash_attention_utils import _flash_attention_forward, flash_attn_supports_top_left_mask
from ..utils import logging
from ..utils.generic import is_flash_attention_requested
from ..utils.import_utils import _make_compile_constant
from .latent_attention import per_head_matmul, precompute_mla_tensors


logger = logging.get_logger(__name__)

_use_top_left_mask = flash_attn_supports_top_left_mask()


def get_target_dtype(query: torch.Tensor, module: torch.nn.Module) -> torch.dtype:
    """If the query is in float32, return a target dtype compatible with flash attention. Return None otherwise."""
    if query.dtype == torch.float32:
        device_type = query.device.type
        if torch.is_autocast_enabled(device_type):
            return torch.get_autocast_dtype(device_type)
        # Handle the case where the model is quantized
        elif hasattr(module.config, "_is_quantized"):
            return module.config.dtype
        else:
            return next(layer for layer in module.modules() if isinstance(layer, torch.nn.Linear)).weight.dtype
    return None


@lru_cache
@_make_compile_constant
def flash_supports_head_dims(attn_implementation: str, head_dim: int, v_head_dim: int) -> bool:
    """Returns True if the flash version takes these query and value head dims on the current hardware, mirroring the
    head dim checks of its kernels in half precision."""
    # The kernels of all versions take head dims that are multiples of 8
    if head_dim % 8 or v_head_dim % 8:
        return False
    same_head_dims = head_dim == v_head_dim
    major = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 0

    # FA3 takes head dims up to 256. Only Hopper takes a different value head dim, for DeepSeek-like shapes (query in
    # (128, 192], value in (96, 128]) and MLA latents (query up to 64, value up to 512)
    if is_flash_attention_requested(requested_attention_implementation=attn_implementation, version=3):
        if same_head_dims:
            return head_dim <= 256
        is_deepseek_shape = 128 < head_dim <= 192 and 96 < v_head_dim <= 128
        is_latent_shape = head_dim <= 64 and v_head_dim <= 512
        return major == 9 and (is_deepseek_shape or is_latent_shape)

    # FA4 checks head dims on Hopper and Blackwell. Hopper takes any head dims up to 256. Blackwell takes head dims up
    # to 128, DeepSeek's (192, 128), MLA latents (64, 512), and has dedicated kernels for (256, 256) and (512, 512)
    if is_flash_attention_requested(requested_attention_implementation=attn_implementation, version=4):
        if major == 9:
            return head_dim <= 256 and v_head_dim <= 256
        if major in (10, 11):
            is_standard_shape = head_dim <= 128 and v_head_dim <= 128
            is_odd_shape = (head_dim, v_head_dim) in ((192, 128), (64, 512), (256, 256), (512, 512))
            return is_standard_shape or is_odd_shape

    # Other versions, like FA2, take head dims up to 256 and require the same head dims. FA4 does not check head dims on
    # other GPUs, so it gets the same rule
    return same_head_dims and head_dim <= 256


def flash_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    sliding_window: int | tuple[int, int] | None = None,
    softcap: float | None = None,
    is_causal: bool | None = None,
    s_aux: torch.Tensor | None = None,  # alias: learnable attention sink
    **kwargs,
) -> tuple[torch.Tensor, None]:
    if kwargs.get("output_attentions", False):
        logger.warning_once(
            "Flash Attention does not support `output_attentions=True`."
            " Please set your attention to `eager` if you want any of these features."
        )

    # This is before the transpose
    seq_len = query.shape[2]

    if any(dim == 0 for dim in query.shape):  # TODO (remi-or) remove this check, it was added because of a TP error
        raise ValueError(
            "Tensor query has shape  with a zero dimension.\n"
            "FlashAttention does not support inputs with dim=0.\n"
            "Please check your input shapes or use SDPA instead."
        )

    # FA uses non-transposed inputs. After this, shape is [batch_size, seq_len, num_heads, head_dim]
    query = query.transpose(1, 2)
    key = key.transpose(1, 2)
    value = value.transpose(1, 2)

    # If the module is an MLA layer and if the latents are not expanded, some tensors need to be precomputed
    if getattr(module, "is_mla", False):
        query, qv, value_weight = precompute_mla_tensors(module, query, key, value)
    else:
        qv, value_weight = None, None

    # FA2 and FA3 (outside a few shapes) require the query and value to share a head dim, so pad `value` up to the query
    # head dim. FA4 supports different head dims for some specific shapes, hence the small (cached) helper
    head_dim, v_head_dim = query.shape[-1], value.shape[-1]
    attn_implementation = module.config._attn_implementation  # type: ignore <- the config is cached on the module
    pad_value = (
        qv is None
        and head_dim > v_head_dim
        and not flash_supports_head_dims(attn_implementation, head_dim, v_head_dim)
    )
    if pad_value:
        value = torch.nn.functional.pad(value, [0, head_dim - v_head_dim])

    # In PEFT, usually we cast the layer norms in float32 for training stability reasons
    # therefore the input hidden states gets silently casted in float32. Hence, we need
    # cast them back in the correct dtype just to be sure everything works as expected.
    # This might slowdown training & inference so it is recommended to not cast the LayerNorms
    # in fp32. (usually our RMSNorm modules handle it correctly)
    target_dtype = get_target_dtype(query, module)

    # Instead of relying on the value set in the module directly, we use the is_causal passed in kwargs if it is presented
    is_causal = is_causal if is_causal is not None else module.is_causal

    attn_output = _flash_attention_forward(
        query,
        key,
        value,
        attention_mask,
        query_length=seq_len,
        is_causal=is_causal,
        dropout=dropout,
        softmax_scale=scaling,
        sliding_window=sliding_window,
        softcap=softcap,
        use_top_left_mask=_use_top_left_mask,
        target_dtype=target_dtype,
        attn_implementation=attn_implementation,
        layer_idx=module.layer_idx if hasattr(module, "layer_idx") else None,
        s_aux=(s_aux.to(query.dtype) if s_aux is not None else None),  # FA only accepts half precision
        qv=qv,
        **kwargs,
    )

    # The output of MLA layers is still a latent per head, which needs to be expanded to the original head dim
    if value_weight is not None:
        attn_output = per_head_matmul(attn_output, value_weight.transpose(1, 2))
    # If we padded the value, crop the output to the original head dim
    elif pad_value:
        attn_output = attn_output[..., :v_head_dim]

    return attn_output, None
