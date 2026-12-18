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
def _flash_need_head_padding(attn_implementation: str, head_dim: int, v_head_dim: int) -> bool:
    """Returns True if the flash version needs to pad the value head dim to the query head dim."""
    # Padding for the values head is never needed if it is already larger than the query head dim
    if head_dim <= v_head_dim:
        return False

    major = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 0

    # FA3 on Hopper accepts a smaller value head dim for some shapes, e.g. DeepSeek's (192, 128)
    if is_flash_attention_requested(requested_attention_implementation=attn_implementation, version=3):
        if major == 9:
            return not ((128 < head_dim <= 192 and 96 < v_head_dim <= 128) or head_dim <= 64)

    # FA4 supports most different head dims, but on Blackwell a query head dim of 256 or 512 still needs padding
    if is_flash_attention_requested(requested_attention_implementation=attn_implementation, version=4):
        if major in (10, 11):
            return head_dim in (256, 512)

    # Other versions, like FA2, require the same head dims
    return True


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
    pad_value = qv is None and _flash_need_head_padding(attn_implementation, head_dim, v_head_dim)
    # # In a compile region of continuous batching, the op below pads the values, after the cache update
    if pad_value: # and "cb_cache_ref" not in kwargs:
        value = torch.nn.functional.pad(value, [0, head_dim - v_head_dim])

    # In PEFT, usually we cast the layer norms in float32 for training stability reasons
    # therefore the input hidden states gets silently casted in float32. Hence, we need
    # cast them back in the correct dtype just to be sure everything works as expected.
    # This might slowdown training & inference so it is recommended to not cast the LayerNorms
    # in fp32. (usually our RMSNorm modules handle it correctly)
    target_dtype = get_target_dtype(query, module)

    # Instead of relying on the value set in the module directly, we use the is_causal passed in kwargs if it is presented
    is_causal = is_causal if is_causal is not None else module.is_causal

    # # In a compile region of continuous batching, the cache can only be used by an op, which updates the cache and
    # # computes the attention (see `compile_regions.py`)
    # if "cb_cache_ref" in kwargs:
    #     attn_output = torch.ops.transformers.cb_flash_attention(
    #         kwargs["cb_cache_ref"],
    #         kwargs["cb_layer_index"],
    #         query,
    #         key,
    #         value,
    #         qv,
    #         pad_value,
    #         not kwargs["cb_is_mla"],  # MLA layers update their latents before expanding them
    #         kwargs["cu_seq_lens_q"],
    #         kwargs["cu_seq_lens_k"],
    #         kwargs["max_length_q"],
    #         kwargs["max_length_k"],
    #         kwargs["read_index"],
    #         kwargs["write_index"],
    #         kwargs.get("block_table"),
    #         attn_implementation,
    #         is_causal,
    #         scaling,
    #         sliding_window,
    #         softcap,
    #         s_aux.to(query.dtype) if s_aux is not None else None,
    #     )
    # else:
    attn_output = _flash_attention_forward(
        query_states=query,
        key_states=key,
        value_states=value,
        attention_mask=attention_mask,
        query_length=seq_len,
        is_causal=is_causal,
        dropout=dropout,
        position_ids=kwargs.get("position_ids"),
        softmax_scale=scaling,
        sliding_window=sliding_window,
        use_top_left_mask=_use_top_left_mask,
        softcap=softcap,
        deterministic=kwargs.get("deterministic"),
        cu_seq_lens_q=kwargs.get("cu_seq_lens_q"),
        cu_seq_lens_k=kwargs.get("cu_seq_lens_k"),
        max_length_q=kwargs.get("max_length_q"),
        max_length_k=kwargs.get("max_length_k"),
        target_dtype=target_dtype,
        attn_implementation=attn_implementation,
        block_table=kwargs.get("block_table"),
        k_cache=kwargs.get("k_cache"),
        v_cache=kwargs.get("v_cache"),
        qv=qv,
        s_aux=(s_aux.to(query.dtype) if s_aux is not None else None),  # FA only accepts half precision
    )

    # The output of MLA layers is still a latent per head, which needs to be expanded to the original head dim
    if value_weight is not None:
        attn_output = per_head_matmul(attn_output, value_weight.transpose(1, 2))
    # If we padded the value, crop the output to the original head dim
    elif pad_value:
        attn_output = attn_output[..., :v_head_dim]

    return attn_output, None
