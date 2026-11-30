import torch

from ..distributed.utils import is_dtensor
from ..modeling_flash_attention_utils import _flash_attention_forward, flash_attn_supports_top_left_mask
from ..utils import logging
from ..utils.generic import is_flash_attention_requested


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


def flash_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    sliding_window: int | None = None,
    softcap: float | None = None,
    is_causal: bool | None = None,
    s_aux: torch.Tensor | None = None,  # alias: learnable attention sink
    kv_latent_weight: torch.Tensor | None = None,  # passed only when using latents (MLA)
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

    # MLA layers attending to their latents pass the rotated key as the key, the KV latent as the value and the weight
    # needed to expand the latents `kv_latent_weight` (see `flash_attn_can_use_latents` and `deepseek_v2` for details)
    qv = None
    if kv_latent_weight is not None:
        # Tensor parallelism shards `kv_b_proj` by heads, like the query: the local rows hold this rank's heads
        kv_weight = kv_latent_weight.to_local() if is_dtensor(kv_latent_weight) else kv_latent_weight
        qk_nope_head_dim = query.shape[-1] - key.shape[-1]
        kv_weight = kv_weight.view(query.shape[2], -1, value.shape[-1])  # [heads, qk_nope + v head dims, kv_lora_rank]
        # Split the weight and the query in RoPE and non-RoPE parts
        key_weight, value_weight = kv_weight[:, :qk_nope_head_dim], kv_weight[:, qk_nope_head_dim:]
        query_nope, query = query[..., :qk_nope_head_dim], query[..., qk_nope_head_dim:]
        qv = torch.einsum("bshn,hnr->bshr", query_nope, key_weight)

    # FA2 and FA3 (outside a few shapes) require the query and value to share a head dim, so pad `value` up to the query
    # head dim. FA4 takes these shapes as they are.
    head_dim, v_head_dim = query.shape[-1], value.shape[-1]
    pad_value = qv is None and head_dim > v_head_dim and not is_flash_attention_requested(module.config, version=4)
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
        attn_implementation=module.config._attn_implementation,  # type: ignore <- the config is cached on the module
        layer_idx=module.layer_idx if hasattr(module, "layer_idx") else None,
        s_aux=(s_aux.to(query.dtype) if s_aux is not None else None),  # FA only accepts half precision
        qv=qv,
        **kwargs,
    )

    # The output of MLA layers is still a latent per head, which needs to be expanded to the original head dim
    if qv is not None:
        attn_output = torch.einsum("bshr,hvr->bshv", attn_output, value_weight)
    # If we padded the value, crop the output to the original head dim
    elif pad_value:
        attn_output = attn_output[..., :v_head_dim]

    return attn_output, None
