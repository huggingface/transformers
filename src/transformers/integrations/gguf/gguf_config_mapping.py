# Copyright 2026 The HuggingFace Team. All rights reserved.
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
"""Rebuilding a model config from a GGUF file's metadata.

A GGUF repo ships no `config.json`: the metadata is the config, under llama.cpp's key names. One
function per architecture turns those into a transformers config dict, so a file loads on its own.

Everything the file states about the model's shape is set even where it matches the config class's
default, since those defaults are one checkpoint's values and would silently apply to another.
"""


def _qwen35_config(metadata: dict, tensor_names: tuple[str, ...], prefix: str = "qwen35") -> dict:
    """Qwen3.5: hybrid GatedDeltaNet + full attention, with an mrope and an MTP block."""
    key = lambda name: metadata[f"{prefix}.{name}"]  # noqa: E731
    head_dim = key("attention.key_length")
    value_heads = key("ssm.time_step_rank")
    mtp_layers = metadata.get(f"{prefix}.nextn_predict_layers", 0)

    config = {
        "model_type": "qwen3_5_text",
        # Nothing in the file states this, but callers that pick a class from `config.architectures`
        # would otherwise need a GGUF special case.
        "architectures": ["Qwen3_5ForCausalLM"],
        "max_position_embeddings": key("context_length"),
        "hidden_size": key("embedding_length"),
        "num_attention_heads": key("attention.head_count"),
        "num_key_value_heads": key("attention.head_count_kv"),
        "head_dim": head_dim,
        "rms_norm_eps": key("attention.layer_norm_rms_epsilon"),
        "full_attention_interval": key("full_attention_interval"),
        "linear_conv_kernel_dim": key("ssm.conv_kernel"),
        "linear_key_head_dim": key("ssm.state_size"),
        "linear_num_key_heads": key("ssm.group_count"),
        "linear_num_value_heads": value_heads,
        # the file counts the multi-token-prediction block as a layer; the decoder stack does not
        "num_hidden_layers": key("block_count") - mtp_layers,
        # the value dimension is stated whole, where transformers wants it per head
        "linear_value_head_dim": key("ssm.inner_size") // value_heads,
        "rope_parameters": {
            "rope_theta": key("rope.freq_base"),
            # one section per axis, padded to four; transformers keeps the ones it uses
            "mrope_section": [section for section in key("rope.dimension_sections") if section],
            "mrope_interleaved": True,
            # a rotary width in dimensions, where transformers takes a fraction of the head
            "partial_rotary_factor": key("rope.dimension_count") / head_dim,
        },
        # `read_gguf_metadata` leaves the vocabulary as its length
        "vocab_size": metadata["tokenizer.ggml.tokens"],
        # llama.cpp writes the output projection only when it is not the embedding matrix
        "tie_word_embeddings": "output.weight" not in tensor_names,
        # absent ids stay `None`, as they are on a config by default
        "eos_token_id": metadata.get("tokenizer.ggml.eos_token_id"),
        "bos_token_id": metadata.get("tokenizer.ggml.bos_token_id"),
        "pad_token_id": metadata.get("tokenizer.ggml.padding_token_id"),
    }
    # An all-expert file has no dense FFN to describe, so llama.cpp omits its width.
    if (feed_forward := metadata.get(f"{prefix}.feed_forward_length")) is not None:
        config["intermediate_size"] = feed_forward
    return config


def _qwen35moe_config(metadata: dict, tensor_names: tuple[str, ...]) -> dict:
    config = _qwen35_config(metadata, tensor_names, prefix="qwen35moe")
    key = lambda name: metadata[f"qwen35moe.{name}"]  # noqa: E731
    return config | {
        "model_type": "qwen3_5_moe_text",
        "architectures": ["Qwen3_5MoeForCausalLM"],
        "moe_intermediate_size": key("expert_feed_forward_length"),
        "shared_expert_intermediate_size": key("expert_shared_feed_forward_length"),
        "num_experts": key("expert_count"),
        "num_experts_per_tok": key("expert_used_count"),
    }


def _lfm2_config(metadata: dict, tensor_names: tuple[str, ...]) -> dict:
    """LFM2: short convolutions, with full attention on some layers."""
    key = lambda name: metadata[f"lfm2.{name}"]  # noqa: E731
    # one count per layer, zero on the convolution ones: the file says which layer is which this way
    kv_heads_per_layer = key("attention.head_count_kv")

    return {
        "model_type": "lfm2",
        "architectures": ["Lfm2ForCausalLM"],
        "max_position_embeddings": key("context_length"),
        "hidden_size": key("embedding_length"),
        "intermediate_size": key("feed_forward_length"),
        # the width above is the final one, which the config would otherwise rescale
        "block_auto_adjust_ff_dim": False,
        "num_hidden_layers": key("block_count"),
        "num_attention_heads": key("attention.head_count"),
        "num_key_value_heads": max(kv_heads_per_layer),
        "layer_types": ["full_attention" if heads else "conv" for heads in kv_heads_per_layer],
        "norm_eps": key("attention.layer_norm_rms_epsilon"),
        "conv_L_cache": key("shortconv.l_cache"),
        "conv_bias": any(name.startswith("blk.") and name.endswith("shortconv.in_proj.bias") for name in tensor_names),
        "rope_parameters": {"rope_type": "default", "rope_theta": key("rope.freq_base")},
        # `read_gguf_metadata` leaves the vocabulary as its length
        "vocab_size": metadata["tokenizer.ggml.tokens"],
        # llama.cpp writes the output projection only when it is not the embedding matrix
        "tie_word_embeddings": "output.weight" not in tensor_names,
        # absent ids stay `None`, as they are on a config by default
        "eos_token_id": metadata.get("tokenizer.ggml.eos_token_id"),
        "bos_token_id": metadata.get("tokenizer.ggml.bos_token_id"),
        "pad_token_id": metadata.get("tokenizer.ggml.padding_token_id"),
    }


def _qwen2_config(metadata: dict, tensor_names: tuple[str, ...]) -> dict:
    """Qwen2: dense decoder with attention Q/K/V biases and optional sliding window."""
    key = lambda name: metadata[f"qwen2.{name}"]  # noqa: E731
    num_attention_heads = key("attention.head_count")
    config = {
        "model_type": "qwen2",
        "architectures": ["Qwen2ForCausalLM"],
        "max_position_embeddings": key("context_length"),
        "hidden_size": key("embedding_length"),
        "intermediate_size": key("feed_forward_length"),
        "num_hidden_layers": key("block_count"),
        "num_attention_heads": num_attention_heads,
        "num_key_value_heads": metadata.get("qwen2.attention.head_count_kv", num_attention_heads),
        "rms_norm_eps": key("attention.layer_norm_rms_epsilon"),
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": metadata.get("qwen2.rope.freq_base", 10000.0),
        },
        # `read_gguf_metadata` leaves the vocabulary as its length
        "vocab_size": metadata["tokenizer.ggml.tokens"],
        # llama.cpp writes the output projection only when it is not the embedding matrix
        "tie_word_embeddings": "output.weight" not in tensor_names,
        # absent ids stay `None`, as they are on a config by default
        "eos_token_id": metadata.get("tokenizer.ggml.eos_token_id"),
        "bos_token_id": metadata.get("tokenizer.ggml.bos_token_id"),
        "pad_token_id": metadata.get("tokenizer.ggml.padding_token_id"),
    }
    if (sliding_window := metadata.get("qwen2.attention.sliding_window")) is not None:
        config["use_sliding_window"] = True
        config["sliding_window"] = sliding_window
    return config


def _qwen3_config(metadata: dict, tensor_names: tuple[str, ...]) -> dict:
    """Qwen3: full rotary, per-head q/k norms, no hybrid layers."""
    key = lambda name: metadata[f"qwen3.{name}"]  # noqa: E731
    return {
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "max_position_embeddings": key("context_length"),
        "hidden_size": key("embedding_length"),
        "num_attention_heads": key("attention.head_count"),
        "num_key_value_heads": key("attention.head_count_kv"),
        "head_dim": key("attention.key_length"),
        "intermediate_size": key("feed_forward_length"),
        "num_hidden_layers": key("block_count"),
        "rms_norm_eps": key("attention.layer_norm_rms_epsilon"),
        "rope_parameters": {"rope_type": "default", "rope_theta": key("rope.freq_base")},
        "vocab_size": metadata["tokenizer.ggml.tokens"],
        "tie_word_embeddings": "output.weight" not in tensor_names,
        "eos_token_id": metadata.get("tokenizer.ggml.eos_token_id"),
        "bos_token_id": metadata.get("tokenizer.ggml.bos_token_id"),
        "pad_token_id": metadata.get("tokenizer.ggml.padding_token_id"),
    }


def _gemma2_config(metadata: dict, tensor_names: tuple[str, ...]) -> dict:
    """Gemma 2: alternating sliding/full attention, logit softcapping, and per-size query scaling."""
    key = lambda name: metadata[f"gemma2.{name}"]  # noqa: E731
    hidden_size = key("embedding_length")
    num_hidden_layers = key("block_count")
    num_attention_heads = key("attention.head_count")
    head_dim = key("attention.key_length")
    config = {
        "model_type": "gemma2",
        "architectures": ["Gemma2ForCausalLM"],
        "max_position_embeddings": key("context_length"),
        "hidden_size": hidden_size,
        "intermediate_size": key("feed_forward_length"),
        "num_hidden_layers": num_hidden_layers,
        "num_attention_heads": num_attention_heads,
        "num_key_value_heads": metadata.get("gemma2.attention.head_count_kv", num_attention_heads),
        "head_dim": head_dim,
        "rms_norm_eps": key("attention.layer_norm_rms_epsilon"),
        # Gemma 2 27B (46 layers) scales queries by `hidden_size // num_attention_heads` (144) instead of `head_dim` (128).
        # llama.cpp omits `query_pre_attn_scalar` from GGUF metadata and applies the same 46-layer check in `gemma2.cpp`.
        "query_pre_attn_scalar": hidden_size // num_attention_heads if num_hidden_layers == 46 else head_dim,
        "sliding_window": metadata.get("gemma2.attention.sliding_window", 4096),
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": metadata.get("gemma2.rope.freq_base", 10000.0),
        },
        # `read_gguf_metadata` leaves the vocabulary as its length
        "vocab_size": metadata["tokenizer.ggml.tokens"],
        # llama.cpp writes the output projection only when it is not the embedding matrix
        "tie_word_embeddings": "output.weight" not in tensor_names,
    }
    # Preserve Gemma2Config's non-None token id defaults (bos=2, eos=1, pad=0) when omitted by the file.
    for config_key, meta_key in (
        ("eos_token_id", "tokenizer.ggml.eos_token_id"),
        ("bos_token_id", "tokenizer.ggml.bos_token_id"),
        ("pad_token_id", "tokenizer.ggml.padding_token_id"),
    ):
        if (token_id := metadata.get(meta_key)) is not None:
            config[config_key] = token_id
    if (attn_softcap := metadata.get("gemma2.attn_logit_softcapping")) is not None:
        config["attn_logit_softcapping"] = attn_softcap or None
    if (final_softcap := metadata.get("gemma2.final_logit_softcapping")) is not None:
        config["final_logit_softcapping"] = final_softcap or None
    return config


GGUF_CONFIG_ARCHS = {
    "qwen2": _qwen2_config,
    "qwen3": _qwen3_config,
    "qwen35": _qwen35_config,
    "qwen35moe": _qwen35moe_config,
    "lfm2": _lfm2_config,
    "gemma2": _gemma2_config,
}


def get_gguf_config(metadata: dict, tensor_names: tuple[str, ...]) -> dict:
    """The transformers config dict for a file with this metadata and these tensors.

    Raises for an architecture with no entry above; callers with a fallback check `GGUF_CONFIG_ARCHS`.
    """
    architecture = metadata["general.architecture"]
    if architecture not in GGUF_CONFIG_ARCHS:
        raise ValueError(
            f"Cannot rebuild a config from a GGUF file of architecture {architecture!r}. "
            f"Supported: {sorted(GGUF_CONFIG_ARCHS)}."
        )
    return GGUF_CONFIG_ARCHS[architecture](metadata, tensor_names)
