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


JETLONG_SUPPORTED_MODEL_TYPES = frozenset(
    {
        "codegen",
        "cohere",
        "deepseek_v2",
        "deepseek_v3",
        "diffllama",
        "ernie4_5",
        "ernie4_5_moe",
        "exaone",
        "falcon",
        "flex_olmo",
        "gemma",
        "gemma2",
        "gemma3_text",
        "gemma3n_text",
        "gemma4_text",
        "glm",
        "glm4",
        "glm4_moe",
        "glm4_moe_lite",
        "gpt_neox",
        "gpt_oss",
        "gptj",
        "granite",
        "granitemoe",
        "hunyuan_v1_dense",
        "hunyuan_v1_moe",
        "internlm3",
        "iquestcoder",
        "jina_embeddings_v3",
        "llama",
        "llama4_text",
        "minimax_m2",
        "ministral",
        "ministral3",
        "mistral",
        "mistral4",
        "mixtral",
        "modernbert",
        "nomic_bert",
        "olmo",
        "olmo2",
        "olmo3",
        "olmoe",
        "phi",
        "phi3",
        "qwen2",
        "qwen2_5_vl_text",
        "qwen2_moe",
        "qwen2_vl_text",
        "qwen3",
        "qwen3_5_moe_text",
        "qwen3_5_text",
        "qwen3_moe",
        "qwen3_next",
        "qwen3_vl_moe_text",
        "qwen3_vl_text",
        "seed_oss",
        "stablelm",
    }
)


def validate_context_extension(extension: dict | None) -> dict | None:
    """Validate and copy the serialized context-extension policy without importing torch."""
    if extension is None:
        return None
    if not isinstance(extension, dict) or extension.get("type") != "jetlong":
        raise ValueError('`context_extension` must be a dictionary with `type="jetlong"`.')
    unexpected = extension.keys() - {"type", "native_context_length", "local_window"}
    if unexpected:
        raise ValueError(f"Unknown Jet-Long context extension settings: {sorted(unexpected)}.")

    native_length = extension.get("native_context_length")
    if type(native_length) is not int or native_length < 2:
        raise ValueError("`native_context_length` must be an integer of at least 2.")
    local_window = extension.get("local_window", min(2048, native_length - 1))
    if type(local_window) is not int or not 0 <= local_window < native_length:
        raise ValueError("`local_window` must be an integer in [0, native_context_length).")

    return {"type": "jetlong", "native_context_length": native_length, "local_window": local_window}
