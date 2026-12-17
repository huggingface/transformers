# Copyright 2026 the HuggingFace Team. All rights reserved.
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
"""Convert the native Mistral5Nemochonk Nano checkpoint to Transformers format (configuration only).

The quantization config describes the target converted weights. Quantized expert
loading requires latent-size and custom activation support in the FP8 integration.
"""

import argparse
import json
from pathlib import Path

from huggingface_hub import hf_hub_download


ATTENTION_TYPES = {"M": "linear_attention", "*": "indexed_attention"}
MLP_TYPES = {"E": "sparse", "-": "dense"}


def convert_layer_types(original_config):
    """Group native mixer and FFN sublayers into Transformers decoder layers."""
    pattern = original_config["hybrid_layer_pattern"]
    if len(pattern) != original_config["n_layers"]:
        raise ValueError("n_layers does not match hybrid_layer_pattern")

    sharing = original_config["dsa"].get("sharing")
    if sharing is not None:
        sharing = sharing.split(",")
        expected = ["full" if symbol == "*" else "off" for symbol in pattern]
        if sharing != expected:
            raise ValueError("Expected an independent indexer on each DSA layer and no indexer elsewhere")

    layer_types, mlp_layer_types = [], []
    for symbol in pattern:
        if symbol in ATTENTION_TYPES:
            layer_types.append(ATTENTION_TYPES[symbol])
            mlp_layer_types.append("none")
        elif symbol in MLP_TYPES:
            if not mlp_layer_types or mlp_layer_types[-1] != "none":
                raise ValueError("FFN must immediately follow a mixer")
            mlp_layer_types[-1] = MLP_TYPES[symbol]
        else:
            raise ValueError(f"Unknown native sublayer: {symbol}")

    return layer_types, mlp_layer_types


def convert_quantization_config(original_config: dict):
    from transformers import FineGrainedFP8Config

    if not original_config.get("converted", {}).get("PackMxfp4RoutedExperts", False):
        raise ValueError("Expected packed MXFP4 routed experts")

    # The FP8/FP4 integration supports both formats with E8M0 scales.
    # GDP, latent projections, the entire indexer and vision stay in BF16.
    modules_to_not_convert = [
        "lm_head",
        "model.vision_tower",
        "model.multi_modal_projector",
        "in_proj_qkv",
        "in_proj_z",
        "in_proj_b",
        "in_proj_a",
        "out_proj",
        "fc1_latent_proj",
        "fc2_latent_proj",
        r".*\.indexer",
    ]
    quantization = original_config.get("quantization")
    if quantization is None:
        raise ValueError("Quantized config conversion currently supports NemoChonk Nano only")

    # Nano: BF16 weights + supplied FP32 qscale_weight are converted to MXFP8,
    # except for the indexer, whose stored BF16 weights are retained.
    if not (
        quantization["qformat_weight"] == quantization["qformat_act"] == "fp8_e4m3"
        and quantization["qscheme_weight"] == quantization["qscheme_act"] == "BLOCK"
        and quantization["qdynamic_act"]
        and quantization["use_ue8m0_for_qscales"]
        and quantization["quantize_attn_projections"]
    ):
        raise ValueError("Expected dynamic MXFP8 quantization")
    weight_block_size = (quantization["block_size_out"], quantization["block_size_in"])

    return FineGrainedFP8Config(
        activation_scheme="dynamic",
        weight_block_size=weight_block_size,
        scale_fmt="ue8m0",
        expert_dtype="fp4",
        modules_to_not_convert=modules_to_not_convert,
    )


def convert_config(original_config: dict):
    from transformers import Mistral5NemochonkConfig, Mistral5NemochonkTextConfig, PixtralVisionConfig

    dsa = original_config["dsa"]
    moe = original_config["moe"]
    gdp = original_config["gdp"]
    wide = original_config["residual"]["wide_residual"]
    vision = original_config["vision_encoder"]
    layer_types, mlp_layer_types = convert_layer_types(original_config)

    if not (original_config["nope"] == "nope" and dsa["rope_head_dim"] == 0 and dsa["match_nope"]):
        raise ValueError("Expected NoPE text attention and indexer")
    if not (
        moe["renorm_strategy"] == "NORMALIZED_SIGMOID"
        and moe["use_load_balancing_bias"]
        and moe["num_expert_groups"] == moe["num_expert_groups_per_tok"] == 1
        and moe["expert_latent_rms_norm"]
        and moe["shortcut_moe_pos1"]
    ):
        raise ValueError("Expected normalized sigmoid latent shortcut MoE")
    if not (gdp["output_gate"] == "mamba2" and gdp["decay"]["activation"] == "softplus"):
        raise ValueError("Expected Mamba2-style GDP output gate and softplus decay")
    if original_config["ffn_type"] != "squared_relu" or wide["wide_embedding"]:
        raise ValueError("Expected squared-ReLU FFNs and repeated token embeddings")
    if not original_config["unemb_logits_in_fp32"]:
        raise ValueError("Expected FP32 unembedding")
    if moe["router_bias_space"] not in ("score", "logit"):
        raise ValueError("Unsupported router bias space")

    text_config = Mistral5NemochonkTextConfig(
        vocab_size=original_config["vocab_size"],
        hidden_size=original_config["dim"],
        intermediate_size=original_config["hidden_dim"],
        num_attention_heads=original_config["n_heads"],
        num_key_value_heads=original_config["n_kv_heads"],
        head_dim=original_config["head_dim"],
        rms_norm_eps=original_config["norm_eps"],
        max_position_embeddings=original_config["max_position_embeddings"],
        tie_word_embeddings=original_config["tied_embeddings"],
        num_hidden_layers=len(layer_types),
        layer_types=layer_types,
        mlp_layer_types=mlp_layer_types,
        index_topk=dsa["topk"],
        index_n_heads=dsa["n_heads"],
        index_head_dim=dsa["head_dim"],
        indexer_norm_eps=dsa["norm_eps"],
        linear_num_key_heads=gdp["n_qk_heads"],
        linear_num_value_heads=gdp["n_v_heads"],
        linear_key_head_dim=gdp["qk_head_dim"],
        linear_value_head_dim=gdp["v_head_dim"],
        linear_conv_kernel_dim=gdp["conv_kernel_size"],
        linear_num_householder=gdp["num_householder"],
        linear_decay_lower_bound=gdp["decay"].get("lower_bound"),
        n_routed_experts=moe["num_experts"],
        n_shared_experts=moe["num_shared_experts"],
        num_experts_per_tok=moe["num_experts_per_tok"],
        moe_intermediate_size=moe["expert_hidden_dim"],
        moe_latent_size=moe["expert_latent_dim"],
        routed_scaling_factor=moe["routed_scale"],
        router_bias_space=moe["router_bias_space"],
        scoring_func="sigmoid",
        mlp_hidden_act="relu2_softcap",
        mlp_softcap=original_config["squared_relu_tanh_clamp_scale"],
        hc_mult=wide["num_residuals"],
        residual_in_fp32=original_config.get("residual_in_fp32", False),
    )

    vision_config = PixtralVisionConfig(
        hidden_size=vision["hidden_size"],
        intermediate_size=vision["intermediate_size"],
        num_hidden_layers=vision["num_hidden_layers"],
        num_attention_heads=vision["num_attention_heads"],
        num_channels=vision["num_channels"],
        image_size=vision["image_size"],
        patch_size=vision["patch_size"],
        hidden_act="gelu",
        rope_parameters={"rope_type": "axial", "rope_theta": vision["rope_theta"]},
    )

    return Mistral5NemochonkConfig(
        text_config=text_config,
        vision_config=vision_config,
        quantization_config=convert_quantization_config(original_config).to_dict(),
        architectures=["Mistral5NemochonkForConditionalGeneration"],
        image_token_index=vision["image_token_id"],
        spatial_merge_size=vision["spatial_merge_size"],
        multimodal_projector_bias=vision["adapter_bias"],
        projector_hidden_act="gelu_pytorch_tanh" if vision["projector_gelu_tanh_approximate"] else "gelu",
        vision_feature_layer=-1,
        tie_word_embeddings=original_config["tied_embeddings"],
    )


def convert_and_write_config(repo_id: str, output_dir: Path, revision: str = "main"):
    repo_id = repo_id.removeprefix("https://huggingface.co/").rstrip("/")
    params_path = hf_hub_download(repo_id=repo_id, filename="params.json", revision=revision)
    with open(params_path, encoding="utf-8") as f:
        original_config = json.load(f)
    config = convert_config(original_config)
    config.save_pretrained(output_dir)
    print(f"Configuration written to {output_dir}; quantized weights not converted yet.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo_id", help="Native Hugging Face model repository ID or URL")
    parser.add_argument("output_dir", type=Path, help="Directory to save the Transformers configuration")
    parser.add_argument("--revision", default="main", help="Hub branch, tag or commit hash")
    args = parser.parse_args()

    convert_and_write_config(args.repo_id, args.output_dir, args.revision)


if __name__ == "__main__":
    main()
