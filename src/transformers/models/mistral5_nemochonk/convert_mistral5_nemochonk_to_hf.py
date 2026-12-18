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
"""Convert the native Mistral5Nemochonk Nano checkpoint to Transformers format.

Converts the configuration and sharded weights in one invocation. MTP is omitted,
the indexer stays BF16, and packed MXFP4 experts are preserved without requantization.
Quantized expert loading requires latent-size and custom activation support in the
FP8 integration.
"""

import argparse
import json
import math
import shutil
import tempfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import torch
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file


REPO_ID = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
TEXT_PREFIX = "model.language_model."
DTYPES = {"BF16": torch.bfloat16, "F32": torch.float32, "U8": torch.uint8}
OUTPUT_DTYPES = {
    torch.bfloat16: "BF16",
    torch.float32: "F32",
    torch.int8: "I8",
    torch.float8_e4m3fn: "F8_E4M3",
    torch.float8_e8m0fnu: "F8_E8M0",
}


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
        dtype="bfloat16",
        quantization_config=convert_quantization_config(original_config).to_dict(),
        architectures=["Mistral5NemochonkForConditionalGeneration"],
        image_token_index=vision["image_token_id"],
        spatial_merge_size=vision["spatial_merge_size"],
        multimodal_projector_bias=vision["adapter_bias"],
        projector_hidden_act="gelu_pytorch_tanh" if vision["projector_gelu_tanh_approximate"] else "gelu",
        vision_feature_layer=-1,
        tie_word_embeddings=original_config["tied_embeddings"],
    )


def inspect_checkpoint(repo_id, revision="main", index_file="consolidated.safetensors.index.json"):
    repo_id = repo_id.removeprefix("https://huggingface.co/").rstrip("/")
    api = HfApi()
    # Pin all requests to the same commit, even if the source branch changes.
    repo = api.model_info(repo_id, revision=revision, files_metadata=True)
    revision = repo.sha
    files = {file.rfilename: file for file in repo.siblings}
    index_path = hf_hub_download(repo_id, index_file, revision=revision)
    params_path = hf_hub_download(repo_id, "params.json", revision=revision)
    index = json.loads(Path(index_path).read_text(encoding="utf-8"))
    params = json.loads(Path(params_path).read_text(encoding="utf-8"))
    weight_map = {name: str(PurePosixPath(index_file).parent / shard) for name, shard in index["weight_map"].items()}
    shards = sorted(set(weight_map.values()))
    tensors = []
    shard_info = []
    locations = defaultdict(list)
    for i, shard in enumerate(shards, 1):
        print(f"[{i}/{len(shards)}] Reading header: {shard}", flush=True)
        metadata = api.parse_safetensors_file_metadata(repo_id, shard, revision=revision)
        shard_info.append({"file": shard, "size_bytes": files[shard].size, "metadata": metadata.metadata})
        for name, info in metadata.tensors.items():
            start, end = info.data_offsets
            tensors.append(
                {
                    "name": name,
                    "shape": list(info.shape),
                    "dtype": info.dtype,
                    "file": shard,
                    "data_offsets": [start, end],
                    "nbytes": end - start,
                }
            )
            locations[name].append(shard)

    tensors.sort(key=lambda t: (t["name"], t["file"]))
    return {
        "repo_id": repo_id,
        "revision": revision,
        "index_file": index_file,
        "index_metadata": index.get("metadata", {}),
        "shards": shard_info,
        "tensor_count": len(tensors),
        "unique_tensor_count": len(locations),
        "dtype_counts": dict(Counter(t["dtype"] for t in tensors)),
        "tensor_bytes": sum(t["nbytes"] for t in tensors),
        "duplicate_keys": {name: paths for name, paths in locations.items() if len(paths) > 1},
        "index_mismatches": {
            "missing_from_expected_shard": {
                name: shard for name, shard in weight_map.items() if shard not in locations.get(name, [])
            },
            "unindexed_keys": sorted(set(locations) - set(weight_map)),
        },
        "params": params,
        "tensors": tensors,
    }


@dataclass(frozen=True)
class Conversion:
    sources: tuple[str, ...]
    targets: tuple[str, ...]
    shapes: tuple[tuple[int, ...], ...]
    dtypes: tuple[torch.dtype, ...]
    operation: str = "copy"

    @property
    def nbytes(self):
        return sum(math.prod(shape) * dtype.itemsize for shape, dtype in zip(self.shapes, self.dtypes))


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_plan(config, layout):
    """Resolve every source and target key before downloading weights."""
    if layout["repo_id"] != REPO_ID:
        raise ValueError("This converter supports Nano only")
    if layout["duplicate_keys"] or any(layout["index_mismatches"].values()):
        raise ValueError("Invalid source metadata report")
    if config["model_type"] != "mistral5_nemochonk":
        raise ValueError("Expected a Mistral5Nemochonk config")
    quant = config["quantization_config"]
    expected_quant = {
        "quant_method": "fp8",
        "expert_dtype": "fp4",
        "scale_fmt": "ue8m0",
        "weight_block_size": [1, 32],
        "activation_scheme": "dynamic",
        "dequantize": False,
    }
    if any(quant.get(key) != value for key, value in expected_quant.items()):
        raise ValueError("Config must describe MXFP8 linears and MXFP4 experts")
    if r".*\.indexer" not in quant["modules_to_not_convert"]:
        raise ValueError("Expected the BF16 indexer exclusion")

    params = layout["params"]
    text = config["text_config"]
    vision = config["vision_config"]
    for key, expected in {
        "hidden_size": params["dim"],
        "vocab_size": params["vocab_size"],
        "intermediate_size": params["hidden_dim"],
        "num_attention_heads": params["n_heads"],
        "num_key_value_heads": params["n_kv_heads"],
        "head_dim": params["head_dim"],
        "moe_intermediate_size": params["moe"]["expert_hidden_dim"],
        "moe_latent_size": params["moe"]["expert_latent_dim"],
        "n_routed_experts": params["moe"]["num_experts"],
        "linear_num_key_heads": params["gdp"]["n_qk_heads"],
        "linear_num_value_heads": params["gdp"]["n_v_heads"],
        "linear_key_head_dim": params["gdp"]["qk_head_dim"],
        "linear_value_head_dim": params["gdp"]["v_head_dim"],
        "linear_num_householder": params["gdp"]["num_householder"],
        "linear_conv_kernel_dim": params["gdp"]["conv_kernel_size"],
    }.items():
        if text[key] != expected:
            raise ValueError(f"Config mismatch: {key}: {text[key]} != {expected}")
    if not params["converted"]["PackMxfp4RoutedExperts"]:
        raise ValueError("Expected packed MXFP4 experts")
    if len(params["hybrid_layer_pattern"]) != params["n_layers"]:
        raise ValueError("Native layer pattern length mismatch")

    metadata = {t["name"]: t for t in layout["tensors"]}
    if len(metadata) != layout["tensor_count"]:
        raise ValueError("Duplicate or missing tensor metadata")
    plan, consumed, targets = [], set(), set()

    def add(sources, target, operation="copy", *, shape=None, dtype=None):
        sources = (sources,) if isinstance(sources, str) else tuple(sources)
        records = [metadata[key] for key in sources]
        if consumed.intersection(sources):
            raise ValueError(f"Source used twice: {sources[0]}")
        src_shapes = [tuple(record["shape"]) for record in records]
        src_dtypes = [DTYPES[record["dtype"]] for record in records]
        output_shape = src_shapes[0]
        output_dtype = src_dtypes[0]
        names = (target,)
        if operation in ("concat", "conv"):
            if any(s[1:] != src_shapes[0][1:] for s in src_shapes) or len(set(src_dtypes)) != 1:
                raise ValueError(f"Incompatible concatenation: {target}")
            output_shape = (sum(s[0] for s in src_shapes), *src_shapes[0][1:])
            if operation == "conv":
                output_shape = (output_shape[0], 1, output_shape[1])
        elif operation in ("fp4", "fp4_scale"):
            if len(set(src_shapes)) != 1 or set(src_dtypes) != {torch.uint8}:
                raise ValueError(f"Invalid packed expert tensors: {target}")
            output_shape = (len(sources), *output_shape)
            output_dtype = torch.int8 if operation == "fp4" else torch.float8_e8m0fnu
        elif operation == "fp8":
            if src_dtypes != [torch.bfloat16, torch.float32] or len(output_shape) != 2:
                raise ValueError(f"Invalid MXFP8 source pair: {target}")
            if output_shape[1] % 32 or src_shapes[1] != (output_shape[0], output_shape[1] // 32):
                raise ValueError(f"Invalid MXFP8 scale shape: {target}")
            names = (target, target.removesuffix(".weight") + ".weight_scale_inv")
            output_dtype = torch.float8_e4m3fn
        elif operation in ("read", "write", "retention", "float"):
            output_dtype = torch.float32
        if shape is not None and tuple(shape) != output_shape:
            raise ValueError(f"{target}: {output_shape} != {tuple(shape)}")
        if dtype is not None and dtype != output_dtype:
            raise ValueError(f"{target}: {output_dtype} != {dtype}")
        shapes, dtypes = (output_shape,), (output_dtype,)
        if operation == "fp8":
            shapes += (src_shapes[1],)
            dtypes += (torch.float8_e8m0fnu,)
        if targets.intersection(names):
            raise ValueError(f"Duplicate target: {target}")
        plan.append(Conversion(sources, names, shapes, dtypes, operation))
        consumed.update(sources)
        targets.update(names)

    def linear(source, target, out_features, in_features, quantized=False):
        sources = (source + ".weight", source + ".qscale_weight") if quantized else source + ".weight"
        add(
            sources,
            target + ".weight",
            "fp8" if quantized else "copy",
            shape=(out_features, in_features),
            dtype=torch.float8_e4m3fn if quantized else torch.bfloat16,
        )

    def connection(source, target):
        for suffix, name, op in (
            ("reader.read_logit", "hc_pre", "read"),
            ("writer.write_logit", "hc_post", "write"),
            ("writer.discount.retention_logit", "hc_res", "retention"),
        ):
            add(f"{source}.{suffix}", f"{target}.{name}", op, shape=(text["hc_mult"],))

    h = text["hidden_size"]
    i = text["intermediate_size"]
    v = text["vocab_size"]
    n = text["n_routed_experts"]
    latent = text["moe_latent_size"]
    expert_i = text["moe_intermediate_size"]
    qdim = text["linear_num_key_heads"] * text["linear_key_head_dim"]
    vdim = text["linear_num_value_heads"] * text["linear_value_head_dim"]
    hh = text["linear_num_householder"]
    conv = text["linear_conv_kernel_dim"]
    conv_dim = qdim + hh * (qdim + vdim)
    qattn = text["num_attention_heads"] * text["head_dim"]
    kvattn = text["num_key_value_heads"] * text["head_dim"]
    index_h = text["index_n_heads"]
    index_d = text["index_head_dim"]
    add("tok_embeddings.weight", TEXT_PREFIX + "embed_tokens.weight", shape=(v, h), dtype=torch.bfloat16)
    add("norm.weight", TEXT_PREFIX + "norm.weight", shape=(h,))
    add("wide_residual_readout.read_logit", TEXT_PREFIX + "hc_head.hc_pre", "read", shape=(text["hc_mult"],))
    add("output.weight", "lm_head.weight", "float", shape=(v, h))

    pattern = params["hybrid_layer_pattern"]
    layer_types, mlp_types = [], []
    for native_idx, symbol in enumerate(pattern):
        if symbol in "E-":
            if native_idx == 0 or pattern[native_idx - 1] not in "M*":
                raise ValueError("FFN must follow a mixer")
            continue
        if symbol not in "M*":
            raise ValueError(f"Unknown native layer type {symbol!r}")
        idx = len(layer_types)
        next_symbol = pattern[native_idx + 1 : native_idx + 2]
        mlp_type = {"E": "sparse", "-": "dense"}.get(next_symbol, "none")
        layer_types.append("linear_attention" if symbol == "M" else "indexed_attention")
        mlp_types.append(mlp_type)
        src = f"layers.{native_idx}"
        dst = f"{TEXT_PREFIX}layers.{idx}"
        attn = dst + ".self_attn"
        native_attn = src + ".attention"
        add(src + ".attention_norm.weight", dst + ".input_layernorm.weight", shape=(h,))
        connection(src + ".attention_connection", dst + ".attn_hc")
        if symbol == "M":
            # Native Q/K/V rows already have [head, Householder, head_dim] order.
            add(
                [f"{native_attn}.w{x}.weight" for x in "qkv"],
                attn + ".in_proj_qkv.weight",
                "concat",
                shape=(conv_dim, h),
                dtype=torch.bfloat16,
            )
            add(
                [f"{native_attn}.{x}_conv1d.weight" for x in "qkv"],
                attn + ".conv1d.weight",
                "conv",
                shape=(conv_dim, 1, conv),
                dtype=torch.bfloat16,
            )
            for old, new, out_f, in_f in (
                ("wo_gate", "in_proj_z", vdim, h),
                ("w_beta", "in_proj_b", text["linear_num_value_heads"] * hh, h),
                ("w_decay", "in_proj_a", text["linear_num_value_heads"], h),
                ("wo", "out_proj", h, vdim),
            ):
                linear(f"{native_attn}.{old}", f"{attn}.{new}", out_f, in_f)
            for name in ("A_log", "dt_bias"):
                add(f"{native_attn}.decay.{name}", f"{attn}.{name}", "float", shape=(text["linear_num_value_heads"],))
            add(native_attn + ".o_norm.weight", attn + ".norm.weight", shape=(vdim,))
        else:
            for x, out_f, in_f in (("q", qattn, h), ("k", kvattn, h), ("v", kvattn, h), ("o", h, qattn)):
                linear(f"{native_attn}.w{x}", f"{attn}.{x}_proj", out_f, in_f, quantized=True)
            # Text attention is NoPE; do not apply a rotary permutation.
            source = native_attn + ".indexer"
            target = attn + ".indexer"
            linear(source + ".wq_b", target + ".wq_b", index_h * index_d, h)
            linear(source + ".wk", target + ".wk", index_d, h)
            linear(source + ".weights_proj", target + ".selector.weights_proj", index_h, h)
            for old, new, dim in (("q_input_norm", "q_norm", h), ("k_norm", "k_norm", index_d)):
                for name in ("weight", "bias"):
                    add(f"{source}.{old}.{name}", f"{target}.{new}.{name}", shape=(dim,))
            consumed.add(source + ".wq_b.qscale_weight")  # intentionally retain native BF16 query weights

        if mlp_type == "none":
            continue
        # Native dense FFNs use the next sublayer index. Shortcut MoEs use the mixer index.
        ffn = f"layers.{native_idx + 1}" if mlp_type == "dense" else src
        mlp = dst + ".mlp"
        add(ffn + ".ffn_norm.weight", dst + ".post_attention_layernorm.weight", shape=(h,))
        connection(ffn + ".ffn_connection", dst + ".ffn_hc")
        if mlp_type == "dense":
            linear(ffn + ".ffn.ffn.w1", mlp + ".up_proj", i, h, quantized=True)
            linear(ffn + ".ffn.ffn.w2", mlp + ".down_proj", h, i, quantized=True)
        else:
            add(ffn + ".gate.weight", mlp + ".gate.weight", "float", shape=(n, h))
            add(ffn + ".router_biases", mlp + ".gate.e_score_correction_bias", "float", shape=(n,))
            add(ffn + ".shortcut_moe_reader.read_logit", mlp + ".hc.hc_pre", "read", shape=(text["hc_mult"],))
            add(ffn + ".shortcut_moe_pre_norm.weight", mlp + ".norm.weight", shape=(h,))
            linear(ffn + ".routed_expert_down_proj", mlp + ".fc1_latent_proj", latent, h)
            linear(ffn + ".routed_expert_up_proj", mlp + ".fc2_latent_proj", h, latent)
            add(ffn + ".routed_expert_norm.weight", mlp + ".latent_norm.weight", shape=(latent,))
            shared_i = text["n_shared_experts"] * expert_i
            linear(ffn + ".shared_experts.w1", mlp + ".shared_experts.up_proj", shared_i, h, quantized=True)
            linear(ffn + ".shared_experts.w2", mlp + ".shared_experts.down_proj", h, shared_i, quantized=True)
            for old, new, out_f, in_f in (("w1", "up_proj", expert_i, latent), ("w2", "down_proj", latent, expert_i)):
                prefix = f"{mlp}.experts.{new}"
                # Stack in numerical expert order, not lexicographic checkpoint order.
                add([f"{ffn}.experts.{e}.{old}.weight" for e in range(n)], prefix, "fp4", shape=(n, out_f, in_f // 2))
                add(
                    [f"{ffn}.experts.{e}.{old}.weight_scale" for e in range(n)],
                    prefix + "_scale_inv",
                    "fp4_scale",
                    shape=(n, out_f, in_f // 32),
                )

    if layer_types != text["layer_types"] or mlp_types != text["mlp_layer_types"]:
        raise ValueError("Converted config layer schedules do not match native checkpoint")
    if len(layer_types) != text["num_hidden_layers"]:
        raise ValueError("Decoder layer count mismatch")

    # Pixtral conversion follows the existing Mistral3 converter, including vision Q/K RoPE.
    tower = "model.vision_tower."
    projector = "model.multi_modal_projector."
    vh = vision["hidden_size"]
    vi = vision["intermediate_size"]
    add(
        "vision_encoder.patch_conv.weight",
        tower + "patch_conv.weight",
        shape=(vh, vision["num_channels"], vision["patch_size"], vision["patch_size"]),
    )
    add("vision_encoder.ln_pre.weight", tower + "ln_pre.weight", shape=(vh,))
    for idx in range(vision["num_hidden_layers"]):
        src = f"vision_encoder.transformer.layers.{idx}"
        dst = f"{tower}transformer.layers.{idx}"
        for name in ("attention_norm", "ffn_norm"):
            add(f"{src}.{name}.weight", f"{dst}.{name}.weight", shape=(vh,))
        for x in "qkvo":
            add(
                f"{src}.attention.w{x}.weight",
                f"{dst}.attention.{x}_proj.weight",
                "vision_rope" if x in "qk" else "copy",
                shape=(vh, vh),
            )
        for old, new, out_f, in_f in (
            ("w1", "gate_proj", vi, vh),
            ("w2", "down_proj", vh, vi),
            ("w3", "up_proj", vi, vh),
        ):
            linear(f"{src}.feed_forward.{old}", f"{dst}.feed_forward.{new}", out_f, in_f)
    add("pre_mm_projector_norm.weight", projector + "norm.weight", shape=(vh,))
    add(
        "patch_merger.merging_layer.weight",
        projector + "patch_merger.merging_layer.weight",
        shape=(vh, vh * config["spatial_merge_size"] ** 2),
    )
    linear("vision_language_adapter.w_in", projector + "linear_1", h, vh)
    linear("vision_language_adapter.w_out", projector + "linear_2", h, h)

    ignored = {name for name in metadata if name.startswith("mtp_")}
    unknown = set(metadata) - consumed - ignored
    if unknown or consumed - set(metadata) or consumed & ignored:
        raise ValueError(
            f"Unmapped or invalid source keys: {sorted(unknown | (consumed - set(metadata)) | (consumed & ignored))[:20]}"
        )
    print(
        f"Mapped {len(consumed):,} native tensors (including 8 discarded indexer scales); omitted {len(ignored):,} MTP tensors"
    )
    print(f"Target: {len(targets):,} tensors, {sum(x.nbytes for x in plan) / 1e9:.2f} GB")
    print("Operations:", dict(Counter(x.operation for x in plan)))
    return plan, metadata


def check_model(config_dir, plan):
    """Check logical shapes against the actual installed modeling code on meta."""
    from transformers import Mistral5NemochonkConfig, Mistral5NemochonkForConditionalGeneration
    from transformers.quantizers.quantizers_utils import should_convert_module

    config = Mistral5NemochonkConfig.from_pretrained(config_dir)
    with torch.device("meta"):
        model = Mistral5NemochonkForConditionalGeneration(config)
    expected = {key: tuple(value.shape) for key, value in model.state_dict().items()}
    logical = {}
    for item in plan:
        if item.operation == "fp4_scale":
            continue
        shape = item.shapes[0]
        if item.operation == "fp4":
            shape = (*shape[:-1], shape[-1] * 2)
        logical[item.targets[0]] = shape
    missing = expected.keys() - logical.keys()
    extra = logical.keys() - expected.keys()
    wrong = {k: (logical[k], expected[k]) for k in logical.keys() & expected.keys() if logical[k] != expected[k]}
    if missing or extra or wrong:
        raise ValueError(f"Model mismatch: missing={sorted(missing)}, extra={sorted(extra)}, shapes={wrong}")
    print(f"Meta model logical key/shape check passed: {len(logical)} tensors")
    quant = read_json(config_dir / "config.json")["quantization_config"]
    expected_linears = {
        name
        for name, module in model.named_modules()
        if type(module) is torch.nn.Linear and should_convert_module(name, quant["modules_to_not_convert"])
    }
    planned_linears = {item.targets[0].removesuffix(".weight") for item in plan if item.operation == "fp8"}
    expected_experts = {
        name
        for name, module in model.named_modules()
        if name.endswith(".experts") and should_convert_module(name, quant["modules_to_not_convert"])
    }
    planned_experts = {item.targets[0].rsplit(".", 1)[0] for item in plan if item.operation == "fp4"}
    if expected_linears != planned_linears or expected_experts != planned_experts:
        raise ValueError(
            f"Quantization scope mismatch: linears={sorted(expected_linears ^ planned_linears)}, "
            f"experts={sorted(expected_experts ^ planned_experts)}"
        )
    print(
        f"Quantization scope check passed: {len(planned_linears)} FP8 linears, {len(planned_experts)} FP4 expert modules"
    )


def quantize_mxfp8(weight, scale, device):
    # Match the native vLLM loader: supplied power-of-two scales, not recalibration.
    scale = scale.float().contiguous()
    bits = scale.view(torch.int32)
    exponents = (bits >> 23) & 255
    if not bool(((bits & 0x807FFFFF) == 0).all() and ((exponents >= 1) & (exponents <= 254)).all()):
        raise ValueError("MXFP8 scales must be positive normal powers of two")
    rows, cols = weight.shape
    weight = weight.to(device=device, dtype=torch.float32)
    scaled = weight.reshape(rows, cols // 32, 32) / scale.to(device).unsqueeze(-1)
    limit = torch.finfo(torch.float8_e4m3fn).max
    quantized = scaled.clamp(-limit, limit).reshape(rows, cols).to(torch.float8_e4m3fn).cpu()
    return quantized, exponents.to(torch.uint8).view(torch.float8_e8m0fnu)


def execute(item, read, params, device):
    op = item.operation
    if op in ("fp4", "fp4_scale"):
        # Avoid materializing all 512 separate experts plus a second stacked copy.
        packed = torch.empty(item.shapes[0], dtype=torch.uint8)
        for idx, key in enumerate(item.sources):
            packed[idx].copy_(read(key))
        return (packed.view(item.dtypes[0]),)
    values = [read(key) for key in item.sources]
    value = values[0]
    if op == "fp8":
        return quantize_mxfp8(value, values[1], device)
    if op in ("concat", "conv"):
        value = torch.cat(values, dim=0)
        if op == "conv":
            value = value.unsqueeze(1)
    elif op == "float":
        value = value.float()
    elif op == "read":
        value = value.float().sigmoid()
    elif op == "write":
        value = 2 * value.float().sigmoid()
    elif op == "retention":
        max_forget = params["residual"]["wide_residual"]["retention"]["max_forget"]
        value = 1 - max_forget * (-value.float()).sigmoid()
    elif op == "vision_rope":
        heads = params["vision_encoder"]["num_attention_heads"]
        value = value.reshape(heads, value.shape[0] // heads // 2, 2, value.shape[1]).transpose(1, 2).reshape_as(value)
    elif op != "copy":
        raise ValueError(f"Unknown operation: {op}")
    return (value.contiguous(),)


def group_shards(plan, limit):
    groups, current, size = [], [], 0
    for item in plan:
        if current and size + item.nbytes > limit:
            groups.append(current)
            current, size = [], 0
        current.append(item)
        size += item.nbytes
    if current:
        groups.append(current)
    return groups


@torch.no_grad()
def convert(config_dir, output_dir, layout_path, device, max_shard_size, dry_run=False, verify_model=False):
    config = read_json(config_dir / "config.json")
    layout = read_json(layout_path)
    plan, metadata = build_plan(config, layout)
    if verify_model:
        check_model(config_dir, plan)
    groups = group_shards(plan, max_shard_size)
    print(f"Output shards: {len(groups)}")
    if dry_run:
        return
    if output_dir.exists():
        raise FileExistsError(f"Output already exists: {output_dir}; choose a new directory or move it first")
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    # Validate that the exact source index still matches the inspected revision.
    index_path = hf_hub_download(repo_id=layout["repo_id"], filename=layout["index_file"], revision=layout["revision"])
    weight_map = read_json(index_path)["weight_map"]
    if weight_map != {name: item["file"] for name, item in metadata.items()}:
        raise ValueError("Hub index differs from the supplied layout")
    source_files = sorted({item["file"] for item in metadata.values()})
    print(f"Downloading {len(source_files)} native shards from {layout['revision']}", flush=True)
    source_dir = Path(
        snapshot_download(repo_id=layout["repo_id"], revision=layout["revision"], allow_patterns=source_files)
    )
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output_dir.parent).free < sum(x.nbytes for x in plan):
        raise OSError("Insufficient space for converted weights")
    output_map = {}
    with (
        tempfile.TemporaryDirectory(prefix=".nemochonk-conversion-", dir=output_dir.parent) as temp,
        ExitStack() as stack,
    ):
        staging = Path(temp) / "converted"
        staging.mkdir()
        handles = {
            name: stack.enter_context(safe_open(source_dir / name, framework="pt", device="cpu"))
            for name in source_files
        }

        def read(name):
            record = metadata[name]
            value = handles[record["file"]].get_tensor(name)
            if list(value.shape) != record["shape"] or value.dtype != DTYPES[record["dtype"]]:
                raise ValueError(f"Actual tensor differs from metadata: {name}")
            return value

        for idx, group in enumerate(groups, 1):
            filename = f"model-{idx:05d}-of-{len(groups):05d}.safetensors"
            print(f"Converting {filename} ({sum(x.nbytes for x in group) / 1e9:.2f} GB)", flush=True)
            state = {}
            for item in group:
                values = execute(item, read, layout["params"], device)
                for key, value, shape, dtype in zip(item.targets, values, item.shapes, item.dtypes, strict=True):
                    if tuple(value.shape) != shape or value.dtype != dtype:
                        raise ValueError(f"Output tensor mismatch: {key}")
                    state[key] = value.contiguous()
                    output_map[key] = filename
                del values
            save_file(state, staging / filename, metadata={"format": "pt"})
            del state
        expected_tensors = {
            name: (shape, dtype)
            for item in plan
            for name, shape, dtype in zip(item.targets, item.shapes, item.dtypes, strict=True)
        }
        if output_map.keys() != expected_tensors.keys():
            raise ValueError("Output index incomplete")
        # Verify saved header shapes/dtypes without materializing the checkpoint.
        for filename in sorted(set(output_map.values())):
            with safe_open(staging / filename, framework="pt", device="cpu") as handle:
                if set(handle.keys()) != {key for key, value in output_map.items() if value == filename}:
                    raise ValueError(f"Saved shard keys differ: {filename}")
                for key in handle.keys():
                    shape, dtype = expected_tensors[key]
                    view = handle.get_slice(key)
                    if tuple(view.get_shape()) != shape or view.get_dtype() != OUTPUT_DTYPES[dtype]:
                        raise ValueError(f"Saved tensor header differs: {key}")
        index = {
            "metadata": {"total_size": sum(x.nbytes for x in plan)},
            "weight_map": dict(sorted(output_map.items())),
        }
        (staging / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
        shutil.copyfile(config_dir / "config.json", staging / "config.json")
        staging.rename(output_dir)
    print(f"Converted checkpoint written to {output_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo_id", help="Native Hugging Face model repository ID or URL")
    parser.add_argument("config_dir", type=Path, help="Directory for config.json and the native layout report")
    parser.add_argument("--revision", help="Hub revision; defaults to the layout revision, or main for a new layout")
    parser.add_argument("--layout", type=Path, help="Existing layout report; auto-discovered or fetched if omitted")
    parser.add_argument("--output-dir", type=Path, help="Weights destination; defaults to config_dir/converted")
    parser.add_argument("--device", default="auto", help="Device for FP8 conversion only; auto, cpu or cuda:N")
    parser.add_argument("--max-shard-size-gb", type=float, default=4.0)
    parser.add_argument("--cpu-threads", type=int, default=4, help="Threads for CPU expert stacking and serialization")
    parser.add_argument(
        "--dry-run", action="store_true", help="Convert config and validate plan without downloading weights"
    )
    parser.add_argument(
        "--check-model", action="store_true", help="Check logical target shapes against the installed model on meta"
    )
    parser.add_argument("--config-only", action="store_true", help="Convert only the configuration")
    args = parser.parse_args()
    if args.max_shard_size_gb <= 0 or args.cpu_threads <= 0:
        parser.error("Shard size and CPU thread count must be positive")
    repo_id = args.repo_id.removeprefix("https://huggingface.co/").rstrip("/")
    if repo_id != REPO_ID:
        parser.error(f"This converter supports {REPO_ID} only")
    if args.config_only:
        params_path = hf_hub_download(repo_id, "params.json", revision=args.revision or "main")
        convert_config(read_json(params_path)).save_pretrained(args.config_dir)
        print(f"Configuration written to {args.config_dir}")
        return

    output_dir = args.output_dir or args.config_dir / "converted"
    if output_dir.exists() and not args.dry_run:
        raise FileExistsError(f"Output already exists: {output_dir}; choose a new directory or move it first")
    args.config_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.cpu_threads)

    layout_path = args.layout
    if layout_path is None:
        candidates = sorted(args.config_dir.glob("*layout*.json"))
        if len(candidates) > 1:
            parser.error("Multiple layout reports found; pass --layout explicitly")
        if candidates:
            layout_path = candidates[0]
        else:
            layout_path = args.config_dir / "nano_weights_layout.json"
            report = inspect_checkpoint(repo_id, args.revision or "main")
            with layout_path.open("w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
                f.write("\n")
            print(f"Native layout written to {layout_path}")

    layout = read_json(layout_path)
    if layout["repo_id"] != repo_id:
        raise ValueError("Layout repository does not match the requested repository")
    if args.revision is not None and args.revision != layout["revision"]:
        requested_revision = HfApi().model_info(repo_id, revision=args.revision).sha
        if requested_revision != layout["revision"]:
            raise ValueError("Layout revision differs from the requested revision; use a matching report")

    # The report contains the params.json from the exact revision used for the weights.
    # Use it rather than fetching a potentially newer configuration from main.
    config = convert_config(layout["params"])
    config.save_pretrained(args.config_dir)
    print(f"Configuration written to {args.config_dir} (native revision {layout['revision']})")
    convert(
        args.config_dir,
        output_dir,
        layout_path,
        args.device,
        int(args.max_shard_size_gb * 1e9),
        dry_run=args.dry_run,
        verify_model=args.check_model,
    )


if __name__ == "__main__":
    main()
