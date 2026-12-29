# Copyright 2026 Zyphra and The HuggingFace Inc. team. All rights reserved.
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
"""
Convert the ZAC-1 release files (`Zyphra/ZAC-1`, format `zac-1/1`) to a transformers `ZacModel`.

The encoder file holds the encoder, the semantic branch, the quantizers and the Wav2Vec2-BERT teacher; each decoder file
(`keep2_plain` or `full_mr`) holds the decoder stages and the iSTFT head. Their configs are JSON stage specs stored in
the safetensors metadata, and the weight-normed convolutions are stored unfolded, so the conversion runs offline. The
output (`config.json`, `preprocessor_config.json`, `model.safetensors`) goes next to the release files of
`Zyphra/ZAC-1`, none of which it replaces (`--push_to_hub Zyphra/ZAC-1` opens that pull request).

    python src/transformers/models/zac/convert_zac_to_hf.py --variant keep2_plain --output_dir zac-1-hf
"""

import argparse
import json
import os
import re

import torch
from safetensors import safe_open

from transformers import ZacConfig, ZacDecoderConfig, ZacEncoderConfig, ZacFeatureExtractor, ZacModel


FORMAT = "zac-1/1"
REPO_ID = "Zyphra/ZAC-1"
REVISION = "0744aff6858a33f83e3946f0d26c050659906b97"
ENCODER_FILE = "zac-1-encoder.safetensors"
DECODER_FILES = {
    "keep2_plain": "zac-1-decoder-keep2_plain.safetensors",
    "full_mr": "zac-1-decoder-full_mr.safetensors",
}
TEACHER_LAYERS = 16
# encoder stages: `conv_in`, the downsampling blocks, then (patch, transformer) pairs from this index on
ENCODER_FIRST_STAGE = 4


def _block(match: re.Match) -> str:
    return f"encoder.acoustic_encoder.subsampler.blocks.{int(match[1]) - 1}"


# Release (`zac/codec.py`, weight norm folded) -> transformers keys, applied in order with `re.sub`
STATE_DICT_MAPPING = {
    # encoder: `S1CausalWNConv1d`, then the `S1EncoderBlock`s (three residual units, snake, strided conv)
    r"^encoder\.0\.conv\.": "encoder.acoustic_encoder.subsampler.conv_in.conv.",
    r"^encoder\.(\d+)\.module\.block\.(\d+)\.module\.block\.0\.": lambda m: f"{_block(m)}.res_unit{int(m[2]) + 1}.snake1.",
    r"^encoder\.(\d+)\.module\.block\.(\d+)\.module\.block\.1\.conv\.": lambda m: (
        f"{_block(m)}.res_unit{int(m[2]) + 1}.conv1.conv."
    ),
    r"^encoder\.(\d+)\.module\.block\.(\d+)\.module\.block\.2\.": lambda m: f"{_block(m)}.res_unit{int(m[2]) + 1}.snake2.",
    r"^encoder\.(\d+)\.module\.block\.(\d+)\.module\.block\.3\.conv\.": lambda m: (
        f"{_block(m)}.res_unit{int(m[2]) + 1}.conv2."
    ),
    r"^encoder\.(\d+)\.module\.block\.3\.": lambda m: f"{_block(m)}.snake1.",
    r"^encoder\.(\d+)\.module\.block\.4\.conv\.": lambda m: f"{_block(m)}.conv1.conv.",
    # encoder and decoder transformer stages (the patch / un-patch stages in between hold no weights)
    r"^encoder\.(\d+)\.": lambda m: f"encoder.acoustic_encoder.stages.{(int(m[1]) - ENCODER_FIRST_STAGE) // 2}.",
    r"^stages\.(\d+)\.": lambda m: f"decoder.stages.{int(m[1]) // 2}.",
    # `zac/moss.py::MossLayer` (`self_attn.qkv_proj` is split into q/k/v below)
    r"(stages\.\d+\.layers\.\d+)\.qkv\.": r"\1.self_attn.qkv_proj.",
    r"(stages\.\d+\.layers\.\d+)\.norm1\.": r"\1.input_layernorm.",
    r"(stages\.\d+\.layers\.\d+)\.norm2\.": r"\1.post_attention_layernorm.",
    r"(stages\.\d+\.layers\.\d+)\.attention_out\.": r"\1.self_attn.o_proj.",
    r"(stages\.\d+\.layers\.\d+)\.attention_scale$": r"\1.self_attn_layer_scale.scale",
    r"(stages\.\d+\.layers\.\d+)\.ffn_scale$": r"\1.mlp_layer_scale.scale",
    r"(stages\.\d+\.layers\.\d+)\.ffn\.0\.": r"\1.mlp.fc1.",
    r"(stages\.\d+\.layers\.\d+)\.ffn\.3\.": r"\1.mlp.fc2.",
    # semantic adapter and semantic head: input / output projections around ConvNeXt blocks
    r"^semantic_encoder\.0\.": "encoder.semantic_adapter.in_proj.",
    r"^semantic_encoder\.(\d+)\.": lambda m: f"encoder.semantic_adapter.layers.{int(m[1]) - 1}.",
    r"^semantic_head\.(\d+)\.(weight|bias)$": r"quantizer.semantic_head.out_proj.\2",
    r"^semantic_head\.(\d+)\.": r"quantizer.semantic_head.layers.\1.",
    r"^quantizer\.semantic_quantizer\.quantizers\.0\.": "quantizer.semantic_quantizer.",
    r"^quantizer\.quantizer\.": "quantizer.acoustic_quantizer.",
    # decoder iSTFT head
    r"^head\.blocks\.": "decoder.head.layers.",
    r"^head\.outs\.(\d+)\.": r"decoder.head.branches.\1.linear.",
    r"^head\.(norm|mixer)\.": r"decoder.head.\1.",
    r"\.dwconv\.": ".dwconv.conv.",
}


def read_checkpoint(
    path: str, kind: str, variant: str | None = None
) -> tuple[dict, dict[str, dict[str, torch.Tensor]]]:
    """`(metadata, {group: {name: tensor}})` of a `zac-1/1` file (`zac/checkpoint.py::read_checkpoint`)."""
    groups = {"codec": {}, "teacher": {}}
    with safe_open(path, framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        if metadata.get("format") != FORMAT:
            raise ValueError(f"{path} is not a {FORMAT} checkpoint (format {metadata.get('format')!r}).")
        if metadata.get("kind") != kind:
            raise ValueError(f"{path} is a ZAC-1 {metadata.get('kind')!r} checkpoint; expected {kind!r}.")
        if variant is not None and metadata.get("variant") != variant:
            raise ValueError(f"{path} holds the {metadata.get('variant')!r} decoder, not {variant!r}.")
        for name in handle.keys():
            prefix, _, rest = name.partition(".")
            if prefix not in groups or not rest:
                raise ValueError(f"Unexpected tensor {name!r} in {path}.")
            groups[prefix][rest] = handle.get_tensor(name)
    return metadata, groups


def fold_weight_norm(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Fold `weight_g`/`weight_v` and `parametrizations.weight.original0/1` pairs into plain weights (norm over dim 0)."""
    folded = {}
    for name, tensor in state.items():
        for g_suffix, v_suffix in (("weight_g", "weight_v"), ("parametrizations.weight.original0", None)):
            if name.endswith(g_suffix):
                prefix = name[: -len(g_suffix)]
                v_name = prefix + (v_suffix or "parametrizations.weight.original1")
                v = state[v_name]
                folded[prefix + "weight"] = tensor * v / v.norm(dim=tuple(range(1, v.ndim)), keepdim=True)
                break
        else:
            if not name.endswith(("weight_v", "parametrizations.weight.original1")):
                folded[name] = tensor
    return folded


def stage_specs(specs: list[dict], kind: str) -> list[dict]:
    return [spec for spec in specs if spec["type"] == kind]


def build_config(model_config: dict, head_config: dict, teacher_config: dict) -> ZacConfig:
    if head_config.get("type") != "mr_istft":
        raise ValueError(f"Unsupported head type {head_config.get('type')!r}; ZAC-1 decoders use 'mr_istft'.")
    # constants the port hardcodes
    hardcoded = {
        "FIR mixer kernel size": (head_config.get("fir_kernel", 127), 127),
        "output resampler lowpass filter width": (model_config["boundary_resampler"]["lowpass_filter_width"], 16),
        "output resampler rolloff": (model_config["boundary_resampler"]["rolloff"], 0.99),
        "semantic window ratio": (model_config["dual_encoding"]["window_ratio"], 2.0),
    }
    for name, (value, expected) in hardcoded.items():
        if value != expected:
            raise ValueError(f"The port hardcodes the {name} to {expected}, the original config gives {value}.")
    encoder_stages = model_config["encoder_stages"]
    convs = stage_specs(encoder_stages, "S1CausalWNConv1d")
    blocks = stage_specs(encoder_stages, "S1EncoderBlock")
    patches = stage_specs(encoder_stages, "PatchedPretransform")
    encoder_transformers = stage_specs(encoder_stages, "MossProjectedTransformer")
    # decoder stages 0..8: transformers at even indices, x2 un-patches at odd ones (the S1 tail is not used)
    decoder_stages = model_config["decoder_stages"][:9]
    decoder_transformers = decoder_stages[0::2]
    unpatches = decoder_stages[1::2]
    stage_layers = head_config.get("stage_layers", {})
    teacher_config = {
        k: v for k, v in teacher_config.items() if k not in ("dtype", "architectures", "transformers_version")
    }
    teacher_config["num_hidden_layers"] = TEACHER_LAYERS
    dual = model_config["dual_encoding"]
    head_dim = decoder_transformers[0]["d_model"] // decoder_transformers[0]["num_heads"]
    mlp_ratio = encoder_transformers[0]["dim_feedforward"] // encoder_transformers[0]["d_model"]
    transformer_kwargs = {
        "head_dim": head_dim,
        "mlp_ratio": mlp_ratio,
        "layer_scale_initial_scale": encoder_transformers[0]["layer_scale"],
    }
    if model_config["sample_rate"] % model_config["external_samples_per_frame"]:
        raise ValueError("A code frame must be a whole number of samples at the output sampling rate.")
    frame_rate = model_config["sample_rate"] // model_config["external_samples_per_frame"]
    config = ZacConfig(
        encoder_config={
            "semantic_model_config": teacher_config,
            "subsampling_conv_channels": convs[0]["out_channels"],
            "downsampling_ratios": [spec["stride"] for spec in blocks],
            "patch_sizes": [spec["patch_size"] for spec in patches],
            "hidden_sizes": [spec["d_model"] for spec in encoder_transformers],
            "depths": [spec["num_layers"] for spec in encoder_transformers],
            "sliding_windows": [spec["context_frames"] for spec in encoder_transformers],
            "latent_size": encoder_transformers[-1]["output_dimension"],
            "semantic_hidden_size": dual["width"],
            "semantic_adapter_intermediate_size": dual["hidden"],
            "semantic_adapter_num_layers": dual["depth"],
            "sampling_rate": model_config["sample_rate"],
            "frame_rate": frame_rate,
            **transformer_kwargs,
        },
        decoder_config={
            "latent_size": decoder_transformers[0]["input_dimension"],
            "upsampling_ratios": [spec["patch_size"] for spec in unpatches],
            "hidden_sizes": [spec["d_model"] for spec in decoder_transformers],
            "depths": [
                len(stage_layers[str(2 * k)]) if str(2 * k) in stage_layers else spec["num_layers"]
                for k, spec in enumerate(decoder_transformers)
            ],
            "sliding_windows": [spec["context_frames"] for spec in decoder_transformers],
            "head_num_layers": head_config["depth"],
            "head_intermediate_size": head_config["hidden"],
            "istft_hop_length": head_config["hop"],
            "istft_n_ffts": head_config["n_ffts"],
            "sampling_rate": model_config["sample_rate"],
            "frame_rate": frame_rate,
            **transformer_kwargs,
        },
        sampling_rate=model_config["sample_rate"],
        frame_rate=frame_rate,
        num_codebooks=1 + model_config["residual_codebooks"],
        codebook_size=model_config["residual_codebook_size"],
        codebook_dim=model_config["codebook_dim"],
        latent_size=encoder_transformers[-1]["output_dimension"],
        semantic_hidden_size=dual["width"],
        semantic_head_intermediate_size=dual["hidden"],
        semantic_head_num_layers=dual["depth"],
    )
    # the config derives these from the fields above: check them against the original's explicit values
    for half, transformers in (
        (config.encoder_config, encoder_transformers),
        (config.decoder_config, decoder_transformers),
    ):
        derived = {
            "input_dimension": list(half.input_sizes),
            "output_dimension": list(half.output_sizes) if half is config.encoder_config else None,
            "num_heads": [size // half.head_dim for size in half.hidden_sizes],
            "dim_feedforward": [size * half.mlp_ratio for size in half.hidden_sizes],
            "layer_scale": [half.layer_scale_initial_scale] * len(transformers),
        }
        if half is config.decoder_config:
            # the output projection of a decoder stage keeps its width (the upsampling), none on the last stage
            derived["output_dimension"] = [*half.hidden_sizes[:-1], None]
            transformers = [*transformers[:-1], {**transformers[-1], "output_dimension": None}]
        for key, values in derived.items():
            original = [spec[key] for spec in transformers]
            if values != original:
                raise ValueError(
                    f"`{key}` of the {half.model_type} stages: the config gives {values}, the original {original}."
                )
    for half in (config.encoder_config, config.decoder_config):
        if half.internal_sampling_rate != model_config["internal_sample_rate"]:
            raise ValueError(
                f"The {half.model_type} config gives an internal sampling rate of {half.internal_sampling_rate} Hz, "
                f"the original config {model_config['internal_sample_rate']} Hz."
            )
    if config.encoder_config.hop_length != model_config["internal_hop_length"]:
        raise ValueError(
            f"The encoder strides give {config.encoder_config.hop_length} internal samples per frame, the original "
            f"config {model_config['internal_hop_length']}."
        )
    return config


def permute_for_rotate_half(weight: torch.Tensor, head_dim: int) -> torch.Tensor:
    """
    Reorder each head's output rows from interleaved `(x0, x1), (x2, x3), ...` RoPE pairs to `rotate_half` halves.

    ZAC-1 rotates adjacent pairs; with the rows of each head stored `x0, x2, ..., x1, x3, ...` the standard
    `apply_rotary_pos_emb` gives the same rotation. Queries and keys are permuted alike, so the attention scores (and
    the values, left untouched) are unchanged.
    """
    out_features, in_features = weight.shape
    weight = weight.view(out_features // head_dim, head_dim // 2, 2, in_features)
    return weight.transpose(1, 2).reshape(out_features, in_features)


def permute_for_patch_merging(weight: torch.Tensor, patch_size: int) -> torch.Tensor:
    """
    Reorder the input columns of an encoder stage's input projection from `(channel, frame)` to `(frame, channel)`.

    ZAC-1 merges `patch_size` frames of `(batch, channels, frames)` features channel by channel; with the columns
    stored frame by frame, merging the frames of `(batch, frames, channels)` features is a plain reshape.
    """
    out_features, in_features = weight.shape
    weight = weight.view(out_features, in_features // patch_size, patch_size)
    return weight.transpose(1, 2).reshape(out_features, in_features)


def permute_for_patch_splitting(weight: torch.Tensor, upsampling_ratio: int) -> torch.Tensor:
    """
    Reorder the output rows of a decoder stage's output projection from `(channel, frame)` to `(frame, channel)`,
    so that splitting each frame into `upsampling_ratio` frames is a plain reshape.
    """
    out_features, in_features = weight.shape
    weight = weight.view(out_features // upsampling_ratio, upsampling_ratio, in_features)
    return weight.transpose(0, 1).reshape(out_features, in_features)


def convert_state_dict(
    state: dict[str, torch.Tensor], config: ZacEncoderConfig | ZacDecoderConfig
) -> dict[str, torch.Tensor]:
    """
    Rename the release codec tensors with `STATE_DICT_MAPPING`, split the fused attention projections, permute the
    query / key rows from interleaved to `rotate_half` RoPE order and the stage projections next to a patch merging or
    splitting to frame order.
    """
    head_dim = config.head_dim
    converted = {}
    for name, value in state.items():
        new_name, num_matches = name, 0
        for pattern, replacement in STATE_DICT_MAPPING.items():
            new_name, count = re.subn(pattern, replacement, new_name)
            num_matches += count
        if not num_matches:
            raise ValueError(f"Unexpected codec tensor {name!r}.")
        if new_name.endswith(".self_attn.qkv_proj.weight"):
            prefix = new_name.removesuffix("qkv_proj.weight")
            q_weight, k_weight, v_weight = value.chunk(3, dim=0)
            new_tensors = {
                f"{prefix}q_proj.weight": permute_for_rotate_half(q_weight, head_dim),
                f"{prefix}k_proj.weight": permute_for_rotate_half(k_weight, head_dim),
                f"{prefix}v_proj.weight": v_weight,
            }
        elif match := re.fullmatch(r"encoder\.acoustic_encoder\.stages\.(\d+)\.input_proj\.weight", new_name):
            new_tensors = {new_name: permute_for_patch_merging(value, config.patch_sizes[int(match[1])])}
        elif match := re.fullmatch(r"decoder\.stages\.(\d+)\.output_proj\.weight", new_name):
            new_tensors = {new_name: permute_for_patch_splitting(value, config.upsampling_ratios[int(match[1])])}
        else:
            new_tensors = {new_name: value}
        for key, tensor in new_tensors.items():
            if key in converted:
                raise ValueError(f"{name!r} maps to {key!r}, already converted.")
            converted[key] = tensor
    return converted


def check_shared(encoder_state: dict[str, torch.Tensor], decoder_state: dict[str, torch.Tensor]):
    """The decoder file repeats the quantizers and the semantic head: they must equal the encoder file's."""
    shared = [name for name in decoder_state if name.startswith(("quantizer.", "semantic_head."))]
    for name in shared:
        if not torch.equal(encoder_state[name], decoder_state[name]):
            raise ValueError(f"{name} differs between the encoder and the decoder files.")
    print(f"{len(shared)} quantizer / semantic head tensors match between the encoder and the decoder files")


def check_kernel(stored: torch.Tensor, resampler: torch.nn.Module, name: str):
    if stored.shape != resampler.kernel.shape or not torch.allclose(stored, resampler.kernel, atol=1e-7, rtol=0):
        raise ValueError(f"The stored {name} kernel differs from the recomputed one.")
    print(f"{name} kernel matches (max abs diff {(stored - resampler.kernel).abs().max().item():.2e})")


def check_reload(output_dir: str):
    model, loading_info = ZacModel.from_pretrained(output_dir, output_loading_info=True)
    if any(loading_info[key] for key in ("missing_keys", "unexpected_keys", "mismatched_keys")):
        raise ValueError(f"Reloading {output_dir} is not clean: {loading_info}")
    feature_extractor = ZacFeatureExtractor.from_pretrained(output_dir)
    # one second of a 440 Hz sine
    time = torch.arange(feature_extractor.sampling_rate) / feature_extractor.sampling_rate
    waveform = 0.5 * torch.sin(2 * torch.pi * 440 * time)
    inputs = feature_extractor(waveform.numpy(), sampling_rate=feature_extractor.sampling_rate, return_tensors="pt")
    with torch.no_grad():
        audio_codes = model.eval().encode(**inputs).audio_codes
    print(f"Reloaded {output_dir} cleanly; codes of a 440 Hz sine: {audio_codes[0, :, :4].tolist()}")


def convert(input_dir: str | None, revision: str, variant: str, output_dir: str, push_to_hub: str | None):
    if input_dir is None:
        from huggingface_hub import hf_hub_download

        encoder_path = hf_hub_download(REPO_ID, ENCODER_FILE, revision=revision)
        decoder_path = hf_hub_download(REPO_ID, DECODER_FILES[variant], revision=revision)
    else:
        encoder_path = os.path.join(input_dir, ENCODER_FILE)
        decoder_path = os.path.join(input_dir, DECODER_FILES[variant])

    encoder_metadata, encoder_groups = read_checkpoint(encoder_path, "encoder")
    decoder_metadata, decoder_groups = read_checkpoint(decoder_path, "decoder", variant)
    if json.loads(encoder_metadata["model_config"]) != json.loads(decoder_metadata["model_config"]):
        raise ValueError("The encoder and decoder files hold different codec configs.")
    model_config = json.loads(decoder_metadata["model_config"])
    config = build_config(
        model_config,
        json.loads(decoder_metadata["head_config"]),
        json.loads(encoder_metadata["teacher_config"]),
    )

    encoder_state = fold_weight_norm(encoder_groups["codec"])
    decoder_state = fold_weight_norm(decoder_groups["codec"])
    check_shared(encoder_state, decoder_state)

    encoder_config, decoder_config = config.encoder_config, config.decoder_config
    if 2 + len(encoder_config.downsampling_ratios) != ENCODER_FIRST_STAGE:
        raise ValueError(f"The encoder transformer stages are expected from index {ENCODER_FIRST_STAGE} on.")
    encoder_kernel = encoder_state.pop("to_internal.kernel")
    decoder_kernel = decoder_state.pop("to_external.kernel")
    # the decoder file repeats the quantizers and the semantic head (checked equal above)
    decoder_state = {k: v for k, v in decoder_state.items() if not k.startswith(("quantizer.", "semantic_head."))}
    state_dict = convert_state_dict(encoder_state, encoder_config)
    state_dict.update(convert_state_dict(decoder_state, decoder_config))
    teacher_state = {f"encoder.semantic_model.{k}": v for k, v in encoder_groups["teacher"].items()}
    if any(tensor.dtype != torch.bfloat16 for tensor in teacher_state.values()):
        raise ValueError("The release stores the Wav2Vec2-BERT teacher in bfloat16.")
    state_dict.update(teacher_state)

    feature_extractor = ZacFeatureExtractor(
        sampling_rate=config.sampling_rate,
        hop_length=config.hop_length,
        chunk_length=encoder_config.chunk_length,
        chunk_stride=encoder_config.chunk_stride,
    )
    model = ZacModel(config).float().eval()
    check_kernel(encoder_kernel, model.encoder.resampler, "44100 -> 44160 Hz")
    check_kernel(decoder_kernel, model.decoder.resampler, "44160 -> 44100 Hz")
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        raise ValueError(f"Missing keys: {missing}\nUnexpected keys: {unexpected}")
    print(f"Loaded {len(state_dict)} tensors strictly into ZacModel ({variant})")

    # the teacher is saved in bfloat16, as released (float32 loading upcasts it exactly), the codec in float32
    model.encoder.semantic_model.to(torch.bfloat16)
    model.save_pretrained(output_dir)
    feature_extractor.save_pretrained(output_dir)
    print(f"Saved to {output_dir}")
    check_reload(output_dir)
    if push_to_hub:
        from huggingface_hub import create_repo, upload_folder

        # model and feature extractor in one commit, one pull request
        create_repo(push_to_hub, exist_ok=True)
        upload_folder(repo_id=push_to_hub, folder_path=output_dir, commit_message="Add ZAC-1", create_pr=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--input_dir", default=None, help="Local `Zyphra/ZAC-1` snapshot (default: download).")
    parser.add_argument("--revision", default=REVISION, help="`Zyphra/ZAC-1` revision to download.")
    parser.add_argument("--variant", default="keep2_plain", choices=sorted(DECODER_FILES), help="Decoder variant.")
    parser.add_argument("--output_dir", required=True, help="Where to save the converted model.")
    parser.add_argument(
        "--push_to_hub", default=None, help="Optional Hub repo id to open a pull request on with the converted model."
    )
    args = parser.parse_args()
    convert(args.input_dir, args.revision, args.variant, args.output_dir, args.push_to_hub)
