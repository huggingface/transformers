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
import argparse
import json
import os
import re
import shutil

import torch
from huggingface_hub import HfApi
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Regex, normalizers

from transformers import (
    AddedToken,
    GenerationConfig,
    TokenizersBackend,
    ZacFeatureExtractor,
    ZacModel,
    Zonos3MiniConfig,
    Zonos3MiniFeatureExtractor,
    Zonos3MiniForConditionalGeneration,
    Zonos3MiniProcessor,
)


AUDIO_TOKENIZER_REPO = "Zyphra/ZAC-1"

# One `user` message (the text, optionally with the voice), optionally followed by the `assistant` target audio to
# train on. The template renders
# `[<|audio|>]<|loudness_unknown|><|fmax_unknown|><|speaking_rate_unknown|><|zonos_bos|>{text}<|zonos_eos|>`: the voice
# placeholder, the three condition tokens and the text. The processor expands `<|audio|>` to one token per audio frame
# of the voice, and sets the condition tokens of the conditions that are given a value.
CHAT_TEMPLATE = """
{%- set training = messages | length == 2 -%}
{%- if messages | length > 2 or messages[0]['role'] != 'user' or (training and messages[1]['role'] != 'assistant') -%}
    {{- raise_exception('ZONOS3-Mini takes one `user` message per conversation, optionally followed by the `assistant` target audio to train on.') -}}
{%- endif -%}
{%- if training -%}
    {%- set target = messages[1]['content'] -%}
    {%- if target is string or target | length != 1 or target[0]['type'] != 'audio' -%}
        {{- raise_exception('The `assistant` turn holds one `audio` item, the target.') -}}
    {%- endif -%}
{%- endif -%}
{%- set content = messages[0]['content'] -%}
{%- if content is string -%}
    {%- set texts = [content] -%}
    {%- set num_audio = 0 -%}
{%- else -%}
    {%- set texts = content | selectattr('type', 'equalto', 'text') | map(attribute='text') | list -%}
    {%- set num_audio = content | selectattr('type', 'equalto', 'audio') | list | length -%}
{%- endif -%}
{%- if texts | length != 1 or num_audio > 1 -%}
    {{- raise_exception('The `user` turn holds one `text` item and at most one `audio` item (the voice).') -}}
{%- endif -%}
{%- if num_audio -%}
    {{- '<|audio|>' -}}
{%- endif -%}
{{- '<|loudness_unknown|><|fmax_unknown|><|speaking_rate_unknown|>' + bos_token + texts[0] + eos_token -}}
{%- if training -%}
    {{- '<|audio|>' -}}
{%- endif -%}
"""

# Release (`lm.*`, `speaker_encoder.*`) -> transformers keys, applied in order with `re.sub`. The fused tensors get
# intermediate names (`linear_attn.in_proj`, `self_attn.kv_proj`, `mlp.up_gate_proj`) and are split in `convert_state_dict`
STATE_DICT_MAPPING = {
    r"^lm\.speaker_projection\.": "model.speaker_proj.",
    r"^lm\.block_attnres_queries$": "model.attention_residual_queries",
    r"^lm\.out_norm\.": "model.norm.",
    r"^lm\.multi_output\.": "lm_head.",
    r"^lm\.layers\.": "model.layers.",
    r"^(model\.layers\.\d+)\.attention_norm\.": r"\1.input_layernorm.",
    r"^(model\.layers\.\d+)\.ffn_norm\.": r"\1.post_attention_layernorm.",
    # gated delta net layers (`attention.wo` is moved to `linear_attn.out_proj` in `convert_state_dict`)
    r"^(model\.layers\.\d+)\.attention\.in_proj\.": r"\1.linear_attn.in_proj.",
    r"^(model\.layers\.\d+)\.attention\.conv\.": r"\1.linear_attn.conv1d.",
    r"^(model\.layers\.\d+)\.attention\.out_weight$": r"\1.linear_attn.norm.weight",
    r"^(model\.layers\.\d+)\.attention\.(A_log|dt_bias)$": r"\1.linear_attn.\2",
    # full attention layers
    r"^(model\.layers\.\d+)\.attention\.wq\.": r"\1.self_attn.q_proj.",
    r"^(model\.layers\.\d+)\.attention\.wkv\.": r"\1.self_attn.kv_proj.",
    r"^(model\.layers\.\d+)\.attention\.wo\.": r"\1.self_attn.o_proj.",
    r"^(model\.layers\.\d+)\.attention\.gater\.": r"\1.self_attn.g_proj.",
    r"^(model\.layers\.\d+)\.attention\.temp$": r"\1.self_attn.temperature",
    # dense (first layer) and MoE feed-forwards
    r"^(model\.layers\.\d+)\.feed_forward\.w_in\.": r"\1.mlp.up_gate_proj.",
    r"^(model\.layers\.\d+)\.feed_forward\.w_out\.": r"\1.mlp.down_proj.",
    r"^(model\.layers\.\d+)\.feed_forward\.router\.router_linear\.": r"\1.mlp.gate.",
    r"^(model\.layers\.\d+)\.feed_forward\.router\.rmsnorm_eda\.": r"\1.mlp.gate.norm.",
    r"^(model\.layers\.\d+)\.feed_forward\.router\.balancing_biases$": r"\1.mlp.gate.balancing_biases",
    r"^(model\.layers\.\d+)\.feed_forward\.latent_down\.": r"\1.mlp.fc1_latent_proj.",
    r"^(model\.layers\.\d+)\.feed_forward\.latent_up\.": r"\1.mlp.fc2_latent_proj.",
    r"^(model\.layers\.\d+)\.feed_forward\.experts\.": r"\1.mlp.experts.",
    # speaker encoder
    r"^speaker_encoder\.feature_extractor\.head\.0\.": "model.speaker_encoder.stem_conv.",
    r"^speaker_encoder\.feature_extractor\.head\.1\.": "model.speaker_encoder.stem_norm.",
    r"^speaker_encoder\.feature_extractor\.dense3\.inputs_weights$": "model.speaker_encoder.stage_weights",
    r"^speaker_encoder\.feature_extractor\.mect_block(\d+)\.": lambda m: f"model.speaker_encoder.stages.{int(m[1]) - 1}.",
    r"^(model\.speaker_encoder\.stages\..+)\.cnn_block\.": r"\1.res_blocks.",
    r"^(model\.speaker_encoder\.stages\..+)\.shortcut\.0\.": r"\1.shortcut.convolution.",
    r"^(model\.speaker_encoder\.stages\..+)\.shortcut\.1\.": r"\1.shortcut.normalization.",
    r"^(model\.speaker_encoder\.stages\..+)\.reduce_conv\.0\.": r"\1.reduce_conv.",
    r"^(model\.speaker_encoder\.stages\..+)\.reduce_conv\.1\.": r"\1.reduce_norm.",
    r"^(model\.speaker_encoder\.stages\..+)\.reduce_project\.0\.": r"\1.reduce_proj.",
    r"^(model\.speaker_encoder\.stages\..+)\.reduce_project\.1\.": r"\1.reduce_layer_norm.",
    r"^(model\.speaker_encoder\.stages\..+)\.pos_conv\.pos_conv\.0\.": r"\1.pos_conv.conv.",
    r"^(model\.speaker_encoder\.stages\..+)\.pos_conv\.pos_conv\.1\.": r"\1.pos_conv.norm.",
    r"^(model\.speaker_encoder\.stages\..+)\.pos_conv\.pos_conv\.3\.": r"\1.pos_conv.proj.",
    r"^(model\.speaker_encoder\.stages\..+)\.expansion_project\.0\.": r"\1.expansion_proj.",
    r"^(model\.speaker_encoder\.stages\..+)\.intermediate_dense\.token_moe\.": r"\1.intermediate_dense.",
    r"^(model\.speaker_encoder\.stages\..+)\.conv_pw(\d)\.": r"\1.pointwise_conv\2.",
    r"^(model\.speaker_encoder\.stages\..+)\.bn(\d)\.": r"\1.norm\2.",
    r"^(model\.speaker_encoder\.stages\..+)\.transformer\.": r"\1.layer.",
    r"^speaker_encoder\.encoding_layers\.linear(\d)\.": r"model.speaker_encoder.pooling.conv\1.",
    r"^speaker_encoder\.bn\.": "model.speaker_encoder.norm.",
    r"^speaker_encoder\.linear\.": "model.speaker_encoder.proj.",
}


def build_config(release: dict) -> Zonos3MiniConfig:
    lm, speaker = release["lm"], release["speaker_encoder"]
    if lm["text_rows"] != lm["text_vocab"] + 1:
        raise ValueError("The text embedding rows are expected to be the vocabulary plus the padding row.")
    return Zonos3MiniConfig(
        # the text tokens and the audio token, the speaker token, then the condition tokens
        vocab_size=lm["text_rows"] + 1 + sum(count + 1 for count in lm["condition_bucket_counts"]),
        hidden_size=lm["dim"],
        intermediate_size=lm["ffn_hidden"],
        num_hidden_layers=lm["n_layers"],
        num_attention_heads=lm["n_heads"],
        num_key_value_heads=lm["n_kv_heads"],
        head_dim=lm["head_dim"],
        rms_norm_eps=lm["norm_eps"],
        max_position_embeddings=lm["max_seqlen"],
        rope_parameters={"rope_type": "default", "rope_theta": lm["rope_theta"]},
        layer_types=[
            "linear_attention" if (i + 1) % lm["gdn_period"] else "full_attention" for i in range(lm["n_layers"])
        ],
        mlp_layer_types=["dense"] + ["sparse"] * (lm["n_layers"] - 1),
        linear_conv_kernel_dim=lm["gdn_kernel"],
        linear_key_head_dim=lm["gdn_head_dim"],
        linear_value_head_dim=lm["gdn_head_dim"],
        linear_num_key_heads=lm["gdn_heads"],
        linear_num_value_heads=lm["gdn_heads"],
        moe_intermediate_size=lm["moe_hidden"],
        moe_latent_size=lm["moe_routed_dim"],
        num_experts=lm["n_experts"],
        num_experts_per_tok=lm["moe_topk"],
        num_codebooks=lm["n_codebooks"],
        codebook_size=lm["codebook_size"],
        audio_stream_eos_id=lm["eoa_id"],
        audio_stream_bos_id=lm["audio_pad_id"],
        # the release's text padding id, the id past the vocabulary, marks the rows that hold audio
        audio_token_id=lm["text_vocab"],
        # the release writes the speaker embedding over a row of the sequence: the speaker token marks that row
        speaker_token_id=lm["text_rows"],
        condition_bucket_counts=lm["condition_bucket_counts"],
        silence_frame=release["generation"]["silence_frame"],
        final_logit_softcapping=lm["loss_softcap"],
        speaker_encoder_config={
            "num_mel_bins": speaker["num_mel_bins"],
            "in_channels": speaker["in_channels"],
            "hidden_size": speaker["hidden_dim"],
            "num_experts": speaker["num_experts"],
            "bottleneck_size": speaker["bottleneck_dim"],
            "embedding_size": speaker["embed_dim"],
            "stage_block_specs": speaker["stages"],
        },
        dtype="bfloat16",
    )


def permute_for_rotate_half(weight: torch.Tensor, head_dim: int) -> torch.Tensor:
    """
    Reorder each head's output rows from interleaved `(x0, x1), (x2, x3), ...` RoPE pairs to `rotate_half` halves.

    The release rotates adjacent pairs; with the rows of each head stored `x0, x2, ..., x1, x3, ...` the standard
    `apply_rotary_pos_emb` gives the same rotation. Queries and keys are permuted alike and their norms are over the
    whole head, so the attention scores are unchanged.
    """
    out_features, in_features = weight.shape
    weight = weight.view(out_features // head_dim, head_dim // 2, 2, in_features)
    return weight.transpose(1, 2).reshape(out_features, in_features)


def convert_state_dict(state: dict[str, torch.Tensor], config: Zonos3MiniConfig) -> dict[str, torch.Tensor]:
    """
    Merge the per-codebook embeddings, rename with `STATE_DICT_MAPPING`, split the fused tensors and permute the
    query / key rows from interleaved to `rotate_half` RoPE order. The release stores fused GDN projections, the
    attention keys and values as one stacked tensor, the dense feed-forward as a stacked `[2, hidden, dim]` tensor,
    and reuses `attention.wo` for both mixers.
    """
    state = dict(state)
    num_codebooks = config.num_codebooks
    text_embeddings = state.pop(f"lm.multi_embedder.embedders.{num_codebooks}.weight")
    converted = {
        "model.embed_audio_tokens.embed_audio_tokens.weight": torch.cat(
            [state.pop(f"lm.multi_embedder.embedders.{i}.weight") for i in range(num_codebooks)]
        ),
        # the text embeddings, the row of the speaker token (never read: the speaker embedding takes its place), then
        # the condition embeddings (for each condition, its buckets then unknown): the condition tokens are the last
        # ids of the vocabulary
        "model.embed_tokens.weight": torch.cat(
            [text_embeddings, torch.zeros_like(text_embeddings[:1])]
            + [state.pop(f"lm.condition_embeddings.{i}.weight") for i in range(len(config.condition_bucket_counts))]
        ),
    }
    # The release sums the audio and text embeddings of every row, padded where the row has no audio or no text. The
    # model scatters the frames' embeddings into the token embeddings instead: the same only with negligible padding rows
    # (about 1e-17 in the release).
    audio_embeddings = converted["model.embed_audio_tokens.embed_audio_tokens.weight"].view(
        num_codebooks, config.audio_vocab_size, -1
    )
    text_embeddings = converted["model.embed_tokens.weight"]
    padding_rows = [
        audio_embeddings[:, config.audio_stream_bos_id],
        text_embeddings[config.audio_token_id],
        text_embeddings[config.pad_token_id],
    ]
    if any(rows.abs().max() > 1e-12 for rows in padding_rows):
        raise ValueError("The audio and text padding embeddings are expected to be negligible.")
    for name, value in state.items():
        new_name, num_matches = name, 0
        for pattern, replacement in STATE_DICT_MAPPING.items():
            new_name, count = re.subn(pattern, replacement, new_name)
            num_matches += count
        if not num_matches:
            raise ValueError(f"Unexpected tensor {name!r}.")
        if new_name in converted:
            raise ValueError(f"{name!r} maps to {new_name!r}, already converted.")
        converted[new_name] = value

    key_dim = config.linear_num_key_heads * config.linear_key_head_dim
    value_dim = config.linear_num_value_heads * config.linear_value_head_dim
    num_v_heads = config.linear_num_value_heads
    for layer, layer_type in enumerate(config.layer_types):
        prefix = f"model.layers.{layer}"
        if layer_type == "linear_attention":
            gdn = f"{prefix}.linear_attn"
            # the release reuses `attention.wo` for both mixers
            converted[f"{gdn}.out_proj.weight"] = converted.pop(f"{prefix}.self_attn.o_proj.weight")
            # rows: [q, k, v | z | a | b] (the release splits `(qkv, z, a, b)`)
            qkv, z, a, b = converted.pop(f"{gdn}.in_proj.weight").split(
                [2 * key_dim + value_dim, value_dim, num_v_heads, num_v_heads]
            )
            converted.update(
                {
                    f"{gdn}.in_proj_qkv.weight": qkv,
                    f"{gdn}.in_proj_z.weight": z,
                    f"{gdn}.in_proj_a.weight": a,
                    f"{gdn}.in_proj_b.weight": b,
                }
            )
        else:
            attn = f"{prefix}.self_attn"
            k_weight, converted[f"{attn}.v_proj.weight"] = converted.pop(f"{attn}.kv_proj.weight").unbind(0)
            converted[f"{attn}.k_proj.weight"] = permute_for_rotate_half(k_weight, config.head_dim)
            converted[f"{attn}.q_proj.weight"] = permute_for_rotate_half(
                converted[f"{attn}.q_proj.weight"], config.head_dim
            )
            converted[f"{attn}.temperature"] = converted[f"{attn}.temperature"].reshape(-1)
        mlp = f"{prefix}.mlp"
        if config.mlp_layer_types[layer] == "dense":
            # the release computes `w_in[0](x) * silu(w_in[1](x))`
            converted[f"{mlp}.up_proj.weight"], converted[f"{mlp}.gate_proj.weight"] = converted.pop(
                f"{mlp}.up_gate_proj.weight"
            ).unbind(0)
    return converted


def convert_weights(hf_repo_dir: str, config: Zonos3MiniConfig) -> Zonos3MiniForConditionalGeneration:
    # the release's `codec.*` tensors are not used: the codec is ZAC-1
    with safe_open(os.path.join(hf_repo_dir, "model.safetensors"), framework="pt") as handle:
        state = {name: handle.get_tensor(name) for name in handle.keys() if not name.startswith("codec.")}
    state_dict = convert_state_dict(state, config)

    model = Zonos3MiniForConditionalGeneration(config).eval()
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    missing = [key for key in missing if not key.endswith("num_batches_tracked")]
    if missing or unexpected:
        raise ValueError(f"Missing keys: {missing}\nUnexpected keys: {unexpected}")
    print(f"Loaded {len(state_dict)} tensors strictly into Zonos3MiniForConditionalGeneration")
    # the release LM is bf16; the speaker encoder and the routers' balancing biases stay fp32
    for name, tensor in [*model.named_parameters(), *model.named_buffers()]:
        keep_fp32 = name.startswith("model.speaker_encoder.") or name.endswith("balancing_biases")
        if tensor.is_floating_point() and not keep_fp32:
            tensor.data = tensor.data.to(torch.bfloat16)
    return model


def convert_tokenizer(
    hf_repo_dir: str, output_dir: str, condition_names: list[str], condition_bucket_counts: list[int]
) -> TokenizersBackend:
    tokenizer = TokenizersBackend(
        tokenizer_file=os.path.join(hf_repo_dir, "tokenizer.json"),
        bos_token="<|zonos_bos|>",
        eos_token="<|zonos_eos|>",
        pad_token="<|zonos_pad|>",
        unk_token="<|zonos_unk|>",
        padding_side="left",
        model_max_length=32768,
        clean_up_tokenization_spaces=False,
    )
    # the chat template's audio placeholder, the id past the text vocabulary (the model config's `audio_token_id`,
    # checked by the processor)
    tokenizer.add_tokens([AddedToken("<|audio|>", special=True, normalized=False)], special_tokens=True)
    # the placeholder of a speaker embedding (the model config's `speaker_token_id`)
    tokenizer.add_tokens([AddedToken("<|speaker|>", special=True, normalized=False)], special_tokens=True)
    # the condition tokens, the last ids of the vocabulary: for each condition, one per bucket, then one for unknown
    condition_tokens = [
        f"<|{name}_{bucket}|>"
        for name, count in zip(condition_names, condition_bucket_counts)
        for bucket in [*range(count), "unknown"]
    ]
    tokenizer.add_tokens(
        [AddedToken(token, special=True, normalized=False) for token in condition_tokens], special_tokens=True
    )
    # one plain space for every whitespace run that holds a line break, tab or other non-space whitespace
    tokenizer.backend_tokenizer.normalizer = normalizers.Replace(Regex(r"\s*[^\S ]\s*"), " ")
    tokenizer.save_pretrained(output_dir)
    return tokenizer


def convert_voices(hf_repo_dir: str, output_dir: str):
    """One `voices/<Name>.safetensors` per release voice: its reference codes and its speaker embedding."""
    voices_dir = os.path.join(output_dir, "voices")
    os.makedirs(voices_dir, exist_ok=True)
    with open(os.path.join(hf_repo_dir, "voices.json"), encoding="utf-8") as f:
        index = json.load(f)
    with safe_open(os.path.join(hf_repo_dir, "voices.safetensors"), framework="pt") as handle:
        for name in index:
            save_file(
                {
                    "codes": handle.get_tensor(f"{name}.codes").to(torch.int32).contiguous(),
                    "embedding": handle.get_tensor(f"{name}.embedding").float().contiguous(),
                },
                os.path.join(voices_dir, f"{name}.safetensors"),
            )
    shutil.copy(os.path.join(hf_repo_dir, "voices.json"), os.path.join(voices_dir, "voices.json"))
    print(f"Saved {len(index)} voices to {voices_dir}")


def check_reload(output_dir: str):
    model, loading_info = Zonos3MiniForConditionalGeneration.from_pretrained(output_dir, output_loading_info=True)
    missing = [key for key in loading_info["missing_keys"] if not key.endswith("num_batches_tracked")]
    if missing or loading_info["unexpected_keys"] or loading_info["mismatched_keys"]:
        raise ValueError(f"Reloading {output_dir} is not clean: {loading_info}")
    # a fixed prompt: a few text tokens
    input_ids = torch.arange(100, 108)[None]
    with torch.no_grad():
        logits = model.eval()(input_ids=input_ids).logits
    print(f"Reloaded {output_dir} cleanly; logits sum on a fixed prompt: {logits.float().sum().item():.4f}")


def convert(hf_repo_dir: str, output_dir: str, audio_tokenizer_dir: str, audio_tokenizer_repo: str, push_to_hub):
    with open(os.path.join(hf_repo_dir, "config.json"), encoding="utf-8") as f:
        release = json.load(f)
    config = build_config(release)
    model = convert_weights(hf_repo_dir, config)

    generation = release["generation"]
    lm = release["lm"]
    model.generation_config = GenerationConfig(
        do_sample=True,
        temperature=generation["temperature"],
        top_k=generation["topk"],
        top_p=generation["top_p"],
        repetition_penalty=generation["repetition_penalty"],
        # ZONOS3-Mini fields: the frames and codebooks `repetition_penalty` applies to
        repetition_window=generation["repetition_window"],
        repetition_codebooks=generation["repetition_codebooks"],
        # the number of silence frames the prompt ends with
        silence_prefill_frames=3,
        # the release has no frame budget (it generates up to `max_seqlen` rows): 2000 frames at 15 frames per second
        # is ~133 s of audio, well past one sentence
        max_new_tokens=2000,
        eos_token_id=config.eos_token_id,
        pad_token_id=config.pad_token_id,
    )
    model.save_pretrained(output_dir)

    tokenizer = convert_tokenizer(hf_repo_dir, output_dir, lm["condition_names"], lm["condition_bucket_counts"])
    # `processor_config.json` gets an `audio_tokenizer` entry only with `audio_tokenizer_repo`: `from_pretrained` always
    # loads that entry (from the repo's default revision), even when `audio_tokenizer=` is passed
    audio_tokenizer = None
    if audio_tokenizer_repo is not None:
        audio_tokenizer = ZacModel.from_pretrained(audio_tokenizer_dir)
        audio_tokenizer.name_or_path = audio_tokenizer_repo
    processor = Zonos3MiniProcessor(
        Zonos3MiniFeatureExtractor(
            sampling_rate=release["sampling_rate"],
            speaker_sampling_rate=release["speaker_encoder"]["sample_rate"],
            feature_size=release["speaker_encoder"]["num_mel_bins"],
            max_seconds=release["speaker_encoder"]["max_seconds"],
            waveform_scale=release["speaker_encoder"]["waveform_scale"],
        ),
        tokenizer,
        ZacFeatureExtractor.from_pretrained(audio_tokenizer_dir),
        audio_tokenizer=audio_tokenizer,
        chat_template=CHAT_TEMPLATE.strip() + "\n",
        condition_names=lm["condition_names"],
        condition_edges=lm["condition_edges"],
        # the token layout comes from the model config, so `processor_config.json` and `config.json` agree
        num_codebooks=config.num_codebooks,
        audio_stream_eos_id=config.audio_stream_eos_id,
        audio_stream_bos_id=config.audio_stream_bos_id,
        condition_bucket_counts=list(config.condition_bucket_counts),
        reference_max_frames=lm["reference_max_frames"],
        overlap_frames=generation["overlap_frames"],
        decode_context_frames=generation["decode_context_frames"],
        headroom_db=generation["headroom_db"],
        output_limit_dbfs=generation["output_limit_dbfs"],
    )
    processor.save_pretrained(output_dir)
    convert_voices(hf_repo_dir, output_dir)
    print(f"Saved to {output_dir}")
    check_reload(output_dir)

    if push_to_hub:
        model.push_to_hub(push_to_hub, create_pr=True)
        processor.push_to_hub(push_to_hub, create_pr=True)
        # the voices are not loaded by the processor: they are read from `voices/` as in the model doc
        HfApi().upload_folder(
            repo_id=push_to_hub,
            folder_path=os.path.join(output_dir, "voices"),
            path_in_repo="voices",
            create_pr=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert the ZONOS3-Mini release to transformers.")
    parser.add_argument("--hf_repo_dir", required=True, help="Local snapshot of `Zyphra/ZONOS3-Mini-hf`.")
    parser.add_argument("--output_dir", required=True, help="Where to save the converted model and processor.")
    parser.add_argument(
        "--audio_tokenizer_dir", required=True, help="Local ZAC-1 checkpoint converted with `convert_zac_to_hf.py`."
    )
    parser.add_argument(
        "--audio_tokenizer_repo",
        default=None,
        help=(
            "Hub repo of the audio tokenizer the saved processor points to, loadable at its default revision. Without "
            "it the processor config has no audio tokenizer: pass `audio_tokenizer=` to `from_pretrained`."
        ),
    )
    parser.add_argument(
        "--push_to_hub", default=None, help="Optional Hub repo id to open pull requests on with the converted files."
    )
    args = parser.parse_args()
    convert(args.hf_repo_dir, args.output_dir, args.audio_tokenizer_dir, args.audio_tokenizer_repo, args.push_to_hub)
