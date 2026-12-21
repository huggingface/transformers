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

"""
Conversion script to convert the original Qwen3-TTS checkpoint to Hugging Face format.

Usage:

1) Download the original Qwen3-TTS model checkpoint:
```bash
huggingface-cli download Qwen/Qwen3-TTS-12Hz-0.6B-Base --local-dir /path/to/qwen3-tts
```

2) Run conversion script (with optional `push_to_hub` argument):
```bash
python src/transformers/models/qwen3_tts/convert_qwen3_tts_to_hf.py \
    --checkpoint_path /path/to/qwen3-tts \
    --output_dir ./qwen3_tts_hf \
    --push_to_hub your-username/Qwen3-TTS-12Hz-0.6B-Base-HF
```

The processor saved here uses the original Qwen3-TTS-Tokenizer-12Hz checkpoint to encode reference recordings and
decode generated codes; pass a different tokenizer with `--audio_tokenizer_id`. It holds the chat template and the
prompt's codec tokens (languages, built-in speakers). The source `generation_config.json` is kept, with the defaults
of the original's runtime added.
"""

import argparse
import gc
import json
import logging
import re
from pathlib import Path

import torch
from safetensors.torch import load_file

from transformers import (
    AutoModel,
    AutoTokenizer,
    GenerationConfig,
    Qwen3TTSConfig,
    Qwen3TTSFeatureExtractor,
    Qwen3TTSForConditionalGeneration,
    Qwen3TTSProcessor,
)


logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

# The original's prompt layout. `system` messages give the voice instruction, rendered as the original's instruction
# turn. Each `user` message is a text to speak, rendered as the original's speech turn, with an optional recording of
# the voice to clone. An `assistant` message holds a recording: after a first `user` message, the reference whose
# transcript that message is (voice cloning in context); last, the training target. `<|audio_pad|>` marks each
# recording, and the processor lays the turns out as the model's two input streams.
CHAT_TEMPLATE = """
{%- set ns = namespace(instructions=[], turns='') -%}
{%- for message in messages -%}
    {%- set content = message['content'] -%}
    {%- if content is string -%}
        {%- set texts = [content] -%}
        {%- set num_audio = 0 -%}
    {%- else -%}
        {%- set texts = content | selectattr('type', 'equalto', 'text') | map(attribute='text') | list -%}
        {%- set num_audio = content | selectattr('type', 'equalto', 'audio') | list | length -%}
    {%- endif -%}
    {%- if message['role'] == 'system' -%}
        {%- if ns.turns or num_audio -%}
            {{- raise_exception('`system` messages come first and hold text only: the voice instruction.') -}}
        {%- endif -%}
        {%- set ns.instructions = ns.instructions + texts -%}
    {%- elif message['role'] == 'user' -%}
        {%- if texts | length != 1 or num_audio > 1 -%}
            {{- raise_exception('A `user` message holds one `text` item, the text to speak, and at most one `audio` item, the voice to clone.') -}}
        {%- endif -%}
        {%- set ns.turns = ns.turns ~ '<|im_start|>assistant\\n' ~ ('<|audio_pad|>' if num_audio else '') ~ texts[0] ~ '<|im_end|>\\n' -%}
    {%- elif message['role'] == 'assistant' -%}
        {%- if texts or num_audio != 1 -%}
            {{- raise_exception('An `assistant` message holds one `audio` item: the reference recording of the previous `user` text, or the training target.') -}}
        {%- endif -%}
        {%- set ns.turns = ns.turns ~ '<|audio_pad|>' -%}
    {%- else -%}
        {{- raise_exception('Unsupported role for Qwen3-TTS: ' ~ message['role']) -}}
    {%- endif -%}
{%- endfor -%}
{%- if ns.instructions -%}
    {{- '<|im_start|>user\\n' ~ (ns.instructions | join(' ')) ~ '<|im_end|>\\n' -}}
{%- endif -%}
{{- ns.turns -}}
{%- if add_generation_prompt -%}
    {{- '<|im_start|>assistant\\n' -}}
{%- endif -%}
"""


def load_original_checkpoint(checkpoint_path: Path) -> dict[str, torch.Tensor]:
    """Load original checkpoint weights from safetensors file(s)."""
    # Single file checkpoint
    single_file = checkpoint_path / "model.safetensors"
    if single_file.exists():
        logger.info(f"Loading checkpoint from {single_file}")
        return load_file(str(single_file))

    # Sharded checkpoint
    index_path = checkpoint_path / "model.safetensors.index.json"
    if index_path.exists():
        logger.info(f"Loading sharded checkpoint from {checkpoint_path}")
        with open(index_path, "r", encoding="utf-8") as f:
            index = json.load(f)

        state_dict = {}
        shard_files = sorted(set(index["weight_map"].values()))
        for shard_file in shard_files:
            shard_path = checkpoint_path / shard_file
            logger.info(f"Loading shard: {shard_file}")
            shard_dict = load_file(str(shard_path))
            state_dict.update(shard_dict)
        return state_dict

    raise FileNotFoundError(
        f"Could not find 'model.safetensors' or 'model.safetensors.index.json' in {checkpoint_path}"
    )


def create_config_from_checkpoint(
    checkpoint_path: Path, audio_token_id: int, audio_pad_token_id: int
) -> tuple[Qwen3TTSConfig, dict]:
    """
    Create the HF config from the original checkpoint's config.json, and the processor's prompt settings: the codec
    tokens of the prompt (control tokens, languages, built-in speakers), which the processor lays out.
    `audio_token_id` and `audio_pad_token_id` are the tokenizer's ids of the speaker placeholder (which the original
    config does not hold) and of the text stream's padding: the processor takes them from the tokenizer too.
    """
    with open(checkpoint_path / "config.json", "r", encoding="utf-8") as f:
        original_config = json.load(f)

    talker_dict = original_config.get("talker_config", {})
    code_predictor_dict = talker_dict.pop("code_predictor_config", {})

    # The original talker config mixes the language model's architecture with codec/speaker metadata. The
    # architecture becomes a standard Qwen3 `text_config`; the metadata the model reads moves to the top-level
    # `Qwen3TTSConfig`, and the prompt's codec tokens to the processor.
    keys_to_keep_text = {
        "vocab_size",
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "hidden_act",
        "max_position_embeddings",
        "initializer_range",
        "rms_norm_eps",
        "use_cache",
        "tie_word_embeddings",
        "attention_bias",
        "use_sliding_window",
        "sliding_window",
        "max_window_layers",
        "layer_types",
        "attention_dropout",
    }
    keys_to_keep_top_level = {"num_code_groups", "text_hidden_size", "codec_eos_token_id", "text_vocab_size"}
    prompt_settings = {
        "num_code_groups": talker_dict["num_code_groups"],
        "language_ids": talker_dict.get("codec_language_id") or {},
        "speaker_ids": talker_dict.get("spk_id") or {},
        "speaker_dialects": {
            speaker: dialect for speaker, dialect in (talker_dict.get("spk_is_dialect") or {}).items() if dialect
        },
        "codec_pad_token_id": talker_dict["codec_pad_id"],
        "codec_bos_token_id": talker_dict["codec_bos_id"],
        "codec_eos_token_id": talker_dict["codec_eos_token_id"],
        "codec_think_token_id": talker_dict["codec_think_id"],
        "codec_nothink_token_id": talker_dict["codec_nothink_id"],
        "codec_think_bos_token_id": talker_dict["codec_think_bos_id"],
        "codec_think_eos_token_id": talker_dict["codec_think_eos_id"],
        # the original's CustomVoice and VoiceDesign modes pass the whole text in the prompt, its voice cloning does not
        "non_streaming_mode": original_config["tts_model_type"] in ("custom_voice", "voice_design"),
    }
    keys_to_keep_code_predictor = keys_to_keep_text | {"num_code_groups"}

    text_filtered = {k: v for k, v in talker_dict.items() if k in keys_to_keep_text}
    top_level = {k: v for k, v in talker_dict.items() if k in keys_to_keep_top_level}
    code_predictor_filtered = {k: v for k, v in code_predictor_dict.items() if k in keys_to_keep_code_predictor}

    # Canonical RoPE parameters take precedence; legacy scaling and theta are independent inputs.
    for source, filtered in (
        (talker_dict, text_filtered),
        (code_predictor_dict, code_predictor_filtered),
    ):
        rope_params = source.get("rope_parameters")
        if rope_params is not None:
            filtered["rope_parameters"] = dict(rope_params)
        else:
            rope_params = dict(source.get("rope_scaling") or {})
            if source.get("rope_theta") is not None:
                rope_params["rope_theta"] = source["rope_theta"]
            if rope_params:
                filtered["rope_parameters"] = rope_params
        # Legacy `rope_scaling` names the type `type`; the canonical key is `rope_type`.
        if "type" in filtered.get("rope_parameters", {}):
            legacy_type = filtered["rope_parameters"].pop("type")
            filtered["rope_parameters"].setdefault("rope_type", legacy_type)

    # The original talker applies mRoPE, but feeds identical position ids to all three sections, so every
    # frequency sees the same position as in standard 1D RoPE. The language model is therefore a plain Qwen3
    # model and the mRoPE-only fields are dropped.
    if "rope_parameters" in text_filtered:
        for key in ("mrope_section", "interleaved", "mrope_interleaved"):
            text_filtered["rope_parameters"].pop(key, None)

    # The original records the reference audio's sampling rate here; the feature extractor owns it instead.
    speaker_encoder_dict = original_config.get("speaker_encoder_config")
    if speaker_encoder_dict is not None:
        speaker_encoder_dict = {k: v for k, v in speaker_encoder_dict.items() if k != "sample_rate"}

    config = Qwen3TTSConfig(
        text_config={"model_type": "qwen3", **text_filtered},
        code_predictor_config=code_predictor_filtered,
        speaker_encoder_config=speaker_encoder_dict,
        audio_pad_token_id=audio_pad_token_id,
        audio_token_id=audio_token_id,
        **top_level,
    )

    return config, prompt_settings


def convert_processor(
    checkpoint_path: Path,
    output_path: Path,
    tokenizer,
    audio_tokenizer_id: str,
    prompt_settings: dict,
    push_to_hub: str | None,
):
    """Build the processor and record which audio tokenizer encodes and decodes this model's codes.

    The tokenizer's weights are not copied into the checkpoint: saving the processor stores only its class and
    repository id, and `from_pretrained` loads the tokenizer from there.
    """
    logger.info(f"Loading audio tokenizer from {audio_tokenizer_id}")
    audio_tokenizer = AutoModel.from_pretrained(audio_tokenizer_id)

    # The original checkpoint carries the padding settings the feature extractor should keep; the rest of its
    # fields fall back to the class defaults.
    processor = Qwen3TTSProcessor(
        feature_extractor=Qwen3TTSFeatureExtractor.from_pretrained(str(checkpoint_path)),
        tokenizer=tokenizer,
        audio_tokenizer=audio_tokenizer,
        chat_template=CHAT_TEMPLATE.strip() + "\n",
        **prompt_settings,
    )

    logger.info(f"Saving processor to {output_path}")
    processor.save_pretrained(str(output_path))

    if push_to_hub:
        processor.push_to_hub(push_to_hub)


def convert_checkpoint(checkpoint_path, output_dir, push_to_hub, bfloat16, max_shard_size, audio_tokenizer_id):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    logger.info("Creating config from checkpoint")
    # prompts are left-padded for generation, also when a pipeline batches them
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_path), padding_side="left")
    audio_token_id = tokenizer.convert_tokens_to_ids(Qwen3TTSProcessor.audio_token)
    audio_pad_token_id = tokenizer.convert_tokens_to_ids(Qwen3TTSProcessor.text_pad_token)
    config, prompt_settings = create_config_from_checkpoint(Path(checkpoint_path), audio_token_id, audio_pad_token_id)
    config.save_pretrained(str(output_path))

    logger.info(f"Loading checkpoint from {checkpoint_path}")
    original_state_dict = load_original_checkpoint(Path(checkpoint_path))
    logger.info(f"Number of parameters in original state dict: {len(original_state_dict)}")

    # Original key prefix -> converted key prefix, first match wins. `Qwen3TTSForConditionalGeneration` holds the
    # base `model` (language model, text embedding/projection, speaker encoder), the first-codebook `lm_head`, and
    # the residual-codebook `code_predictor`.
    #   * The talker's codec embedding is the language model's input embedding, `embed_tokens`; the residual
    #     codebooks' embeddings (a `ModuleList`) move from the code predictor to the base model's `codec_embedding`,
    #     which the code predictor ties to.
    #   * The text projection reuses Voxtral's `MultiModalProjector` (`linear_1` / `linear_2` instead of
    #     `linear_fc1` / `linear_fc2`).
    key_renames = [
        (r"^talker\.model\.codec_embedding\.", "model.language_model.embed_tokens."),
        (r"^talker\.model\.text_embedding\.", "model.text_embedding."),
        (r"^talker\.model\.", "model.language_model."),
        (r"^talker\.text_projection\.linear_fc(\d)\.", r"model.text_projection.linear_\1."),
        (r"^talker\.codec_head\.", "lm_head."),
        (r"^talker\.code_predictor\.model\.codec_embedding\.", "model.codec_embedding."),
        (r"^talker\.code_predictor\.", "code_predictor."),
        (r"^speaker_encoder\.", "model.speaker_encoder."),
    ]
    converted_state_dict = {}
    for key, value in original_state_dict.items():
        new_key = key
        for pattern, replacement in key_renames:
            new_key, count = re.subn(pattern, replacement, key)
            if count:
                break
        converted_state_dict[new_key] = value

    # The code predictor projects every codec group with a single fused `nn.Linear` of shape
    # `((num_code_groups - 1) * vocab_size, hidden_size)` rather than a `ModuleList` of per-group
    # heads, so the checkpoint's `lm_head.{i}.weight` tensors are concatenated in group order.
    # `forward` slices each codebook's rows out of the fused weight.
    lm_head_keys = sorted(
        (key for key in converted_state_dict if key.startswith("code_predictor.lm_head.")),
        key=lambda key: int(key.split(".")[-2]),
    )
    converted_state_dict["code_predictor.lm_head.weight"] = torch.cat(
        [converted_state_dict.pop(key) for key in lm_head_keys], dim=0
    )

    if bfloat16:
        dtype = torch.bfloat16
    else:
        dtype = torch.float32
    logger.info(f"Creating model with dtype {dtype}")
    # Loading through `from_pretrained` builds the model on the meta device and assigns the converted tensors, so
    # the weights are held once rather than twice (the 1.7B checkpoints would not fit in 16 GB of RAM otherwise).
    model = Qwen3TTSForConditionalGeneration.from_pretrained(
        None, config=config, state_dict=converted_state_dict, dtype=dtype
    )
    del converted_state_dict, original_state_dict
    gc.collect()

    # The original's sampling settings, and its runtime's defaults: generation stops at the end-of-audio token after
    # at least two frames, the codec's control tokens are never generated, and `generate` returns the padded audio codes
    # with their mask, which `processor.decode` takes as they are.
    generation_config_path = Path(checkpoint_path) / "generation_config.json"
    generation_config = (
        GenerationConfig.from_pretrained(str(checkpoint_path))
        if generation_config_path.exists()
        else GenerationConfig()
    )
    vocab_size = config.text_config.vocab_size
    generation_config.update(
        eos_token_id=config.codec_eos_token_id,
        pad_token_id=config.codec_eos_token_id,
        min_new_tokens=2,
        suppress_tokens=[
            token for token in range(vocab_size - 1024, vocab_size) if token != config.codec_eos_token_id
        ],
        return_dict_in_generate=True,
    )
    model.generation_config = generation_config

    logger.info(f"Saving model to {output_path}")
    model.save_pretrained(str(output_path), max_shard_size=max_shard_size)

    if push_to_hub:
        logger.info(f"Pushing to Hub: {push_to_hub}")
        model.push_to_hub(push_to_hub, max_shard_size=max_shard_size)

    convert_processor(Path(checkpoint_path), output_path, tokenizer, audio_tokenizer_id, prompt_settings, push_to_hub)

    logger.info("Verifying conversion by reloading model")
    del model
    gc.collect()
    reloaded = Qwen3TTSForConditionalGeneration.from_pretrained(str(output_path))
    logger.info(f"Model reloaded successfully with {sum(p.numel() for p in reloaded.parameters())} parameters")
    logger.info("Conversion complete!")


def main():
    parser = argparse.ArgumentParser(description="Convert Qwen3-TTS checkpoint to Hugging Face format")
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        required=True,
        help="Path to the original Qwen3-TTS checkpoint directory",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory to save the converted checkpoint",
    )
    parser.add_argument(
        "--push_to_hub",
        type=str,
        default=None,
        help="Repository ID for pushing to Hub (e.g., 'username/Qwen3-TTS-12Hz-0.6B-Base-HF')",
    )
    parser.add_argument(
        "--float32",
        action="store_true",
        help="Whether to use float32 precision. Default is bfloat16.",
    )
    parser.add_argument(
        "--max_shard_size",
        type=str,
        default="2.5GB",
        help="Maximum shard size for safetensors files.",
    )
    parser.add_argument(
        "--audio_tokenizer_id",
        type=str,
        default="Qwen/Qwen3-TTS-Tokenizer-12Hz",
        help="Repository ID of the audio tokenizer the processor should decode with.",
    )
    args = parser.parse_args()

    convert_checkpoint(
        checkpoint_path=args.checkpoint_path,
        output_dir=args.output_dir,
        push_to_hub=args.push_to_hub,
        bfloat16=not args.float32,
        max_shard_size=args.max_shard_size,
        audio_tokenizer_id=args.audio_tokenizer_id,
    )


if __name__ == "__main__":
    main()
