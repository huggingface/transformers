#!/usr/bin/env python
# Copyright 2026 The HuggingFace Inc. team.
# Licensed under the Apache License, Version 2.0.
"""Prepare the 65,536-token vocabulary for a converted RWKV-7S Safetensors checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import shutil
from contextlib import ExitStack
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import AddedToken, Tokenizer, decoders, models, processors

from transformers import AutoTokenizer, GenerationConfig, Rwkv7sConfig, RwkvTokenizer


_pth2st = importlib.import_module(f"{__package__ + '.' if __package__ else ''}rwkv_pth2st")
GENERATION_CONFIGS = _pth2st.GENERATION_CONFIGS
TOKENIZER_FILE = _pth2st.TOKENIZER_FILE
TOKENIZER_REPO = _pth2st.TOKENIZER_REPO
TOKENIZER_REVISION = _pth2st.TOKENIZER_REVISION
TOKENIZER_SHA256 = _pth2st.TOKENIZER_SHA256
CHAT_TEMPLATE = Path(__file__).with_name("rwkv7s_chat_template.jinja")
BASE_VOCAB_SIZE = 65530
VOCAB_SIZE = 65536
BOS = "<|endoftext|>"
IM_START = "<|im_start|>"
EOS = "<|im_end|>"
CHAT_TOKENS = (IM_START, EOS, "<think>", "</think>")
RESERVED_TOKENS = ("<|reserved_65534|>", "<|reserved_65535|>")
SPECIAL_IDS = {0, 65530, 65531}
VOCAB_WEIGHTS = ("model.embed_tokens.weight", "lm_head.weight")


def build_rwkv7s_tokenizer(tokenizer_source: Path | None, context_length: int) -> RwkvTokenizer:
    if context_length <= 0:
        raise ValueError("context_length must be positive.")
    if tokenizer_source is None:
        tokenizer_source = Path(
            hf_hub_download(repo_id=TOKENIZER_REPO, filename=TOKENIZER_FILE, revision=TOKENIZER_REVISION)
        )
    if tokenizer_source.is_dir():
        tokenizer_source = tokenizer_source / "tokenizer.json"

    source_bytes = tokenizer_source.read_bytes()
    source = json.loads(source_bytes)
    if tokenizer_source.name == TOKENIZER_FILE or "model" not in source:
        digest = hashlib.sha256(source_bytes).hexdigest()
        if digest != TOKENIZER_SHA256:
            raise ValueError(f"RWKV World vocabulary SHA-256 mismatch: expected {TOKENIZER_SHA256}, got {digest}.")
        vocab = source
    else:
        model = source["model"]
        if model["type"] != "RwkvTrie":
            raise ValueError(f"Expected an RwkvTrie model in {tokenizer_source}, got {model['type']}.")
        vocab = model["vocab"]
    if len(vocab) != BASE_VOCAB_SIZE or set(vocab.values()) != set(range(BASE_VOCAB_SIZE)) or vocab.get(BOS) != 0:
        raise ValueError("RWKV-7S requires World vocabulary IDs 0 through 65529 with <|endoftext|> at ID 0.")

    backend = Tokenizer(models.RwkvTrie(vocab))
    backend.add_tokens(
        [AddedToken(BOS, special=True, normalized=False)]
        + [
            AddedToken(token, special=token in (IM_START, EOS), normalized=False)
            for token in CHAT_TOKENS + RESERVED_TOKENS
        ]
    )
    backend.decoder = decoders.ByteLevel()
    backend.post_processor = processors.TemplateProcessing(
        single=f"{BOS} $A",
        pair=f"{BOS} $A $B",
        special_tokens=[(BOS, 0)],
    )
    tokenizer = RwkvTokenizer(
        tokenizer_object=backend,
        bos_token=BOS,
        eos_token=EOS,
        pad_token=BOS,
        extra_special_tokens=[IM_START],
        model_max_length=context_length,
        clean_up_tokenization_spaces=False,
    )
    tokenizer.chat_template = CHAT_TEMPLATE.read_text(encoding="utf-8")
    return tokenizer


def validate_rwkv7s_tokenizer(tokenizer: RwkvTokenizer) -> None:
    if type(tokenizer) is not RwkvTokenizer:
        raise ValueError(f"Expected RwkvTokenizer, got {type(tokenizer).__name__}.")
    if tokenizer.vocab_size != BASE_VOCAB_SIZE or len(tokenizer) != VOCAB_SIZE:
        raise ValueError("RWKV-7S requires a 65,530-token trie and a 65,536-token total vocabulary.")
    if set(tokenizer.get_vocab().values()) != set(range(VOCAB_SIZE)):
        raise ValueError("RWKV-7S vocabulary IDs must be contiguous from 0 through 65535.")
    token_ids = tokenizer.convert_tokens_to_ids([BOS, *CHAT_TOKENS, *RESERVED_TOKENS])
    if token_ids != [0, *range(BASE_VOCAB_SIZE, VOCAB_SIZE)]:
        raise ValueError(f"Unexpected RWKV-7S marker IDs: {token_ids}.")
    special_ids = (tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id, tokenizer.unk_token_id)
    if special_ids != (0, 65531, 0, None) or set(tokenizer.all_special_ids) != SPECIAL_IDS:
        raise ValueError("RWKV-7S requires BOS/PAD=0, EOS=65531, no UNK, and special IDs 0, 65530, and 65531.")
    unsplit = tokenizer.encode(f"{IM_START}hi", add_special_tokens=False, split_special_tokens=False)
    split = tokenizer.encode(f"{IM_START}hi", add_special_tokens=False, split_special_tokens=True)
    if unsplit[:1] != [65530] or 65530 in split:
        raise ValueError("RWKV-7S <|im_start|> must split into World pieces only when split_special_tokens=True.")
    for text in ("RWKV-7S tokenizer", " hello\n", "你好，世界！", "a\x00b\t\r\n"):
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        if tokenizer.decode(token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) != text:
            raise ValueError(f"RWKV-7S tokenizer failed a byte-preserving round trip for {text!r}.")


def apply_rwkv7s_vocabulary(
    checkpoint_dir: Path,
    output_dir: Path | None = None,
    *,
    tokenizer_source: Path | None = None,
    context_length: int | None = None,
) -> Path:
    """Initialize the RWKV-7S vocabulary rows and save the matching tokenizer and generation profiles."""
    target_dir = checkpoint_dir if output_dir is None else output_dir
    in_place = target_dir.resolve() == checkpoint_dir.resolve()
    config_dict, _ = Rwkv7sConfig.get_config_dict(checkpoint_dir, local_files_only=True)
    if config_dict.get("model_type") != "rwkv7s":
        raise ValueError("The input checkpoint must have model_type='rwkv7s'.")
    config = Rwkv7sConfig.from_pretrained(checkpoint_dir, local_files_only=True)
    if config.vocab_size != VOCAB_SIZE:
        raise ValueError(f"RWKV-7S requires a checkpoint with vocab_size={VOCAB_SIZE}, got {config.vocab_size}.")
    config.bos_token_id = config.pad_token_id = 0
    config.eos_token_id = 65531
    config.architectures = ["Rwkv7sForCausalLM"]
    if context_length is not None:
        config.context_length = context_length

    if tokenizer_source is None and (checkpoint_dir / "tokenizer.json").is_file():
        tokenizer_source = checkpoint_dir
    tokenizer = build_rwkv7s_tokenizer(tokenizer_source, config.context_length)
    validate_rwkv7s_tokenizer(tokenizer)
    trie = tokenizer.backend_tokenizer.model
    piece_ids = [[piece.id for piece in trie.tokenize(token)] for token in CHAT_TOKENS]

    index_path = checkpoint_dir / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        if not set(VOCAB_WEIGHTS).issubset(weight_map):
            raise ValueError(f"{index_path} must index both RWKV-7S vocabulary weights.")
        weight_files = {name: weight_map[name] for name in VOCAB_WEIGHTS}
        passthrough = set(weight_map.values()) - set(weight_files.values()) | {index_path.name}
    else:
        weight_files = dict.fromkeys(VOCAB_WEIGHTS, "model.safetensors")
        passthrough = set()
    if (checkpoint_dir / "topology_manifest.safetensors").is_file():
        passthrough.add("topology_manifest.safetensors")
    provenance_path = checkpoint_dir / "PROVENANCE.json"

    target_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target_dir) as staging_dir, ExitStack() as stack:
        staging = Path(staging_dir)
        config.save_pretrained(staging)
        for filename, parameters in GENERATION_CONFIGS.items():
            GenerationConfig(bos_token_id=0, pad_token_id=0, eos_token_id=[65531, 0], **parameters).save_pretrained(
                staging, config_file_name=filename
            )
        tokenizer.save_pretrained(staging)
        validate_rwkv7s_tokenizer(
            AutoTokenizer.from_pretrained(staging, local_files_only=True, trust_remote_code=False)
        )

        if provenance_path.is_file():
            provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
            provenance["vocabulary"] = {
                "special_tokens": {BOS: 0, IM_START: 65530, EOS: 65531},
                "thinking_tokens": {"<think>": 65532, "</think>": 65533},
                "reserved_tokens": dict(zip(RESERVED_TOKENS, (65534, 65535))),
                "eos_token_id": 65531,
                "bos_token_id": 0,
                "pad_token_id": 0,
            }
            (staging / provenance_path.name).write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")

        if not in_place:
            for name in sorted(passthrough):
                source, destination = checkpoint_dir / name, staging / name
                try:
                    os.link(source, destination)
                except OSError:
                    shutil.copy2(source, destination)

        replacements = {}
        for filename in sorted(set(weight_files.values())):
            with safe_open(checkpoint_dir / filename, framework="pt") as shard:
                tensors = {name: shard.get_tensor(name) for name in shard.keys()}
                metadata = shard.metadata()
            for name, weight_file in weight_files.items():
                if weight_file != filename:
                    continue
                if name not in tensors or tensors[name].ndim != 2 or tensors[name].shape[0] != VOCAB_SIZE:
                    raise ValueError(f"{filename} must contain a {VOCAB_SIZE}-row matrix for {name}.")
                weight = tensors[name].clone()
                tensors[name] = weight
                for row, pieces in enumerate(piece_ids, BASE_VOCAB_SIZE):
                    weight[row] = weight[pieces].float().mean(dim=0).to(weight.dtype)
                weight[BASE_VOCAB_SIZE + len(CHAT_TOKENS) :].zero_()
            with NamedTemporaryFile(dir=target_dir, prefix=f".{filename}.", delete=False) as temporary:
                temporary_path = Path(temporary.name)
            stack.callback(temporary_path.unlink, missing_ok=True)
            save_file(tensors, temporary_path, metadata=metadata)
            os.chmod(temporary_path, (checkpoint_dir / filename).stat().st_mode & 0o777)
            replacements[filename] = temporary_path
            del tensors, weight

        for name, path in replacements.items():
            os.replace(path, target_dir / name)
        for path in staging.iterdir():
            os.replace(path, target_dir / path.name)
        if not in_place:
            current_files = passthrough | set(replacements)
            for path in (*target_dir.glob("model*.safetensors"), target_dir / index_path.name):
                if path.name not in current_files and (path.is_file() or path.is_symlink()):
                    path.unlink()
        for name in ("special_tokens_map.json", "added_tokens.json"):
            (target_dir / name).unlink(missing_ok=True)

    return target_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path, nargs="?", help="Defaults to updating the input checkpoint in place.")
    parser.add_argument("--tokenizer-source", type=Path)
    parser.add_argument("--context-length", type=int)
    args = parser.parse_args()
    apply_rwkv7s_vocabulary(
        args.checkpoint, args.output, tokenizer_source=args.tokenizer_source, context_length=args.context_length
    )


if __name__ == "__main__":
    main()
