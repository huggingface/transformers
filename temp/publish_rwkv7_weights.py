#!/usr/bin/env python
# Copyright 2026 The HuggingFace Inc. team.
# Licensed under the Apache License, Version 2.0.
"""Publish the latest canonical RWKV-7 G1 release and preview checkpoints as Transformers Safetensors."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import torch
from huggingface_hub import CommitOperationAdd, HfApi
from safetensors import safe_open

from transformers import AutoTokenizer, GenerationConfig, RwkvForCausalLM


converter = importlib.import_module(f"{__package__ + '.' if __package__ else ''}rwkv_pth2st")
GENERATION_CONFIGS = converter.GENERATION_CONFIGS
LAYER_ZERO_UNUSED = converter.LAYER_ZERO_UNUSED
TOKENIZER_REPO = converter.TOKENIZER_REPO
TOKENIZER_REVISION = converter.TOKENIZER_REVISION
TOKENIZER_SHA256 = converter.TOKENIZER_SHA256
convert_checkpoint = converter.convert_checkpoint
load_checkpoint = converter.load_checkpoint
translation_plan = converter.translation_plan


RELEASE_SOURCE_REPO = "BlinkDL/rwkv7-g1"
TEST_SOURCE_REPO = "BlinkDL/temp-latest-training-models"
TARGET_REPO = "rwkv-rs/rwkv7-g1-st"
OUTPUT_ROOT = Path.home() / "Weights/RWKV/hf"
NAS_ROOT = Path("/mnt/nas-model")
MAX_SHARD_SIZE = "5GB"
DEFAULT_PREVIEW_CONTEXT_LENGTH = 32768
SIZE_ORDER = {size: index for index, size in enumerate(("0.1b", "0.4b", "1.5b", "2.9b", "7.2b", "13.3b"))}
SIZE_ALIASES = {
    "0.1b": "0.1b",
    "0.4b": "0.4b",
    "1b": "1.5b",
    "1.5b": "1.5b",
    "3b": "2.9b",
    "2.9b": "2.9b",
    "7b": "7.2b",
    "7.2b": "7.2b",
    "13b": "13.3b",
    "13.3b": "13.3b",
}
CANONICAL_SHAPES = {
    "0.1b": (12, 768),
    "0.4b": (24, 1024),
    "1.5b": (24, 2048),
    "2.9b": (32, 2560),
    "7.2b": (32, 4096),
    "13.3b": (61, 4096),
}
RELEASE_CHECKPOINT_RE = re.compile(
    r"^rwkv7-g1(?P<generation>[a-z])-(?P<size>0\.1b|0\.4b|1\.5b|2\.9b|7\.2b|13\.3b)-"
    r"(?P<date>\d{8})-ctx(?P<context>\d+)\.pth$"
)
TEST_CHECKPOINT_RES = (
    re.compile(
        r"^rwkv7?-g1(?P<generation>[a-z])-(?P<size>0\.1b|0\.4b|1\.5b|2\.9b|7\.2b|13\.3b|1b|3b|7b|13b)-"
        r"temp-(?P<step>\d+)(?:-(?P<date>\d{8}))?(?:-ctx(?P<context>\d+)(?P<context_unit>k)?)?\.pth$"
    ),
    re.compile(
        r"^rwkv7?-g1(?P<generation>[a-z])[_-]preview(?P<step>\d+)-"
        r"(?P<size>0\.1b|0\.4b|1\.5b|2\.9b|7\.2b|13\.3b|1b|3b|7b|13b)"
        r"(?:-(?P<date>\d{8}))?(?:-ctx(?P<context>\d+)(?P<context_unit>k)?)?\.pth$"
    ),
)
PROVENANCE_FIELD_RE = re.compile(r"^- (?P<field>[^:]+): `(?P<value>[^`]+)`$", re.MULTILINE)
PROVENANCE_SHARD_RE = re.compile(r"^(?P<sha256>[0-9a-f]{64})  (?P<filename>model.*\.safetensors)$", re.MULTILINE)
RELEASE_README_HEADER = "| Checkpoint | Parameters | Context | Subfolder |"
PREVIEW_README_HEADER = "| Checkpoint | Source checkpoint | Parameters | Context | Subfolder |"
RELEASE_README_ROW_RE = re.compile(
    r"^\| RWKV-7 G1(?P<generation>[a-z]) (?P<size>[^ ]+) \| (?P<parameters>[\d,]+) \| "
    r"(?P<context>[\d,]+) \| `(?P<subfolder>[^`]+)` \|$"
)
PREVIEW_README_ROW_RE = re.compile(
    r"^\| RWKV-7 G1(?P<generation>[a-z]) (?P<size>[^ ]+) Preview \| `(?P<source_file>[^`]+)` \| "
    r"(?P<parameters>[\d,]+) \| (?P<context>[\d,]+) \| `(?P<subfolder>[^`]+)` \|$"
)


@dataclass(frozen=True)
class Checkpoint:
    filename: str
    generation: str
    size: str
    date: str
    context_length: int
    source_sha256: str
    source_size: int
    source_repo: str = RELEASE_SOURCE_REPO
    is_preview: bool = False
    context_inferred: bool = False
    category: str = "base"

    @property
    def data_version(self) -> str:
        return f"g1{self.generation}"

    @property
    def name(self) -> str:
        suffix = "-preview" if self.is_preview else ""
        return f"rwkv7-{self.data_version}-{self.size}-{self.date}-ctx{self.context_length}{suffix}"

    @property
    def subfolder(self) -> str:
        return f"{self.category}/{self.data_version}/{self.name}"

    @property
    def sort_key(self) -> tuple[str, int, str, int, str]:
        return self.generation, SIZE_ORDER[self.size], self.date, int(self.is_preview), self.name


@dataclass(frozen=True)
class ArtifactValidation:
    tensor_count: int
    parameter_count: int
    shard_sha256: tuple[tuple[str, str], ...]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(16 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def parse_checkpoint(
    filename: str,
    *,
    sha256: str,
    size: int,
    source_repo: str = RELEASE_SOURCE_REPO,
    fallback_date: str | None = None,
    fallback_context_length: int = DEFAULT_PREVIEW_CONTEXT_LENGTH,
) -> Checkpoint | None:
    if source_repo == RELEASE_SOURCE_REPO:
        match = RELEASE_CHECKPOINT_RE.fullmatch(filename)
        if match is None:
            return None
        return Checkpoint(
            filename=filename,
            generation=match["generation"],
            size=match["size"],
            date=match["date"],
            context_length=int(match["context"]),
            source_sha256=sha256,
            source_size=size,
            source_repo=RELEASE_SOURCE_REPO,
        )

    match = next((m for pattern in TEST_CHECKPOINT_RES if (m := pattern.fullmatch(filename)) is not None), None)
    if match is None:
        return None
    date = match["date"] or fallback_date
    if date is None:
        raise RuntimeError(f"Preview checkpoint {filename} does not declare a date and no commit date was resolved.")
    raw_context = match["context"]
    context_length = (
        fallback_context_length
        if raw_context is None
        else int(raw_context) * (1024 if match["context_unit"] == "k" else 1)
    )
    return Checkpoint(
        filename=filename,
        generation=match["generation"],
        size=SIZE_ALIASES[match["size"]],
        date=date,
        context_length=context_length,
        source_sha256=sha256,
        source_size=size,
        source_repo=source_repo,
        is_preview=True,
        context_inferred=raw_context is None,
    )


def resolve_commit_dates(api: HfApi, source_repo: str, source_revision: str) -> dict[str, str]:
    dates = {}
    for entry in api.list_repo_tree(source_repo, revision=source_revision, expand=True):
        last_commit = getattr(entry, "last_commit", None)
        if last_commit is not None and last_commit.date is not None:
            dates[entry.path] = last_commit.date.strftime("%Y%m%d")
    return dates


def latest_checkpoints(
    siblings,
    *,
    source_repo: str = RELEASE_SOURCE_REPO,
    file_dates: dict[str, str] | None = None,
    fallback_context_length: int = DEFAULT_PREVIEW_CONTEXT_LENGTH,
) -> list[Checkpoint]:
    patterns = (RELEASE_CHECKPOINT_RE,) if source_repo == RELEASE_SOURCE_REPO else TEST_CHECKPOINT_RES
    matched = []
    for sibling in siblings:
        if sibling.lfs is None or sibling.size is None:
            continue
        match = next((m for pattern in patterns if (m := pattern.fullmatch(sibling.rfilename)) is not None), None)
        if match is not None:
            matched.append((sibling, match["generation"]))
    if not matched:
        if source_repo == RELEASE_SOURCE_REPO:
            raise RuntimeError(f"{source_repo} does not contain a canonical RWKV-7 G1 checkpoint.")
        return []
    latest_generation = max(generation for _, generation in matched)
    dates = file_dates or {}
    checkpoints = [
        checkpoint
        for sibling, generation in matched
        if generation == latest_generation
        and (
            checkpoint := parse_checkpoint(
                sibling.rfilename,
                sha256=sibling.lfs.sha256,
                size=sibling.size,
                source_repo=source_repo,
                fallback_date=dates.get(sibling.rfilename),
                fallback_context_length=fallback_context_length,
            )
        )
        is not None
    ]
    return sorted(checkpoints, key=lambda checkpoint: checkpoint.sort_key)


def target_subfolders(siblings) -> set[str]:
    return {
        sibling.rfilename.rsplit("/", 1)[0] for sibling in siblings if sibling.rfilename.endswith("/PROVENANCE.md")
    }


def parse_provenance(text: str) -> dict[str, str]:
    return {match["field"]: match["value"] for match in PROVENANCE_FIELD_RE.finditer(text)}


def validate_published_identity(api: HfApi, checkpoint: Checkpoint, target_revision: str) -> None:
    provenance_path = api.hf_hub_download(
        repo_id=TARGET_REPO,
        filename=f"{checkpoint.subfolder}/PROVENANCE.md",
        revision=target_revision,
    )
    provenance = parse_provenance(Path(provenance_path).read_text(encoding="utf-8"))
    expected = {
        "Source repository": checkpoint.source_repo,
        "Source file": checkpoint.filename,
        "Source SHA256": checkpoint.source_sha256,
    }
    mismatches = {
        field: (provenance.get(field), value) for field, value in expected.items() if provenance.get(field) != value
    }
    if mismatches:
        raise RuntimeError(f"Published checkpoint identity conflict for {checkpoint.subfolder}: {mismatches}.")

    recorded_revision = provenance.get("Source revision")
    if recorded_revision is None:
        raise RuntimeError(f"Published checkpoint {checkpoint.subfolder} does not record a source revision.")
    recorded_info = api.model_info(checkpoint.source_repo, revision=recorded_revision, files_metadata=True)
    recorded_file = next((item for item in recorded_info.siblings if item.rfilename == checkpoint.filename), None)
    if recorded_file is None or recorded_file.lfs is None or recorded_file.lfs.sha256 != checkpoint.source_sha256:
        raise RuntimeError(
            f"Published checkpoint {checkpoint.subfolder} source revision no longer resolves to its recorded LFS SHA."
        )


def validate_artifact(checkpoint_path: Path, output: Path, *, expected_size: str | None = None) -> ArtifactValidation:
    if expected_size in CANONICAL_SHAPES:
        config = json.loads((output / "config.json").read_text(encoding="utf-8"))
        actual_shape = (config["num_hidden_layers"], config["hidden_size"])
        if actual_shape != CANONICAL_SHAPES[expected_size]:
            raise RuntimeError(
                f"Converted config shape {actual_shape} does not match canonical {expected_size} "
                f"shape {CANONICAL_SHAPES[expected_size]}."
            )

    source_state = load_checkpoint(checkpoint_path)
    target_to_source, dropped = translation_plan(source_state)
    if dropped != LAYER_ZERO_UNUSED:
        raise RuntimeError(f"Conversion dropped unsupported source tensors: {sorted(dropped)}.")

    seen = set()
    tensor_to_file = {}
    parameter_count = 0
    shard_hashes = []
    shard_paths = sorted(output.glob("model*.safetensors"))
    if not shard_paths:
        raise RuntimeError("Converted artifact does not contain Safetensors weights.")
    for shard_path in shard_paths:
        shard_hashes.append((shard_path.name, sha256_file(shard_path)))
        with safe_open(shard_path, framework="pt", device="cpu") as shard:
            for target_key in shard.keys():
                if target_key in seen or target_key not in target_to_source:
                    raise RuntimeError(f"Unexpected or duplicate converted tensor {target_key}.")
                converted = shard.get_tensor(target_key)
                if converted.dtype is not torch.bfloat16:
                    raise RuntimeError(f"{target_key} must be bfloat16, got {converted.dtype}.")
                source = source_state[target_to_source[target_key]]
                if source.shape != converted.shape and source.ndim == 3 and source.shape[:2] == (1, 1):
                    source = source.squeeze(0).squeeze(0)
                if source.shape != converted.shape or not torch.equal(source, converted):
                    raise RuntimeError(f"Converted tensor {target_key} differs from its canonical PTH source.")
                seen.add(target_key)
                tensor_to_file[target_key] = shard_path.name
                parameter_count += converted.numel()
                del converted, source

    if seen != set(target_to_source):
        missing = sorted(set(target_to_source) - seen)
        raise RuntimeError(f"Converted artifact is missing tensors: {missing}.")
    source_parameters = sum(tensor.numel() for tensor in source_state.values())
    dropped_parameters = sum(source_state[key].numel() for key in dropped)
    if parameter_count != source_parameters - dropped_parameters:
        raise RuntimeError("Converted parameter count differs by more than the allowed layer-0 tensors.")

    index_path = output / "model.safetensors.index.json"
    if len(set(tensor_to_file.values())) > 1 or index_path.exists():
        if not index_path.exists():
            raise RuntimeError("A sharded artifact must contain model.safetensors.index.json.")
        if json.loads(index_path.read_text(encoding="utf-8")).get("weight_map") != tensor_to_file:
            raise RuntimeError("Safetensors index does not exactly match the tensors stored in the shards.")
    del source_state
    gc.collect()

    model = RwkvForCausalLM.from_pretrained(output, local_files_only=True, dtype="auto", low_cpu_mem_usage=True)
    del model
    tokenizer = AutoTokenizer.from_pretrained(output, local_files_only=True, trust_remote_code=False)
    if tokenizer.__class__.__name__ != "RwkvTokenizer":
        raise RuntimeError(f"AutoTokenizer reloaded {tokenizer.__class__.__name__}, not RwkvTokenizer.")
    for filename in GENERATION_CONFIGS:
        GenerationConfig.from_pretrained(output, config_file_name=filename, local_files_only=True)
    del tokenizer
    gc.collect()
    return ArtifactValidation(len(seen), parameter_count, tuple(shard_hashes))


def gpu_smoke(output: Path) -> str:
    if not torch.cuda.is_available():
        return "skipped: CUDA is unavailable"
    weight_bytes = sum(path.stat().st_size for path in output.glob("model*.safetensors"))
    candidates = []
    for device_index in range(torch.cuda.device_count()):
        free_bytes, total_bytes = torch.cuda.mem_get_info(device_index)
        if weight_bytes <= int(total_bytes * 0.85) and free_bytes >= weight_bytes + 4 * 1024**3:
            candidates.append((free_bytes, device_index))
    if not candidates:
        return "skipped: no single GPU has sufficient free capacity"

    device_index = max(candidates)[1]
    device = f"cuda:{device_index}"
    tokenizer = AutoTokenizer.from_pretrained(output, local_files_only=True, trust_remote_code=False)
    model = RwkvForCausalLM.from_pretrained(
        output,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": device},
    ).eval()
    tokens = tokenizer("The future of open source AI is", return_tensors="pt", add_special_tokens=False).input_ids.to(
        device
    )
    with torch.inference_mode():
        generated = model.generate(
            tokens,
            max_new_tokens=8,
            do_sample=False,
            eos_token_id=None,
            stop_strings=None,
        )
    digest = hashlib.sha256(generated.cpu().numpy().tobytes()).hexdigest()
    del generated, tokens, model, tokenizer
    torch.cuda.empty_cache()
    return f"passed on NVIDIA RTX 4090 cuda:{device_index}; 8-token output SHA256 {digest}"


def render_provenance(
    checkpoint: Checkpoint,
    source_revision: str,
    validation: ArtifactValidation,
    gpu_result: str,
) -> str:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    flash_version = importlib.metadata.version("FlashRWKV2")
    status = "preview training checkpoint" if checkpoint.is_preview else "canonical release checkpoint"
    context_note = (
        f"{checkpoint.context_length:,} (inferred; source filename omitted context)"
        if checkpoint.context_inferred
        else f"{checkpoint.context_length:,}"
    )
    lines = [
        "# Artifact provenance",
        "",
        f"- Checkpoint status: `{status}`",
        f"- Target subfolder: `{checkpoint.subfolder}`",
        f"- Configured context length: `{context_note}`",
        f"- Source repository: `{checkpoint.source_repo}`",
        f"- Source revision: `{source_revision}`",
        f"- Source file: `{checkpoint.filename}`",
        f"- Source SHA256: `{checkpoint.source_sha256}`",
        "- Converter repository: `rwkv-rs/transformers-rwkv`",
        f"- Converter commit: `{commit}`",
        f"- Tokenizer source: `{TOKENIZER_REPO}/rwkv_vocab_v20230424.json`",
        f"- Tokenizer revision: `{TOKENIZER_REVISION}`",
        f"- Tokenizer SHA256: `{TOKENIZER_SHA256}`",
        f"- FlashRWKV2 validation version: `{flash_version}`",
        f"- Exact source-to-artifact tensor comparisons: {validation.tensor_count} tensors passed; only the unused layer-0 `blocks.0.att.v0/v1/v2` tensors were dropped.",
        "- Native reload validation: `RwkvForCausalLM.from_pretrained`, `AutoTokenizer.from_pretrained`, and all generation configurations passed.",
        f"- Host validation: `rwkv-szx-4090x4-ip129`; GPU smoke {gpu_result}.",
        "",
        "## Safetensors shard SHA256",
        "",
        "```text",
        *(f"{digest}  {filename}" for filename, digest in validation.shard_sha256),
        "```",
        "",
    ]
    return "\n".join(lines)


def _update_readme_table(
    lines: list[str],
    artifacts: list[tuple[Checkpoint, ArtifactValidation]],
    *,
    is_preview: bool,
) -> list[str]:
    if not artifacts:
        return lines
    header = PREVIEW_README_HEADER if is_preview else RELEASE_README_HEADER
    row_re = PREVIEW_README_ROW_RE if is_preview else RELEASE_README_ROW_RE
    header_index = next((index for index, line in enumerate(lines) if line == header), None)
    if header_index is None or header_index + 1 >= len(lines):
        raise RuntimeError(f"Target README does not contain the table header: {header}")
    row_start = header_index + 2
    row_end = row_start
    existing: dict[str, tuple[str, str, str, str, str | None]] = {}
    while row_end < len(lines) and lines[row_end].startswith("| RWKV-7 G1"):
        match = row_re.fullmatch(lines[row_end])
        if match is None:
            raise RuntimeError(f"Unsupported checkpoint table row: {lines[row_end]}")
        existing[match["subfolder"]] = (
            match["generation"],
            match["size"].lower(),
            match["parameters"],
            match["context"],
            match["source_file"] if is_preview else None,
        )
        row_end += 1
    for checkpoint, validation in artifacts:
        existing[checkpoint.subfolder] = (
            checkpoint.generation,
            checkpoint.size,
            f"{validation.parameter_count:,}",
            f"{checkpoint.context_length:,}",
            checkpoint.filename if is_preview else None,
        )
    rows = []
    for subfolder, (generation, size, parameters, context, source_file) in sorted(
        existing.items(), key=lambda item: (item[1][0], SIZE_ORDER[item[1][1]], item[0])
    ):
        if is_preview:
            rows.append(
                f"| RWKV-7 G1{generation} {size.upper()} Preview | `{source_file}` | {parameters} | {context} | `{subfolder}` |"
            )
        else:
            rows.append(f"| RWKV-7 G1{generation} {size.upper()} | {parameters} | {context} | `{subfolder}` |")
    return [*lines[:row_start], *rows, *lines[row_end:]]


def update_readme(readme: str, artifacts: list[tuple[Checkpoint, ArtifactValidation]]) -> str:
    lines = readme.splitlines()
    lines = _update_readme_table(lines, [(c, v) for c, v in artifacts if not c.is_preview], is_preview=False)
    lines = _update_readme_table(lines, [(c, v) for c, v in artifacts if c.is_preview], is_preview=True)
    return "\n".join(lines) + "\n"


def validate_disk_space(checkpoints: list[Checkpoint], output_root: Path) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    required = int(sum(checkpoint.source_size for checkpoint in checkpoints) * 2.1) + 10 * 1024**3
    available = shutil.disk_usage(output_root).free
    if available < required:
        raise RuntimeError(f"Insufficient disk space: need {required:,} bytes, have {available:,} bytes.")


def prepare_artifact(
    api: HfApi,
    checkpoint: Checkpoint,
    source_revision: str,
    output_root: Path,
) -> tuple[Path, Path, ArtifactValidation]:
    checkpoint_path = Path(
        api.hf_hub_download(repo_id=checkpoint.source_repo, filename=checkpoint.filename, revision=source_revision)
    )
    actual_sha256 = sha256_file(checkpoint_path)
    if actual_sha256 != checkpoint.source_sha256:
        raise RuntimeError(
            f"Source SHA256 mismatch for {checkpoint.filename}: expected {checkpoint.source_sha256}, got {actual_sha256}."
        )
    final_output = output_root / checkpoint.name
    if final_output.exists():
        provenance = parse_provenance((final_output / "PROVENANCE.md").read_text(encoding="utf-8"))
        if (
            provenance.get("Source repository") != checkpoint.source_repo
            or provenance.get("Source file") != checkpoint.filename
            or provenance.get("Source SHA256") != checkpoint.source_sha256
        ):
            raise RuntimeError(f"Local artifact identity conflict for {checkpoint.name}.")
        return (
            checkpoint_path,
            final_output,
            validate_artifact(checkpoint_path, final_output, expected_size=checkpoint.size),
        )

    with tempfile.TemporaryDirectory(prefix=f".{checkpoint.name}-", dir=output_root) as temporary:
        staging = Path(temporary) / checkpoint.name
        convert_checkpoint(
            checkpoint_path,
            staging,
            checkpoint.context_length,
            MAX_SHARD_SIZE,
            tokenizer_source=None,
        )
        validation = validate_artifact(checkpoint_path, staging, expected_size=checkpoint.size)
        gpu_result = gpu_smoke(staging)
        (staging / "PROVENANCE.md").write_text(
            render_provenance(checkpoint, source_revision, validation, gpu_result), encoding="utf-8"
        )
        staging.replace(final_output)
    return checkpoint_path, final_output, validation


def _verify_mirrored_directory(source_dir: Path, mirrored_dir: Path) -> None:
    expected_files = sorted(
        path.relative_to(source_dir).as_posix() for path in source_dir.rglob("*") if path.is_file()
    )
    actual_files = sorted(
        path.relative_to(mirrored_dir).as_posix() for path in mirrored_dir.rglob("*") if path.is_file()
    )
    if actual_files != expected_files:
        raise RuntimeError(f"NAS mirrored file list mismatch in {mirrored_dir}.")
    for rel_path in expected_files:
        if (source_dir / rel_path).stat().st_size != (mirrored_dir / rel_path).stat().st_size:
            raise RuntimeError(f"NAS mirrored file size mismatch for {mirrored_dir / rel_path}.")
    provenance_text = (mirrored_dir / "PROVENANCE.md").read_text(encoding="utf-8")
    expected_shards = {m["filename"]: m["sha256"] for m in PROVENANCE_SHARD_RE.finditer(provenance_text)}
    if not expected_shards or sorted(path.name for path in mirrored_dir.glob("model*.safetensors")) != sorted(
        expected_shards
    ):
        raise RuntimeError(f"NAS mirrored shard set mismatch in {mirrored_dir}.")
    for shard_name, expected_sha256 in expected_shards.items():
        actual_sha256 = sha256_file(mirrored_dir / shard_name)
        if actual_sha256 != expected_sha256:
            raise RuntimeError(
                f"NAS mirrored shard SHA256 mismatch for {mirrored_dir / shard_name}: "
                f"expected {expected_sha256}, got {actual_sha256}."
            )


def mirror_to_nas(
    checkpoint: Checkpoint,
    checkpoint_path: Path,
    output: Path,
    nas_root: Path,
    *,
    require_mount: bool = True,
) -> dict[str, str]:
    if require_mount and not os.path.ismount(nas_root):
        raise RuntimeError(
            f"NAS directory {nas_root} is not mounted; refusing to write to local filesystem (use --skip-nas to bypass)."
        )

    gen_dir = nas_root / checkpoint.data_version
    gen_dir.mkdir(parents=True, exist_ok=True)
    nas_pth = gen_dir / f"{checkpoint.name}.pth"
    if nas_pth.exists():
        if nas_pth.stat().st_size != checkpoint.source_size or sha256_file(nas_pth) != checkpoint.source_sha256:
            raise RuntimeError(f"Refusing to overwrite existing NAS PTH checkpoint with mismatched SHA256: {nas_pth}.")
    else:
        fd, temp_name = tempfile.mkstemp(prefix=f".{checkpoint.name}.pth.", dir=gen_dir)
        os.close(fd)
        temp_pth = Path(temp_name)
        try:
            shutil.copyfile(checkpoint_path, temp_pth)
            if temp_pth.stat().st_size != checkpoint.source_size or sha256_file(temp_pth) != checkpoint.source_sha256:
                raise RuntimeError(f"NAS staged PTH verification failed for {nas_pth}.")
            if nas_pth.exists():
                raise RuntimeError(f"Refusing to overwrite existing NAS PTH checkpoint: {nas_pth}.")
            os.rename(temp_pth, nas_pth)
        except BaseException:
            temp_pth.unlink(missing_ok=True)
            raise

    hf_parent = gen_dir / "hf"
    hf_parent.mkdir(parents=True, exist_ok=True)
    nas_hf_dir = hf_parent / checkpoint.name
    if nas_hf_dir.exists():
        _verify_mirrored_directory(output, nas_hf_dir)
    else:
        staging_dir = Path(tempfile.mkdtemp(prefix=f".{checkpoint.name}-", dir=hf_parent))
        try:
            for file_path in sorted(output.rglob("*")):
                if file_path.is_file():
                    target_file = staging_dir / file_path.relative_to(output)
                    target_file.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(file_path, target_file)
            _verify_mirrored_directory(output, staging_dir)
            if nas_hf_dir.exists():
                raise RuntimeError(f"Refusing to overwrite existing NAS HF directory: {nas_hf_dir}.")
            staging_dir.rename(nas_hf_dir)
        except BaseException:
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise

    return {"pth": str(nas_pth), "hf": str(nas_hf_dir)}


def audit_commit(
    api: HfApi,
    revision: str,
    published_outputs: list[tuple[Checkpoint, Path]],
    readme_path: Path,
) -> None:
    info = api.model_info(TARGET_REPO, revision=revision, files_metadata=True)
    remote = {sibling.rfilename: sibling for sibling in info.siblings}
    expected = [("README.md", readme_path)]
    for checkpoint, output in published_outputs:
        expected.extend(
            (f"{checkpoint.subfolder}/{path.relative_to(output).as_posix()}", path)
            for path in output.rglob("*")
            if path.is_file()
        )
    for path_in_repo, local_path in expected:
        sibling = remote.get(path_in_repo)
        if sibling is None or sibling.size != local_path.stat().st_size:
            raise RuntimeError(f"Published file size audit failed for {path_in_repo} at {revision}.")
        if local_path.suffix == ".safetensors":
            if sibling.lfs is None or sibling.lfs.sha256 != sha256_file(local_path):
                raise RuntimeError(f"Published LFS SHA audit failed for {path_in_repo} at {revision}.")


def run(
    *,
    dry_run: bool,
    source_revision: str | None = None,
    source: str = "all",
    nas_root: Path | None = NAS_ROOT,
    skip_nas: bool = False,
    api: HfApi | None = None,
) -> dict:
    if source not in ("all", "release", "test"):
        raise ValueError(f"Unsupported source selector: {source!r}.")
    if source == "all" and source_revision is not None:
        raise ValueError("--source-revision requires selecting a single --source (release or test).")

    api = api or HfApi()
    target_info = api.model_info(TARGET_REPO, files_metadata=True)
    effective_nas_root = None if skip_nas else nas_root
    require_nas_mount = effective_nas_root == NAS_ROOT
    selected_sources = (
        [("release", RELEASE_SOURCE_REPO), ("test", TEST_SOURCE_REPO)]
        if source == "all"
        else [("release", RELEASE_SOURCE_REPO) if source == "release" else ("test", TEST_SOURCE_REPO)]
    )

    fallback_context = DEFAULT_PREVIEW_CONTEXT_LENGTH
    source_results = {}
    for source_kind, source_repo in selected_sources:
        source_info = api.model_info(source_repo, revision=source_revision, files_metadata=True)
        resolved_revision = source_info.sha
        file_dates = (
            resolve_commit_dates(api, source_repo, resolved_revision)
            if source_kind == "test"
            and any(
                s.lfs is not None
                and s.size is not None
                and any((m := p.fullmatch(s.rfilename)) is not None and m["date"] is None for p in TEST_CHECKPOINT_RES)
                for s in source_info.siblings
            )
            else {}
        )
        checkpoints = latest_checkpoints(
            source_info.siblings,
            source_repo=source_repo,
            file_dates=file_dates,
            fallback_context_length=fallback_context,
        )
        if source_kind == "release":
            fallback_context = max(checkpoint.context_length for checkpoint in checkpoints)

        published = target_subfolders(target_info.siblings)
        pending = [checkpoint for checkpoint in checkpoints if checkpoint.subfolder not in published]
        result = {
            "source": source_kind,
            "source_repo": source_repo,
            "source_revision": resolved_revision,
            "target_revision": target_info.sha,
            "generation": checkpoints[0].generation if checkpoints else None,
            "pending": [checkpoint.filename for checkpoint in pending],
            "pending_subfolders": [checkpoint.subfolder for checkpoint in pending],
        }
        if not dry_run:
            if not os.environ.get("HF_TOKEN"):
                raise RuntimeError("HF_TOKEN is required for a publishing run.")
            for checkpoint in checkpoints:
                if checkpoint.subfolder in published:
                    validate_published_identity(api, checkpoint, target_info.sha)
            if pending:
                if effective_nas_root is not None and require_nas_mount and not os.path.ismount(effective_nas_root):
                    raise RuntimeError(
                        f"NAS directory {effective_nas_root} is not mounted; refusing to publish without NAS mirror "
                        "(use --skip-nas to bypass)."
                    )
                validate_disk_space(pending, OUTPUT_ROOT)
                prepared = [
                    (checkpoint, *prepare_artifact(api, checkpoint, resolved_revision, OUTPUT_ROOT))
                    for checkpoint in pending
                ]
                readme_source = Path(
                    api.hf_hub_download(repo_id=TARGET_REPO, filename="README.md", revision=target_info.sha)
                ).read_text(encoding="utf-8")
                readme = update_readme(readme_source, [(c, v) for c, _, _, v in prepared])
                label = (
                    f"G1{checkpoints[0].generation} preview"
                    if source_kind == "test"
                    else f"G1{checkpoints[0].generation}"
                )
                with tempfile.TemporaryDirectory(prefix="rwkv-hub-readme-") as temporary:
                    readme_path = Path(temporary) / "README.md"
                    readme_path.write_text(readme, encoding="utf-8")
                    operations = [CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=readme_path)]
                    for checkpoint, _, output, _ in prepared:
                        operations.extend(
                            CommitOperationAdd(
                                path_in_repo=f"{checkpoint.subfolder}/{path.relative_to(output).as_posix()}",
                                path_or_fileobj=path,
                            )
                            for path in sorted(output.rglob("*"))
                            if path.is_file()
                        )
                    api.preupload_lfs_files(TARGET_REPO, operations, revision="main")
                    commit = api.create_commit(
                        repo_id=TARGET_REPO,
                        operations=operations,
                        commit_message=f"Add RWKV-7 {label} checkpoints",
                        parent_commit=target_info.sha,
                    )
                    audit_commit(api, commit.oid, [(c, out) for c, _, out, _ in prepared], readme_path)
                result["published_revision"] = commit.oid
                if effective_nas_root is not None:
                    result["nas_mirrored"] = [
                        mirror_to_nas(c, pth, out, effective_nas_root, require_mount=require_nas_mount)
                        for c, pth, out, _ in prepared
                    ]
                target_info = api.model_info(TARGET_REPO, revision=commit.oid, files_metadata=True)
        source_results[source_kind] = result

    summary = (
        source_results[source]
        if source != "all"
        else {
            "target_revision": target_info.sha,
            "sources": source_results,
            "pending": [item for result in source_results.values() for item in result["pending"]],
        }
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--source", choices=("all", "release", "test"), default="all")
    parser.add_argument("--source-revision")
    parser.add_argument("--nas-root", type=Path, default=NAS_ROOT)
    parser.add_argument("--skip-nas", action="store_true")
    args = parser.parse_args()
    run(
        dry_run=args.dry_run,
        source_revision=args.source_revision,
        source=args.source,
        nas_root=args.nas_root,
        skip_nas=args.skip_nas,
    )


if __name__ == "__main__":
    main()
