"""Verify the local text-inference assets against one immutable Hugging Face revision."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from urllib.request import urlopen


# These files can affect either the native loader or the Transformers reference.
ASSETS = {
    "config.json", "generation_config.json", "model.safetensors.index.json", "tokenizer.json",
    "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json", "tokenizer.model",
    "chat_template.jinja", "vocab.json", "merges.txt",
}


def verify(path, repo, revision):
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("expected a full commit SHA")
    with urlopen(f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true", timeout=60) as response:
        metadata = json.load(response)
    if metadata["sha"] != revision or metadata["id"] != repo:
        raise ValueError("Hub returned a different repository or revision")
    files = {f["rfilename"]: f for f in metadata["siblings"]}
    selected = {name for name in files if "/" not in name and (name in ASSETS or name.endswith(".safetensors"))}
    if not any(name.endswith(".safetensors") for name in selected):
        raise ValueError(f"{repo}: no safetensors weights")
    for local in path.iterdir():
        if (local.name in ASSETS or local.suffix == ".safetensors") and local.name not in selected:
            raise ValueError(f"{local}: unexpected file for revision {revision}")
    for name in sorted(selected):
        entry = files[name]
        asset = path / name
        size = asset.stat().st_size
        if size != entry["size"]:
            raise ValueError(f"{asset}: size mismatch")
        if "lfs" in entry:
            digest = hashlib.sha256()
            expected = entry["lfs"]["sha256"]
        else:
            digest = hashlib.sha1(f"blob {size}\0".encode())
            expected = entry["blobId"]
        with asset.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"{asset}: digest mismatch")
        if name.endswith(".safetensors"):
            print(f"{digest.hexdigest()}  {name}")
    print(f"Verified {len(selected)} files for {repo}@{revision}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("repo")
    parser.add_argument("revision")
    args = parser.parse_args()
    verify(args.directory, args.repo, args.revision)
