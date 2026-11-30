# Copyright 2026 The HuggingFace Inc. team.
# Licensed under the Apache License, Version 2.0.

import hashlib
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from safetensors import safe_open

from temp.publish_rwkv7_weights import (
    TEST_SOURCE_REPO,
    ArtifactValidation,
    Checkpoint,
    mirror_to_nas,
    run,
    update_readme,
)
from temp.rwkv_pth2st import convert_checkpoint, translate_key
from transformers import RwkvConfig, RwkvForCausalLM


def sibling(filename, *, sha256=None, size=1):
    lfs = None if sha256 is None else SimpleNamespace(sha256=sha256)
    return SimpleNamespace(rfilename=filename, lfs=lfs, size=size)


def canonical_key(target_key):
    top_level = {
        "model.embed_tokens.weight": "emb.weight",
        "model.embedding_norm.weight": "blocks.0.ln0.weight",
        "model.embedding_norm.bias": "blocks.0.ln0.bias",
        "model.norm.weight": "ln_out.weight",
        "model.norm.bias": "ln_out.bias",
        "lm_head.weight": "head.weight",
    }
    if target_key in top_level:
        return top_level[target_key]
    _, _, layer, component, *suffix = target_key.split(".")
    component = {
        "input_layernorm": "ln1",
        "post_attention_layernorm": "ln2",
        "linear_attn": "att",
        "mlp": "ffn",
    }[component]
    if component == "att":
        suffix[0] = {
            "r_proj": "receptance",
            "k_proj": "key",
            "v_proj": "value",
            "o_proj": "output",
            "g_norm": "ln_x",
        }.get(suffix[0], suffix[0])
    return ".".join(("blocks", layer, component, *suffix))


class RwkvWeightPublisherTest(unittest.TestCase):
    def test_dual_source_dry_run_selects_latest_release_and_normalized_preview(self):
        target = SimpleNamespace(
            sha="target-sha",
            siblings=[
                sibling("README.md"),
                sibling("base/g1l/rwkv7-g1l-1.5b-20261031-ctx34304/PROVENANCE.md"),
            ],
        )
        release_source = SimpleNamespace(
            sha="release-sha",
            siblings=[
                sibling("rwkv7-g1k-7.2b-20260930-ctx25600.pth", sha256="old", size=10),
                sibling("rwkv7-g1l-1.5b-20261031-ctx34304.pth", sha256="rel-1b", size=10),
                sibling("rwkv7-g1l-7.2b-20261031-ctx34304.pth", sha256="rel-7b", size=10),
                sibling("rwkv7a-g1z-0.1b-20261101-ctx8192.pth", sha256="exp", size=10),
            ],
        )
        test_source = SimpleNamespace(
            sha="test-sha",
            siblings=[
                sibling("rwkv-g1l-1b-temp-6331.pth", sha256="old-test", size=10),
                sibling("rwkv-g1m-7b-temp-3981-ctx65536.pth", sha256="test-7b", size=10),
                sibling("rwkv-g1m-1b-temp-6629-ctx65536.pth", sha256="test-1b", size=10),
                sibling("rwkv-rosa4bit-minipile-loss3dot44-20260221-ctx512.pth", sha256="ignore", size=10),
                sibling("states/rwkv-x060-eng_single_round_qa-7B-20240516-ctx2048.pth", sha256="ignore", size=10),
            ],
        )
        api = Mock()
        api.model_info.side_effect = [target, release_source, test_source]
        api.list_repo_tree.return_value = [
            SimpleNamespace(
                path="rwkv-g1m-7b-temp-3981-ctx65536.pth",
                last_commit=SimpleNamespace(date=datetime(2026, 11, 15, tzinfo=UTC)),
            ),
            SimpleNamespace(
                path="rwkv-g1m-1b-temp-6629-ctx65536.pth",
                last_commit=SimpleNamespace(date=datetime(2026, 11, 15, tzinfo=UTC)),
            ),
        ]
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch("temp.publish_rwkv7_weights.OUTPUT_ROOT", Path(temporary) / "outputs"),
        ):
            result = run(dry_run=True, source="all", api=api)
            self.assertEqual(
                result["sources"]["release"]["pending_subfolders"],
                ["base/g1l/rwkv7-g1l-7.2b-20261031-ctx34304"],
            )
            self.assertEqual(
                result["sources"]["test"]["pending_subfolders"],
                [
                    "base/g1m/rwkv7-g1m-1.5b-20261115-ctx65536-preview",
                    "base/g1m/rwkv7-g1m-7.2b-20261115-ctx65536-preview",
                ],
            )
            self.assertFalse((Path(temporary) / "outputs").exists())
        api.hf_hub_download.assert_not_called()
        api.create_commit.assert_not_called()
        api.preupload_lfs_files.assert_not_called()

    def test_publish_guards_fail_before_upload(self):
        target = SimpleNamespace(sha="target-sha", siblings=[sibling("README.md")])
        source = SimpleNamespace(
            sha="source-sha",
            siblings=[sibling("rwkv7-g1j-1.5b-20260831-ctx16384.pth", sha256="source-lfs", size=10)],
        )
        api = Mock()
        api.model_info.side_effect = [target, source]
        with patch.dict("os.environ", {}, clear=True), self.assertRaisesRegex(RuntimeError, "HF_TOKEN"):
            run(dry_run=False, source="release", skip_nas=True, api=api)
        api.hf_hub_download.assert_not_called()

        api.model_info.side_effect = [target, source]
        with (
            patch.dict("os.environ", {"HF_TOKEN": "test-token"}, clear=True),
            patch("temp.publish_rwkv7_weights.validate_disk_space"),
            patch("temp.publish_rwkv7_weights.prepare_artifact", side_effect=RuntimeError("conversion failed")),
            self.assertRaisesRegex(RuntimeError, "conversion failed"),
        ):
            run(dry_run=False, source="release", skip_nas=True, api=api)
        api.preupload_lfs_files.assert_not_called()
        api.create_commit.assert_not_called()

    def test_update_readme_is_deterministic_for_release_and_preview(self):
        readme = (
            "## Base checkpoints\n\n"
            "### Release\n\n"
            "| Checkpoint | Parameters | Context | Subfolder |\n"
            "| --- | ---: | ---: | --- |\n"
            "| RWKV-7 G1i 7.2B | 7,199 | 16,384 | `base/g1i/rwkv7-g1i-7.2b-20260805-ctx16384` |\n\n"
            "### Preview\n\n"
            "| Checkpoint | Source checkpoint | Parameters | Context | Subfolder |\n"
            "| --- | --- | ---: | ---: | --- |\n"
            "| RWKV-7 G1l 1.5B Preview | `rwkv-g1l-1b-temp-6331.pth` | 1,527 | 32,768 | "
            "`base/g1l/rwkv7-g1l-1.5b-20261015-ctx32768-preview` |\n"
        )
        release = Checkpoint("rwkv7-g1j-1.5b-20260831-ctx16384.pth", "j", "1.5b", "20260831", 16384, "x", 1)
        preview = Checkpoint(
            "rwkv-g1m-1b-temp-6629-ctx65536.pth",
            "m",
            "1.5b",
            "20261115",
            65536,
            "y",
            1,
            source_repo=TEST_SOURCE_REPO,
            is_preview=True,
        )
        validation = ArtifactValidation(1, 1527404544, (("model.safetensors", "hash"),))
        updated = update_readme(readme, [(release, validation), (preview, validation)])
        self.assertLess(updated.index("G1i 7.2B"), updated.index("G1j 1.5B"))
        self.assertLess(updated.index("G1l 1.5B Preview"), updated.index("G1m 1.5B Preview"))
        self.assertEqual(updated, update_readme(updated, [(release, validation), (preview, validation)]))

    def test_mirror_to_nas_archives_pth_and_hf_atomically_without_overwriting(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pth_path = root / "rwkv-g1m-1b-temp-6629-ctx65536.pth"
            pth_bytes = b"canonical-pth-payload"
            pth_path.write_bytes(pth_bytes)
            pth_sha = hashlib.sha256(pth_bytes).hexdigest()

            hf_dir = root / "hf"
            hf_dir.mkdir()
            shard_bytes = b"safetensors-shard-payload"
            (hf_dir / "model.safetensors").write_bytes(shard_bytes)
            shard_sha = hashlib.sha256(shard_bytes).hexdigest()
            (hf_dir / "config.json").write_text('{"model_type": "rwkv"}\n', encoding="utf-8")
            (hf_dir / "PROVENANCE.md").write_text(f"```text\n{shard_sha}  model.safetensors\n```\n", encoding="utf-8")

            checkpoint = Checkpoint(
                filename=pth_path.name,
                generation="m",
                size="1.5b",
                date="20261115",
                context_length=65536,
                source_sha256=pth_sha,
                source_size=len(pth_bytes),
                source_repo=TEST_SOURCE_REPO,
                is_preview=True,
            )
            nas_root = root / "nas"
            nas_root.mkdir()

            with self.assertRaisesRegex(RuntimeError, "not mounted"):
                mirror_to_nas(checkpoint, pth_path, hf_dir, nas_root, require_mount=True)

            mirrored = mirror_to_nas(checkpoint, pth_path, hf_dir, nas_root, require_mount=False)
            nas_pth = nas_root / "g1m" / f"{checkpoint.name}.pth"
            nas_hf = nas_root / "g1m" / "hf" / checkpoint.name
            self.assertEqual(mirrored, {"pth": str(nas_pth), "hf": str(nas_hf)})
            self.assertEqual(nas_pth.read_bytes(), pth_bytes)
            mirror_to_nas(checkpoint, pth_path, hf_dir, nas_root, require_mount=False)

            (nas_hf / "model.safetensors").write_bytes(b"X" * len(shard_bytes))
            with self.assertRaisesRegex(RuntimeError, "SHA256 mismatch"):
                mirror_to_nas(checkpoint, pth_path, hf_dir, nas_root, require_mount=False)

    def test_synthetic_checkpoint_conversion_is_exact_and_shards_by_bfloat16_size(self):
        config = RwkvConfig(
            vocab_size=128,
            context_length=32,
            hidden_size=64,
            num_hidden_layers=2,
            intermediate_size=256,
            head_size=64,
            decay_low_rank_dim=32,
            a_low_rank_dim=32,
            v_low_rank_dim=32,
            gate_low_rank_dim=32,
        )
        target_state = RwkvForCausalLM(config).to(torch.bfloat16).state_dict()
        source_state = {canonical_key(key): tensor for key, tensor in target_state.items()}
        for name in ("v0", "v1", "v2"):
            source_state[f"blocks.0.att.{name}"] = source_state[f"blocks.1.att.{name}"].clone()

        bf16_bytes = sum(tensor.numel() * tensor.element_size() for tensor in target_state.values())
        max_shard_kb = (int(bf16_bytes * 1.25) + 999) // 1000

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "model.pth"
            output = root / "output"
            torch.save(source_state, checkpoint)
            with patch("temp.rwkv_pth2st.save_tokenizer"):
                convert_checkpoint(checkpoint, output, 32, f"{max_shard_kb}KB", tokenizer_source=None)
            self.assertEqual([shard.name for shard in output.glob("model*.safetensors")], ["model.safetensors"])
            with safe_open(output / "model.safetensors", framework="pt", device="cpu") as converted:
                self.assertEqual(set(converted.keys()), set(target_state))
                for source_key, tensor in source_state.items():
                    target_key = translate_key(source_key)
                    if target_key is not None:
                        torch.testing.assert_close(converted.get_tensor(target_key), tensor, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
