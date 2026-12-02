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
"""Unit tests for the ``transformers.exporters`` pieces the per-model export tests don't reach.

The per-model exporter mixins in ``tests/exporters/test_export.py`` end-to-end-exercise
``prepare_for_export``, ``apply_patches`` / ``apply_fx_*_fixes``, the leaf-tensor helpers,
and the bundled input preparers — so those get real coverage on every CI run. What they
DON'T touch:

- The **auto factory** (``AutoExportConfig`` / ``AutoHfExporter``) — models bypass it and
  instantiate concrete exporters directly.
- **Config dict round-trips** — configs are built via constructor calls, never read back from a dict.
- **Registration edge cases** — type-check rejections in ``register_backend``.
- **``ExportedModel`` saving** — the manifest ``save_pretrained`` writes next to the components.
- **`patch_attributes` restore-on-exception** — the happy path is exercised but the exception
  branch never fires in real exports.
- **Patches on sizes the model testers never reach** — vision windows of uneven lengths, and the gated delta rule's
  chunk counts other than the traced one.
- The **`decompose_prefill_decode` guard** against generators that bypass the top-level
  forward — real generators call ``forward`` many times, so the guard is dead code without a
  targeted test.
- **`register_patch`** unresolvable-path fallback — real registrations point at real paths.
- **ExecuTorch's caps on dims export merged**, like each layer's cache length — the model testers have few layers.

Everything below targets one of those gaps.
"""

import json
import math
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from unittest import mock

from transformers import BertConfig, GenerationConfig, PreTrainedConfig
from transformers.exporters import AutoExportConfig, AutoHfExporter, register_backend
from transformers.exporters import utils as exporter_utils
from transformers.exporters.auto import EXPORT_BACKENDS, get_exporter_class
from transformers.exporters.base import ExportedComponent, ExportedModel, HfExporter
from transformers.exporters.configs import DynamoConfig, ExecutorchConfig, ExportFormat, OnnxConfig
from transformers.exporters.decompose import decompose_multimodal, embedded_inputs
from transformers.exporters.metadata import ExportMetadata
from transformers.testing_utils import (
    CaptureLogger,
    require_executorch,
    require_onnx,
    require_onnxruntime,
    require_onnxscript,
    require_openvino,
    require_torch,
)
from transformers.utils.import_utils import is_torch_available


if is_torch_available():
    import torch
    from torch import nn

    from transformers.exporters.decompose import decompose_prefill_decode
    from transformers.exporters.utils import (
        cast_leaf_tensors,
        duplicate_leaf_tensors,
        patch_attributes,
        register_patch,
    )


CONCRETE_CONFIGS = [
    (OnnxConfig, ExportFormat.ONNX),
    (DynamoConfig, ExportFormat.DYNAMO),
    (ExecutorchConfig, ExportFormat.EXECUTORCH),
]


# ─────────────────────────────────────────────────────────────────────────────
# Auto factory + config serialisation
# ─────────────────────────────────────────────────────────────────────────────


# Shared by the optimum loading tests (`test_optimum_*.py`)


def _load(test, repo, library, trust_remote_code=False):
    from transformers.exporters import optimum

    with CaptureLogger(optimum.logger) as captured:
        model = ExportedModel.from_pretrained(repo, device="cpu", trust_remote_code=trust_remote_code)
    test.assertIn(f"is an {library} export", captured.out)
    return model


def _check_encoder(test, repo, library):
    """A BGE export's [CLS] embedding is the eager model's; the graph records no output class, so outputs come back by
    its names."""
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-base-en-v1.5")
    inputs = dict(tokenizer(["The capital of France is Paris."], return_tensors="pt"))
    model = _load(test, repo, library)
    test.assertEqual(type(model).__name__, "ExportedModel")
    with torch.no_grad():
        expected = AutoModel.from_pretrained("BAAI/bge-base-en-v1.5").eval()(**inputs).last_hidden_state[:, 0]
    embedding = model(**inputs)["last_hidden_state"][:, 0].float()
    test.assertGreater(torch.nn.functional.cosine_similarity(embedding, expected, dim=-1).item(), 0.999)


def _check_names_the_cats(test, repo, library, processor_repo=None, max_new_tokens=6, trust_remote_code=False):
    """A multimodal export, asked what animal a COCO image shows, answers cats."""
    from transformers import AutoProcessor
    from transformers.exporters import ExportedMultimodalModelForCausalLM
    from transformers.image_utils import load_image

    processor = AutoProcessor.from_pretrained(processor_repo or repo, trust_remote_code=trust_remote_code)
    image = load_image("http://images.cocodataset.org/val2017/000000039769.jpg")
    content = [{"type": "image"}, {"type": "text", "text": "What animal is in this picture? Answer in one word."}]
    text = processor.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True)
    inputs = processor(text=text, images=image, return_tensors="pt")
    model = _load(test, repo, library)
    test.assertIsInstance(model, ExportedMultimodalModelForCausalLM)
    generation_config = GenerationConfig(max_new_tokens=max_new_tokens, do_sample=False)
    generated = model.generate(**inputs, generation_config=generation_config)
    answer = processor.decode(generated[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    test.assertIn("cat", answer.lower())


class ExportConfigMixinTest(unittest.TestCase):
    def test_to_dict_from_dict_roundtrip_through_json(self):
        for config_cls, export_format in CONCRETE_CONFIGS:
            with self.subTest(config_cls.__name__):
                original = config_cls(dynamic=True)
                restored = AutoExportConfig.from_dict(json.loads(json.dumps(original.to_dict())))
                self.assertEqual(restored, original)
                self.assertEqual(restored.export_format, export_format)


class AutoExportConfigTest(unittest.TestCase):
    def test_from_dict_dispatches_to_concrete_config(self):
        for config_cls, export_format in CONCRETE_CONFIGS:
            with self.subTest(config_cls.__name__):
                self.assertIsInstance(AutoExportConfig.from_dict({"export_format": export_format.value}), config_cls)
                # Enum inputs also work — serialised configs may hold either form.
                self.assertIsInstance(AutoExportConfig.from_dict({"export_format": export_format}), config_cls)

    def test_from_dict_missing_export_format_raises(self):
        with self.assertRaisesRegex(ValueError, "Unknown export format None"):
            AutoExportConfig.from_dict({})

    def test_from_dict_unknown_format_raises(self):
        with self.assertRaisesRegex(ValueError, "Unknown export format"):
            AutoExportConfig.from_dict({"export_format": "not_a_real_backend"})


class AutoHfExporterTest(unittest.TestCase):
    def _check_dispatch(self, config):
        expected_cls = get_exporter_class(config.export_format)
        self.assertIsInstance(AutoHfExporter.from_config(config), expected_cls)
        # Same dispatch works when starting from a plain dict.
        self.assertIsInstance(AutoHfExporter.from_config(config.to_dict()), expected_cls)

    @require_torch
    def test_from_config_dispatches_dynamo(self):
        self._check_dispatch(DynamoConfig())

    @require_torch
    @require_onnx
    @require_onnxscript
    def test_from_config_dispatches_onnx(self):
        self._check_dispatch(OnnxConfig())

    @require_torch
    @require_executorch
    def test_from_config_dispatches_executorch(self):
        self._check_dispatch(ExecutorchConfig())

    def test_from_config_raises_on_unknown_format(self):
        with self.assertRaisesRegex(ValueError, "Unknown export format"):
            AutoHfExporter.from_config({"export_format": "not_a_real_backend"})
        with self.assertRaisesRegex(ValueError, "Unknown export format None"):
            AutoHfExporter.from_config({})


@dataclass
class _StubConfig(DynamoConfig):
    export_format: str = "stub"


class _StubExporter(HfExporter):
    """A custom backend writing each program (a string) as text, so saving is tested without tracing anything."""

    export_format = "stub"
    config_class = _StubConfig
    program_suffix = ".txt"

    def export_program(self, model, sample_inputs, config):
        return "program", ExportMetadata(kwargs={name: {} for name in sample_inputs})

    @classmethod
    def save_program(cls, program, path):
        Path(path).write_text(program, encoding="utf-8")

    @classmethod
    def load_program(cls, path):
        return Path(path).read_text(encoding="utf-8")


class RegistrationTest(unittest.TestCase):
    """Cover the edge cases of `register_backend` that the built-in registrations don't hit. The registry is
    temporarily patched so registrations never leak into other tests."""

    def test_register_backend_rejects_non_subclass(self):
        class _NotAnExporter:
            pass

        class _NotAConfig:
            pass

        class _BadConfigExporter(_StubExporter):
            config_class = _NotAConfig

        with mock.patch.dict(EXPORT_BACKENDS):
            with self.assertRaisesRegex(TypeError, "HfExporter"):
                register_backend(_NotAnExporter)
            with self.assertRaisesRegex(TypeError, "ExportConfigMixin"):
                register_backend(_BadConfigExporter)

    def test_register_backend_installs_stub(self):
        with mock.patch.dict(EXPORT_BACKENDS):
            register_backend(_StubExporter)
            self.assertIs(get_exporter_class("stub"), _StubExporter)
            self.assertIsInstance(AutoHfExporter.from_config(_StubConfig()), _StubExporter)
            self.assertEqual(
                AutoExportConfig.from_dict(_StubConfig(dynamic=True).to_dict()), _StubConfig(dynamic=True)
            )
        self.assertNotIn("stub", EXPORT_BACKENDS)


class ExportedModelTest(unittest.TestCase):
    def test_export_returns_single_model_component(self):
        exported = _StubExporter().export(object(), {"input_ids": None}, _StubConfig())
        self.assertEqual(list(exported.components), ["model"])
        self.assertEqual(exported.program, "program")
        self.assertEqual(list(exported.components["model"].metadata.kwargs), ["input_ids"])

    def test_program_refuses_several_components(self):
        component = ExportedComponent("program", ExportMetadata())
        exported = ExportedModel({"encoder_model": component, "decoder_model": component}, "stub")
        with self.assertRaisesRegex(ValueError, "2 components"):
            exported.program

    def test_save_pretrained_from_pretrained_roundtrip(self):
        components = {
            "encoder_model": ExportedComponent("encoder program", ExportMetadata(architecture="Stub")),
            "decoder_model": ExportedComponent("decoder program", ExportMetadata()),
        }
        config, generation_config = BertConfig(hidden_size=32), GenerationConfig(max_new_tokens=3)
        with mock.patch.dict(EXPORT_BACKENDS):
            register_backend(_StubExporter)
            with tempfile.TemporaryDirectory() as directory:
                ExportedModel(components, "stub", config, generation_config, generation=True).save_pretrained(
                    directory
                )
                self.assertTrue((Path(directory) / "decoder_model.txt").is_file())
                loaded = ExportedModel.from_pretrained(directory)
        self.assertEqual(loaded.export_format, "stub")
        self.assertEqual(
            {name: component.program for name, component in loaded.components.items()},
            {"encoder_model": "encoder program", "decoder_model": "decoder program"},
        )
        self.assertTrue(loaded.generation)
        self.assertEqual(loaded.components["encoder_model"].metadata, components["encoder_model"].metadata)
        self.assertEqual(loaded.config.hidden_size, 32)
        self.assertEqual(loaded.generation_config.max_new_tokens, 3)

    def test_from_pretrained_passes_trust_remote_code_to_the_config(self):
        components = {"model": ExportedComponent("program", ExportMetadata())}
        with mock.patch.dict(EXPORT_BACKENDS):
            register_backend(_StubExporter)
            with tempfile.TemporaryDirectory() as directory:
                ExportedModel(components, "stub", BertConfig(hidden_size=32)).save_pretrained(directory)
                with mock.patch("transformers.exporters.base.AutoConfig.from_pretrained") as load_config:
                    ExportedModel.from_pretrained(directory, trust_remote_code=True)
        self.assertTrue(load_config.call_args.kwargs["trust_remote_code"])

    def test_from_pretrained_needs_trust_remote_code_for_programs_that_run_code(self):
        """A format whose programs run code when loaded (pickled `.pt2`) is refused before any program is read, even
        from a local directory, unless `trust_remote_code=True`."""

        class _PickledStubExporter(_StubExporter):
            requires_trust_remote_code = True

        components = {"model": ExportedComponent("program", ExportMetadata())}
        with mock.patch.dict(EXPORT_BACKENDS):
            register_backend(_PickledStubExporter)
            with tempfile.TemporaryDirectory() as directory:
                ExportedModel(components, "stub").save_pretrained(directory)
                with mock.patch.object(_PickledStubExporter, "load_program") as load_program:
                    with self.assertRaisesRegex(ValueError, "trust_remote_code=True"):
                        ExportedModel.from_pretrained(directory)
                load_program.assert_not_called()
                loaded = ExportedModel.from_pretrained(directory, trust_remote_code=True)
        self.assertEqual(loaded.components["model"].program, "program")

    def test_only_pickled_programs_need_trust_remote_code(self):
        """Only the Dynamo exporter's `.pt2` programs are pickled: the exporters built on it write programs that run no
        code when loaded, so they load without `trust_remote_code=True`."""
        from transformers.exporters import DynamoExporter, ExecutorchExporter, OnnxExporter, OpenVINOExporter

        self.assertTrue(DynamoExporter.requires_trust_remote_code)
        for exporter in (OnnxExporter, OpenVINOExporter, ExecutorchExporter):
            self.assertFalse(exporter.requires_trust_remote_code, exporter.__name__)

    def test_from_pretrained_loads_a_newer_manifest(self):
        """An export from a newer transformers, with a field this version doesn't know, loads with a warning."""
        components = {"model": ExportedComponent("program", ExportMetadata(architecture="Stub"))}
        with mock.patch.dict(EXPORT_BACKENDS):
            register_backend(_StubExporter)
            with tempfile.TemporaryDirectory() as directory:
                ExportedModel(components, "stub").save_pretrained(directory)
                manifest = json.loads(Path(directory, "export.json").read_text(encoding="utf-8"))
                manifest["schema_version"] += 1
                manifest["components"]["model"]["metadata"]["added_later"] = True
                Path(directory, "export.json").write_text(json.dumps(manifest), encoding="utf-8")
                with self.assertLogs("transformers.exporters.base", level="WARNING") as logs:
                    loaded = ExportedModel.from_pretrained(directory)
        self.assertIn("newer format", logs.output[0])
        self.assertEqual(loaded.components["model"].metadata.architecture, "Stub")

    def test_from_pretrained_refuses_a_local_directory_without_an_export(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(OSError, "export.json"):
                ExportedModel.from_pretrained(directory)
            with self.assertRaisesRegex(OSError, "export.json"):
                ExportedModel.from_pretrained(directory, subfolder="onnx")


# ─────────────────────────────────────────────────────────────────────────────
# Registry edge cases the happy-path exports don't exercise
# ─────────────────────────────────────────────────────────────────────────────


class _Owner:
    def method(self):
        return "original"


@require_torch
class PatchRegistryEdgeCasesTest(unittest.TestCase):
    def test_patch_attributes_roll_back_on_exception(self):
        # Real exports never exit the trace via exception, so this rollback path is untested by
        # integration. If it ever regressed to leave already-installed patches in place when a
        # later factory raises, the *next* export would run against a leaked patch and fail in
        # a way that looks unrelated. Only this test would catch that.
        a, b = _Owner(), _Owner()

        def _bad_factory(original):
            raise RuntimeError("factory boom")

        with self.assertRaisesRegex(RuntimeError, "factory boom"):
            with patch_attributes(
                [
                    (a, "method", lambda original: lambda: "a-patched"),
                    (b, "method", _bad_factory),
                ]
            ):
                pass
        self.assertEqual(a.method(), "original")
        self.assertEqual(b.method(), "original")

    def test_register_patch_skips_unresolvable_path(self):
        # Silent-skip lets exporters co-exist when only one backend is installed.
        # Resolution moved from decoration time to apply_patches time (#50000): the string
        # path is now stored in _PATCHES, but apply_patches drops it (resolves to None) —
        # no patch installed, no exception, import-time safety unchanged.
        backend = "_test_unresolvable"

        @register_patch(backend, "does.not.exist.at.all")
        def _patch(original):
            return original

        try:
            # String is stored (lazy — not resolved yet)
            stored = exporter_utils._PATCHES.get(backend, [])
            self.assertEqual(len(stored), 1)
            self.assertEqual(stored[0][:2], ("does.not.exist.at", "all"))
            # apply_patches silently skips it — no patch installed, no exception
            with exporter_utils.apply_patches(backend):
                pass
        finally:
            exporter_utils._PATCHES.pop(backend, None)


@require_torch
class ChunkedVisionAttentionPatchTest(unittest.TestCase):
    def test_window_attention_with_uneven_windows(self):
        # Window attention leaves smaller windows at the image's edges when the grid isn't a multiple of the window
        from transformers import Qwen2_5_VLConfig
        from transformers.exporters import exporter_dynamo  # noqa: F401  (registers the patches)
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLVisionAttention

        torch.manual_seed(0)
        config = Qwen2_5_VLConfig(vision_config={"hidden_size": 32, "num_heads": 4}).vision_config
        config._attn_implementation = "sdpa"
        attention = Qwen2_5_VLVisionAttention(config).eval()

        def inputs(cu_seqlens):
            angles = torch.randn(cu_seqlens[-1], 4).repeat(1, 2)
            return (
                torch.randn(cu_seqlens[-1], 32),
                torch.tensor(cu_seqlens, dtype=torch.int32),
                angles.cos(),
                angles.sin(),
            )

        # The patched forward takes `**kwargs`, for which `dynamic_shapes` can't be given: exported through named inputs
        class Wrapper(nn.Module):
            def __init__(self):
                super().__init__()
                self.attention = attention

            def forward(self, hidden_states, cu_seqlens, cos, sin):
                return self.attention(hidden_states, cu_seqlens=cu_seqlens, position_embeddings=(cos, sin))

        wrapper = Wrapper()
        auto = {0: torch.export.Dim.AUTO}
        with torch.no_grad(), exporter_utils.apply_patches("dynamo"):
            program = torch.export.export(wrapper, inputs([0, 4, 8, 10]), dynamic_shapes=(auto,) * 4)

        new_inputs = inputs([0, 6, 9, 12, 13])
        with torch.no_grad():
            torch.testing.assert_close(program.module()(*new_inputs), wrapper(*new_inputs))


@require_torch
class GatedDeltaRulePatchTest(unittest.TestCase):
    """The chunked gated delta rule loops over 64-token chunks: traced on two, an export serves one, two and four."""

    def setUp(self):
        from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

        torch.manual_seed(0)
        config = Qwen3_5TextConfig(
            vocab_size=99,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            layer_types=["linear_attention", "full_attention"],
            linear_conv_kernel_dim=2,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_num_key_heads=4,
            linear_num_value_heads=8,
        )
        self.model = Qwen3_5ForCausalLM(config).eval()

    def _export_and_check_other_chunk_counts(self, exporter, config):
        def prompt(length):
            return {"input_ids": torch.randint(1, 98, (2, length)), "use_cache": False}

        # Traced on a whole number of chunks, which pads by none
        exported = exporter.export(self.model, prompt(128), config)
        for length in (30, 100, 250):
            inputs = prompt(length)
            with torch.no_grad():
                expected = self.model(**inputs).logits
            torch.testing.assert_close(exported(**inputs).logits.cpu(), expected, atol=1e-4, rtol=1e-4)
        return exported

    def test_dynamo(self):
        from torch.utils._pytree import tree_leaves

        from transformers.exporters import DynamoExporter

        program = self._export_and_check_other_chunk_counts(DynamoExporter(), DynamoConfig(dynamic=True)).program
        # Every backend converts this graph, and some refuse a non-finite constant (TensorRT's int8, from a `-inf` mask
        # fill): none in the ops' arguments or the lifted constants
        arguments = [leaf for node in program.graph.nodes for leaf in tree_leaves((node.args, node.kwargs))]
        self.assertTrue(all(math.isfinite(argument) for argument in arguments if isinstance(argument, float)))
        constants = [value for value in program.constants.values() if isinstance(value, torch.Tensor)]
        self.assertTrue(all(constant.isfinite().all() for constant in constants if constant.is_floating_point()))

    @require_onnxscript
    @require_onnxruntime
    def test_onnx(self):
        from transformers.exporters import OnnxExporter

        self._export_and_check_other_chunk_counts(OnnxExporter(), OnnxConfig(dynamic=True))

    @require_openvino
    def test_openvino(self):
        from transformers.exporters import OpenVINOConfig, OpenVINOExporter

        self._export_and_check_other_chunk_counts(OpenVINOExporter(), OpenVINOConfig(dynamic=True))


# ─────────────────────────────────────────────────────────────────────────────
# Leaf-tensor invariants that integration tests wouldn't visibly catch
# ─────────────────────────────────────────────────────────────────────────────


@require_torch
class LeafTensorInvariantsTest(unittest.TestCase):
    def test_duplicate_leaf_tensors_only_clones_repeats(self):
        # If this ever regressed to ``.clone()``-everything, ONNX exports would still succeed
        # and just get a bit bigger — no integration test would notice. Similarly, if it
        # stopped cloning the second occurrence, ONNX's output-node dedup would rename ports
        # in a way that only manifests as a stale name mapping.
        shared = torch.zeros(2)
        distinct = torch.ones(3)
        result = duplicate_leaf_tensors({"a": shared, "b": shared, "c": distinct})
        self.assertIs(result["a"], shared)
        self.assertIsNot(result["b"], shared)
        self.assertTrue(torch.equal(result["b"], shared))
        self.assertIs(result["c"], distinct)

    def test_cast_leaf_tensors_preserves_integer_dtypes(self):
        # ``prepare_for_export`` casts input trees to the model's dtype. If this ever started
        # coercing integer tensors (``input_ids``, indices, positions) to float, most exports
        # would still trace but embedding-lookup / bincount / index-select paths would fail
        # far downstream with confusing errors. Only this test would attribute it to the cast.
        out = cast_leaf_tensors(
            {
                "input_ids": torch.zeros(2, dtype=torch.int64),
                "attention_mask": torch.ones(2, dtype=torch.int32),
                "hidden": torch.zeros(2, dtype=torch.float32),
            },
            dtype=torch.float16,
            device=torch.device("cpu"),
        )
        self.assertEqual(out["input_ids"].dtype, torch.int64)
        self.assertEqual(out["attention_mask"].dtype, torch.int32)
        self.assertEqual(out["hidden"].dtype, torch.float16)


@require_torch
class AutoDynamicShapesTest(unittest.TestCase):
    def test_batch_feature_keeps_its_nested_structure(self):
        """A processor's `BatchFeature` exports like the dict of its items, a list under one key included (a
        deepstack tower's per-layer features)."""
        from transformers import BatchFeature
        from transformers.exporters import DynamoExporter

        class Model(nn.Module):
            def forward(self, hidden, deepstack):
                return hidden + deepstack[0] + deepstack[1]

        inputs = BatchFeature({"hidden": torch.randn(2, 4), "deepstack": [torch.randn(2, 4), torch.randn(2, 4)]})
        exported = DynamoExporter().export(Model().eval(), inputs, DynamoConfig(dynamic=True))
        hidden, deepstack = torch.randn(3, 4), [torch.randn(3, 4), torch.randn(3, 4)]
        torch.testing.assert_close(exported(hidden=hidden, deepstack=deepstack), hidden + deepstack[0] + deepstack[1])


# ─────────────────────────────────────────────────────────────────────────────
# decompose_prefill_decode guard (dead code without this test — no real generator
# calls forward < 2 times, so the branch would rot silently)
# ─────────────────────────────────────────────────────────────────────────────


@require_torch
class DecomposePrefillDecodeGuardTest(unittest.TestCase):
    def test_raises_when_generate_bypasses_forward(self):
        # Guards against generators that delegate to an inner model — the top-level ``forward``
        # captures at most one call, so the ``calls[0] / calls[1]`` indexing would raise a
        # confusing IndexError instead of the helpful RuntimeError below.
        class _FakeGenerator(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(1, 1)
                # `decompose_prefill_decode` bases its capture config on the model's own (mimics a
                # real `PreTrainedModel`); the guard under test fires afterwards on the capture count.
                self.generation_config = GenerationConfig()
                self.config = PreTrainedConfig()

            def forward(self, input_ids=None, **kwargs):
                return input_ids

            def generate(self, input_ids=None, max_new_tokens=None, min_new_tokens=None, **kwargs):
                return self.forward(input_ids=input_ids)  # a single top-level forward call

        with self.assertRaisesRegex(RuntimeError, "captured 1"):
            decompose_prefill_decode(
                _FakeGenerator(), {"input_ids": torch.zeros(1, 1, dtype=torch.long)}, multi_token_decode=False
            )


def _tiny_llava():
    """A two-layer LLaVA and forward inputs with one 30x30 image (25 patch tokens)."""
    from transformers import CLIPVisionConfig, LlamaConfig, LlavaConfig, LlavaForConditionalGeneration

    vision_config = CLIPVisionConfig(
        hidden_size=32, intermediate_size=37, num_hidden_layers=2, num_attention_heads=4, image_size=30, patch_size=6
    )
    text_config = LlamaConfig(
        vocab_size=99, hidden_size=32, intermediate_size=37, num_hidden_layers=2, num_attention_heads=4, pad_token_id=0
    )
    config = LlavaConfig(vision_config=vision_config, text_config=text_config, image_token_index=98)
    model = LlavaForConditionalGeneration(config).eval()
    input_ids = torch.cat([torch.full((1, 25), 98), torch.randint(1, 98, (1, 7))], dim=1)
    inputs = {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "pixel_values": torch.randn(1, 3, 30, 30),
    }
    return model, inputs


@require_torch
class DecomposeMultimodalTest(unittest.TestCase):
    def test_language_model_is_the_model_on_inputs_embeds(self):
        """The main graph is the model itself on the embeddings its text stack received, so it returns what the whole
        model does, head included."""
        model, inputs = _tiny_llava()
        components = decompose_multimodal(model, inputs)
        self.assertEqual(set(components), {"text_embeddings_model", "vision_embeddings_model", "language_model"})
        main = components["language_model"]
        self.assertIs(main.module, model)
        self.assertNotIn("pixel_values", main.inputs)
        self.assertNotIn("input_ids", main.inputs)
        with torch.no_grad():
            expected = model(**inputs).logits
            actual = main.module(**main.inputs).logits
        torch.testing.assert_close(actual, expected)

    def test_vision_graph_runs_on_another_image_count(self):
        """The vision graph takes other image counts than it was traced on: it exports `get_image_embeddings`, whose
        features are one tensor, where `get_image_features`' per-image split would have fixed the count."""
        from transformers import Qwen2VLConfig, Qwen2VLForConditionalGeneration
        from transformers.exporters import DynamoExporter
        from transformers.exporters.decompose import decompose_multimodal
        from transformers.exporters.utils import with_data_dependent_inputs

        config = Qwen2VLConfig(
            text_config={
                "vocab_size": 99,
                "hidden_size": 32,
                "intermediate_size": 37,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "rope_parameters": {"rope_type": "default", "mrope_section": [1, 1, 2]},
            },
            vision_config={
                "depth": 2,
                "embed_dim": 32,
                "hidden_size": 32,
                "num_heads": 4,
                "patch_size": 2,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2,
            },
            image_token_id=98,
            vision_start_token_id=96,
            vision_end_token_id=97,
        )
        model = Qwen2VLForConditionalGeneration(config).eval()

        def images(count):
            # 4x4 patches each, merged into 4 tokens
            return torch.randn(16 * count, 3 * 2 * 2 * 2), torch.tensor([[1, 4, 4]] * count)

        pixel_values, grid = images(2)
        input_ids = torch.tensor([([96] + [98] * 4 + [97]) * 2 + [5, 6, 7]])
        inputs = {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
            "mm_token_type_ids": (input_ids == 98).long(),
            "pixel_values": pixel_values,
            "image_grid_thw": grid,
        }
        vision = decompose_multimodal(model, with_data_dependent_inputs(model, inputs))["vision_embeddings_model"]
        exported = DynamoExporter().export(vision.module, vision.inputs, DynamoConfig(dynamic=True))
        with torch.no_grad():
            for count in (2, 3, 5):
                pixel_values, grid = images(count)
                feed = {
                    "pixel_values": pixel_values,
                    "grid_thw": grid,
                    **model.model.visual.get_data_dependent_inputs(grid),
                }
                expected = torch.cat(model.model.get_image_features(pixel_values, grid).pooler_output)
                torch.testing.assert_close(exported(**{k: v for k, v in feed.items() if k in vision.inputs}), expected)

    def test_embedded_inputs_drop_the_modality_side_inputs(self):
        """The language model takes the embeddings, not a modality's side inputs (EmbeddingGemma2's
        `image_position_ids`, LLaVA-OneVision's `batch_num_images`, LFM2-VL's `spatial_shapes`, an audio tower's
        `input_features_mask`), which a text-only call doesn't carry."""
        inputs = {
            "inputs_embeds": torch.randn(2, 6, 16),
            "attention_mask": torch.ones(2, 6, dtype=torch.long),
            "pixel_values": torch.randn(2, 16, 48),
            "image_position_ids": torch.zeros(2, 16, 2, dtype=torch.long),
            "batch_num_images": torch.ones(2, dtype=torch.long),
            "spatial_shapes": torch.ones(2, 2, dtype=torch.long),
            "input_features": torch.randn(2, 10, 8),
            "input_features_mask": torch.ones(2, 10, dtype=torch.bool),
        }
        self.assertEqual(sorted(embedded_inputs(inputs, {})), ["attention_mask", "inputs_embeds"])

    def test_modality_specs_cover_every_getter_only_input(self):
        """Every `forward` input a multimodal model reads only to compute its features belongs to a modality in
        `_MODALITY_SPECS`: the language model would otherwise keep it as a graph input, which a text-only call can't
        give. Checked on the source of each model that scatters features into its embeddings, since the processor
        inputs that hit it (LLaVA-OneVision's `batch_num_images`) are rarely in a model tester's."""
        import ast

        import transformers.models
        from transformers.exporters.decompose import _MODALITY_SPECS

        getters = {"get_image_features", "get_video_features", "get_audio_features"}
        merges = {"get_placeholder_mask", "masked_scatter"}
        # Settings rather than tensors, and the anyres image sizes, which only the runtime reads
        not_graph_inputs = {
            "vision_feature_layer",
            "vision_feature_select_strategy",
            "interpolate_pos_encoding",
            "downsample_mode",
            "sample",
            "image_sizes",
        }
        known = {key for spec in _MODALITY_SPECS for key in (*spec.input_keys, spec.grid_key)} | not_graph_inputs
        missing = []
        for path in sorted(Path(transformers.models.__path__[0]).glob("*/modeling_*.py")):
            for cls in [node for node in ast.parse(path.read_text()).body if isinstance(node, ast.ClassDef)]:
                for forward in [
                    node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "forward"
                ]:
                    attributes = {node.attr for node in ast.walk(forward) if isinstance(node, ast.Attribute)}
                    if not (attributes & getters and attributes & merges):
                        continue
                    getter_calls = [
                        node
                        for node in ast.walk(forward)
                        if isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Attribute)
                        and node.func.attr in getters
                    ]
                    in_getters = {id(node) for call in getter_calls for node in ast.walk(call)}
                    for argument in forward.args.args[1:] + forward.args.kwonlyargs:
                        reads = [
                            node
                            for node in ast.walk(forward)
                            if isinstance(node, ast.Name)
                            and node.id == argument.arg
                            and isinstance(node.ctx, ast.Load)
                        ]
                        if reads and argument.arg not in known and all(id(node) in in_getters for node in reads):
                            missing.append(f"{cls.name}.{argument.arg}")
        self.assertEqual(missing, [], "add these inputs to their modality in `exporters.decompose._MODALITY_SPECS`")

    def test_export_multimodal_exports_each_component(self):
        from transformers.exporters import DynamoExporter

        model, inputs = _tiny_llava()
        exported = DynamoExporter().export_multimodal(model, inputs, DynamoConfig())
        names = {"text_embeddings_model", "vision_embeddings_model", "language_model"}
        self.assertEqual(set(exported.components), names)
        with tempfile.TemporaryDirectory() as directory:
            exported.save_pretrained(directory)
            self.assertEqual(set(ExportedModel.from_pretrained(directory, trust_remote_code=True).components), names)


@require_torch
@require_executorch
class ExecutorchRangeConstraintsTest(unittest.TestCase):
    def test_merged_dims_count_once(self):
        from transformers.exporters.exporter_executorch import _MAX_DIM_FLOOR, _fix_range_constraints

        class _PerLayerCaches(nn.Module):
            def forward(self, caches):
                return [cache + caches[0] for cache in caches]

        # one length per layer's cache, which export merges into one symbol since they're added together
        caches = [torch.randn(1, 8) for _ in range(32)]
        program = torch.export.export(
            _PerLayerCaches(), (caches,), dynamic_shapes=([{1: torch.export.Dim.AUTO} for _ in caches],)
        )
        _fix_range_constraints(program)
        self.assertEqual([vr.upper for vr in program.range_constraints.values()], [_MAX_DIM_FLOOR])
