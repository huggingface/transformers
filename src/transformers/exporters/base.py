# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
# Modifications Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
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
"""Abstract base class for all Transformers exporters."""

from __future__ import annotations

import copy
import dataclasses
import functools
import inspect
import json
import os
import sys
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Callable, MutableMapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..dynamic_module_utils import resolve_trust_remote_code
from ..generation import GenerationConfig
from ..models.auto.configuration_auto import AutoConfig
from ..utils import CONFIG_NAME, GENERATION_CONFIG_NAME, PushToHubMixin, logging
from ..utils.hub import cached_file, cached_files, hf_api
from ..utils.import_utils import is_torch_available
from .components import Component
from .configs import ExportConfigMixin, ExportFormat
from .decompose import (
    DECODE_GRAPH,
    PREFILL_GRAPH,
    decode_graph_name,
    decompose_for_generation,
    decompose_multimodal,
)
from .metadata import ExportMetadata, register_treespec_types
from .quantizers.utils import capture_calibration_inputs
from .utils import check_packages, with_data_dependent_inputs


if is_torch_available():
    import torch

if TYPE_CHECKING:
    from ..cache_utils import Cache
    from ..configuration_utils import PreTrainedConfig
    from ..modeling_utils import PreTrainedModel
    from .runners.base import ModelRunner


logger = logging.get_logger(__name__)

# Backend, file and recorded metadata per component. Kept outside the programs because not every format
# can carry the metadata (`torch.export` cannot).
EXPORT_MANIFEST_FILE = "export.json"
EXPORT_SCHEMA_VERSION = 1


@dataclass
class ExportedComponent:
    """One exported graph: the backend's program, and what the exporter recorded about it."""

    program: Any
    metadata: ExportMetadata


class ExportedModel(PushToHubMixin):
    """An exported model: its graphs (`components`, `{name: ExportedComponent}`) and the configs they were traced
    against, called the way you'd call the model it came from.

    [`~HfExporter.export`] produces a single `"model"` component, whose program is `.program`;
    [`~HfExporter.export_multimodal`] one component per modality, plus the text embeddings and the model on
    `inputs_embeds`; [`~HfExporter.export_for_generation`] one component per generation stage.

    ```python
    >>> exported = OnnxExporter().export(model, inputs, OnnxConfig(dynamic=True))
    >>> exported.save_pretrained("exported")
    >>> outputs = ExportedModel.from_pretrained("exported", device="cuda")(**inputs)
    >>> outputs.last_hidden_state
    ```
    """

    def __init__(
        self,
        components: dict[str, ExportedComponent],
        export_format: ExportFormat | str,
        config: PreTrainedConfig | None = None,
        generation_config: GenerationConfig | None = None,
        generation: bool = False,
    ):
        self.components = dict(components)
        self.export_format = export_format
        self.config = config
        self.generation_config = generation_config
        # Graphs `generate` drives (`HfExporter.export_for_generation`)
        self.generation = generation
        self._runners: dict[str, ModelRunner] | None = None

    def __repr__(self) -> str:
        return f"{type(self).__name__}(format={str(self.export_format)!r}, components={list(self.components)})"

    def _single_component(self) -> str:
        """The name of the export's one component: `.program` and calling it need a single graph."""
        if len(self.components) != 1:
            raise ValueError(
                f"This export has {len(self.components)} components ({list(self.components)}): `.program` and "
                "calling it need a single-graph export (`HfExporter.export`); take a component's program from "
                "`.components[name]`."
            )
        return next(iter(self.components))

    @property
    def program(self):
        """The backend's own program, for a single-graph export."""
        return self.components[self._single_component()].program

    @functools.cached_property
    def weightless_model(self) -> PreTrainedModel | None:
        """The source model's base, built from `config` on the meta device (no weights): its code computes the inputs
        the export takes precomputed (`get_data_dependent_inputs`)."""
        from ..models.auto import AutoModel

        try:
            with torch.device("meta"):
                return AutoModel.from_config(self.config)
        except ValueError:
            return None

    def get_data_dependent_inputs(self, **kwargs) -> dict[str, Any]:
        """The source model's `get_data_dependent_inputs`, run by its code alone (`weightless_model`): `generate` adds
        them to the steps it runs, as it does for the model, so each graph gets what it was traced with."""
        get_data_dependent_inputs = getattr(self.weightless_model, "get_data_dependent_inputs", None)
        return get_data_dependent_inputs(**kwargs) if get_data_dependent_inputs is not None else {}

    @property
    def runners(self) -> dict[str, ModelRunner]:
        """The runner of each component, on the backend's default device unless [`~ExportedModel.to`] picked one."""
        if self._runners is None:
            self.to()
        return self._runners

    @property
    def device(self) -> torch.device:
        """Where the export runs."""
        return next(iter(self.runners.values())).device

    @property
    def dtype(self) -> torch.dtype:
        """The precision the export was traced at."""
        return getattr(torch, next(iter(self.components.values())).metadata.export_dtype)

    def to(self, device=None, **runner_kwargs) -> ExportedModel:
        """Load the programs on their backend's runtime, on `device` (the backend's default when `None`).
        `runner_kwargs` go to the backend's runner: `providers` and `session_options` for ONNX Runtime, `config`
        (compile properties) and `torch_threads` (split the CPU with torch work around the model) for OpenVINO."""
        from .auto import get_runner_class

        runner_class = get_runner_class(self.export_format)
        self._runners = {
            name: runner_class.from_program(component.program, component.metadata, device, **runner_kwargs)
            for name, component in self.components.items()
        }
        return self

    def __call__(self, **kwargs) -> Any:
        """Run a single-graph export, returning what the source model returns. Kwargs the export was not traced with
        are dropped, so a processor's whole output can be passed; the runner's `share_inputs` and `share_outputs` go to
        it (see [`ModelRunner.__call__`])."""
        name = self._single_component()
        runner = self.runners[name]
        runner_options = {key: kwargs.pop(key) for key in ("share_inputs", "share_outputs") if key in kwargs}
        traced_kwargs = runner.metadata.kwargs
        if self.config is not None and any(key not in kwargs for key in traced_kwargs):
            kwargs = with_data_dependent_inputs(self.weightless_model, kwargs)
        unused = [key for key in kwargs if key not in traced_kwargs]
        if unused:
            logger.warning_once(f"Dropping inputs the export was not traced with: {unused}.")
        inputs = {key: value for key, value in kwargs.items() if key in traced_kwargs}
        return runner(**runner_options, **inputs)

    def save_pretrained(
        self, save_directory: str | Path, push_to_hub: bool = False, save_weights: bool = True, **kwargs
    ) -> None:
        """Write the components (one file each), the configs, and a manifest naming each component's file and the
        metadata recorded when tracing it. [`~ExportedModel.from_pretrained`] loads them back.

        Args:
            save_directory (`str` or `Path`):
                The directory to write to, created if it does not exist.
            save_weights (`bool`, *optional*, defaults to `True`):
                Whether to write the model's weights. Without them, the export loads them from the model's checkpoint
                in the same directory or repo, through [`~PreTrainedModel.from_pretrained`]: its graphs can be pushed
                next to the model's weights, which aren't uploaded again. Only the MLX exporter supports it.
            push_to_hub (`bool`, *optional*, defaults to `False`):
                Whether to upload the saved files to the Hub too, to `repo_id` (defaults to the name of
                `save_directory` in your namespace).
            kwargs (`dict[str, Any]`, *optional*):
                Passed to the Hub upload: `repo_id`, `commit_message`, `token`, `private`, ...
        """
        from .auto import get_exporter_class

        exporter = get_exporter_class(self.export_format)
        directory = Path(save_directory)
        directory.mkdir(parents=True, exist_ok=True)
        if push_to_hub:
            commit_message = kwargs.pop("commit_message", None)
            repo_id = kwargs.pop("repo_id", directory.name)
            repo_id = hf_api().create_repo(repo_id, exist_ok=True, **kwargs).repo_id
            files_timestamps = self._get_files_timestamps(directory)

        entries = {}
        # Written aside, then moved over the old files: a program loaded from this directory may still read them
        # (OpenVINO maps its weights), and a moved file leaves the one it replaces readable.
        with tempfile.TemporaryDirectory(dir=directory) as staging:
            programs = {}
            for name, component in self.components.items():
                filename = f"{exporter.program_prefix}{name}{exporter.program_suffix}"
                programs[filename] = component.program
                entries[name] = {"file": filename, "metadata": dataclasses.asdict(component.metadata)}
            exporter.save_programs(programs, Path(staging), save_weights=save_weights)
            for file in Path(staging).iterdir():
                os.replace(file, directory / file.name)

        manifest = {
            "schema_version": EXPORT_SCHEMA_VERSION,
            "export_format": str(self.export_format),
            "generation": self.generation,
            "components": entries,
        }
        (directory / EXPORT_MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        if self.config is not None:
            self.config.save_pretrained(directory)
        if self.generation_config is not None:
            self.generation_config.save_pretrained(directory)
        if push_to_hub:
            self._upload_modified_files(
                directory, repo_id, files_timestamps, commit_message=commit_message, token=kwargs.get("token")
            )

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | Path,
        *,
        device=None,
        cache_dir: str | os.PathLike | None = None,
        force_download: bool = False,
        local_files_only: bool = False,
        token: str | bool | None = None,
        revision: str = "main",
        subfolder: str = "",
        trust_remote_code: bool = False,
        **runner_kwargs,
    ) -> ExportedModel:
        """Load what [`~ExportedModel.save_pretrained`] wrote: each component through its backend's
        [`~HfExporter.load_program`], with its metadata, and the configs saved next to them. The programs are loaded
        on their backend's runtime right away, ready to run.

        Args:
            pretrained_model_name_or_path (`str` or `Path`):
                A local directory, or a Hub repo id. From the Hub, only the files the manifest names are
                downloaded, so an export can sit next to the model's own weights.
            device (`str` or `torch.device`, *optional*):
                Where to run it (the backend's default when `None`).
            cache_dir (`Union[str, os.PathLike]`, *optional*):
                Path to a directory in which a downloaded pretrained model configuration should be cached if the
                standard cache should not be used.
            force_download (`bool`, *optional*, defaults to `False`):
                Whether or not to force the (re-)download of the model weights and configuration files, overriding the
                cached versions if they exist.
            local_files_only (`bool`, *optional*, defaults to `False`):
                Whether or not to only look at local files (i.e., do not try to download the model).
            token (`str` or `bool`, *optional*):
                The token to use as HTTP bearer authorization for remote files. If `True`, or not specified, will use
                the token generated when running `hf auth login` (stored in `~/.huggingface`).
            revision (`str`, *optional*, defaults to `"main"`):
                The specific model version to use. It can be a branch name, a tag name, or a commit id, since we use a
                git-based system for storing models and other artifacts on huggingface.co, so `revision` can be any
                identifier allowed by git.

                <Tip>

                To test a pull request you made on the Hub, you can pass `revision="refs/pr/<pr_number>"`.

                </Tip>
            subfolder (`str`, *optional*, defaults to `""`):
                In case the relevant files are located inside a subfolder of the model repo on huggingface.co, you can
                specify the folder name here.
            trust_remote_code (`bool`, *optional*, defaults to `False`):
                Whether to run code the export holds: the config of a model whose code lives in its repo, as for
                [`~AutoConfig.from_pretrained`], and programs of a format whose loading runs code (`torch.export`'s
                pickled `.pt2`), which can't be loaded without it. Only pass it for an export you trust.
            runner_kwargs (*optional*):
                The backend's runner options, as for [`~ExportedModel.to`]: `providers` and `session_options` for
                ONNX Runtime, `config` and `torch_threads` for OpenVINO.
        """
        from .auto import EXPORT_BACKENDS, get_exporter_class, get_runner_class

        download_kwargs = {
            "cache_dir": cache_dir,
            "force_download": force_download,
            "local_files_only": local_files_only,
            "token": token,
            "revision": revision,
            "subfolder": subfolder,
        }
        manifest_file = cached_file(
            pretrained_model_name_or_path,
            EXPORT_MANIFEST_FILE,
            _raise_exceptions_for_missing_entries=False,
            **download_kwargs,
        )
        if manifest_file is None:
            # An optimum library's export, which writes no manifest, loads off its graphs
            from .optimum import load_optimum_export

            return load_optimum_export(
                pretrained_model_name_or_path, cls, device, runner_kwargs, trust_remote_code, **download_kwargs
            )
        manifest = json.loads(Path(manifest_file).read_text(encoding="utf-8"))
        if manifest.get("schema_version", 1) > EXPORT_SCHEMA_VERSION:
            logger.warning(
                f"This export was saved in a newer format (schema {manifest['schema_version']}) than this version of "
                f"transformers reads ({EXPORT_SCHEMA_VERSION}): some fields might be ignored or misinterpreted."
            )
        exporter = get_exporter_class(manifest["export_format"])
        if exporter.requires_trust_remote_code:
            # Gated as remote code even from a local directory, as `custom_generate` is
            trust_remote_code = resolve_trust_remote_code(
                trust_remote_code,
                str(pretrained_model_name_or_path),
                has_local_code=False,
                has_remote_code=True,
                error_message=(
                    f"`{pretrained_model_name_or_path}` holds {exporter.export_format} programs, which run code when "
                    "loaded: they are pickled."
                ),
            )
        has_runner = EXPORT_BACKENDS[exporter.export_format].runner is not None
        runner_options = []
        if has_runner:
            parameters = inspect.signature(get_runner_class(exporter.export_format).from_program).parameters
            runner_options = [name for name in parameters if name not in ("program", "metadata", "device")]
        unknown = [name for name in runner_kwargs if name not in runner_options]
        if unknown:
            raise TypeError(f"Unknown kwargs {unknown}: the {exporter.export_format} runner takes {runner_options}.")
        program_files = list(
            dict.fromkeys(
                file for entry in manifest["components"].values() for file in exporter.program_files(entry["file"])
            )
        )
        cached_files(pretrained_model_name_or_path, program_files, **download_kwargs)
        cached_files(
            pretrained_model_name_or_path,
            [
                file
                for entry in manifest["components"].values()
                for file in exporter.optional_program_files(entry["file"])
            ],
            _raise_exceptions_for_missing_entries=False,
            **download_kwargs,
        )
        cached_files(
            pretrained_model_name_or_path,
            [CONFIG_NAME, GENERATION_CONFIG_NAME],
            _raise_exceptions_for_missing_entries=False,
            **download_kwargs,
        )
        directory = Path(manifest_file).parent
        metadatas = {
            name: ExportMetadata.from_dict(entry["metadata"]) for name, entry in manifest["components"].items()
        }
        # A program whose inputs or outputs hold a cache can't be read back until the cache is a pytree node.
        for metadata in metadatas.values():
            for spec in (metadata.in_spec, metadata.out_spec):
                if spec is not None:
                    register_treespec_types(spec)
        config = (
            AutoConfig.from_pretrained(directory, trust_remote_code=trust_remote_code)
            if (directory / CONFIG_NAME).exists()
            else None
        )

        def load_model(architecture: str) -> PreTrainedModel:
            """The source model from its checkpoint, beside the export, in the precision it was exported at, for its
            weights alone: without the Hub kernels its forward would run."""
            dtype = getattr(torch, next(iter(metadatas.values())).export_dtype)
            return _model_class(config, architecture, pretrained_model_name_or_path, download_kwargs).from_pretrained(
                pretrained_model_name_or_path,
                dtype=dtype,
                trust_remote_code=trust_remote_code,
                use_kernels=False,
                **download_kwargs,
            )

        programs = exporter.load_programs(
            {name: directory / entry["file"] for name, entry in manifest["components"].items()}, load_model
        )
        components = {name: ExportedComponent(programs[name], metadatas[name]) for name in manifest["components"]}
        generation_config = (
            GenerationConfig.from_pretrained(directory) if (directory / GENERATION_CONFIG_NAME).exists() else None
        )
        model_class = _exported_model_class(components, generation=manifest.get("generation", False))
        if not issubclass(model_class, cls):
            raise TypeError(
                f"{pretrained_model_name_or_path} runs as a {model_class.__name__}, not a {cls.__name__}: load it with "
                f"`{model_class.__name__}.from_pretrained` or `ExportedModel.from_pretrained`."
            )
        model = model_class(
            components,
            exporter.export_format,
            config=config,
            generation_config=generation_config,
            generation=manifest.get("generation", False),
        )
        if has_runner:
            model.to(device, **runner_kwargs)
        return model


def _model_class(config, architecture: str, pretrained_model_name_or_path, download_kwargs) -> type[PreTrainedModel]:
    """The class named `architecture`: Transformers', or the one the repo's code defines (`config.auto_map`)."""
    import transformers

    if (model_class := getattr(transformers, architecture, None)) is not None:
        return model_class
    from ..dynamic_module_utils import get_class_from_dynamic_module

    reference = next(ref for ref in getattr(config, "auto_map", {}).values() if ref.endswith(f".{architecture}"))
    return get_class_from_dynamic_module(reference, pretrained_model_name_or_path, **download_kwargs)


def _exported_model_class(component_names, generation: bool = False) -> type[ExportedModel]:
    """The class an export runs as, from its components: a multimodal split as an `ExportedMultimodalModel`, and a
    generation export as the model `generate` drives."""
    from .generation import ExportedModelForCausalLM, ExportedModelForSeq2SeqLM, ExportedMultimodalModelForCausalLM
    from .multimodal import MULTIMODAL_COMPONENTS, ExportedMultimodalModel

    # Beside a prompt graph, the language model is `decode_model`.
    names = {"language_model" if name == DECODE_GRAPH else name for name in component_names if name != PREFILL_GRAPH}
    multimodal = {"language_model", "text_embeddings_model"} <= names <= MULTIMODAL_COMPONENTS
    if generation:
        if "encoder_model" in component_names:
            return ExportedModelForSeq2SeqLM
        return ExportedMultimodalModelForCausalLM if multimodal else ExportedModelForCausalLM
    return ExportedMultimodalModel if multimodal else ExportedModel


def _is_dynamic(config) -> bool:
    """Whether the decode graph's export config (or the single config) exports dynamic shapes."""
    decode_config = config.get(decode_graph_name(config)) if isinstance(config, dict) else config
    return bool(getattr(decode_config, "dynamic", False) or getattr(decode_config, "dynamic_shapes", None))


def _is_dynamic(config) -> bool:
    """Whether the decode graph's export config (or the single config) exports dynamic shapes."""
    decode_config = config.get(decode_graph_name(config)) if isinstance(config, dict) else config
    return bool(getattr(decode_config, "dynamic", False) or getattr(decode_config, "dynamic_shapes", None))


def _switches_kernels_on_query_length(model) -> bool:
    """Whether the model's linear attention runs the chunked gated delta rule beyond one token and the recurrent one
    for a single token (Qwen3.5's, Qwen3-Next's): a decode graph traced on several tokens keeps the chunked kernel,
    which a one-token step then runs wrong, so the decode graph takes one token."""
    return any(
        hasattr(sys.modules.get(type(module).__module__), "torch_chunk_gated_delta_rule") for module in model.modules()
    )


class HfExporter(ABC):
    """
    Abstract base class for all Transformers exporters.

    To add a backend, subclass and implement [`~HfExporter.export_program`] to trace one graph, and
    [`~HfExporter.save_program`] / [`~HfExporter.load_program`] to write one out and read it back. The public
    [`~HfExporter.export`] and [`~HfExporter.export_for_generation`] build an [`ExportedModel`] on top of
    them.
    """

    export_format: ExportFormat | str
    config_class: type[ExportConfigMixin]
    # A saved component's file is `<program_prefix><name><program_suffix>` (`model.onnx`, `openvino_decode.xml`).
    program_suffix: str
    # Only for formats whose extension doesn't name them (OpenVINO's `.xml` / `.bin`).
    program_prefix: str = ""
    # `export_for_generation`'s default: whether an encoder-decoder's decode graph writes its own cross-attention cache.
    decoder_writes_cross_cache: bool = False
    # Whether loading a saved program runs code from it (a pickle), so `from_pretrained` needs `trust_remote_code`.
    requires_trust_remote_code: bool = False

    required_packages: list[str] = []
    # Hard minimum versions — the exporter raises below these (features it relies on are absent).
    min_versions: dict[str, str] = {}
    # Versions the exporter is validated against — a mismatch only warns.
    tested_versions: dict[str, str] = {}

    def __init__(self):
        self.validate_environment()
        # The model `export`, `export_multimodal` or `export_for_generation` is exporting: its components trace parts of
        # it, whose weights a backend can name as the model does (MLX's, to load them from its checkpoint)
        self.source_model: PreTrainedModel | None = None

    def validate_environment(self):
        """Check `required_packages` are installed and warn on version drift from `tested_versions`."""
        check_packages(self.__class__.__name__, self.required_packages, self.min_versions, self.tested_versions)

    @abstractmethod
    def export_program(
        self,
        model: PreTrainedModel,
        sample_inputs: MutableMapping[str, torch.Tensor | Cache],
        config: ExportConfigMixin,
    ) -> tuple[Any, ExportMetadata]:
        """
        Trace one graph. The backend extension point, paired with [`~HfExporter.save_program`].

        Args:
            model ([`PreTrainedModel`]):
                The model to export.
            sample_inputs (`dict[str, torch.Tensor | Cache]`):
                **Forward** kwargs — what you'd pass to `model(**sample_inputs)`. These are used
                directly as the example inputs during tracing. For an autoregressive decode-step
                export, this means you need to include `cache`, etc.
                If you only have generation-style inputs, use [`~HfExporter.export_for_generation`]
                instead — it runs `model.generate` for you and exports each stage.
            config ([`~transformers.exporters.configs.ExportConfigMixin`]):
                Backend-specific configuration.

        Returns:
            `tuple[Any, ExportMetadata]`: The backend's program object (`ExportedProgram`, `onnx_ir.Model`,
            `ExecutorchProgramManager`, `openvino.Model`) and the metadata recorded while tracing it
            ([`~exporters.metadata.build_export_metadata`]), returned separately since only some formats can
            carry it.
        """

    @classmethod
    @abstractmethod
    def save_program(cls, program: Any, path: str | Path) -> None:
        """Write one program returned by [`~HfExporter.export_program`] to `path`, in the backend's file format."""

    @classmethod
    @abstractmethod
    def load_program(cls, path: str | Path) -> Any:
        """Read back a program written by [`~HfExporter.save_program`]. It can differ from what
        [`~HfExporter.export_program`] returned: a runtime `Program` for ExecuTorch, whose `ExecutorchProgramManager`
        can't be rebuilt from the file."""

    @classmethod
    def save_programs(cls, programs: dict[str, Any], directory: Path, save_weights: bool = True) -> None:
        """Write the programs of one export, `{filename: program}`, to `directory`: each with
        [`~HfExporter.save_program`], unless the backend writes what they share once (MLX's weights). Without
        `save_weights`, the weights are left to the model's checkpoint, which a backend that can't load them from it
        refuses."""
        if not save_weights:
            raise NotImplementedError(f"{cls.__name__} can't load its weights from the model's checkpoint.")
        for filename, program in programs.items():
            cls.save_program(program, directory / filename)

    @classmethod
    def load_programs(
        cls, paths: dict[str, Path], load_model: Callable[[str], PreTrainedModel] | None = None
    ) -> dict[str, Any]:
        """Read back what [`~HfExporter.save_programs`] wrote, `{name: path}` to `{name: program}`. `load_model(class
        name)` loads the source model from its checkpoint, for the weights an export saved without."""
        return {name: cls.load_program(path) for name, path in paths.items()}

    @classmethod
    def optional_program_files(cls, filename: str) -> list[str]:
        """Files a program saved as `filename` may have beside it, downloaded where they exist (MLX's `.mlxfn`)."""
        return []

    @classmethod
    def program_files(cls, filename: str) -> list[str]:
        """The files [`~HfExporter.save_program`] writes for a program saved as `filename`: the file itself, plus
        any the format keeps beside it (weights, external data)."""
        return [filename]

    def _export_component(self, model, sample_inputs, config: ExportConfigMixin | dict[str, Any]) -> ExportedComponent:
        if isinstance(config, dict):
            config = self.config_class(**config)
        elif not isinstance(config, self.config_class):
            raise TypeError(f"Expected config to be a {self.config_class.__name__} or dict, got {type(config)}")
        program, metadata = self.export_program(model, sample_inputs, config=config)
        metadata.export_config = json.loads(config.to_json_string())
        return ExportedComponent(program, metadata)

    def _export_components(
        self,
        components: dict[str, Component],
        config: ExportConfigMixin | dict[str, ExportConfigMixin],
        calibration: Callable[[list], dict[str, list]] | None = None,
    ) -> dict[str, ExportedComponent]:
        """Export each component with `config`, or with its entry in a per-component `config` dict. A single config
        whose quantizer has a `calibration_dataset` is spread over the components: `calibration(dataset)` gives each
        component's own inputs to those samples, which it calibrates on."""
        quantizer = None if isinstance(config, dict) else config.quantizer
        if calibration is not None and quantizer is not None and quantizer.calibration_dataset:
            samples = calibration(quantizer.calibration_dataset)
            config = {
                name: dataclasses.replace(config, quantizer=quantizer.with_calibration(samples[name]))
                for name in components
            }
        if isinstance(config, dict):
            missing = set(components) - set(config)
            if missing:
                raise ValueError(
                    f"Per-component `config` dict is missing entries for: {sorted(missing)}. "
                    f"Expected one entry per component: {sorted(components)}."
                )
        exported: dict[str, ExportedComponent] = {}
        for name, component in components.items():
            component_config = config[name] if isinstance(config, dict) else config
            # A single config's prompt graph is dynamic, taking any prompt, even behind a static decode graph.
            if name == PREFILL_GRAPH and not isinstance(config, dict):
                component_config = dataclasses.replace(config, dynamic=True)
            try:
                exported[name] = self._export_component(component.module, component.inputs, component_config)
            except Exception as e:
                raise RuntimeError(
                    f"{self.__class__.__name__}.export_program failed on component '{name}' "
                    f"(submodel={type(component.module).__name__}, input keys={list(component.inputs)})."
                ) from e
        return exported

    def export(
        self,
        model: PreTrainedModel,
        sample_inputs: MutableMapping[str, torch.Tensor | Cache],
        config: ExportConfigMixin | dict[str, Any],
    ) -> ExportedModel:
        """
        Export the model as one graph.

        Takes the same **forward** kwargs as [`~HfExporter.export_program`].

        Returns:
            [`ExportedModel`]: A single `"model"` component; the backend's program is `.program`, and
            `save_pretrained` writes it with its metadata and the model config.
        """
        self.source_model = model
        component = self._export_component(model, sample_inputs, config)
        # A decomposed component (e.g. `FSMTEncoder`) is a plain `nn.Module` with no config.
        return ExportedModel({"model": component}, self.export_format, config=getattr(model, "config", None))

    def export_multimodal(
        self,
        model: PreTrainedModel,
        sample_inputs: MutableMapping[str, torch.Tensor | Cache],
        config: ExportConfigMixin | dict[str, ExportConfigMixin],
    ) -> ExportedModel:
        """
        Split a multi-modal model and export each component.

        Takes **forward** kwargs, like [`~HfExporter.export`]. The model is split by
        [`~exporters.decompose.decompose_multimodal`]: the token embeddings (`"text_embeddings_model"`), one graph per
        modality present (`"vision_embeddings_model"`, `"audio_embeddings_model"`, ...), and the model itself on
        `inputs_embeds` (`"language_model"`), its head included. Scattering the features into the embeddings stays
        outside the graphs.

        Args:
            model ([`PreTrainedModel`]):
                The multi-modal model to export.
            sample_inputs (`dict[str, torch.Tensor]`):
                **Forward** kwargs, typically a processor's output: `input_ids`, `attention_mask` and the modality
                inputs (`pixel_values`, `input_features`, ...).
            config ([`~transformers.exporters.configs.ExportConfigMixin`] or `dict[str, ExportConfigMixin]`):
                Backend settings: one for all components, or a dict naming every component. With one config whose
                quantizer has a `calibration_dataset` of forward kwargs, each component calibrates on its own inputs
                to those samples.

        Returns:
            [`ExportedMultimodalModel`]: One [`ExportedComponent`] per component, called like the model.
        """
        self.source_model = model
        components = decompose_multimodal(model, with_data_dependent_inputs(model, sample_inputs))

        def calibration(dataset):
            samples: dict[str, list] = {}
            for sample in dataset:
                for name, component in decompose_multimodal(model, with_data_dependent_inputs(model, sample)).items():
                    samples.setdefault(name, []).append(component.inputs)
            return samples

        from .multimodal import ExportedMultimodalModel

        return ExportedMultimodalModel(
            self._export_components(components, config, calibration),
            self.export_format,
            config=getattr(model, "config", None),
        )

    def export_for_generation(
        self,
        model: PreTrainedModel,
        sample_inputs: MutableMapping[str, torch.Tensor | Cache],
        config: ExportConfigMixin | dict[str, ExportConfigMixin],
        *,
        generation_config: GenerationConfig | None = None,
        multi_token_decode: bool | None = None,
        decoder_writes_cross_cache: bool | None = None,
        keep_all_logits: bool = False,
    ) -> ExportedModel:
        """
        Decompose a generative model into the components a generation loop drives, and export each.

        The model is run on **generate** kwargs to capture what each component is called with
        ([`~exporters.decompose.decompose_for_generation`]). A decode graph taking several tokens
        (`multi_token_decode`) also serves the prompt. One taking a single token (a static export's, or with
        `multi_token_decode=False`) is named `"decode_model"` and leaves the prompt to a graph of its own,
        `"prefill_model"`: prefill and decode are disaggregated, at the cost of a second copy of the weights. With a
        single static config, the prompt graph is dynamic all the same; a static one (a per-component config) takes
        prompts of the captured length only (another raises). A stateful export (OpenVINO's) keeps the cache as each
        graph's state: the decode graph continues from a copy of the prompt graph's.

        Args:
            model ([`PreTrainedModel`]):
                The generative model to export. Must support `model.generate(**sample_inputs)`.
            sample_inputs (`dict[str, torch.Tensor | Cache]`):
                **Generate** kwargs: typically `input_ids` + `attention_mask`, plus any modality inputs.
            config ([`~transformers.exporters.configs.ExportConfigMixin`] or `dict[str, ExportConfigMixin]`):
                Backend settings: one for all components, or a dict naming every component.
            generation_config ([`~generation.GenerationConfig`], *optional*):
                The config the capture generates under, which fixes the cache the graphs are traced against (pass
                `cache_implementation="static"` for a fixed-size `StaticCache`). Saved with the export.
            multi_token_decode (`bool`, *optional*):
                Whether the decode graph takes several query tokens at once, so it takes the whole prompt in one call.
                Defaults to whether the decode config is dynamic, except for a model whose linear attention switches
                kernels on the query length (Qwen3.5's); refused on a static one. Without it the prompt gets a graph
                of its own (see above).
            decoder_writes_cross_cache (`bool`, *optional*):
                For an encoder-decoder, whether the decode graph computes its own cross-attention cache instead of
                the encoder graph. Defaults to the exporter's `decoder_writes_cross_cache`.
            keep_all_logits (`bool`, *optional*, defaults to `False`):
                Whether the graphs return logits for every position, which assisted (speculative) decoding needs,
                instead of the last position only, which greedy and sampled decoding read.

        Returns:
            [`ExportedModel`]: One [`ExportedComponent`] per component, named as optimum-intel does: a causal LM's
            `"model"`; an encoder-decoder's `"encoder_model"` and `"decoder_model"`; a multi-modal model's
            `"language_model"`, `"text_embeddings_model"` and one `"<modality>_embeddings_model"` per modality. Beside
            a prompt graph, `"prefill_model"`, the decode graph is `"decode_model"`.
        """
        generation_config, multi_token_decode, decoder_writes_cross_cache = self._resolve_generation_options(
            model, config, generation_config, multi_token_decode, decoder_writes_cross_cache
        )
        self.source_model = model
        components = decompose_for_generation(
            model,
            sample_inputs,
            generation_config=generation_config,
            multi_token_decode=multi_token_decode,
            decoder_writes_cross_cache=decoder_writes_cross_cache,
        )
        prefill = components.pop("prefill")
        # A decode graph taking one token leaves the prompt to a graph of its own: `prefill_model` and `decode_model`.
        if not multi_token_decode:
            components[DECODE_GRAPH] = components.pop(decode_graph_name(components))
            components[PREFILL_GRAPH] = prefill
        if keep_all_logits:
            # Without the captured `logits_to_keep` the forward defaults to 0, i.e. every position.
            for component in components.values():
                component.inputs.pop("logits_to_keep", None)

        def calibration(dataset):
            # Generate-level samples: each component's own forward inputs, captured from them
            return capture_calibration_inputs(
                model,
                dataset,
                generation_config=generation_config,
                multi_token_decode=multi_token_decode,
                decoder_writes_cross_cache=decoder_writes_cross_cache,
            )

        return _exported_model_class(components, generation=True)(
            self._export_components(components, config, calibration),
            self.export_format,
            config=getattr(model, "config", None),
            generation_config=generation_config,
            generation=True,
        )

    def _resolve_generation_options(
        self, model, config, generation_config, multi_token_decode, decoder_writes_cross_cache
    ) -> tuple[GenerationConfig | None, bool, bool]:
        """`export_for_generation`'s defaults, checked.

        `generation_config` is completed from the model's own (e.g. `forced_eos_token_id`), as `generate` does: the
        export saves it, and a runtime generating with it alone would otherwise diverge from eager.
        """
        if generation_config is not None and getattr(model, "generation_config", None) is not None:
            generation_config = copy.deepcopy(generation_config)
            generation_config.update(
                **model.generation_config.to_dict(), defaults_only=True, allow_custom_entries=True
            )
            # The model's sampling defaults (qwen3's `temperature`) don't apply to a greedy config, and would make it
            # unsaveable: `save_pretrained` validates strictly.
            if not generation_config.do_sample:
                defaults = GenerationConfig()
                for name in ("temperature", "top_p", "top_k", "min_p", "typical_p", "epsilon_cutoff", "eta_cutoff"):
                    setattr(generation_config, name, getattr(defaults, name))
        dynamic = _is_dynamic(config)
        if multi_token_decode is None:
            multi_token_decode = dynamic and not _switches_kernels_on_query_length(model)
        elif multi_token_decode and not dynamic:
            raise ValueError(
                "`multi_token_decode=True` needs a dynamic export: a static one freezes the decode graph's query axis "
                "at the captured length."
            )
        if decoder_writes_cross_cache is None:
            decoder_writes_cross_cache = self.decoder_writes_cross_cache
        return generation_config, multi_token_decode, decoder_writes_cross_cache
