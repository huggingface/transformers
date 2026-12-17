# Copyright 2026 The CZUR contributors.
# Licensed under Apache-2.0; see LICENSE.

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

from ...modeling_utils import PreTrainedModel
from ...utils import ModelOutput
from .configuration_czur_doc import CZURDocConfig
from .image_processing_czur_doc import ConvNeXtV2TinyUNetDewarpModel, CropModel, CZURDocImageProcessor


@dataclass
class CZURDocOutput(ModelOutput):
    """UV grid in (B,H,W,2), with pixel-center coordinates in [-1,1]."""

    last_hidden_state: torch.Tensor | None = None
    images: list | None = None
    document_corners: list | None = None
    detection_scores: list | None = None
    crop_metadata: list | None = None


class CZURDocModel(PreTrainedModel):
    """CZUR corner detector and Stage1 geometry only; no restoration heads."""

    config_class = CZURDocConfig
    base_model_prefix = "czur_doc"

    def __init__(self, config):
        super().__init__(config)
        self.detector = CropModel(config.crop_config) if config.crop_config is not None else None
        self.geometry = ConvNeXtV2TinyUNetDewarpModel(**config.uv_config)
        # Include deterministic sampling/normalization buffers in converted
        # checkpoints so loading under the meta device preserves their values.
        self.geometry._non_persistent_buffers_set.clear()
        self.post_init()

    def forward(self, pixel_values, **kwargs):
        """Run the geometry stage on already cropped and normalized tensors."""
        prediction = self.geometry(pixel_values.float())
        return CZURDocOutput(last_hidden_state=prediction["grid_small"])

    @staticmethod
    @torch.inference_mode()
    def _detect_quad(detector, source):
        result = detector.predict(source=source[..., ::-1].copy())[0]
        h, w = source.shape[:2]
        candidates = []
        if result.boxes is not None and result.keypoints is not None:
            for points, score in zip(result.keypoints.data.cpu().numpy(), result.boxes.conf.cpu().numpy()):
                corners = points[:4, :2].astype(np.float32)
                if corners.shape != (4, 2) or not np.isfinite(corners).all() or score < 0.5:
                    continue
                if not cv2.isContourConvex(corners) or cv2.contourArea(corners) < w * h * 0.02:
                    continue
                if (
                    corners[:, 0].min() < -0.25 * w
                    or corners[:, 0].max() > 1.25 * w
                    or corners[:, 1].min() < -0.25 * h
                    or corners[:, 1].max() > 1.25 * h
                ):
                    continue
                candidates.append((float(score), corners))
        return max(candidates, key=lambda item: item[0]) if candidates else (None, None)

    @torch.inference_mode()
    def predict(
        self,
        images,
        *,
        document_corners=None,
        crop=True,
        on_no_document="keep",
        dewarp=True,
        max_side=None,
        fill="white",
        return_images=True,
    ):
        """Run detection, document cropping, geometry inference, and rectification.

        ``forward`` remains the low-level Tensor API for preprocessed crops. This method
        is the end-to-end API and owns the optional detector stage.
        """
        if crop and document_corners is None and self.detector is None:
            raise ValueError("This model has no detector; pass document_corners or set crop=False")
        processor = CZURDocImageProcessor(blur_uv=self.config.blur_uv)
        if not isinstance(images, (list, tuple)):
            images = [images]
        detection_scores = [None] * len(images)
        if crop and document_corners is None:
            detected_corners = []
            for image in images:
                source = processor._rgb_array(image)
                confidence, corners = self._detect_quad(self.detector, source)
                detection_scores[len(detected_corners)] = confidence
                detected_corners.append(corners)
            document_corners = detected_corners
        inputs = processor.preprocess(
            images,
            document_corners=document_corners,
            crop=crop,
            on_no_document=on_no_document,
            return_tensors="pt",
        )
        for metadata, confidence in zip(inputs["crop_metadata"], detection_scores):
            if confidence is not None:
                metadata["confidence"] = confidence
        geometry_outputs = self.forward(inputs["pixel_values"].to(self.device))
        metadata = inputs["crop_metadata"]
        images_out = None
        if return_images:
            images_out = processor.post_process_document_rectification(
                geometry_outputs.last_hidden_state,
                inputs["original_images"],
                metadata,
                max_side=max_side,
                fill=fill,
                dewarp=dewarp,
            )
        return CZURDocOutput(
            last_hidden_state=geometry_outputs.last_hidden_state,
            images=images_out,
            document_corners=[item["corners"] for item in metadata],
            detection_scores=[item["confidence"] for item in metadata],
            crop_metadata=metadata,
        )

    @classmethod
    def from_czur_pretrained(
        cls,
        model_directory,
        device="cpu",
        crop=True,
        *,
        revision=None,
        cache_dir=None,
        force_download=False,
        local_files_only=False,
        token=None,
    ):
        """Load an original schema-3 bundle from a Hub model ID or local directory.

        For example, model_directory="CZUR-Research/czur_doc_small" downloads
        the config and crop/stage1 weights to the Hugging Face cache. Stage2
        is not downloaded. Set crop=False to also omit detector weights.

        The result can subsequently be saved with save_pretrained and loaded
        with the normal Transformers from_pretrained method.
        """
        root = Path(model_directory).expanduser()
        if not root.is_dir():
            patterns = ["config.json", "weights/stage1.safetensors"]
            if crop:
                patterns.append("weights/crop.safetensors")
            root = Path(
                snapshot_download(
                    repo_id=str(model_directory),
                    revision=revision,
                    cache_dir=cache_dir,
                    force_download=force_download,
                    local_files_only=local_files_only,
                    token=token,
                    allow_patterns=patterns,
                )
            )
        root = root.absolute()
        manifest = json.loads((root / "config.json").read_text())
        if manifest.get("schema") != 3 or manifest.get("weight_format") != "safetensors":
            raise ValueError("Expected CZUR schema-3 Safetensors bundle")
        config = CZURDocConfig(
            crop_config=manifest["models"]["crop"] if crop else None,
            uv_config=manifest["models"]["stage1"]["uv_config"],
            blur_uv=manifest.get("blur_uv", True),
        )
        model = cls(config)

        def load(name):
            entry = manifest["weights"][name]
            relative = Path(entry["path"])
            if relative.is_absolute() or ".." in relative.parts or relative.suffix != ".safetensors":
                raise ValueError("Expected a relative Safetensors path inside the bundle")
            path = root / relative
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != entry["sha256"]:
                raise ValueError(f"Weight fingerprint changed: {name}")
            return load_file(str(path), device="cpu")

        state = load("stage1")
        geometry = {
            key.removeprefix("geometry."): value for key, value in state.items() if key.startswith("geometry.")
        }
        for name in ("identity_pix_128", "input_mean", "input_std"):
            if name in dict(model.geometry.named_buffers()):
                geometry[name] = dict(model.geometry.named_buffers())[name]
        model.geometry.load_state_dict(geometry, strict=True)
        if crop:
            model.detector.load_state_dict(load("crop"), strict=True)
        return model.eval().to(device)


__all__ = ["CZURDocModel", "CZURDocOutput"]
