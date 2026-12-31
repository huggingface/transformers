"""Parity checks against the native CZUR geometry checkpoint.

Run with CZUR_DOC_DEWARP_BUNDLE=/path/to/czur_doc_dewarp python -m unittest
tests.models.czur_doc_dewarp.test_czur_doc_dewarp. The native package must be importable for parity.
"""
# ruff: noqa: E402, I001

import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from transformers.testing_utils import (
    is_cv2_available,
    is_timm_available,
    is_torch_available,
    is_torchvision_available,
    is_vision_available,
)


CZURDOCDEWARP_AVAILABLE = all(
    (is_torch_available(), is_torchvision_available(), is_timm_available(), is_vision_available())
)
if not CZURDOCDEWARP_AVAILABLE:
    raise unittest.SkipTest("CZUR Doc Dewarp tests require PyTorch, torchvision, timm, and Pillow")

import torch  # noqa: E402
from PIL import Image  # noqa: E402

if CZURDOCDEWARP_AVAILABLE:
    from transformers.models.czur_doc_dewarp import (
        CZURDocDewarpConfig,
        CZURDocDewarpImageProcessor,
        CZURDocDewarpModel,
        CZURDocDewarpUVConfig,
    )


@unittest.skipUnless(CZURDOCDEWARP_AVAILABLE, "CZUR Doc Dewarp dependencies are unavailable")
class CZURDocDewarpGeometryTest(unittest.TestCase):
    def test_config_round_trip(self):
        config = CZURDocDewarpConfig(uv_config={"uv_size": 16}, blur_uv=False)
        with tempfile.TemporaryDirectory() as folder:
            config.save_pretrained(folder)
            restored = CZURDocDewarpConfig.from_pretrained(folder)
        self.assertEqual(restored.model_type, "czur_doc_dewarp")
        self.assertIsInstance(restored.uv_config, CZURDocDewarpUVConfig)
        self.assertEqual(restored.uv_config.uv_size, 16)
        self.assertEqual(
            json.dumps(restored.uv_config.to_dict(), sort_keys=True),
            json.dumps(config.uv_config.to_dict(), sort_keys=True),
        )
        self.assertFalse(restored.blur_uv)

    def test_default_config_and_legacy_detector_flag(self):
        default = CZURDocDewarpConfig()
        self.assertNotIn("crop_config", default.to_dict())

        expected = {
            "backbone_depths": (3, 3, 9, 3),
            "backbone_dims": (68, 136, 272, 544),
            "decoder_depth": 2,
            "decoder_local_kernel": 3,
            "decoder_document_token": False,
        }

        legacy = CZURDocDewarpConfig.from_dict({"crop_config": {"input_size": 64}})
        self.assertNotIn("crop_config", legacy.to_dict())

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            default.save_pretrained(folder)
            restored = CZURDocDewarpConfig.from_json_file(path)
            path.write_text('{"model_type": "czur_doc_dewarp"}', encoding="utf-8")
            minimal = CZURDocDewarpConfig.from_json_file(path)

        for label, config in {
            "standalone": CZURDocDewarpUVConfig(),
            "nested": default.uv_config,
            "reloaded": restored.uv_config,
            "omitted": minimal.uv_config,
            "null": CZURDocDewarpConfig.from_dict({"uv_config": None}).uv_config,
            "empty": CZURDocDewarpConfig.from_dict({"uv_config": {}}).uv_config,
        }.items():
            with self.subTest(config=label):
                self.assertEqual({name: getattr(config, name) for name in expected}, expected)

        explicit = CZURDocDewarpConfig.from_dict({"uv_config": {"decoder_depth": 4}}).uv_config
        self.assertEqual(explicit.decoder_depth, 4)
        self.assertEqual(explicit.backbone_dims, expected["backbone_dims"])

    def test_legacy_uv_config_and_no_detector(self):
        fields = {
            "input_size": 32,
            "uv_size": 8,
            "unet_channels": [8, 16, 24, 32],
            "encoder_token_dim": 32,
            "decoder_embed_dim": 16,
            "decoder_depth": 1,
            "decoder_num_heads": 2,
            "patch_size": 8,
            "backbone_depths": [1, 1, 1, 1],
            "backbone_dims": [8, 16, 24, 32],
        }
        legacy_config = CZURDocDewarpConfig.from_dict({"model_type": "czur_doc_dewarp", "uv_config": fields})
        typed_config = CZURDocDewarpConfig(uv_config=CZURDocDewarpUVConfig(**fields))
        legacy = CZURDocDewarpModel(legacy_config)
        with tempfile.TemporaryDirectory() as folder:
            typed_config.save_pretrained(folder)
            reloaded = CZURDocDewarpModel(CZURDocDewarpConfig.from_pretrained(folder))
        self.assertFalse(hasattr(reloaded, "detector"))
        self.assertEqual(
            {k: v.shape for k, v in legacy.state_dict().items()},
            {k: v.shape for k, v in reloaded.state_dict().items()},
        )

    @unittest.skipUnless(is_cv2_available(), "Requires the native OpenCV implementation")
    @unittest.skipUnless(os.environ.get("CZUR_DOC_DEWARP_BUNDLE"), "Requires original CZUR bundle")
    def test_native_geometry_parity_on_pre_cropped_input(self):
        import cv2
        from czur_doc.geometry import rectify_heads
        from czur_doc.weights import load_component

        torch.set_num_threads(2)
        root = Path(os.environ["CZUR_DOC_DEWARP_BUNDLE"])
        model = CZURDocDewarpModel.from_czur_pretrained(root)
        cfg = json.loads((root / "config.json").read_text())
        for entry in cfg["weights"].values():
            entry["path"] = str(root / entry["path"])
        native = load_component(cfg, "stage1")
        processor = CZURDocDewarpImageProcessor(blur_uv=model.config.blur_uv)
        image = Image.open(root / "data/document.jpg").convert("RGB")
        source = np.asarray(image.crop((8, 8, image.width - 8, image.height - 8)))
        inputs = processor(source)
        small = cv2.resize(source, (512, 512), interpolation=cv2.INTER_AREA)
        expected = torch.from_numpy(small.copy()).permute(2, 0, 1)[None].float() / 255
        torch.testing.assert_close(inputs["pixel_values"], expected, rtol=0, atol=0)
        with torch.inference_mode():
            actual = model(inputs["pixel_values"]).last_hidden_state
            pred = native(expected)
        torch.testing.assert_close(actual, pred["uv"], rtol=0, atol=0)
        result = processor.post_process_document_rectification(actual, inputs.original_images, max_side=128)
        output_size = result[0].shape[:2]
        native_result = rectify_heads(
            source.astype(np.float32) / 255,
            pred["uv"][0].numpy(),
            pred["shadow"][0].permute(1, 2, 0).numpy(),
            pred["finger"][0, 0].numpy(),
            source.shape[:2],
            output_size,
            np.eye(3),
            blur=cfg.get("blur_uv", True),
            fill="white",
        )
        # OpenCV's float-map kernels can differ across releases and builds.
        # Test the fixed-point remap policy using the native projected coordinates.
        map_x, map_y = np.ascontiguousarray(native_result["xy"], dtype=np.float32).transpose(2, 0, 1)
        fixed, fraction = cv2.convertMaps(map_x, map_y, cv2.CV_16SC2)
        remapped = cv2.remap(
            source.astype(np.float32) / 255, fixed, fraction, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
        )
        filled = np.where(native_result["outside"][..., None], 1, remapped)
        reference = np.rint(filled.clip(0, 1) * 255).astype(np.uint8)
        np.testing.assert_array_equal(result[0], reference)
        from transformers import AutoImageProcessor, AutoModel

        with tempfile.TemporaryDirectory() as folder:
            model.save_pretrained(folder)
            processor.save_pretrained(folder)
            restored = AutoModel.from_pretrained(folder, use_kernels=False)
            restored_processor = AutoImageProcessor.from_pretrained(folder, backend="pil")
            self.assertFalse(any(key.startswith("detector.") for key in restored.state_dict()))
            self.assertIsInstance(restored_processor, CZURDocDewarpImageProcessor)
            with torch.inference_mode():
                reloaded = restored(expected).last_hidden_state
            torch.testing.assert_close(reloaded, actual, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
