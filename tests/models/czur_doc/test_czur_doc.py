"""Parity checks against the native CZUR crop and geometry checkpoint.

Run with CZUR_DOC_BUNDLE=/path/to/czur_doc python -m unittest
tests.models.czur_doc.test_czur_doc. The native package must be importable for parity.
"""
# ruff: noqa: E402, I001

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


CZURDOC_AVAILABLE = all(
    (is_torch_available(), is_torchvision_available(), is_timm_available(), is_cv2_available(), is_vision_available())
)
if not CZURDOC_AVAILABLE:
    raise unittest.SkipTest("CZUR Doc tests require PyTorch, torchvision, timm, OpenCV, and Pillow")

import torch  # noqa: E402
from PIL import Image  # noqa: E402

if CZURDOC_AVAILABLE:
    from transformers.models.czur_doc import CZURDocConfig, CZURDocImageProcessor, CZURDocModel


@unittest.skipUnless(CZURDOC_AVAILABLE, "CZUR Doc dependencies are unavailable")
class CZURDocGeometryTest(unittest.TestCase):
    def test_config_round_trip(self):
        config = CZURDocConfig(crop_config={"input_size": 64}, uv_config={"uv_size": 16}, blur_uv=False)
        with tempfile.TemporaryDirectory() as folder:
            config.save_pretrained(folder)
            restored = CZURDocConfig.from_pretrained(folder)
        self.assertEqual(restored.model_type, "czur_doc")
        self.assertEqual(restored.crop_config, config.crop_config)
        self.assertEqual(restored.uv_config, config.uv_config)
        self.assertFalse(restored.blur_uv)

    def test_preprocess_with_explicit_corners(self):
        processor = CZURDocImageProcessor(size={"height": 32, "width": 32})
        image = np.zeros((24, 32, 3), dtype=np.uint8)
        corners = np.array([[2, 2], [29, 2], [29, 21], [2, 21]], dtype=np.float32)
        inputs = processor(image, document_corners=[corners])
        self.assertEqual(tuple(inputs["pixel_values"].shape), (1, 3, 32, 32))
        self.assertEqual(inputs["crop_metadata"][0]["crop_status"], "detected")
        np.testing.assert_allclose(inputs["crop_metadata"][0]["corners"], corners)

    def test_preprocess_without_crop_does_not_require_detector(self):
        processor = CZURDocImageProcessor(size={"height": 16, "width": 16})
        image = np.zeros((12, 16, 3), dtype=np.uint8)
        inputs = processor(image, crop=False)
        self.assertEqual(tuple(inputs["pixel_values"].shape), (1, 3, 16, 16))
        self.assertEqual(inputs["crop_metadata"][0]["crop_status"], "skipped")

    def test_preprocess_rejects_crop_without_corners_or_detector(self):
        processor = CZURDocImageProcessor()
        image = np.zeros((12, 16, 3), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "Cropping requires document_corners"):
            processor(image)

    def test_identity_postprocessing(self):
        processor = CZURDocImageProcessor()
        image = np.arange(12 * 16 * 3, dtype=np.uint8).reshape(12, 16, 3)
        inputs = processor(image, crop=False)
        y, x = torch.meshgrid((torch.arange(4) + 0.5) * 2 / 4 - 1, (torch.arange(4) + 0.5) * 2 / 4 - 1, indexing="ij")
        uv = torch.stack((x, y), -1)[None]
        result = processor.post_process_document_rectification(uv, inputs["original_images"], inputs["crop_metadata"])
        np.testing.assert_array_equal(result[0]["images"], image)
        with tempfile.TemporaryDirectory() as folder:
            processor.save_pretrained(folder)
            restored = CZURDocImageProcessor.from_pretrained(folder)
            self.assertEqual(restored.size, processor.size)

    @unittest.skipUnless(os.environ.get("CZUR_DOC_BUNDLE"), "Requires original CZUR bundle")
    def test_native_crop_and_geometry_parity(self):
        import json

        import cv2
        from czur_doc import crop_geometry
        from czur_doc.geometry import rectify_heads
        from czur_doc.weights import load_component

        torch.set_num_threads(2)
        root = Path(os.environ["CZUR_DOC_BUNDLE"])
        model = CZURDocModel.from_czur_pretrained(root)
        cfg = json.loads((root / "config.json").read_text())
        for entry in cfg["weights"].values():
            entry["path"] = str(root / entry["path"])
        native = load_component(cfg, "stage1")
        processor = CZURDocImageProcessor(blur_uv=model.config.blur_uv)
        source = np.asarray(Image.open(root / "data/document.jpg").convert("RGB"))
        _, corners = model._detect_quad(model.detector, source)
        inputs = processor(source, document_corners=[corners])
        info = inputs["crop_metadata"][0]
        self.assertEqual(info["crop_status"], "detected")
        corners = info["corners"]
        w, h = crop_geometry.crop_size(corners, upscale=False)
        matrix, _ = cv2.findHomography(corners, np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32), 0)
        crop = crop_geometry.perspective_sample(source, matrix, (w, h))
        small = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_AREA)
        expected = torch.from_numpy(small.copy()).permute(2, 0, 1)[None].float() / 255
        torch.testing.assert_close(inputs["pixel_values"], expected, rtol=0, atol=0)
        with torch.inference_mode():
            actual = model(inputs["pixel_values"]).last_hidden_state
            pred = native(expected)
        torch.testing.assert_close(actual, pred["uv"], rtol=0, atol=0)
        result = processor.post_process_document_rectification(
            actual, inputs["original_images"], inputs["crop_metadata"], max_side=128
        )
        output_size = result[0]["images"].shape[:2]
        native_result = rectify_heads(
            source.astype(np.float32) / 255,
            pred["uv"][0].numpy(),
            pred["shadow"][0].permute(1, 2, 0).numpy(),
            pred["finger"][0, 0].numpy(),
            crop.shape[:2],
            output_size,
            np.linalg.inv(matrix),
            blur=cfg.get("blur_uv", True),
            fill="white",
        )
        reference = np.rint(native_result["filled"].clip(0, 1) * 255).astype(np.uint8)
        np.testing.assert_array_equal(result[0]["images"], reference)
        from transformers import AutoImageProcessor, AutoModel

        with tempfile.TemporaryDirectory() as folder:
            model.save_pretrained(folder)
            processor.save_pretrained(folder)
            restored = AutoModel.from_pretrained(folder, use_kernels=False)
            restored_processor = AutoImageProcessor.from_pretrained(folder, backend="pil")
            self.assertIsInstance(restored_processor, CZURDocImageProcessor)
            with torch.inference_mode():
                reloaded = restored(expected).last_hidden_state
            torch.testing.assert_close(reloaded, actual, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
