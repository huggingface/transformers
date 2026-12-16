"""Parity checks against the native CZUR crop and geometry checkpoint.

Run with CZUR_DOC_BUNDLE=/path/to/czur_doc python -m unittest discover
-s tests/models/czur_doc. The native package must be importable for parity.
"""

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from transformers.models.czur_doc import CZURDocImageProcessor, CZURDocModel


class CZURDocGeometryTest(unittest.TestCase):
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
        inputs = processor(source, detector=model.detector)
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
