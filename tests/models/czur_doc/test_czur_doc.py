"""Parity checks against the native CZUR crop and geometry checkpoint.

Run with CZUR_DOC_BUNDLE=/path/to/czur_doc python -m unittest
tests.models.czur_doc.test_czur_doc. The native package must be importable for parity.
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


CZURDOC_AVAILABLE = all((is_torch_available(), is_torchvision_available(), is_timm_available(), is_vision_available()))
if not CZURDOC_AVAILABLE:
    raise unittest.SkipTest("CZUR Doc tests require PyTorch, torchvision, timm, and Pillow")

import torch  # noqa: E402
from PIL import Image  # noqa: E402

if CZURDOC_AVAILABLE:
    from transformers.models.czur_doc import (
        CZURDocConfig,
        CZURDocCropConfig,
        CZURDocImageProcessor,
        CZURDocModel,
        CZURDocUVConfig,
    )


@unittest.skipUnless(CZURDOC_AVAILABLE, "CZUR Doc dependencies are unavailable")
class CZURDocGeometryTest(unittest.TestCase):
    def test_config_round_trip(self):
        config = CZURDocConfig(crop_config={"input_size": 64}, uv_config={"uv_size": 16}, blur_uv=False)
        with tempfile.TemporaryDirectory() as folder:
            config.save_pretrained(folder)
            restored = CZURDocConfig.from_pretrained(folder)
        self.assertEqual(restored.model_type, "czur_doc")
        self.assertIsInstance(restored.crop_config, CZURDocCropConfig)
        self.assertIsInstance(restored.uv_config, CZURDocUVConfig)
        self.assertEqual(restored.crop_config.input_size, 64)
        self.assertEqual(restored.uv_config.uv_size, 16)
        self.assertEqual(
            json.dumps(restored.crop_config.to_dict(), sort_keys=True),
            json.dumps(config.crop_config.to_dict(), sort_keys=True),
        )
        self.assertEqual(
            json.dumps(restored.uv_config.to_dict(), sort_keys=True),
            json.dumps(config.uv_config.to_dict(), sort_keys=True),
        )
        self.assertFalse(restored.blur_uv)

    def test_default_config_and_legacy_detector_flag(self):
        default = CZURDocConfig()
        self.assertEqual(default.crop_config.inference_head, "one2one_only")
        self.assertTrue(default.crop_config.graph["backbone"])
        self.assertEqual(default.uv_config.backbone_dims, (68, 136, 272, 544))
        self.assertEqual(default.uv_config.decoder_depth, 2)
        self.assertEqual(default.uv_config.decoder_local_kernel, 3)
        self.assertFalse(default.uv_config.decoder_document_token)

        default.crop_config.graph["nc"] = 2
        self.assertEqual(CZURDocConfig().crop_config.graph["nc"], 1)
        legacy = CZURDocConfig.from_dict(
            {"crop_config": {"input_size": 64, "fuse_for_inference": True, "fused": False}}
        )
        self.assertNotIn("fuse_for_inference", legacy.crop_config.to_dict())
        self.assertFalse(legacy.crop_config.fused)

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            CZURDocConfig().save_pretrained(folder)
            restored = CZURDocConfig.from_json_file(path)
            self.assertDictEqual(restored.crop_config.graph, CZURDocConfig().crop_config.graph)
            self.assertEqual(restored.uv_config.decoder_depth, 2)
            path.write_text('{"model_type": "czur_doc"}')
            old = CZURDocConfig.from_json_file(path)
            self.assertIsNone(old.crop_config)
            self.assertEqual(old.uv_config.decoder_depth, 4)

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
        legacy_config = CZURDocConfig.from_dict({"model_type": "czur_doc", "uv_config": fields})
        typed_config = CZURDocConfig(uv_config=CZURDocUVConfig(**fields), crop_config=None)
        self.assertIsNone(legacy_config.crop_config)
        self.assertIsNone(typed_config.crop_config)
        legacy = CZURDocModel(legacy_config)
        with tempfile.TemporaryDirectory() as folder:
            typed_config.save_pretrained(folder)
            reloaded = CZURDocModel(CZURDocConfig.from_pretrained(folder))
        self.assertIsNone(reloaded.detector)
        self.assertEqual(
            {k: v.shape for k, v in legacy.state_dict().items()},
            {k: v.shape for k, v in reloaded.state_dict().items()},
        )

    @unittest.skipUnless(is_cv2_available(), "Requires the native OpenCV implementation")
    @unittest.skipUnless(os.environ.get("CZUR_DOC_BUNDLE"), "Requires original CZUR bundle")
    def test_native_crop_and_geometry_parity(self):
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
        # OpenCV's float-map kernels can differ across releases and builds.
        # Test the fixed-point remap policy using the native projected coordinates.
        map_x, map_y = np.ascontiguousarray(native_result["xy"], dtype=np.float32).transpose(2, 0, 1)
        fixed, fraction = cv2.convertMaps(map_x, map_y, cv2.CV_16SC2)
        remapped = cv2.remap(
            source.astype(np.float32) / 255, fixed, fraction, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
        )
        filled = np.where(native_result["outside"][..., None], 1, remapped)
        reference = np.rint(filled.clip(0, 1) * 255).astype(np.uint8)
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
