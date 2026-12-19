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
    from transformers.models.czur_doc.image_processing_czur_doc import _crop_page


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

    def test_rgb_input_layout_and_exif(self):
        processor = CZURDocImageProcessor(size={"height": 12, "width": 12})
        rgb = np.zeros((4, 6, 3), dtype=np.uint8)
        rgb[:2, :, 0] = 255
        rgb[2:, :, 2] = 255
        pil_image = Image.fromarray(rgb)
        pil_image.getexif()[274] = 6  # 90 degrees clockwise
        expected = np.rot90(rgb, k=-1)
        for image in (pil_image, expected, torch.from_numpy(expected.copy()).permute(2, 0, 1)):
            inputs = processor(image, crop=False)
            np.testing.assert_array_equal(inputs["original_images"][0], expected)

    def test_mixed_batch_matches_single_images(self):
        processor = CZURDocImageProcessor(size={"height": 32, "width": 32}, blur_uv=False)
        first = np.arange(24 * 32 * 3, dtype=np.uint8).reshape(24, 32, 3)
        second = np.arange(18 * 28 * 3, dtype=np.uint8).reshape(18, 28, 3)
        third = np.flip(first, axis=1).copy()
        corners = np.array([[2, 2], [29, 2], [29, 21], [2, 21]], dtype=np.float32)
        images, quads = [first, second, third], [corners, None, corners]
        inputs = processor(images, document_corners=quads, on_no_document="keep")
        self.assertEqual(
            [dict_item["crop_status"] for dict_item in inputs["crop_metadata"]],
            ["detected", "no_detection_full_image", "detected"],
        )
        y, x = torch.meshgrid((torch.arange(4) + 0.5) * 2 / 4 - 1, (torch.arange(4) + 0.5) * 2 / 4 - 1, indexing="ij")
        uv = torch.stack((x, y), -1)[None]
        batch_result = processor.post_process_document_rectification(
            uv.repeat(3, 1, 1, 1), inputs["original_images"], inputs["crop_metadata"]
        )
        for index, (image, quad) in enumerate(zip(images, quads)):
            single = processor(image, document_corners=[quad])
            torch.testing.assert_close(inputs["pixel_values"][index], single["pixel_values"][0], rtol=0, atol=0)
            result = processor.post_process_document_rectification(
                uv, single["original_images"], single["crop_metadata"]
            )
            np.testing.assert_array_equal(batch_result[index]["images"], result[0]["images"])

    def test_resize_area_mixed_axes(self):
        # An area reduction along height alone would give 100 instead of 0.
        source = np.broadcast_to(np.array([0, 0, 200, 200, 0, 0, 200, 200], dtype=np.uint8)[:, None, None], (8, 2, 3))
        processor = CZURDocImageProcessor(size={"height": 2, "width": 4})
        result = processor(source, crop=False).pixel_values
        torch.testing.assert_close(result, torch.zeros((1, 3, 2, 4)), rtol=0, atol=0)

    @unittest.skipUnless(is_cv2_available(), "Requires an OpenCV resize reference")
    def test_resize_area_matches_opencv(self):
        import cv2

        generator = np.random.default_rng(82)
        for source_size, target_size in (
            ((1024, 1024), (512, 512)),
            ((911, 1023), (512, 512)),
            ((256, 2048), (512, 512)),
            ((2048, 256), (512, 512)),
            ((7, 11), (16, 19)),
            ((1, 1), (5, 7)),
        ):
            with self.subTest(source=source_size, target=target_size):
                height, width = target_size
                image = generator.integers(0, 256, (*source_size, 3), dtype=np.uint8)
                processor = CZURDocImageProcessor(size={"height": height, "width": width})
                expected = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
                result = processor(image, crop=False).pixel_values[0]
                torch.testing.assert_close(
                    result, torch.from_numpy(expected).permute(2, 0, 1).float() / 255, rtol=0, atol=0
                )

    @unittest.skipUnless(is_cv2_available(), "Requires an OpenCV remap reference")
    def test_rectification_matches_fixed_point_remap(self):
        import cv2

        generator = np.random.default_rng(54)
        image = generator.integers(0, 256, (33, 47, 3), dtype=np.uint8)
        processor = CZURDocImageProcessor(size={"height": 16, "width": 16})
        inputs = processor(image, crop=False)
        inputs.crop_metadata[0]["inverse"][0, 2] = 0.361
        inputs.crop_metadata[0]["inverse"][1, 2] = -0.222
        rows, columns = np.indices(image.shape[:2], dtype=np.float32)
        source_x, source_y = columns + 0.361, rows - 0.222
        fixed, fraction = cv2.convertMaps(source_x, source_y, cv2.CV_16SC2)
        outside = (source_y < 0) | (source_x > image.shape[1] - 1)
        for fill, border in (
            ("white", cv2.BORDER_CONSTANT),
            ("black", cv2.BORDER_CONSTANT),
            ("replicate", cv2.BORDER_REPLICATE),
        ):
            with self.subTest(fill=fill):
                reference = cv2.remap(
                    image.astype(np.float32) / 255, fixed, fraction, cv2.INTER_LINEAR, borderMode=border
                )
                if fill != "replicate":
                    reference[outside] = float(fill == "white")
                result = processor.post_process_document_rectification(
                    torch.zeros((1, 4, 4, 2)), inputs.original_images, inputs.crop_metadata, fill=fill, dewarp=False
                )
                np.testing.assert_array_equal(result[0]["images"], np.rint(reference * 255).astype(np.uint8))

    def test_reflect_101_uses_pixel_centers(self):
        image = torch.tensor([0, 128, 255], dtype=torch.uint8).view(1, 3, 1).expand(-1, -1, 3)
        inverse = torch.eye(3, dtype=torch.float64)
        inverse[0, 2] = -1
        output = _crop_page(image, inverse, (1, 5))
        torch.testing.assert_close(output[0, :, 0], torch.tensor([128, 0, 128, 255, 128], dtype=torch.uint8))
        inverse[0, 2] = -0.25
        output = _crop_page(image, inverse, (1, 1))
        self.assertEqual(output[0, 0, 0].item(), 32)

    def test_max_side_keeps_original_coordinate_scale(self):
        processor = CZURDocImageProcessor(size={"height": 4, "width": 4})
        ramp = np.broadcast_to(np.arange(0, 160, 20, dtype=np.uint8)[None, :, None], (8, 8, 3))
        inputs = processor(ramp, crop=False)
        result = processor.post_process_document_rectification(
            torch.zeros((1, 4, 4, 2)), inputs["original_images"], inputs["crop_metadata"], max_side=4, dewarp=False
        )
        np.testing.assert_array_equal(result[0]["images"][0, :, 0], [10, 50, 90, 130])

    def test_long_page_identity_preserves_pixels(self):
        processor = CZURDocImageProcessor(size={"height": 4, "width": 4})
        image = np.arange(4 * 32768 * 3, dtype=np.uint8).reshape(4, 32768, 3)
        crop = _crop_page(torch.from_numpy(image), torch.eye(3, dtype=torch.float64), image.shape[:2])
        np.testing.assert_array_equal(crop.numpy(), image)
        inputs = processor(image, crop=False)
        result = processor.post_process_document_rectification(
            torch.zeros((1, 4, 4, 2)), inputs["original_images"], inputs["crop_metadata"], dewarp=False
        )
        np.testing.assert_array_equal(result[0]["images"], image)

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
