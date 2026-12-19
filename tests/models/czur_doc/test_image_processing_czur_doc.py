"""Image processor tests that do not require a model checkpoint."""

# ruff: noqa: E402
import tempfile
import unittest

import numpy as np

from transformers.testing_utils import is_cv2_available, is_torch_available, is_vision_available


if not (is_torch_available() and is_vision_available()):
    raise unittest.SkipTest("CZUR Doc image processor tests require PyTorch and Pillow")

import torch
from PIL import Image

from transformers import CZURDocImageProcessor
from transformers.models.czur_doc.image_processing_czur_doc import _crop_page


class CZURDocImageProcessingTest(unittest.TestCase):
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
