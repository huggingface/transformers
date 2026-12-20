# Copyright 2026 The HuggingFace Team. All rights reserved.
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
import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from transformers.testing_utils import require_torch, require_torchvision, slow
from transformers.utils import is_torchvision_available


if is_torchvision_available():
    import torch
    from PIL import Image

    from transformers import AutoModelForObjectDetection, DyHeadConfig, DyHeadForObjectDetection, DyHeadImageProcessor
    from transformers.models.dyhead.modeling_dyhead import DyHeadBlock, DyHeadObjectDetectionOutput


@require_torch
@require_torchvision
class DyHeadTest(unittest.TestCase):
    def test_attention_and_gradients(self):
        block = DyHeadBlock(32)
        features = [torch.randn(2, 32, h, w, requires_grad=True) for h, w in [(9, 11), (5, 6), (3, 3)]]
        result = block(features)
        for source, output in zip(features, result):
            self.assertEqual(source.shape, output.shape)
        result[1].square().mean().backward()
        for feature in features:
            self.assertTrue(torch.isfinite(feature.grad).all())
            self.assertGreater(feature.grad.abs().sum().item(), 0)

    def test_inference(self):
        model = AutoModelForObjectDetection.from_config(
            DyHeadConfig(hidden_size=32, num_hidden_layers=1, num_labels=3)
        ).eval()
        self.assertIsInstance(model, DyHeadForObjectDetection)
        with torch.no_grad():
            outputs = model(torch.zeros(1, 3, 128, 128))
        self.assertEqual(outputs.logits.shape, (1, 341, 3))
        self.assertEqual(outputs.pred_boxes.shape, (1, 341, 4))
        self.assertEqual(outputs.centerness.shape, (1, 341))

    def test_padding_and_postprocessing(self):
        proc = DyHeadImageProcessor()
        pixels = proc(Image.new("RGB", (40, 35), (1, 2, 3)), return_tensors="pt").pixel_values
        self.assertEqual(tuple(pixels.shape), (1, 3, 128, 128))
        torch.testing.assert_close(pixels[0, :, 0, 0], torch.tensor([3.0, 2.0, 1.0]) - torch.tensor(proc.image_mean))
        self.assertEqual(pixels[0, :, 40, 40].sum().item(), 0)
        outputs = DyHeadObjectDetectionOutput(
            logits=torch.tensor([[[8.0, -8.0], [6.0, -8.0], [-8.0, 8.0]]]),
            centerness=torch.ones(1, 3),
            pred_boxes=torch.tensor([[[-1.0, 0.0, 45.0, 42.0]] * 3]),
        )
        detections = proc.post_process_object_detection(outputs, target_sizes=[(35, 40)])[0]
        self.assertEqual(sorted(detections["labels"].tolist()), [0, 1])
        self.assertEqual(detections["boxes"].tolist(), [[0, 0, 40, 35]] * 2)

    @slow
    def test_coco(self):
        from transformers.models.dyhead.convert_dyhead import convert_checkpoint

        if "DYHEAD_CHECKPOINT" in os.environ:
            path = Path(os.environ["DYHEAD_CHECKPOINT"])
        else:
            temp_dir = tempfile.TemporaryDirectory()
            self.addCleanup(temp_dir.cleanup)
            path = Path(temp_dir.name) / "atss.pth"
            torch.hub.download_url_to_file(
                "https://download.openmmlab.com/mmdetection/v2.0/dyhead/atss_r50_fpn_dyhead_for_reproduction_1x_coco/atss_r50_fpn_dyhead_for_reproduction_4x4_1x_coco_20220107_213939-162888e6.pth",
                str(path),
                hash_prefix="162888e6",
            )
        with path.open("rb") as handle:
            self.assertEqual(
                hashlib.file_digest(handle, "sha256").hexdigest(),
                "162888e6ffab8d9681d1ee48eae7efd892bd1c486ed24a1e5786e01ae6ddbb92",
            )
        with tempfile.TemporaryDirectory() as directory:
            convert_checkpoint(path).save_pretrained(directory)
            DyHeadImageProcessor().save_pretrained(directory)
            model = DyHeadForObjectDetection.from_pretrained(directory, use_kernels=False).eval()
            proc = DyHeadImageProcessor.from_pretrained(directory)
        with Image.open("tests/fixtures/tests_samples/COCO/000000039769.png") as image, torch.no_grad():
            inputs = proc(image, return_tensors="pt")
            result = proc.post_process_object_detection(
                model(**inputs), threshold=0.3, target_sizes=[image.size[::-1]]
            )[0]
        self.assertEqual(result["labels"].tolist(), [15, 15, 65])
        torch.testing.assert_close(result["scores"], torch.tensor([0.48345, 0.44430, 0.39823]), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(
            result["boxes"][0], torch.tensor([339.2484, 23.8933, 640.0, 378.3138]), atol=1e-2, rtol=1e-4
        )
