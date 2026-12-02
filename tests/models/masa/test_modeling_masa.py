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
"""Testing suite for the PyTorch MASA model."""

import unittest

from transformers import MasaConfig, ResNetConfig, is_torch_available
from transformers.testing_utils import require_torch, require_torchvision, slow, torch_device

from ...test_configuration_common import ConfigTester


if is_torch_available():
    import torch

    from transformers import MasaForObjectTracking, MasaImageProcessor, MasaModel, MasaTracker


def get_tiny_config(**kwargs):
    backbone_config = ResNetConfig(
        embedding_size=8,
        hidden_sizes=[8, 16, 32, 64],
        depths=[1, 1, 1, 1],
        downsample_in_bottleneck=True,
        out_features=["stage1", "stage2", "stage3", "stage4"],
    )
    return MasaConfig(
        backbone_config=backbone_config,
        fpn_out_channels=32,
        num_deform_fusion_blocks=2,
        deform_fusion_num_groups=8,
        roi_output_size=3,
        embed_num_convs=2,
        embed_num_groups=8,
        embed_fc_hidden_size=64,
        embed_dim=16,
        **kwargs,
    )


@require_torch
@require_torchvision
class MasaModelTest(unittest.TestCase):
    def setUp(self):
        self.config_tester = ConfigTester(self, config_class=MasaConfig, has_text_modality=False)

    def test_config(self):
        self.config_tester.run_common_tests()

    def _inputs(self):
        pixel_values = torch.randn(2, 3, 96, 128, device=torch_device)
        boxes = [
            torch.tensor([[4.0, 8.0, 60.0, 70.0], [0.0, 0.0, 10.0, 10.0], [10.0, 10.0, 120.0, 90.0]]),
            torch.tensor([[20.0, 20.0, 50.0, 50.0]]),
        ]
        return pixel_values, [b.to(torch_device) for b in boxes]

    def test_feature_maps_and_embeddings_shapes(self):
        model = MasaForObjectTracking(get_tiny_config()).to(torch_device).eval()
        pixel_values, boxes = self._inputs()
        with torch.no_grad():
            outputs = model(pixel_values=pixel_values, boxes=boxes)
        self.assertEqual(
            [tuple(f.shape[-2:]) for f in outputs.feature_maps], [(24, 32), (12, 16), (6, 8), (3, 4), (2, 2)]
        )
        self.assertEqual([tuple(e.shape) for e in outputs.embeddings], [(3, 16), (1, 16)])

    def test_masa_model(self):
        model = MasaModel(get_tiny_config()).to(torch_device).eval()
        with torch.no_grad():
            feature_maps = model(self._inputs()[0])
        self.assertEqual(len(feature_maps), 5)

    def test_embeddings_do_not_depend_on_batch_composition(self):
        model = MasaForObjectTracking(get_tiny_config()).to(torch_device).eval()
        # non-zero offsets, otherwise the deformable convolutions are regular convolutions and nothing can leak
        for module in model.modules():
            if hasattr(module, "spatial_conv_offset"):
                torch.nn.init.normal_(module.spatial_conv_offset.weight, std=0.5)
                torch.nn.init.normal_(module.spatial_conv_offset.bias, std=0.5)
        pixel_values, boxes = self._inputs()
        with torch.no_grad():
            batched = model(pixel_values=pixel_values, boxes=boxes).embeddings
            single = model(pixel_values=pixel_values[1:], boxes=boxes[1:]).embeddings
        torch.testing.assert_close(batched[1], single[0], rtol=1e-4, atol=1e-4)

    def test_fix_upsample_variant_runs(self):
        model = MasaForObjectTracking(get_tiny_config(fix_upsample=True)).to(torch_device).eval()
        pixel_values, boxes = self._inputs()
        with torch.no_grad():
            outputs = model(pixel_values=pixel_values, boxes=boxes)
        self.assertEqual(outputs.embeddings[0].shape, (3, 16))

    def test_save_load(self):
        import tempfile

        model = MasaForObjectTracking(get_tiny_config()).to(torch_device).eval()
        pixel_values, boxes = self._inputs()
        with tempfile.TemporaryDirectory() as tmp:
            model.save_pretrained(tmp)
            reloaded = MasaForObjectTracking.from_pretrained(tmp).to(torch_device).eval()
        with torch.no_grad():
            a = model(pixel_values=pixel_values, boxes=boxes).embeddings[0]
            b = reloaded(pixel_values=pixel_values, boxes=boxes).embeddings[0]
        torch.testing.assert_close(a, b)

    def test_public_api_boxes_from_any_detector_to_tracks(self):
        # the documented flow: image + boxes of any detector -> processor -> model -> tracker
        import numpy as np

        processor = MasaImageProcessor(size={"longest_edge": 128})
        model = MasaForObjectTracking(get_tiny_config()).to(torch_device).eval()
        tracker = MasaTracker(max_distance=-1)

        frame = np.random.default_rng(0).integers(0, 256, (60, 100, 3), dtype=np.uint8)  # RGB frame
        scale = 128 / max(frame.shape[:2])
        boxes = torch.tensor([[5.0, 5.0, 40.0, 30.0], [55.0, 20.0, 95.0, 55.0]])  # detector boxes, original pixels
        scores = torch.tensor([0.9, 0.8])

        ids_per_frame = []
        for _ in range(3):  # the same object layout in 3 frames
            pixel_values = processor(images=frame, return_tensors="pt")["pixel_values"].to(torch_device)
            with torch.no_grad():
                embeddings = model(pixel_values, boxes=[(boxes * scale).to(torch_device)]).embeddings[0].cpu()
            self.assertEqual(embeddings.shape, (2, 16))
            tracks = tracker.update(boxes * scale, scores, embeddings)
            ids_per_frame.append(dict(zip(tracks["indices"].tolist(), tracks["track_ids"].tolist())))
            self.assertEqual(tracks["boxes"].shape, (2, 4))
        self.assertEqual(ids_per_frame[0], ids_per_frame[1])
        self.assertEqual(ids_per_frame[1], ids_per_frame[2])
        self.assertEqual(len(set(ids_per_frame[0].values())), 2)

    @slow
    def test_conversion_is_exact_and_reproducible(self):
        # every weight of the original checkpoint is either mapped to a parameter of the HF model or belongs to the
        # detector part (`rpn_head`/`roi_head`) that is not needed to embed given boxes; nothing is missing or extra
        import tempfile

        from huggingface_hub import hf_hub_download

        from transformers.models.masa.convert_masa_to_hf import IGNORED_PREFIXES, convert_state_dict

        original = torch.load(
            hf_hub_download("dereksiyuanli/masa", "masa_r50.pth"), map_location="cpu", weights_only=False
        )
        original = original.get("state_dict", original)
        converted = convert_state_dict(original)

        expected_keys = set(MasaForObjectTracking(MasaConfig()).state_dict())
        self.assertEqual(set(converted), expected_keys)  # no missing and no unexpected weights
        ignored = [key for key in original if key.startswith(IGNORED_PREFIXES)]
        self.assertEqual(len(original), len(converted) + len(ignored))

        again = convert_state_dict(original)  # reproducible
        for key, value in converted.items():
            torch.testing.assert_close(value, again[key], rtol=0, atol=0)

        model = MasaForObjectTracking(MasaConfig()).eval()
        model.load_state_dict(converted, strict=True)
        with tempfile.TemporaryDirectory() as tmp:  # and the conversion survives save/load
            model.save_pretrained(tmp)
            reloaded = MasaForObjectTracking.from_pretrained(tmp)
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, reloaded.state_dict()[key], rtol=0, atol=0)

    @slow
    def test_from_pretrained_hub_weights_match_conversion(self):
        # the published converted weights must be what the conversion script produces
        from huggingface_hub import hf_hub_download

        from transformers import AutoImageProcessor
        from transformers.models.masa.convert_masa_to_hf import convert_masa_checkpoint

        converted = (
            convert_masa_checkpoint(hf_hub_download("dereksiyuanli/masa", "masa_r50.pth")).to(torch_device).eval()
        )
        model = MasaForObjectTracking.from_pretrained("omkar334/masa-r50").to(torch_device).eval()
        self.assertIsInstance(AutoImageProcessor.from_pretrained("omkar334/masa-r50"), MasaImageProcessor)
        pixel_values = torch.randn(1, 3, 256, 320, generator=torch.Generator().manual_seed(1)).to(torch_device)
        boxes = [torch.tensor([[10.0, 20.0, 200.0, 240.0], [40.0, 30.0, 90.0, 120.0]]).to(torch_device)]
        with torch.no_grad():
            torch.testing.assert_close(
                model(pixel_values, boxes=boxes).embeddings[0], converted(pixel_values, boxes=boxes).embeddings[0]
            )
            self.assertEqual(len(MasaModel.from_pretrained("omkar334/masa-r50").to(torch_device)(pixel_values)), 5)

    @slow
    def test_inference_masa_r50(self):
        # Converts the original checkpoint on the fly and compares with values computed by an independent
        # re-implementation of the original (MMDetection / mmcv) forward pass.
        from huggingface_hub import hf_hub_download

        from transformers.models.masa.convert_masa_to_hf import convert_masa_checkpoint

        model = convert_masa_checkpoint(hf_hub_download("dereksiyuanli/masa", "masa_r50.pth")).to(torch_device).eval()
        generator = torch.Generator().manual_seed(0)
        pixel_values = torch.randn(1, 3, 320, 416, generator=generator).to(torch_device)
        boxes = [torch.tensor([[10.0, 20.0, 200.0, 240.0], [0.0, 0.0, 30.0, 30.0]]).to(torch_device)]
        with torch.no_grad():
            embeddings = model(pixel_values=pixel_values, boxes=boxes).embeddings[0]
        expected = torch.tensor(
            [[-0.0756, -0.5603, 0.5598, -0.3709, -0.0829], [0.3427, 0.2828, 0.1611, 0.0574, 0.0420]]
        ).to(torch_device)
        self.assertEqual(embeddings.shape, (2, 256))
        torch.testing.assert_close(embeddings[:, :5], expected, rtol=1e-3, atol=1e-3)


@require_torch
class MasaTrackerTest(unittest.TestCase):
    def test_tracks_ids_are_kept_across_frames(self):
        tracker = MasaTracker(max_distance=-1)
        embeddings = torch.eye(2, 8) * 5
        boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [50.0, 50.0, 80.0, 80.0]])
        scores = torch.tensor([0.9, 0.8])
        first = tracker.update(boxes, scores, embeddings)
        # the objects swap positions in the list and move slightly
        second = tracker.update(boxes.flip(0) + 1, scores.flip(0), embeddings.flip(0))
        self.assertEqual(sorted(first["track_ids"].tolist()), [0, 1])
        by_index = dict(zip(second["indices"].tolist(), second["track_ids"].tolist()))
        # input index 0 of the second frame is the object that was at index 1 in the first frame
        self.assertEqual(by_index[0], first["track_ids"][first["indices"] == 1].item())
        self.assertEqual(by_index[1], first["track_ids"][first["indices"] == 0].item())

    def test_new_tracks_and_low_scores(self):
        tracker = MasaTracker(max_distance=-1, init_score_thr=0.5)
        out = tracker.update(torch.tensor([[0.0, 0.0, 5.0, 5.0]]), torch.tensor([0.3]), torch.randn(1, 8))
        self.assertEqual(len(out["track_ids"]), 0)
        self.assertEqual(tracker.num_tracks, 0)

    def test_empty_frame(self):
        tracker = MasaTracker()
        out = tracker.update(torch.zeros(0, 4), torch.zeros(0), torch.zeros(0, 8))
        self.assertEqual(len(out["track_ids"]), 0)

    def test_tracklets_expire(self):
        tracker = MasaTracker(max_distance=-1, memo_tracklet_frames=2)
        tracker.update(torch.tensor([[0.0, 0.0, 5.0, 5.0]]), torch.tensor([0.9]), torch.randn(1, 8))
        tracker.update(torch.tensor([[50.0, 50.0, 60.0, 60.0]]), torch.tensor([0.0]), torch.randn(1, 8), frame_id=5)
        tracker.update(torch.tensor([[0.0, 0.0, 5.0, 5.0]]), torch.tensor([0.9]), torch.randn(1, 8), frame_id=6)
        self.assertEqual(tracker.num_tracks, 2)


@require_torch
@require_torchvision
class MasaImageProcessorTest(unittest.TestCase):
    def test_resize_longest_edge_and_pad_to_divisor(self):
        processor = MasaImageProcessor()
        image = torch.randint(0, 256, (3, 300, 500), dtype=torch.uint8)
        pixel_values = processor(image, return_tensors="pt").pixel_values
        # 500x300 -> 1024x614, then padded (bottom/right) to a multiple of 32
        self.assertEqual(pixel_values.shape, (1, 3, 640, 1024))
        self.assertEqual(pixel_values[0, :, 614:].abs().max().item(), 0.0)

    def test_batch_is_padded_to_the_largest_image(self):
        processor = MasaImageProcessor(size={"longest_edge": 128})
        images = [
            torch.randint(0, 256, (3, 60, 100), dtype=torch.uint8),
            torch.randint(0, 256, (3, 100, 50), dtype=torch.uint8),
        ]
        self.assertEqual(processor(images, return_tensors="pt").pixel_values.shape, (2, 3, 128, 128))
