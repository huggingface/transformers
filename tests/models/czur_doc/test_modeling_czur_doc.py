import os
import unittest

from PIL import Image

from transformers import CZURDocModel
from transformers.testing_utils import require_torch

from ...test_modeling_common import ModelTesterMixin


class CZURDocModelTester:
    def __init__(self, parent):
        self.parent = parent

    def prepare_config_and_inputs_for_common(self):
        import torch

        from transformers import CZURDocConfig

        config = CZURDocConfig(
            crop_config=None,
            uv_config={
                "input_size": 32,
                "uv_size": 8,
                "unet_channels": (8, 16, 24, 32),
                "encoder_token_dim": 32,
                "decoder_embed_dim": 16,
                "decoder_depth": 1,
                "decoder_num_heads": 2,
                "patch_size": 8,
                "backbone_depths": (1, 1, 1, 1),
                "backbone_dims": (8, 16, 24, 32),
            },
        )
        return config, {"pixel_values": torch.rand(2, 3, 32, 32)}


@require_torch
class CZURDocModelTest(ModelTesterMixin, unittest.TestCase):
    """Standard model-test entry point; end-to-end Hub coverage is below."""

    all_model_classes = (CZURDocModel,)

    def setUp(self):
        self.model_tester = CZURDocModelTester(self)


class CZURDocHubIntegrationTest(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("RUN_CZUR_DOC_HUB_TESTS"), "Requires Hub integration test opt-in")
    def test_auto_model_predict_runs_detector(self):
        from transformers import AutoModel

        model = AutoModel.from_pretrained("CZUR-Research/czur_doc_small_hf", use_kernels=False)
        image = Image.open("data/document.jpg").convert("RGB")
        outputs = model.predict(image, on_no_document="error")
        self.assertEqual(outputs.document_corners[0].shape, (4, 2))
