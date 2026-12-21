# ruff: noqa: E402, I001

import unittest

from transformers.testing_utils import (
    is_timm_available,
    is_torch_available,
    is_torchvision_available,
    is_vision_available,
    slow,
)

CZURDOC_AVAILABLE = all((is_torch_available(), is_torchvision_available(), is_timm_available(), is_vision_available()))
if not CZURDOC_AVAILABLE:
    raise unittest.SkipTest("CZUR Doc tests require PyTorch, torchvision, timm, and Pillow")

from ...test_modeling_common import ModelTesterMixin  # noqa: E402
from ...test_processing_common import url_to_local_path  # noqa: E402


if CZURDOC_AVAILABLE:
    from transformers import CZURDocModel


class CZURDocModelTester:
    batch_size = 2
    is_training = False

    def __init__(self, parent):
        self.parent = parent

    def prepare_config_and_inputs_for_common(self):
        import torch

        config = self.get_config()
        return config, {"pixel_values": torch.rand(self.batch_size, 3, 32, 32)}

    def get_config(self):
        from transformers import CZURDocConfig

        return CZURDocConfig(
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


@unittest.skipUnless(CZURDOC_AVAILABLE, "CZUR Doc dependencies are unavailable")
class CZURDocModelTest(ModelTesterMixin, unittest.TestCase):
    """Standard model-test entry point; end-to-end Hub coverage is below."""

    all_model_classes = (CZURDocModel,) if CZURDOC_AVAILABLE else ()
    has_attentions = False
    test_resize_embeddings = False

    @unittest.skip(reason="CzurDoc does not expose intermediate hidden states")
    def test_hidden_states_output(self):
        pass

    @unittest.skip(reason="CzurDoc does not expose intermediate hidden states")
    def test_retain_grad_hidden_states_attentions(self):
        pass

    @unittest.skip(reason="CzurDoc does not expose token embeddings")
    def test_model_get_set_embeddings(self):
        pass

    def setUp(self):
        self.model_tester = CZURDocModelTester(self)

    def test_predict_uses_configured_input_size(self):
        import numpy as np

        model = CZURDocModel(self.model_tester.get_config()).eval()
        image = np.zeros((14, 21, 3), dtype=np.uint8)
        output = model.predict(image)
        self.assertEqual(output.images[0].shape, image.shape)
        self.assertEqual(tuple(output.last_hidden_state.shape), (1, 8, 8, 2))
        with self.assertRaises(TypeError):
            model.predict(image, document_corners=None)


class CZURDocHubIntegrationTest(unittest.TestCase):
    @slow
    @unittest.skipUnless(CZURDOC_AVAILABLE, "CZUR Doc dependencies are unavailable")
    def test_auto_model_dewarps_pre_cropped_image(self):
        import torch

        from transformers import AutoImageProcessor, AutoModel
        from transformers.image_utils import load_image

        checkpoint = "CZUR-Research/czur_doc_small_hf"
        model = AutoModel.from_pretrained(checkpoint, use_kernels=False)
        processor = AutoImageProcessor.from_pretrained(checkpoint, backend="pil")
        image_path = url_to_local_path(
            "https://raw.githubusercontent.com/CZUR-Developer/czur_doc/"
            "32cc6c9468ce8712035685e2c4362b3ab16f2c7e/data/document.jpg"
        )
        image = load_image(image_path)
        # The crop is prepared by the caller, not by the model.
        image = image.crop((8, 8, image.width - 8, image.height - 8))
        outputs = model.predict(image, max_side=128)
        self.assertEqual(max(outputs.images[0].shape[:2]), 128)
        self.assertEqual(tuple(outputs.last_hidden_state.shape[-1:]), (2,))
        self.assertFalse(any(key.startswith("detector.") for key in model.state_dict()))
        with torch.inference_mode():
            direct = model(processor(image).pixel_values).last_hidden_state
        torch.testing.assert_close(outputs.last_hidden_state, direct, rtol=0, atol=0)
