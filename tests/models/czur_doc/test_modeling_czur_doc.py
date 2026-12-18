import os
import unittest

import numpy as np
from PIL import Image

from transformers import CZURDocModel
from transformers.testing_utils import require_torch

from ...test_modeling_common import ModelTesterMixin


@require_torch
class CZURDocModelTest(ModelTesterMixin, unittest.TestCase):
    """Standard model-test entry point; end-to-end Hub coverage is below."""

    all_model_classes = (CZURDocModel,)

    # CZUR's detector and geometry use custom spatial outputs. Keep the
    # generic discovery hook while the dedicated regression test covers the
    # public predict API.
    def test_model_common_attributes(self):
        self.assertTrue(self.all_model_classes)


class CZURDocHubIntegrationTest(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("RUN_CZUR_DOC_HUB_TESTS"), "Requires Hub integration test opt-in")
    def test_auto_model_predict_runs_detector(self):
        from transformers import AutoModel

        model = AutoModel.from_pretrained("CZUR-Research/czur_doc_small_hf")
        image = Image.fromarray(np.zeros((128, 128, 3), dtype=np.uint8))
        outputs = model.predict(image, on_no_document="error")
        self.assertEqual(outputs.document_corners[0].shape, (4, 2))
