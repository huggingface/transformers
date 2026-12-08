import os
import sys
import unittest

import libcst as cst


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
sys.path.append(os.path.join(ROOT_DIR, "utils"))

from modular_model_converter import ModularFileMapper, ReplaceNameTransformer, create_modules  # noqa: E402


# The method to delete is the first statement of the class, so there is no blank line above it
DELETED_METHOD_MODULAR_CODE = """
from ..llama.modeling_llama import LlamaRMSNorm


class DummyRMSNorm(LlamaRMSNorm):
    def extra_repr(self):
        raise AttributeError("Not needed for Dummy")
"""


def convert_modeling_code(modular_code: str) -> str:
    module = cst.parse_module(modular_code)
    mapper = ModularFileMapper(module, "dummy", "transformers")
    module.visit(mapper)
    return create_modules(mapper)["modeling"].code


class ModularConverterTest(unittest.TestCase):
    def test_method_is_deleted_without_blank_line_above(self):
        code = convert_modeling_code(DELETED_METHOD_MODULAR_CODE)

        self.assertIn("class DummyRMSNorm(nn.Module):", code)
        self.assertNotIn("def extra_repr", code)
        self.assertNotIn("Not needed for Dummy", code)

    def test_urls_keep_the_original_name(self):
        code = '# See https://github.com/state-spaces/mamba/issues/66, which Mamba works around\nNAME = "mamba"\n'
        renamed = cst.parse_module(code).visit(ReplaceNameTransformer("mamba", "dummy")).code

        expected = '# See https://github.com/state-spaces/mamba/issues/66, which Dummy works around\nNAME = "dummy"\n'
        self.assertEqual(renamed, expected)
