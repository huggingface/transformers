import ast
from pathlib import Path


def test_bailing_hybrid_kda_lower_bound_accepts_int_and_float():
    for rel in (
        "src/transformers/models/bailing_hybrid/modular_bailing_hybrid.py",
        "src/transformers/models/bailing_hybrid/configuration_bailing_hybrid.py",
    ):
        src = (Path(__file__).resolve().parents[3] / rel).read_text(encoding="utf-8")
        tree = ast.parse(src)
        found = None
        for node in ast.walk(tree):
            if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == "kda_lower_bound":
                found = ast.unparse(node.annotation)
                break
        assert found == "float | int", f"{rel}: expected 'float | int', got {found!r}"
