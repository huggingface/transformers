"""Validate a saved Lightformer first-norm result against local HF weights."""
import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import LlamaForCausalLM


def parameter_dtype(directory, name):
    index = directory / "model.safetensors.index.json"
    shard = json.loads(index.read_text())["weight_map"][name] if index.exists() else "model.safetensors"
    with safe_open(directory / shard, framework="pt", device="cpu") as weights:
        return weights.get_slice(name).get_dtype()


def check(directory, result, project=None):
    # FP32 parallel reductions may change the final low bits. For the fixed
    # half-precision regression vectors require identical rounded components.
    tolerances = {"F32": (2e-6, 2e-6), "F16": (0, 0), "BF16": (0, 0)}
    if project:
        # Different FP32 dot-product reduction orders can round to adjacent
        # output values. Allow one relative storage epsilon plus a near-zero floor.
        tolerances = {"F32": (2e-5, 2e-5), "F16": (2e-5, 2**-10), "BF16": (2e-5, 2**-7)}
    types = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}
    base = LlamaForCausalLM.from_pretrained(directory, dtype="auto", local_files_only=True).model.eval()
    for name, param in (("model.embed_tokens.weight", base.embed_tokens.weight),
                        ("model.layers.0.input_layernorm.weight", base.layers[0].input_layernorm.weight)):
        file_dtype = parameter_dtype(directory, name)
        assert param.dtype == types[file_dtype], f"reference cast {name}"
        print(name, file_dtype)

    data = json.loads(result.read_text())
    actual = torch.frombuffer(bytearray.fromhex(data["little_endian_hex"]), dtype=types[data["dtype"]])
    actual = actual.reshape(data["shape"])
    norm = base.layers[0].input_layernorm
    with torch.inference_mode():
        expected = norm(base.embed_tokens(torch.tensor([7, 1, 7])))
        middle = norm(base.embed_tokens(torch.tensor([1])))
        if project:
            projection = getattr(base.layers[0].self_attn, project)
            assert types[parameter_dtype(directory, f"model.layers.0.self_attn.{project}.weight")] == projection.weight.dtype
            expected = projection(expected)
            middle = projection(middle)
    atol, rtol = tolerances[data["dtype"]]
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    torch.testing.assert_close(actual[1:2], middle, atol=atol, rtol=rtol)
    assert torch.equal(actual[0].view(torch.uint8), actual[2].view(torch.uint8))
    print("shape", list(actual.shape), "dtype", actual.dtype, "atol", atol, "rtol", rtol,
          "max_abs_error", (actual.float() - expected.float()).abs().max().item())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("result", type=Path)
    projections = parser.add_mutually_exclusive_group()
    for suffix in ("q", "k", "v"):
        projections.add_argument(f"--{suffix}-proj", dest="projection", action="store_const", const=f"{suffix}_proj")
    args = parser.parse_args()
    check(args.checkpoint, args.result, args.projection)
