"""Run from the repository root with PYTHONPATH=.:src and a Transformers test environment."""

import argparse
from contextlib import nullcontext
from itertools import product

import torch

from native.rmsnorm import native_rmsnorm
from transformers.models.gemma.modeling_gemma import GemmaRMSNorm
from transformers.models.llama.modeling_llama import LlamaRMSNorm


def check(device):
    torch.manual_seed(42)
    dtypes = (torch.float32, torch.float16, torch.bfloat16)
    stream = torch.cuda.Stream(device=device) if device == "cuda" else None
    with torch.inference_mode(), torch.cuda.stream(stream) if stream else nullcontext():
        for cls, input_dtype, weight_dtype in product((LlamaRMSNorm, GemmaRMSNorm), dtypes, dtypes):
            layer = cls(37, eps=3e-5).to(device=device, dtype=weight_dtype)
            layer.weight.copy_(torch.randn(37, device=device))
            x = torch.randn(2, 37, 3, device=device).transpose(1, 2).to(input_dtype)
            expected = layer(x)
            with native_rmsnorm(layer):
                actual = layer(x)
            if actual.dtype == torch.float32:
                torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
            else:
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)

            if input_dtype == weight_dtype and input_dtype != torch.float32:
                norm = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 3e-5)
                if cls is LlamaRMSNorm:
                    wrong = (norm * layer.weight.float()).to(input_dtype)
                else:
                    wrong = (norm.to(input_dtype).float() * (1 + layer.weight.float())).to(input_dtype)
                assert torch.any(wrong != expected), "fixture must distinguish the rounding orders"
    print(f"{device}: 18 model and dtype combinations passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("devices", nargs="+", choices=("cpu", "cuda"))
    for device in parser.parse_args().devices:
        check(device)
