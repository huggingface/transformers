"""Optional inference binding for the RMSNorm layers in a Transformers module."""

import ctypes as ct
from contextlib import ExitStack, contextmanager, nullcontext
from functools import lru_cache, partial
from pathlib import Path

import torch

from transformers.models.gemma.modeling_gemma import GemmaRMSNorm
from transformers.models.llama.modeling_llama import LlamaRMSNorm


class _Format(ct.Structure):
    _fields_ = [(name, ct.c_int) for name in ("input", "weight", "output", "scale", "round_before_scale")]


_DTYPES = {torch.float32: 0, torch.float16: 1, torch.bfloat16: 2}


@lru_cache
def _library(backend):
    library = ct.CDLL(str(Path(__file__).resolve().parents[3] / "build" / f"liblightformer_{backend}.so"))
    kernel = getattr(library, f"lf_rmsnorm_forward_{backend}")
    kernel.argtypes = [ct.c_void_p] * 3 + [ct.c_size_t, ct.c_size_t, ct.c_float, _Format, ct.c_void_p]
    kernel.restype = ct.c_int
    select = library.lf_model_rmsnorm_format
    select.argtypes = [ct.c_int, ct.c_int, ct.c_int, ct.POINTER(_Format)]
    select.restype = ct.c_int
    return kernel, select


@lru_cache
def _format(backend, llama, input_dtype, weight_dtype):
    fmt = _Format()
    _, select = _library(backend)
    if select(0 if llama else 1, _DTYPES[input_dtype], _DTYPES[weight_dtype], ct.byref(fmt)):
        raise ValueError("Unsupported native RMSNorm format")
    return fmt, (torch.float32, torch.float16, torch.bfloat16)[fmt.output]


def _forward(layer, original, states):
    weight = layer.weight
    if (
        torch.is_grad_enabled()
        or states.device.type not in ("cuda", "cpu")
        or states.dtype not in _DTYPES
        or weight.dtype not in _DTYPES
        or weight.device != states.device
        or states.ndim == 0
        or states.numel() == 0
        or weight.shape != states.shape[-1:]
    ):
        return original(states)

    llama = type(layer) is LlamaRMSNorm
    epsilon = layer.variance_epsilon if llama else layer.eps
    backend = ("hip" if torch.version.hip else "cuda") if states.is_cuda else "cpu"
    fmt, dtype = _format(backend, llama, states.dtype, weight.dtype)
    kernel, _ = _library(backend)
    with torch.cuda.device(states.device) if states.is_cuda else nullcontext():
        states = states.contiguous()
        weight = weight.contiguous()
        out = torch.empty(states.shape, device=states.device, dtype=dtype)
        stream = torch.cuda.current_stream(states.device) if states.is_cuda else None
        width = states.shape[-1]
        status = kernel(
            out.data_ptr(), states.data_ptr(), weight.data_ptr(), states.numel() // width, width,
            epsilon, fmt, stream.cuda_stream if stream else None,
        )
        if status:
            raise RuntimeError(f"Lightformer RMSNorm ({backend}) returned {status}")
        if stream is not None:
            states.record_stream(stream)
            weight.record_stream(stream)
        return out


def _llama_forward(layer, original, hidden_states):
    return _forward(layer, original, hidden_states)


def _gemma_forward(layer, original, x):
    return _forward(layer, original, x)


@contextmanager
def native_rmsnorm(model):
    """Temporarily run Llama and Gemma RMSNorm through Lightformer during inference."""
    with ExitStack() as stack:
        for layer in model.modules():
            if type(layer) in (LlamaRMSNorm, GemmaRMSNorm):
                if "forward" in vars(layer):
                    stack.callback(setattr, layer, "forward", layer.forward)
                else:
                    stack.callback(delattr, layer, "forward")
                adapter = _llama_forward if type(layer) is LlamaRMSNorm else _gemma_forward
                layer.forward = partial(adapter, layer, layer.forward)
        yield model
