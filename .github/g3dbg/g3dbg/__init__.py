"""Debug capture for the flaky vLLM test test_single_image_models[gemma3-test_case21].

Every repetition sets G3DBG_DIR; both sides write there:
- vLLM (engine core / worker processes, loaded as a `vllm.general_plugins` entry point): `vllm_plugin.register`
- transformers + the final outputs (pytest process, `-p g3dbg.pytest_plugin`)
"""

import hashlib
import json
import os

import torch

TOPK = 20
MAX_STEPS = 80


def out_dir(sub: str) -> str | None:
    root = os.environ.get("G3DBG_DIR")
    if not root:
        return None
    d = os.path.join(root, sub)
    os.makedirs(d, exist_ok=True)
    return d


def tensor_info(t: torch.Tensor) -> dict:
    """Exact fingerprint + a few statistics of a tensor (computed in float64 on CPU)."""
    t = t.detach().cpu()
    raw = t.contiguous().view(torch.uint8) if t.dtype != torch.bool else t.to(torch.uint8)
    f = t.to(torch.float64)
    return {
        "shape": list(t.shape),
        "dtype": str(t.dtype),
        "sha256": hashlib.sha256(raw.numpy().tobytes()).hexdigest(),
        "sum": float(f.sum()),
        "abs_sum": float(f.abs().sum()),
        "min": float(f.min()) if t.numel() else None,
        "max": float(f.max()) if t.numel() else None,
    }


def topk_row(logits_row: torch.Tensor, k: int = TOPK) -> dict:
    vals, ids = torch.topk(logits_row.detach().float().cpu(), k)
    return {"ids": ids.tolist(), "vals": [float(v) for v in vals]}


def env_info() -> dict:
    keys = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "VLLM_CPU_OMP_THREADS_BIND", "VLLM_CPU_KVCACHE_SPACE",
            "VLLM_CPU_CI_ENV", "CUDA_VISIBLE_DEVICES")
    info = {k: os.environ.get(k) for k in keys}
    info.update(
        pid=os.getpid(),
        nproc=os.cpu_count(),
        sched_affinity=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        torch_threads=torch.get_num_threads(),
        torch_interop_threads=torch.get_num_interop_threads(),
        torch_version=torch.__version__,
        cpu_capability=getattr(torch.backends.cpu, "get_cpu_capability", lambda: None)(),
    )
    return info


def append_jsonl(path: str, record: dict) -> None:
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def safe(fn):
    """Never let the capture change the test: errors go to $G3DBG_DIR/capture_errors.txt."""
    import functools
    import traceback

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception:
            root = os.environ.get("G3DBG_DIR")
            if root:
                os.makedirs(root, exist_ok=True)
                with open(os.path.join(root, "capture_errors.txt"), "a") as fh:
                    fh.write(f"[pid {os.getpid()}] {fn.__name__}:\n{traceback.format_exc()}\n")
            return None

    return wrapper
