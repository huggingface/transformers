"""Standalone reproducer: torch SDPA on the exact layer-0 arguments saved by trace.py, in a fresh process.

    python sdpa_repro.py <full.pt of one trace run> <threads>

Prints the sha of the SDPA output (and whether it equals the output recorded in the traced model run).
"""

import hashlib
import json
import sys

import torch

full_path, threads = sys.argv[1], int(sys.argv[2])
torch.set_num_threads(threads)
saved = torch.load(full_path, weights_only=False)["sdpa_L0"]
t, other = saved["tensors"], saved["other"]
kwargs = dict(other)
for k, v in t.items():
    if k not in ("query", "key", "value"):
        kwargs[k] = v
out = torch.nn.functional.scaled_dot_product_attention(t["query"], t["key"], t["value"], **kwargs)


def sha(x):
    return hashlib.sha256(x.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]


print(json.dumps({"threads": threads, "out_sha": sha(out), "equals_traced_output": bool(torch.equal(out, saved["out"])),
                  "max_abs_diff_vs_traced": float((out.float() - saved["out"].float()).abs().max()),
                  "args": {k: list(v.shape) for k, v in t.items()}, "other": {k: str(v) for k, v in other.items()}}))
