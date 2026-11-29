"""One fresh process: gemma3 global-RoPE cos and sin exactly as Gemma3RotaryEmbedding.forward, with N threads and 1 thread.

    python chase.py <threads> <out_dir>

Appends one JSON line to <out_dir>/results.jsonl. The first time a given multi-thread result (sha) of a function appears,
saves the float32 tensors (multi-thread result, 1-thread result, input) to <out_dir>/<fn>_<sha>.pt.
"""

import hashlib
import json
import os
import sys

import torch

threads, out_dir = int(sys.argv[1]), sys.argv[2]
torch.set_num_threads(threads)
inv_freq = 1.0 / (1_000_000.0 ** (torch.arange(0, 256, 2, dtype=torch.int64).to(torch.float) / 256))
position_ids = torch.arange(820)[None]
freqs = position_ids[..., None].float() * inv_freq
emb = torch.cat((freqs, freqs), dim=-1)
results = {"cos": {"mt": emb.cos()}, "sin": {"mt": emb.sin()}}
torch.set_num_threads(1)
for fn in results:
    results[fn]["st"] = getattr(emb, fn)()


def sha(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]


rec = {"pid": os.getpid(), "threads": threads, "torch": torch.__version__, "affinity": len(os.sched_getaffinity(0)),
       "emb": sha(emb), "emb_ptr_mod4096": emb.data_ptr() % 4096}
for fn, r in results.items():
    rec[f"{fn}_mt"] = sha(r["mt"])
    rec[f"{fn}_st"] = sha(r["st"])
    rec[f"{fn}_n_diff_mt_vs_st"] = int((r["mt"] != r["st"]).sum())
    path = f"{out_dir}/{fn}_{rec[f'{fn}_mt']}.pt"
    if not os.path.exists(path):
        torch.save({"mt": r["mt"], "st": r["st"], "emb": emb}, path)
with open(f"{out_dir}/results.jsonl", "a") as fh:
    fh.write(json.dumps(rec) + "\n")
