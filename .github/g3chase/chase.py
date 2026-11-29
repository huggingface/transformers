"""One fresh process: gemma3 global-RoPE cos exactly as Gemma3RotaryEmbedding.forward, with N threads and with 1 thread.

    python chase.py <threads> <out_dir>

Appends one JSON line to <out_dir>/results.jsonl. The first time a given multi-thread result (sha) appears, saves the
float32 tensors (multi-thread result, 1-thread result, input) to <out_dir>/cos_<sha>.pt.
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
cos_mt = emb.cos()
torch.set_num_threads(1)
cos_st = emb.cos()


def sha(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]


rec = {"pid": os.getpid(), "threads": threads, "affinity": len(os.sched_getaffinity(0)),
       "emb": sha(emb), "cos_mt": sha(cos_mt), "cos_st": sha(cos_st),
       "n_diff_mt_vs_st": int((cos_mt != cos_st).sum()), "emb_ptr_mod4096": emb.data_ptr() % 4096,
       "cpu": os.sched_getcpu() if hasattr(os, "sched_getcpu") else None}
path = f"{out_dir}/cos_{rec['cos_mt']}.pt"
if not os.path.exists(path):
    torch.save({"cos_mt": cos_mt, "cos_st": cos_st, "emb": emb}, path)
with open(f"{out_dir}/results.jsonl", "a") as fh:
    fh.write(json.dumps(rec) + "\n")
