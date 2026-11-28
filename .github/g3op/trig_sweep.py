"""torch CPU cos/sin reproducibility over common RoPE settings and dtypes (one process).  python trig_sweep.py <threads>

For each (theta, head_dim, seq_len, dtype): emb = positions x inv_freq (float32, as in transformers' rotary embeddings),
cast to dtype, then cos/sin with <threads> threads and with 1 thread. Records the sha of the multi-thread result and how many
elements differ from the 1-thread result (and the largest difference), one JSON line per process.
"""

import hashlib
import json
import sys

import torch

threads = int(sys.argv[1])


def sha(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:12]


out = {"torch": torch.__version__, "threads": threads, "cfg": {}}
for theta in (1e4, 5e5, 1e6, 1e7):
    for head_dim in (64, 128, 256):
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float) / head_dim))
        for seq_len in (820, 4096):
            freqs = torch.arange(seq_len)[None, :, None].float() * inv_freq
            emb32 = torch.cat((freqs, freqs), dim=-1)
            for dtype in (torch.float32, torch.bfloat16, torch.float16):
                x = emb32.to(dtype)
                rec = {}
                for fn in ("cos", "sin"):
                    torch.set_num_threads(threads)
                    mt = getattr(x, fn)()
                    torch.set_num_threads(1)
                    st = getattr(x, fn)()
                    diff = mt.float() != st.float()
                    rec[fn] = {"sha": sha(mt), "n_diff_vs_1thread": int(diff.sum()),
                               "max_diff_vs_1thread": float((mt.float() - st.float()).abs().max())}
                    if dtype == torch.float32:  # what bf16 models get after `cos.to(x.dtype)`
                        rec[fn]["sha_bf16_cast"] = sha(mt.to(torch.bfloat16))
                        rec[fn]["n_diff_bf16_cast"] = int((mt.to(torch.bfloat16) != st.to(torch.bfloat16)).sum())
                key = f"theta={theta:g}|dim={head_dim}|seq={seq_len}|{str(dtype).split('.')[-1]}"
                out["cfg"][key] = rec
print(json.dumps(out))
