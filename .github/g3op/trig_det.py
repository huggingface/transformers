"""Is torch's CPU float32 cos/sin (gemma3 rotary inputs) deterministic?  python trig_det.py <threads> <repeats>

Inputs exactly as Gemma3RotaryEmbedding.forward for the 820-token prefill: position_ids 0..819 times the gemma-3-4b-it
inv_freq (head_dim 256, rope_theta 1e6 global / 1e4 local). Prints one sha per repeat for cos/sin in float32 and after the
bf16 cast, for both rope types.
"""

import hashlib
import json
import sys

import torch

threads, repeats = int(sys.argv[1]), int(sys.argv[2])
torch.set_num_threads(threads)
dim = 256
position_ids = torch.arange(820)[None]


def sha(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:12]


out = {"threads": torch.get_num_threads(), "torch": torch.__version__, "runs": []}
for _ in range(repeats):
    rec = {}
    for name, base in (("global", 1_000_000.0), ("local", 10_000.0)):
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        freqs = position_ids[..., None].float() * inv_freq
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos(), emb.sin()
        rec[name] = {"freqs": sha(freqs), "cos32": sha(cos), "sin32": sha(sin),
                     "cos16": sha(cos.to(torch.bfloat16)), "sin16": sha(sin.to(torch.bfloat16))}
    out["runs"].append(rec)
print(json.dumps(out))
