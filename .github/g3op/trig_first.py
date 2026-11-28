"""gemma3 global-RoPE cos as the FIRST operation of a fresh process, fixed thread count, no thread switching.

    python trig_first.py <threads>
"""

import hashlib
import sys

import torch

torch.set_num_threads(int(sys.argv[1]))
inv_freq = 1.0 / (1_000_000.0 ** (torch.arange(0, 256, 2, dtype=torch.float) / 256))
freqs = torch.arange(820)[None][..., None].float() * inv_freq
emb = torch.cat((freqs, freqs), dim=-1)
cos = emb.cos()
print(hashlib.sha256(cos.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:12],
      hashlib.sha256(emb.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:12],
      emb.data_ptr() % 4096)
