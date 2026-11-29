import torch

torch.set_num_threads(16)
inv_freq = 1.0 / (1_000_000.0 ** (torch.arange(0, 256, 2).float() / 256))
emb32 = torch.arange(820)[None, :, None].float() * inv_freq
emb32 = torch.cat((emb32, emb32), dim=-1)  # shape (1, 820, 256), values in [0, 819]

parts = []
for dtype in (torch.float32, torch.float64, torch.bfloat16, torch.float16):
    x = emb32.to(dtype)
    for fn in ("cos", "sin"):
        torch.set_num_threads(16)
        mt = getattr(x, fn)()
        torch.set_num_threads(1)
        st = getattr(x, fn)()
        parts.append(f"{str(dtype).split('.')[-1]}.{fn}={int((mt != st).sum())}")
print("elements_differing_16threads_vs_1thread: " + " ".join(parts))
