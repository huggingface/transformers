"""Compare main vs PR #51202 outputs saved by run_model.py.

    python compare.py <out_dir>
"""

import sys

import torch

d = sys.argv[1]
a = torch.load(f"{d}/main.pt", weights_only=False)
b = torch.load(f"{d}/pr.pt", weights_only=False)
print("main transformers:", a["transformers_file"], "| pr transformers:", b["transformers_file"])
print("torch", a["torch"], "threads", a["threads"])
for key in [k for k in a if "|" in k]:
    x, y = a[key], b[key]
    print(f"\n===== {key}")
    for side, v in (("main", x), ("pr", y)):
        if v["loading_info"]:
            print(f"  {side} loading info: {v['loading_info']}")
    lx, ly = x["logits"], y["logits"]
    diff = (lx - ly).abs()
    print(f"  logits max |main - pr| = {diff.max().item():.6g} (mean {diff.mean().item():.3g}); "
          f"logit scale max |main| = {lx.abs().max().item():.4g}")
    am_x, am_y = lx.argmax(-1), ly.argmax(-1)
    print(f"  argmax equal at {(am_x == am_y).float().mean().item() * 100:.1f}% of positions; "
          f"last position argmax main {am_x[:, -1].tolist()} pr {am_y[:, -1].tolist()}")
    mx, my = x["modules"], y["modules"]
    print(f"  hooked modules: main {len(mx)} ({sorted({c for _, c, _ in mx})}), pr {len(my)} ({sorted({c for _, c, _ in my})})")
    # pair modules of the same kind (indexer / compressor; class names differ between main and the PR) in call order
    by_cls = {}
    for side, mods in (("main", mx), ("pr", my)):
        for n, c, t in mods:
            kind = "Indexer" if "Indexer" in c else "Compressor"
            by_cls.setdefault(kind, {"main": [], "pr": []})[side].append((n, t))
    for c, sides in by_cls.items():
        for i, ((nx, tx), (ny, ty)) in enumerate(zip(sides["main"], sides["pr"])):
            if tx.shape == ty.shape:
                md = (tx - ty).abs().max().item()
                print(f"    {c}[{i}] {nx} | shape {tuple(tx.shape)} | max |diff| {md:.6g}")
            else:
                print(f"    {c}[{i}] {nx} vs {ny} | shapes differ: main {tuple(tx.shape)} pr {tuple(ty.shape)}")
            if i >= 5:
                break
