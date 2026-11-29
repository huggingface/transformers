"""Analyze chase.py results of one pod and one torch version.  python chase_analyze.py <out_dir>"""

import collections
import glob
import json
import os
import sys

import torch

d = sys.argv[1]
rows = [json.loads(line) for line in open(f"{d}/results.jsonl")]
print(f"[{os.path.basename(d)}] torch {sorted({r['torch'] for r in rows})}: {len(rows)} fresh processes, threads {rows[0]['threads']}, "
      f"affinity {sorted({r['affinity'] for r in rows})}, emb (input) distinct: {len({r['emb'] for r in rows})}")
n_rows = 13120  # elements per thread chunk with 16 threads (820 * 256 / 16)
for fn in ("cos", "sin"):
    mt = collections.Counter(r[f"{fn}_mt"] for r in rows)
    st = collections.Counter(r[f"{fn}_st"] for r in rows)
    n_odd = sum(r[f"{fn}_n_diff_mt_vs_st"] > 0 for r in rows)
    print(f"  {fn}: 16-thread distinct {len(mt)} | 1-thread distinct {len(st)} | processes where 16-thread != 1-thread: "
          f"{n_odd}/{len(rows)} ({100 * n_odd / len(rows):.1f}%)")
    majority = mt.most_common(1)[0][0]
    ref = torch.load(f"{d}/{fn}_{majority}.pt", weights_only=True)
    for path in sorted(glob.glob(f"{d}/{fn}_*.pt")):
        s = path.rsplit("_", 1)[1][:-3]
        if s == majority:
            continue
        t = torch.load(path, weights_only=True)
        a, b = ref["mt"], t["mt"]
        mask = a != b
        ulp = (a.view(torch.int32).long() - b.view(torch.int32).long()).abs()[mask]
        pos = sorted({int(i[1]) for i in mask.nonzero()})
        own = "equals" if torch.equal(t["st"], ref["st"]) else "DIFFERS from"
        print(f"    odd {s} (x{mt[s]}): {int(mask.sum())} elements differ (= {int(mask.sum()) / n_rows:.2f} thread chunks), "
              f"positions {pos[0]}..{pos[-1]}, ULP diff max {int(ulp.max())} median {int(ulp.median())}; "
              f"its 1-thread result {own} the majority's")
