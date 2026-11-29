"""Analyze chase.py results of one pod.  python chase_analyze.py <out_dir>"""

import collections
import glob
import json
import sys

import torch

d = sys.argv[1]
rows = [json.loads(line) for line in open(f"{d}/results.jsonl")]
print(f"{len(rows)} fresh processes, threads {rows[0]['threads']}, affinity {sorted({r['affinity'] for r in rows})}")
print(f"  emb (input) distinct: {len({r['emb'] for r in rows})}")
mt = collections.Counter(r["cos_mt"] for r in rows)
st = collections.Counter(r["cos_st"] for r in rows)
print(f"  multi-thread cos distinct: {len(mt)} {dict(mt)}")
print(f"  1-thread cos distinct:     {len(st)} {dict(st)}")
print(f"  processes where multi-thread != 1-thread: {sum(r['n_diff_mt_vs_st'] > 0 for r in rows)}")
majority = mt.most_common(1)[0][0]
ref = torch.load(f"{d}/cos_{majority}.pt", weights_only=True)
for path in sorted(glob.glob(f"{d}/cos_*.pt")):
    s = path.rsplit("_", 1)[1][:-3]
    if s == majority:
        continue
    t = torch.load(path, weights_only=True)
    a, b = ref["cos_mt"], t["cos_mt"]
    mask = a != b
    ulp = (a.view(torch.int32).long() - b.view(torch.int32).long()).abs()[mask]
    idx = mask.nonzero()
    pos = sorted({int(i[1]) for i in idx})
    dims = sorted({int(i[2]) for i in idx})
    print(f"\n  odd result {s} (x{mt[s]}) vs majority {majority} (x{mt[majority]}):")
    print(f"    {int(mask.sum())} elements differ; ULP differences {sorted(collections.Counter(ulp.tolist()).items())}")
    print(f"    positions (dim 1): {len(pos)} distinct, range {pos[:3]}..{pos[-3:]}; dims (dim 2): {dims[:20]}{'...' if len(dims) > 20 else ''}")
    print(f"    emb at differing elements, e.g. {[float(t['emb'][tuple(i)]) for i in idx[:4].tolist()]}")
    print(f"    odd process: its own 1-thread result {'equals' if torch.equal(t['cos_st'], ref['cos_st']) else 'DIFFERS from'} the majority's 1-thread result; "
          f"its multi-thread result {'equals' if torch.equal(b, t['cos_st']) else 'differs from'} its own 1-thread result")
    sample = [r for r in rows if r["cos_mt"] == s][:5]
    print(f"    odd processes' details: {[{k: r[k] for k in ('emb_ptr_mod4096', 'cpu', 'n_diff_mt_vs_st')} for r in sample]}")
