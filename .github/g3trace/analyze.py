"""Analyze trace.py runs: which op gets identical inputs but gives different outputs across fresh processes.

    python analyze.py <root>     (root/sdpa_run_<i>/, root/eager_run_<i>/, root/repro_*.jsonl)
"""

import glob
import json
import os
import sys

import torch

root = sys.argv[1]


def fields(rec):
    """(input field -> sha, output field -> sha) of a record."""
    if rec["kind"] == "module":
        return ({k: v["sha"] for k, v in rec["inputs"].items()}, {k: v["sha"] for k, v in rec["outputs"].items()})
    if rec["kind"] == "rope":
        return ({k: rec[k]["sha"] for k in ("q", "k", "cos", "sin")}, {k: rec[k]["sha"] for k in ("q_rot", "k_rot")})
    ins = {k: v["sha"] for k, v in rec.items() if isinstance(v, dict) and "sha" in v and k != "out"}
    return ins, {"out": rec["out"]["sha"]}


def label(rec):
    if rec["kind"] == "module":
        extra = f" [{rec['layer_type']}]" if "layer_type" in rec else ""
        return f"module {rec['name']} ({rec['cls']}){extra}"
    return f"{rec['kind']} layer {rec.get('layer')} call {rec.get('call')}"


for impl in ("sdpa", "eager"):
    dirs = sorted(glob.glob(f"{root}/{impl}_run_*"), key=lambda p: int(p.rsplit("_", 1)[1]))
    if not dirs:
        continue
    runs = [json.load(open(f"{d}/records.json")) for d in dirs]
    logits = [torch.load(f"{d}/full.pt", weights_only=False)["logits_last"] for d in dirs]
    print(f"\n========== attn_implementation={impl}: {len(runs)} fresh processes")
    env = json.load(open(f"{dirs[0]}/env.json"))
    print(f"  env: torch {env['torch']}, threads {env['threads']}, nproc {env['nproc']}, cpu_capability {env['cpu_capability']}, "
          f"PYTHONHASHSEED {env['PYTHONHASHSEED']}, env vars {env['env']}")
    print(f"  records per run: {[len(r) for r in runs]}")
    print(f"  last-position logits: {len({lg.view(torch.int16).numpy().tobytes() for lg in logits})} distinct; top-2 per run "
          f"{[[round(float(v), 3) for v in torch.topk(lg.float(), 2).values] for lg in logits]}")
    n = min(len(r) for r in runs)
    culprits, first_any = [], None
    for i in range(n):
        recs = [r[i] for r in runs]
        if len({label(x) for x in recs}) > 1:
            print(f"  call order differs at record {i}: {sorted({label(x) for x in recs})}")
            break
        ins = [fields(x)[0] for x in recs]
        outs = [fields(x)[1] for x in recs]
        in_same = all(x == ins[0] for x in ins)
        out_same = all(x == outs[0] for x in outs)
        if not out_same and first_any is None:
            first_any = (i, label(recs[0]), in_same)
        if in_same and not out_same:
            culprits.append((i, label(recs[0]), [k for k in outs[0] if len({o[k] for o in outs}) > 1]))
    if first_any is None:
        print("  all records identical across processes: deterministic")
    else:
        print(f"  first record with a differing output: #{first_any[0]} {first_any[1]} (inputs identical: {first_any[2]})")
        print(f"  ops with IDENTICAL inputs but DIFFERENT outputs ({len(culprits)}), first 15:")
        for i, lab, ks in culprits[:15]:
            print(f"    #{i} {lab}: outputs differing {ks}")
    # element-wise detail of layer 0 tensors
    fulls = [torch.load(f"{d}/full.pt", weights_only=False) for d in dirs]
    for key in ("rope_L0", "attn_L0"):
        if key not in fulls[0]:
            continue
        for name, ref in fulls[0][key].items():
            diffs = [f[key][name] for f in fulls[1:] if not torch.equal(f[key][name], ref)]
            if diffs:
                d = diffs[0]
                print(f"  {key}.{name}: {len(diffs)}/{len(fulls) - 1} runs differ from run 1; e.g. "
                      f"{int((d != ref).sum())} of {ref.numel()} elements, max |diff| {float((d.float() - ref.float()).abs().max()):.4g}")
for path in sorted(glob.glob(f"{root}/repro_*.jsonl")):
    rows = [json.loads(line) for line in open(path)]
    print(f"\n{os.path.basename(path)}: {len(rows)} fresh processes, threads {rows[0]['threads']}: "
          f"{len({r['out_sha'] for r in rows})} distinct SDPA outputs; equal to the traced output in "
          f"{sum(r['equals_traced_output'] for r in rows)}/{len(rows)}; args {rows[0]['args']} {rows[0]['other']}")
