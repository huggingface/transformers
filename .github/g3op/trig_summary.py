"""Summarize trig_sweep.py JSON lines (one per fresh process).  python trig_summary.py <file.jsonl>"""

import json
import sys

runs = [json.loads(line) for line in open(sys.argv[1])]
print(f"torch {runs[0]['torch']}, {runs[0]['threads']} threads, {len(runs)} fresh processes")
print(f"{'config':40s} | fn  | distinct results over processes | max elements != 1-thread (max |diff|) | after bf16 cast: distinct / max elements !=")
for key in runs[0]["cfg"]:
    for fn in ("cos", "sin"):
        recs = [r["cfg"][key][fn] for r in runs]
        distinct = len({x["sha"] for x in recs})
        nd = max(x["n_diff_vs_1thread"] for x in recs)
        md = max(x["max_diff_vs_1thread"] for x in recs)
        cast = ""
        if "sha_bf16_cast" in recs[0]:
            cast = f"{len({x['sha_bf16_cast'] for x in recs})} / {max(x['n_diff_bf16_cast'] for x in recs)}"
        flag = "  <-- varies" if distinct > 1 or nd else ""
        print(f"{key:40s} | {fn} | {distinct:2d} | {nd:6d} ({md:.3g}) | {cast}{flag}")
