"""Compare run_prefill.py outputs of several processes: first module whose output differs.  python compare.py <dir>"""

import glob
import json
import sys

runs = [json.load(open(p)) for p in sorted(glob.glob(f"{sys.argv[1]}/run_*.json"))]
print(f"{len(runs)} runs; env of run 0: {runs[0]['env']}")
for k in ("input_ids_sha", "pixel_values_sha"):
    print(f"  {k}: {len({r['env'][k] for r in runs})} distinct")
print("  top5 per run:", [(r["top5"]["ids"][:2], [round(v, 4) for v in r["top5"]["vals"][:2]]) for r in runs])
n = min(len(r["records"]) for r in runs)
print(f"  modules recorded: {[len(r['records']) for r in runs]}")
first = None
for i in range(n):
    recs = [r["records"][i] for r in runs]
    assert len({x["module"] for x in recs}) == 1, f"call order differs at {i}"
    distinct = len({x["sha"] for x in recs})
    if distinct > 1 and first is None:
        first = i
        print(f"\nFIRST DIFFERING OUTPUT: call #{i} {recs[0]['module']} ({recs[0]['cls']}, shape {recs[0]['shape']}): "
              f"{distinct} distinct over {len(runs)} runs")
        print("  previous calls (identical in all runs):")
        for j in range(max(0, i - 6), i):
            print(f"    #{j} {runs[0]['records'][j]['module']} ({runs[0]['records'][j]['cls']})")
        print("  next calls:")
        for j in range(i + 1, min(n, i + 12)):
            rj = [r["records"][j] for r in runs]
            print(f"    #{j} {rj[0]['module']} ({rj[0]['cls']}): {len({x['sha'] for x in rj})} distinct")
if first is None:
    print("\nall recorded module outputs are bit-identical across runs")
else:
    by_cls = {}
    for i in range(n):
        recs = [r["records"][i] for r in runs]
        if len({x["sha"] for x in recs}) > 1:
            by_cls[recs[0]["cls"]] = by_cls.get(recs[0]["cls"], 0) + 1
    print("\ndiffering outputs by module class:", by_cls)
