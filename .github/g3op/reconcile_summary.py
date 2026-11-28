"""Summarize the reconciliation runs.  python reconcile_summary.py <dir>"""

import json
import sys

d = sys.argv[1]
runs = [json.loads(line)["runs"][0] for line in open(f"{d}/trig_det.jsonl")]
print(f"trig_det.py x{len(runs)} (as before), distinct:",
      {f"{rt}.{k}": len({r[rt][k] for r in runs}) for rt in ("global", "local") for k in runs[0][rt]})
rows = [line.split() for line in open(f"{d}/first.txt")]
print(f"global cos as first op x{len(rows)}: distinct cos {len({r[0] for r in rows})}, distinct emb {len({r[1] for r in rows})}, "
      f"emb address % 4096 values: {sorted({int(r[2]) for r in rows})}")
