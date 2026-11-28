#!/bin/bash
# run_contracts.sh <first> <last>: runs <first>..<last> of the 2 blocked contracts (prototypes fleet, bfloat16), each with
# MICDBG_DIR=/tmp/micdbg/run_<i> (topk capture), result records + log kept per run, one summary line per run.
python -c "import torch; print('CPU threads:', torch.get_num_threads())"
for i in $(seq "$1" "$2"); do
  d=/tmp/micdbg/run_$i; mkdir -p $d
  MICDBG_DIR=$d run-model-contracts --fixtures-only --fleet prototypes --fleet-revision "$FLEET_REVISION" \
    --variant bfloat16 --target DeepSeek-V4-Flash-0731-mic --target Qwen3.8-Flash-Next-mic \
    --output $d/results.jsonl > $d/run.log 2>&1
  line=$(python - "$d/results.jsonl" "$i" <<'EOF'
import json, sys
path, i = sys.argv[1:]
try:
    rows = [json.loads(l) for l in open(path)]
except FileNotFoundError:
    rows = []
parts = []
for r in rows:
    fails = "; ".join(r.get("failures") or [])
    parts.append(f"{r['target']}={r['status']}" + (f" ({fails[:150]})" if r["status"] != "pass" else ""))
print(f"run {i}: " + (" | ".join(parts) if parts else "no results (see run.log)"))
EOF
)
  echo "$line" | tee -a /tmp/micdbg/summary.txt
done
