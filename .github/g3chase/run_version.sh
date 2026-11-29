#!/bin/bash
# run_version.sh <major.minor | major.minor.patch>: install the latest torch <major.minor>.x (or exactly major.minor.patch),
# CPU wheel, run 200 fresh chase.py processes, analyze.
set -uo pipefail
v=$1
if [[ "$v" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then spec="torch==${v}"; else spec="torch~=${v}.0"; fi
uv pip install --reinstall -q "$spec" --index-url https://download.pytorch.org/whl/cpu || { echo "$spec: install failed"; exit 1; }
installed=$(python -c "import torch; print(torch.__version__)") || { echo "torch ${v}.x: import failed"; exit 1; }
echo "installed torch ${installed}"
out=/tmp/chase/torch_${installed}
mkdir -p "$out"
for i in $(seq 200); do python .github/g3chase/chase.py 16 "$out"; done
python .github/g3chase/chase_analyze.py "$out" | tee "$out/analysis.txt"
