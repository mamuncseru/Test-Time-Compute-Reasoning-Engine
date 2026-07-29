#!/bin/bash
# The full held-out benchmark, end to end. Each stage caches, so re-running
# skips whatever already succeeded.
#
#   ./scripts/run_benchmark.sh          # submit every stage
#   ./scripts/run_benchmark.sh finish   # assemble + report from finished stages
set -euo pipefail
cd "$(dirname "$0")/.."
POOL=${POOL:-runs/pools/pool_a5d5a7b006205aa7.jsonl}
TRAIN_POOL=${TRAIN_POOL:-}

if [ "${1:-}" = "finish" ]; then
  export PYTHONPATH=src
  ARGS=(--pool "$POOL" --baseline runs/baseline_0.5b.json --baseline runs/baseline_1.5b.json)
  [ -f runs/beam_w4e4.json ] && ARGS+=(--beam runs/beam_w4e4.json)
  [ -f runs/adaptive.json ] && ARGS+=(--adaptive runs/adaptive.json)
  python3 -m ttc assemble "${ARGS[@]}" --out runs/benchmark.json
  python3 -m ttc report --results runs/benchmark.json --out-dir runs
  exit 0
fi

sbatch -J baseline --export=ALL,STAGE=baseline,CMD="python3 -m ttc baseline --model Qwen/Qwen2.5-0.5B-Instruct --out runs/baseline_0.5b.json && python3 -m ttc baseline --model Qwen/Qwen2.5-1.5B-Instruct --out runs/baseline_1.5b.json" scripts/stage.sh
sbatch -J prm  --export=ALL,STAGE=prm,CMD="python3 -m ttc prm --pool $POOL --out runs/prm_meta.json" scripts/stage.sh
sbatch -J beam --export=ALL,STAGE=beam,CMD="python3 -m ttc beam --width 4 --expand 4 --n-problems 250 --out runs/beam_w4e4.json" scripts/stage.sh
sbatch -J trainpool --export=ALL,STAGE=trainpool,CMD="python3 -m ttc sweep --backend hf --split train --n-problems 200 --n 64 --tag hf_train_n64" scripts/stage.sh
echo "submitted; when trainpool finishes, run the adaptive stage then: $0 finish"
