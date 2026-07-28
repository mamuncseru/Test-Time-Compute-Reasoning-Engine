#!/bin/bash
# GSM8K is not vendored (see .gitignore) — pull it from the official repo.
set -euo pipefail
cd "$(dirname "$0")/.."
BASE=https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data
for split in train test; do
  echo "fetching $split..."
  curl -sSL -o "data/gsm8k_${split}.jsonl" "$BASE/${split}.jsonl"
done
wc -l data/gsm8k_*.jsonl
