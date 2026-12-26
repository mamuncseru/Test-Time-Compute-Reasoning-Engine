# Reproducing the Benchmark

This guide walks through reproducing the full held-out benchmark in
`runs/benchmark.json` on a machine with at least one 48 GB GPU (or four GPUs in
parallel). All reported numbers were generated on NVIDIA A40 48 GB GPUs.

---

## 1. Environment and data

```bash
git clone https://github.com/mamuncseru/Test-Time-Compute-Reasoning-Engine.git
cd Test-Time-Compute-Reasoning-Engine
pip install -r requirements.txt
./scripts/fetch_data.sh
export PYTHONPATH="$PWD/src"
pytest
```

Verify that all **137 tests** pass before launching GPU work.

## 2. Pre-fetch the models

Three HuggingFace checkpoints are used:

- `Qwen/Qwen2.5-0.5B-Instruct` (policy)
- `Qwen/Qwen2.5-1.5B-Instruct` (3×-parameter greedy reference)
- `Qwen/Qwen2.5-Math-PRM-7B` (process reward model verifier)

`HFBackend` and `PRMVerifier` call `resolve_model_path`, which loads from the
local HuggingFace cache (`local_files_only=True`). Pre-download them once on a
machine with network access:

```bash
python -c "
from huggingface_hub import snapshot_download
for m in [
    'Qwen/Qwen2.5-0.5B-Instruct',
    'Qwen/Qwen2.5-1.5B-Instruct',
    'Qwen/Qwen2.5-Math-PRM-7B',
]:
    print(m, '->', snapshot_download(m))
"
```

## 3. Run the GPU stages

These four stages are independent and can run concurrently on four GPUs (or
sequentially on one GPU in ~2.5 hours total):

```bash
# 1. Greedy baselines (~2 min)
python -m ttc baseline --model Qwen/Qwen2.5-0.5B-Instruct --split test --n-problems 250 --out runs/baseline_0.5b.json
python -m ttc baseline --model Qwen/Qwen2.5-1.5B-Instruct --split test --n-problems 250 --out runs/baseline_1.5b.json

# 2. Held-out test sample pool: 250 problems × 64 samples (~44 min)
python -m ttc sweep --backend hf --model Qwen/Qwen2.5-0.5B-Instruct \
  --split test --n-problems 250 --n 64 --max-tokens 512 --max-batch 256 \
  --replicates 16 --tag hf_test_n64

# 3. Train sample pool: 200 problems × 64 samples (~35 min)
python -m ttc sweep --backend hf --model Qwen/Qwen2.5-0.5B-Instruct \
  --split train --n-problems 200 --n 64 --max-tokens 512 --max-batch 256 \
  --replicates 16 --tag hf_train_n64

# 4. PRM-guided beam search: width 4 × expand 4, depth 8 (~21 min)
python -m ttc beam --model Qwen/Qwen2.5-0.5B-Instruct \
  --split test --n-problems 250 --width 4 --expand 4 --max-depth 8 \
  --step-tokens 80 --batch-problems 32 --out runs/beam_w4e4.json
```

Each `sweep` writes a content-hashed pool file under `runs/pools/pool_<hash>.jsonl`
(for the defaults above: `pool_a5d5a7b006205aa7.jsonl` for test and
`pool_d0d65256444ffb45.jsonl` for train). If a run is interrupted, re-running
the exact same command resumes from the last completed problem.

## 4. Score both pools with the PRM

Once the sample pools finish, score them with `Qwen2.5-Math-PRM-7B` (~25 min
for test, ~20 min for train):

```bash
TEST_POOL=runs/pools/pool_a5d5a7b006205aa7.jsonl
TRAIN_POOL=runs/pools/pool_d0d65256444ffb45.jsonl

python -m ttc prm --pool "$TEST_POOL" --max-batch 16 --out runs/prm_meta.json
python -m ttc prm --pool "$TRAIN_POOL" --max-batch 16 --out runs/prm_meta_train.json
```

`ttc prm` writes all four step aggregations (`prm`, `prm_mean`, `prm_last`,
`prm_prod`) atomically back into each pool file.

## 5. Tune, run adaptive replay, assemble, and report

Everything remaining runs on CPU in seconds:

```bash
python -m ttc tune --train-pool "$TRAIN_POOL" --out runs/tuning.json

python -m ttc adaptive \
  --train-pool "$TRAIN_POOL" \
  --test-pool "$TEST_POOL" \
  --out runs/adaptive.json

python -m ttc assemble \
  --pool "$TEST_POOL" \
  --baseline runs/baseline_0.5b.json \
  --baseline runs/baseline_1.5b.json \
  --beam runs/beam_w4e4.json \
  --adaptive runs/adaptive.json \
  --tuning runs/tuning.json \
  --verifier-weight 15.4 \
  --out runs/benchmark.json

python -m ttc report --results runs/benchmark.json --out-dir runs
```

This produces `runs/report.md`, self-contained `runs/report.html`, and
`runs/report.json`.

## Re-rendering without a GPU

To regenerate the report from the committed `runs/benchmark.json` without
touching tracked files:

```bash
python -m ttc report --results runs/benchmark.json --out-dir /tmp/ttc_report
```
