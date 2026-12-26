# End-to-End Guide

The benchmark runs as a staged pipeline. Each stage caches its artifact under
`runs/`, and every number on the [results page](results.md) is derived from
those committed JSON files. Because stages are separated, re-rendering the
report or re-running an analysis never re-runs a 25-minute PRM pass.

```mermaid
flowchart LR
  A["Phase 0: bench/probe.py<br/>throughput & operating point"] --> B["ttc baseline<br/>0.5B & 1.5B greedy"]
  A --> C["ttc sweep --split test<br/>250 × 64 test pool"]
  A --> D["ttc sweep --split train<br/>200 × 64 train pool"]
  A --> E["ttc beam<br/>w4 × e4 tree search"]
  C --> F["ttc prm (test)<br/>7.6B step scores"]
  D --> G["ttc prm (train)<br/>7.6B step scores"]
  G --> H["ttc tune<br/>vote temperature"]
  C --> I["ttc adaptive<br/>gain model + replay"]
  D --> I
  B --> J["ttc assemble<br/>runs/benchmark.json"]
  F --> J
  E --> J
  H --> J
  I --> J
  J --> K["ttc report<br/>Markdown + HTML + JSON"]
```

| Stage | Command | Output | Cost (A40 48GB) |
| --- | --- | --- | --- |
| Operating-point probe | `python bench/probe.py` | stdout / log | ~5 min |
| Greedy baselines (0.5B + 1.5B) | `python -m ttc baseline ...` | `runs/baseline_0.5b.json`, `runs/baseline_1.5b.json` | ~2 min |
| Test sample pool (250 × 64) | `python -m ttc sweep --backend hf --split test ...` | `runs/pools/pool_*.jsonl`, `runs/hf_test_n64.json` | ~44 min |
| Train sample pool (200 × 64) | `python -m ttc sweep --backend hf --split train ...` | `runs/pools/pool_*.jsonl`, `runs/hf_train_n64.json` | ~35 min |
| PRM scoring (test + train) | `python -m ttc prm --pool ...` | updates pool in place + `runs/prm_meta*.json` | ~25 min + ~20 min |
| Beam search (w4 × e4) | `python -m ttc beam --width 4 --expand 4 ...` | `runs/beam_w4e4.json` | ~21 min |
| Vote temperature tuning | `python -m ttc tune --train-pool ...` | `runs/tuning.json` | CPU, seconds |
| Adaptive controllers | `python -m ttc adaptive --train-pool ... --test-pool ...` | `runs/adaptive.json` | CPU, seconds |
| Assemble results | `python -m ttc assemble ...` | `runs/benchmark.json` | CPU, seconds |
| Render report | `python -m ttc report --results runs/benchmark.json` | `runs/report.{md,html,json}` | CPU, seconds |

Sample pools (`runs/pools/*.jsonl`) are too large to commit and are git-ignored;
every derived JSON artifact and the rendered report are committed in `runs/`.

---

## 1. Probe throughput and operating point

Before committing to a dataset size or sample count, `bench/probe.py` measures
greedy accuracy and sampling throughput on the target GPU:

```bash
python bench/probe.py
```

On one A40 over 100 GSM8K test problems, `Qwen2.5-0.5B-Instruct` scored 0.400
greedy at 2,914 tok/s (`B=256`, 4.3 GiB) and `Qwen2.5-1.5B-Instruct` scored
0.640 at 1,476 tok/s (8.2 GiB). That 24-point gap for 3× the parameters set the
benchmark's central question and sized the held-out sweep at 250 problems ×
N=64.

## 2. Measure the greedy baselines

The first draft of the benchmark used sample 1 of the temperature-0.8 pool as
single-shot (0.304), which would have inflated every reported gain by ~12
points. Nobody deploys a single temperature-0.8 sample, so greedy decoding is
measured separately for both the policy and the 3×-larger reference model:

```bash
python -m ttc baseline --model Qwen/Qwen2.5-0.5B-Instruct --split test --n-problems 250 --out runs/baseline_0.5b.json
python -m ttc baseline --model Qwen/Qwen2.5-1.5B-Instruct --split test --n-problems 250 --out runs/baseline_1.5b.json
```

## 3. Build the shared sample pools

Single-shot, self-consistency, best-of-N and weighted voting differ only in how
they aggregate samples. Generating one pool per split lets every strategy be
evaluated on identical draws:

```bash
python -m ttc sweep --backend hf --split test --n-problems 250 --n 64 --tag hf_test_n64
python -m ttc sweep --backend hf --split train --n-problems 200 --n 64 --tag hf_train_n64
```

Each pool is keyed by a content hash of `(model, temperature, max_tokens, n,
seed, stepwise, problem_ids)` and appended problem-by-problem, so an
interrupted run resumes without regenerating finished problems.

## 4. Score both pools with the PRM

`ttc prm` runs one forward pass of `Qwen2.5-Math-PRM-7B` per candidate,
reduces the per-step probabilities under all four aggregation rules (`min`,
`mean`, `last`, `prod`), and atomically writes the scores and per-sample token
costs back into the pool JSONL:

```bash
python -m ttc prm --pool runs/pools/pool_a5d5a7b006205aa7.jsonl --out runs/prm_meta.json
python -m ttc prm --pool runs/pools/pool_d0d65256444ffb45.jsonl --out runs/prm_meta_train.json
```

## 5. Run PRM-guided beam search

Beam search steers generation step by step, so it cannot reuse the sample pool.
It runs live with both models loaded and both charging the same `TokenLedger`:

```bash
python -m ttc beam --split test --n-problems 250 --width 4 --expand 4 --max-depth 8 --step-tokens 80 --out runs/beam_w4e4.json
```

## 6. Tune and fit on train, never on test

Two stages fit parameters on the train pool before anything touches the test
report:

```bash
# Softmax temperature for WeightedVote (logprob and PRM live on different scales)
python -m ttc tune --train-pool runs/pools/pool_d0d65256444ffb45.jsonl --out runs/tuning.json

# Per-bucket marginal gain model, then replay both adaptive controllers on test
python -m ttc adaptive \
  --train-pool runs/pools/pool_d0d65256444ffb45.jsonl \
  --test-pool runs/pools/pool_a5d5a7b006205aa7.jsonl \
  --out runs/adaptive.json
```

## 7. Assemble and render the report

`ttc assemble` computes all curves in both cost currencies (raw tokens and
compute-equivalents at `verifier_weight=15.4`), the Pareto frontier, paired
bootstrap comparisons against greedy, and the verifier ablation. `ttc report`
turns `runs/benchmark.json` into Markdown, self-contained HTML with inline
SVGs, and a compact JSON summary:

```bash
python -m ttc assemble \
  --pool runs/pools/pool_a5d5a7b006205aa7.jsonl \
  --baseline runs/baseline_0.5b.json \
  --baseline runs/baseline_1.5b.json \
  --beam runs/beam_w4e4.json \
  --adaptive runs/adaptive.json \
  --tuning runs/tuning.json \
  --out runs/benchmark.json

python -m ttc report --results runs/benchmark.json --out-dir runs
```

On a Slurm cluster, `scripts/run_benchmark.sh` submits the GPU stages in
parallel and `scripts/run_benchmark.sh finish` runs assembly and reporting; see
the [cluster guide](guides/cluster.md).
