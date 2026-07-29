# ttc — a test-time-compute reasoning engine

Spend more inference compute to get better answers out of a **fixed** base LLM.
Four strategies — single-shot, best-of-N, self-consistency voting, and
verifier-guided beam search — plus an adaptive controller that keys the budget
to estimated problem difficulty, benchmarked on a held-out GSM8K subset and
reported as **accuracy vs. tokens-spent** curves.

See [ROADMAP.md](ROADMAP.md) for the plan and what has landed.

## The question, and the answer

A 0.5B model answers 42% of GSM8K correctly. A 1.5B model — 3× the parameters —
answers 67%. So:

> **Can Qwen2.5-0.5B plus test-time compute beat Qwen2.5-1.5B answering once —
> and at what token price?**

**Yes, and the price is the point.** Held-out subset, 250 problems, read once:

| Strategy | Accuracy | Tokens | Compute-eq |
| --- | --- | --- | --- |
| Qwen2.5-0.5B greedy | 0.424 | 428 | 428 |
| Beam search, w4×e4 | 0.536 | 21,139 | 281,729 |
| Self-consistency, N=64 | 0.560 | 21,358 | 21,358 |
| Weighted vote (logprob), N=64 | 0.588 | 21,358 | 21,358 |
| **Qwen2.5-1.5B greedy** | **0.672** | **397** | **397** |
| Best-of-N (PRM), N=16 | 0.680 | 12,655 | 116,666 |
| **Best-of-N (PRM), N=64** | **0.792** | 50,250 | 466,294 |
| *Coverage ceiling, N=64* | *0.908* | — | — |

**+0.368 over greedy**, paired bootstrap 95% CI [+0.304, +0.432], p < 0.0001.

Search does substitute for parameters — at **32× the tokens and 294× the
compute**. If the larger model is available, use it. The full report, with
curves and the derivation of every claim: [runs/report.md](runs/report.md).

Four things the curves show that a single number would hide:

- **The bottleneck is the verifier, not the sampler.** A correct solution is in
  the pool for 90.8% of problems; the best rule recovers 79.2%. The free
  verifier leaves 43 of those points on the table.
- **Trust a good verifier, outvote a weak one.** With the free logprob signal
  (AUC 0.768) weighted voting beats best-of-N by 11 points; with the PRM (AUC
  0.954) the tuned vote temperature collapses to near-argmax and the two
  converge exactly.
- **Beam search is dominated** — beaten by plain voting at the same price and by
  best-of-N with the same PRM at half of it. 18.1k of its 21.1k tokens go on
  scoring partial solutions that are then thrown away.
- **Adaptive allocation reaches a flat budget's accuracy for 55% fewer tokens**,
  and the fitted gain model is non-monotone: problems the model always gets
  wrong are as poor an investment as ones it always gets right.

## Why the token axis is the whole point

Any strategy wins if it may spend without limit, so "which is most accurate" is
not a real question. This project charges **every token a strategy causes to be
processed**:

- **Prompt tokens** count. Re-sending a prompt N times costs N times.
- **Verifier tokens count.** A 7.6B process reward model scoring 64 candidates
  for a 0.5B policy costs far more than the generation it is ranking. Reporting
  only policy completion tokens, as much of the literature does, quietly
  subsidises verifier-heavy methods.
- **Discarded work counts.** Beam search pays for every pruned branch; the
  adaptive controller pays for the probe samples that told it to stop.

Strategies never account for their own cost: the backend charges a shared
[`TokenLedger`](src/ttc/ledger.py) as a side effect of doing the work.

Because the verifier is 15× the policy's size, every curve is reported in **two
currencies** — raw tokens (what an API bills) and policy-token-equivalents
(what the FLOPs actually cost). A strategy that wins in one and loses in the
other is reported as exactly that.

## How the comparison is made fair

Single-shot, best-of-N, and self-consistency differ only in how they *aggregate*
samples. So generation happens **once** into a shared pool, and every rule is
evaluated over identical draws:

- At a given N, two strategies see the same samples, so their gap is the
  aggregation rule rather than sampling luck — and comparisons become paired,
  which tightens the bootstrap intervals.
- The N=8 point is estimated by resampling 8-subsets from the pool of 64 rather
  than generating afresh, so one pass yields the entire curve.

Beam search is the exception: it steers generation as it goes, which is exactly
what makes it a different kind of method, so it generates its own.

Two numbers are reported alongside every strategy because they make the rest
interpretable:

- **Coverage** — the fraction of problems where *some* sample in the budget is
  correct. It is the ceiling any selection rule is chasing, and the gap to it is
  what a better verifier could still win.
- **Verifier AUC** — the probability a correct solution outranks an incorrect
  one. Best-of-N with a 0.55-AUC verifier and with a 0.94-AUC verifier are two
  different methods wearing the same name.

## Quick start

```bash
pip install -r requirements.txt
./scripts/fetch_data.sh          # GSM8K train + test
export PYTHONPATH=src
pytest tests/ -q                 # 137 tests, no GPU or network needed
```

The engine runs on a deterministic offline `mock` backend or the real `hf` one:

```bash
python -m ttc sweep --backend mock --n-problems 60 --n 32   # instant, no GPU
python -m ttc sweep --backend hf --split test --n 64        # the real thing
```

On a slurm cluster the full benchmark is four parallel GPU stages:

```bash
./scripts/run_benchmark.sh          # baselines, PRM scoring, beam, train pool
./scripts/run_benchmark.sh finish   # assemble + render the report
```

Each stage caches its artifact, so nothing re-runs a 25-minute PRM pass to
re-render a plot.

## Reproducing the numbers

Everything came from one idle node: 4× A40 48GB, `HF_HUB_OFFLINE=1` (compute
nodes have no egress, so models must be pre-fetched on the login node).

| Stage | Cost |
| --- | --- |
| Sample pool, 250 problems × 64 samples | ~44 min, 7.2M tokens |
| PRM scoring of 16,000 solutions | ~25 min, ~7M tokens |
| Beam search, width 4 × expand 4 | ~21 min |
| Greedy baselines (both models) | ~2 min |
| Train pool + PRM + tuning + adaptive | ~55 min |

Total ~2.5 h across four A40s run in parallel, inside the 3-hour budget.

## Layout

```
src/ttc/
  dataset.py     GSM8K loading, splits, answer extraction, exact-match grading
  ledger.py      TokenLedger — the single source of truth for compute spent
  prompts.py     Prompt construction (one prompt for every strategy, so it is
                 never a confound)
  sampling.py    Disk-cached, resumable sample pools
  backends/      base.py (interface), hf.py (real), mock.py (simulator)
  verifiers/     base.py, prm.py (Qwen2.5-Math-PRM-7B), logprob.py (free), mock.py
  strategies/    aggregate.py (single-shot, vote, best-of-N, weighted), beam.py
  adaptive.py    Label-free difficulty estimation and budget allocation
  analysis.py    Curves, coverage, exact rank-sum AUC, Pareto, paired bootstrap
  bench.py       Benchmark stages: baseline | prm | adaptive | assemble
  report.py      Markdown + self-contained HTML, findings derived from the data
  cli.py         python -m ttc <command>
```

## Notes on the mock backend

None of the reported numbers come from the mock — it exists so the engine, the
controllers, the analysis, and the report can be developed and tested with no
GPU in milliseconds. For that to be useful it has to reproduce the statistical
facts that make the four strategies differ, so it models per-problem difficulty,
**attractor errors** (wrong answers that agree with each other, which is what
lets majority voting fail), verifier-detectable quality, and error propagation
through steps. Those properties are pinned by tests — including an AUC band, after
an early version accidentally made its verifier an oracle and best-of-N sat
exactly on the coverage ceiling at every N.
