# ttc — a test-time-compute reasoning engine

Spend more inference compute to get better answers out of a **fixed** base LLM.
Four strategies — single-shot, best-of-N, self-consistency voting, and
verifier-guided beam search — plus an adaptive controller that keys the budget
to estimated problem difficulty, benchmarked on a held-out GSM8K subset and
reported as **accuracy vs. tokens-spent** curves.

See [ROADMAP.md](ROADMAP.md) for the plan and what has landed.

## The question

A 0.5B model answers 42% of GSM8K correctly. A 1.5B model — 3× the parameters —
answers 67%. So:

> **Can Qwen2.5-0.5B plus test-time compute beat Qwen2.5-1.5B answering once —
> and at what token price?**

Both are plotted in the same units, so the answer is a fact about the curves
rather than a matter of framing. Results: [runs/report.md](runs/report.md).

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
pytest tests/ -q                 # 132 tests, no GPU or network needed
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
| Beam search, width 4 × expand 4 | ~1 h |
| Greedy baselines (both models) | ~2 min |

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
