# Test-Time Compute Reasoning Engine

[![Docs](https://img.shields.io/badge/docs-mamuncseru.github.io-9333ea)](https://mamuncseru.github.io/Test-Time-Compute-Reasoning-Engine/)
![Status](https://img.shields.io/badge/status-complete-22c55e)
![Python](https://img.shields.io/badge/python-3.10%2B-3776ab)

Spend more inference compute to get better answers out of a **fixed** base LLM.
Four strategies (single-shot, best-of-N, self-consistency voting, and
verifier-guided beam search) plus an adaptive controller that keys the budget to
estimated problem difficulty, benchmarked on a held-out GSM8K subset and
reported as **accuracy vs. tokens-spent** curves, with every prompt, verifier
and discarded token charged.

📖 **Documentation:** <https://mamuncseru.github.io/Test-Time-Compute-Reasoning-Engine/>

## The question

A 0.5B model answers 42% of GSM8K correctly. A 1.5B model, with 3× the
parameters, answers 67%. So:

> **Can Qwen2.5-0.5B plus test-time compute beat Qwen2.5-1.5B answering once,
> and at what token price?**

## Headline result

**Yes, and the price is the point.** Held-out subset, 250 problems, read once.
Policy Qwen2.5-0.5B-Instruct, verifier Qwen2.5-Math-PRM-7B. `Compute-eq` prices
verifier tokens at 15.4× a policy token.

| Strategy | Accuracy | Tokens | Compute-eq |
| --- | --- | --- | --- |
| Qwen2.5-0.5B greedy | 0.424 | 428 | 428 |
| Best-of-N (logprob), N=64 | 0.476 | 21,358 | 21,358 |
| Beam search, w4×e4 | 0.536 | 21,139 | 281,729 |
| Self-consistency, N=64 | 0.560 | 21,358 | 21,358 |
| Weighted vote (logprob), N=64 | 0.588 | 21,358 | 21,358 |
| **Qwen2.5-1.5B greedy** | **0.672** | **397** | **397** |
| Best-of-N (PRM), N=16 | 0.680 | 12,655 | 116,666 |
| **Best-of-N (PRM), N=64** | **0.792** | 50,250 | 466,294 |
| *Coverage ceiling, N=64* | *0.908* | — | — |

**+0.368 over greedy**, paired bootstrap 95% CI [+0.304, +0.432], p < 0.0001.

Search does substitute for parameters, at **32× the tokens and 294× the
compute**. If the larger model is available, use it. The 1.5B model was never
given a search budget of its own, so this shows substitution, not that search
competes with a larger model that may also search.

Four things the curves show that a single number would hide:

- **The bottleneck is the verifier, not the sampler.** A correct solution is in
  the pool for 90.8% of problems; the best rule recovers 79.2%. The free
  verifier leaves 43 points on the table (0.476 vs 0.908).
- **Trust a good verifier, outvote a weak one.** With the free logprob signal
  (AUC 0.768) weighted voting beats best-of-N by 11 points; with the PRM (AUC
  0.954) the tuned vote temperature collapses to 0.02, near-argmax, and the two
  converge exactly (0.792 both).
- **Beam search is dominated** in this configuration: beaten by plain voting at
  the same price and by best-of-N with the same PRM at half of it. 18.1k of its
  21.1k tokens go on scoring partial solutions that are then thrown away.
- **Adaptive allocation reaches a flat budget's accuracy for 55% fewer tokens**,
  and the fitted gain model is non-monotone: problems the model always gets
  wrong are as poor an investment as ones it always gets right.

The full report, with curves and the derivation of every claim, is
[runs/report.md](runs/report.md) (self-contained HTML: `runs/report.html`).

## Quick start

```bash
git clone https://github.com/mamuncseru/Test-Time-Compute-Reasoning-Engine.git
cd Test-Time-Compute-Reasoning-Engine
pip install -r requirements.txt
./scripts/fetch_data.sh          # GSM8K train + test (not vendored)

export PYTHONPATH=src
pytest                           # 137 tests, no GPU or model download needed
```

The engine runs on a deterministic offline `mock` backend or the real `hf` one:

```bash
python -m ttc sweep --backend mock --n-problems 60 --n 32   # seconds, no GPU
python -m ttc sweep --backend hf --split test --n 64        # the real thing (GPU)
python -m ttc report --results runs/benchmark.json --out-dir /tmp/report  # re-render from committed results
```

On a Slurm cluster the full benchmark is four parallel GPU stages, then a few
cheap ones; see the [reproduction guide](https://mamuncseru.github.io/Test-Time-Compute-Reasoning-Engine/guides/reproduce/).

## How the comparison is kept honest

| Contract | Enforced by |
| --- | --- |
| **Every token counts:** prompt, completion, verifier, and difficulty-probe tokens, including pruned beam branches | Backends and verifiers charge a shared `TokenLedger`; strategies never touch it |
| **Identical draws:** single-shot, best-of-N and voting differ only in aggregation, so they are evaluated on the same subsets of one pool | `sampling.build_pool` + content-seeded subsets in `analysis.curve` |
| **Two currencies:** raw tokens and policy-token-equivalents (verifier × 15.4) | `Aggregator.cost(verifier_weight=...)`, `BeamOutcome.compute` |
| **Prefix sharing stated, not assumed:** a shared prompt is charged once (as a prefix-caching server does); the uncached figure is reported beside it | `share_prefix` in `Aggregator.cost`; `mean_tokens_naive` |
| **Split discipline:** vote temperature and adaptive gain model fit on train; test read once | `ttc tune`, `ttc adaptive` take a train pool |
| **No judge in the scorer:** exact match on a normalised number | `dataset.extract_answer`, `dataset.grade` |

Two diagnostics are reported beside every strategy: **coverage** (the fraction of
problems where *some* sample in the budget is correct, the ceiling any selection
rule chases) and **verifier AUC** (the probability a correct solution outranks
an incorrect one).

## Status

| Phase | State |
| --- | --- |
| 0: scaffold, data, throughput and operating-point probe | ✅ Done |
| 1–2: backends, ledger, grading, greedy baseline | ✅ Done |
| 3–4: best-of-N, self-consistency, weighted vote; PRM, logprob and mock verifiers | ✅ Done |
| 5: PRM-guided beam search (with DVTS subtrees) | ✅ Done |
| 6: adaptive compute (sequential stopping, global allocation) | ✅ Done |
| 7: held-out benchmark, Pareto, paired bootstrap, verifier ablation, report | ✅ Done |

The full plan, decisions, engineering notes and known limitations are in
[ROADMAP.md](ROADMAP.md).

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

Total ~2.5 h across four A40s run in parallel, inside the 3-hour budget. Each
stage caches its artifact, so nothing re-runs a 25-minute PRM pass to re-render
a plot. The sample pools themselves (`runs/pools/*.jsonl`) are too large to
commit; every JSON derived from them is in `runs/`.

## Layout

```
src/ttc/
  dataset.py     GSM8K loading, splits, answer extraction, exact-match grading
  ledger.py      TokenLedger, the single source of truth for compute spent
  prompts.py     One prompt for every strategy, so it is never a confound
  sampling.py    Disk-cached, resumable sample pools
  backends/      base.py (interface), hf.py (real), mock.py (simulator)
  verifiers/     base.py (+ oracle), prm.py (Qwen2.5-Math-PRM-7B), logprob.py (free), mock.py
  strategies/    aggregate.py (single-shot, vote, best-of-N, weighted), beam.py
  adaptive.py    Label-free difficulty estimation and budget allocation
  analysis.py    Curves, coverage, exact rank-sum AUC, Pareto, paired bootstrap
  runner.py      sweep: build a pool, score it, curve every strategy
  bench.py       Benchmark stages: baseline | prm | tune | adaptive | assemble
  run_beam.py    Beam-search stage on the real backend
  report.py      Markdown + self-contained HTML, findings derived from the data
  cli.py         python -m ttc <command>
bench/           Phase-0 probe and GPU smoke tests (+ Slurm wrappers)
scripts/         fetch_data.sh, Slurm stage wrappers, run_benchmark.sh
runs/            committed JSON results and the rendered report
tests/           137 tests, CPU only
docs/            this project's documentation site
```

## Notes on the mock backend

None of the reported numbers come from the mock. It exists so the engine, the
controllers, the analysis, and the report can be developed and tested with no
GPU in milliseconds. For that to be useful it has to reproduce the statistical
facts that make the four strategies differ, so it models per-problem difficulty,
**attractor errors** (wrong answers that agree with each other, which is what
lets majority voting fail), verifier-detectable quality, and error propagation
through steps. Those properties are pinned by tests, including an AUC band,
after an early version accidentally made its verifier an oracle and best-of-N
sat exactly on the coverage ceiling at every N.

## Documentation site

```bash
pip install -r requirements-docs.txt
mkdocs serve
```

It deploys to GitHub Pages automatically on every push to `main`.
