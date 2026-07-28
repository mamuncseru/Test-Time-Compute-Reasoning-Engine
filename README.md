# ttc — a test-time-compute reasoning engine

Spend more inference compute to get better answers out of a **fixed** base LLM.
Four strategies — single-shot, best-of-N, self-consistency voting, and
verifier-guided beam search — plus an adaptive controller that keys the budget
to estimated problem difficulty, all benchmarked on GSM8K and reported as
**accuracy vs. tokens-spent** curves.

Work in progress. See [ROADMAP.md](ROADMAP.md) for the plan and what has landed.

## The question

Phase 0 measured both candidate policies on GSM8K, greedy, one A40:

| Model | Greedy accuracy | tok/s @ B=256 |
| --- | --- | --- |
| Qwen2.5-0.5B-Instruct | 0.400 | 2914 |
| Qwen2.5-1.5B-Instruct | 0.640 | 1476 |

24 points for 3× the parameters. So:

> **Can Qwen2.5-0.5B plus test-time compute beat Qwen2.5-1.5B answering once —
> and at what token price?**

Both are plotted in the same units, so the answer is a fact about the curves
rather than a matter of framing.

## Why the token axis is the whole point

Any strategy wins if it may spend without limit, so "which is most accurate" is
not a real question. This project charges **every token a strategy causes to be
processed** — prompt tokens, verifier tokens, difficulty-probe tokens, and work
that gets thrown away such as pruned beam branches. Reporting only policy
completion tokens, as much of the literature does, quietly subsidises
verifier-heavy methods.

Strategies never account for their own cost: the backend charges a shared
[`TokenLedger`](src/ttc/ledger.py) as a side effect of doing the work.

## Quick start

```bash
pip install -r requirements.txt
./scripts/fetch_data.sh          # GSM8K train + test
export PYTHONPATH=src
pytest tests/ -q                 # 46 tests, no GPU or network needed
```

The engine runs on a `mock` backend (deterministic, offline) or the real `hf`
backend. On this cluster the real runs go through slurm:

```bash
sbatch bench/smoke.sh            # 7 GPU checks on the HF backend
```

## Layout

```
src/ttc/
  dataset.py     GSM8K loading, splits, answer extraction, exact-match grading
  ledger.py      TokenLedger — the single source of truth for compute spent
  backends/      base.py (interface), hf.py (real), mock.py (simulator)
```
