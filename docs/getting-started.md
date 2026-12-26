# Getting Started

This page takes you from a fresh clone to a passing test suite and a first set
of accuracy-vs-tokens curves on the offline mock backend. Nothing here needs a
GPU or a model download.

!!! note "Status"
    All seven roadmap phases are complete and the held-out benchmark is
    published in `runs/`. The mock backend is for development and tests only:
    no number on the [results page](results.md) comes from it.

---

## Requirements

- **Python 3.10 or later** (developed on 3.11).
- For the tests and the mock backend: the standard library is enough. The
  report renderer writes plain Markdown and self-contained HTML/SVG.
- For the real `hf` backend and the PRM verifier: `torch >= 2.2`,
  `transformers >= 4.40`, `huggingface_hub`, and a GPU. The benchmark ran on
  NVIDIA A40s.

## Install

```bash
git clone https://github.com/mamuncseru/Test-Time-Compute-Reasoning-Engine.git
cd Test-Time-Compute-Reasoning-Engine

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` also lists `anthropic` as optional. No Anthropic backend
ships in `src/ttc/backends/`, so you can skip it.

There is no package to install. Put `src/` on the path once per shell:

```bash
export PYTHONPATH="$PWD/src:$PYTHONPATH"
```

## Fetch GSM8K

The dataset is not vendored (`data/*.jsonl` is git-ignored). Pull it from the
official OpenAI repository:

```bash
./scripts/fetch_data.sh
```

This writes `data/gsm8k_train.jsonl` (7,473 problems) and
`data/gsm8k_test.jsonl` (1,319 problems). The tests read them too.

---

## Step 1: Run the test suite

```bash
pytest
```

You should see **137 passed**. They run on the mock backend and on
hand-built sample pools, so they take seconds. A few worth knowing about:

- `tests/test_dataset.py` pins answer extraction and grading, the one place a
  silent bug would corrupt every result.
- `tests/test_ledger_and_mock.py` checks that the ledger is charged for every
  token and that the mock's verifier sits inside an AUC band (an early mock
  verifier was accidentally an oracle).
- `tests/test_beam.py` checks that pruned branches are charged and that beam
  search accuracy actually moves with verifier noise ("search is working", not
  just "search is running").
- `tests/test_report.py` asserts that the report's written findings *flip* when
  the underlying numbers flip.

## Step 2: Run a sweep on the mock

```bash
python -m ttc sweep --backend mock --n-problems 60 --n 32 --no-cache --tag mock_demo
```

This draws 32 samples for each of 60 test problems from the simulator, scores
them with the free logprob verifiers and the oracle, curves every strategy, and
prints:

```text
backend=mock  split=test  n_problems=60  pool_n=32  truncated=0.0%

strategy                      N     acc     tokens  ceiling
------------------------------------------------------------
single_shot                   1   0.300        139    0.300
self_consistency              1   0.300        139    0.300
self_consistency              2   0.332        182    0.521
self_consistency              4   0.388        269    0.740
self_consistency              8   0.431        442    0.893
self_consistency             16   0.465        789    0.960
self_consistency             32   0.474       1482    0.983
self_consistency             64   0.473       1482    0.983
best_of_n[logprob]            1   0.300        139    0.300
best_of_n[logprob]            2   0.395        182    0.521
best_of_n[logprob]            4   0.484        269    0.740
best_of_n[logprob]            8   0.546        442    0.893
best_of_n[logprob]           16   0.593        789    0.960
best_of_n[logprob]           32   0.641       1482    0.983
best_of_n[logprob]           64   0.657       1482    0.983
weighted_vote[logprob]        1   0.300        139    0.300
weighted_vote[logprob]        2   0.395        182    0.521
weighted_vote[logprob]        4   0.427        269    0.740
weighted_vote[logprob]        8   0.490        442    0.893
weighted_vote[logprob]       16   0.518        789    0.960
weighted_vote[logprob]       32   0.533       1482    0.983
weighted_vote[logprob]       64   0.533       1482    0.983
```

How to read the columns:

| Column | Meaning |
| --- | --- |
| `N` | Samples the strategy may use per problem. The N=64 row equals N=32 here because the pool only has 32 |
| `acc` | Exact-match accuracy, averaged over 16 random N-subsets of the pool per problem |
| `tokens` | Mean tokens charged per problem, with the shared prompt counted once |
| `ceiling` | Coverage: the fraction of problems where *some* sample in the N-subset is correct |

!!! warning "Mock numbers are not results"
    On the mock, best-of-N with the logprob verifier beats voting. On the real
    model it is the other way round (0.476 vs 0.560 at N=64). The mock only has
    to reproduce the *kinds* of behaviour that make strategies differ, so the
    engine can be tested. It is not a model of Qwen2.5.

The run writes `runs/mock_demo.json`. Without `--no-cache` it also caches the
pool under `runs/pools/`, which is git-ignored. Delete `runs/mock_demo.json`
when you are done, or keep it out of commits.

## Step 3: Re-render the published report

The committed `runs/benchmark.json` holds every number behind the results. You
can regenerate the report from it without a GPU:

```bash
python -m ttc report --results runs/benchmark.json --out-dir /tmp/ttc_report
```

```text
[report] markdown: /tmp/ttc_report/report.md
[report] html: /tmp/ttc_report/report.html
[report] json: /tmp/ttc_report/report.json
```

The Markdown is identical to the committed `runs/report.md`. Use an `--out-dir`
outside `runs/` so the committed files are not rewritten.

You can also print the summary table of any finished sweep:

```bash
python -m ttc show runs/hf_test_n64.json
```

---

## What next

- Walk through the whole benchmark pipeline in the [End-to-End Guide](end-to-end.md).
- Read [Concepts](concepts.md) for the accounting contract and the strategies.
- Work through the [tutorials](tutorials/index.md).
- Jump straight to the [Results](results.md).
