# Roadmap — Test-Time-Compute Reasoning Engine

Living plan. Updated as phases land.

**Goal.** Spend more inference compute to get better answers out of a *fixed*
base LLM. Implement four strategies — single-shot, best-of-N, self-consistency
voting, and verifier-guided beam search — plus an adaptive controller that
keys the compute budget to estimated problem difficulty. Benchmark all of them
on a held-out GSM8K subset and report **accuracy vs. tokens-spent** curves.

The question is not "which strategy is most accurate." Any strategy wins if you
let it spend without limit. The question is **which strategy buys the most
accuracy per token**, which is why every number here is a point on a curve
rather than a scalar.

## Decisions locked in

| Decision | Choice | Why |
| --- | --- | --- |
| Compute | Slurm `gpu` partition, `nedc_012` — 4× A40 48GB, no walltime limit | Idle and unshared; lets policy and verifier sit on separate GPUs |
| Policy model | **Qwen2.5-0.5B-Instruct** (measured 40.0% greedy), with **Qwen2.5-1.5B-Instruct** (64.0%) as a reference line | Small policy is the *point*: TTC's claim is that a small model plus search rivals a big one. 40% leaves maximum headroom, and the 3×-larger model's greedy score gives the benchmark its central question |
| Verifier | `Qwen2.5-Math-PRM-7B` (real step-level PRM), + logprob and LLM-judge variants | Large-verifier / small-policy is the canonical TTC setup; a real PRM beats a prompted judge, and sharing the Qwen tokenizer family avoids retokenization drift |
| Dataset | GSM8K, official 1319-problem test set + 7473 train | Standard, exact-match gradable, no LLM judge in the scoring loop |
| Backend | Mock-first (deterministic, offline) with real `hf` and `anthropic` backends behind one interface | Tests and CI must run without a GPU |
| Token accounting | **Every token counts** — prompt, completion, verifier, and difficulty-probe | See the accounting contract below. This is the load-bearing methodological choice |
| Sweep budget | ~3h wall-clock per full sweep | Set by the user; sizes the test subset and max N |

## The token accounting contract

A test-time-compute benchmark is only as honest as its x-axis. This project
charges **every token the strategy causes to be processed**, at every stage:

- **Prompt tokens** count. Few-shot prompting is not free, and a strategy that
  re-sends a long prompt N times pays for it N times.
- **Verifier tokens count.** A 7B PRM scoring 64 candidates for a 1.5B policy
  can cost more than the generation it is ranking. Reporting only policy
  completion tokens — as much of the literature does — silently subsidises
  verifier-heavy methods and is the single easiest way to fake a good curve.
- **Discarded work counts.** Beam search pays for every pruned branch. Adaptive
  early-stopping pays for the probe samples that told it to stop.
- Prompt and completion tokens are tracked separately, since they differ in
  cost and in latency, and reported both ways: total tokens, and a
  cost-weighted variant with configurable prompt/completion weights.

Every strategy writes to one shared `TokenLedger`. No strategy is allowed to
account for its own cost.

## Phases

- [x] **Phase 0 — Scaffold & probe.** Repo, package layout, this roadmap. Pull
      GSM8K. Measure real A40 sampling throughput and each candidate policy's
      greedy accuracy, then pick the operating point from the measurement
      rather than from a guess. **Done — see "The central question" below.**
- [ ] **Phase 1 — Core runtime.** `LLMBackend` interface (batched sampling with
      logprobs), `hf` / `mock` / `anthropic` implementations, `TokenLedger`,
      dataset schema and train/val/test splits, answer extraction and
      exact-match grading.
- [ ] **Phase 2 — Baseline.** Single-shot greedy CoT on every split. This is the
      origin of every curve: one point, at one cost.
- [ ] **Phase 3 — Best-of-N & self-consistency.** Temperature sampling, answer
      normalisation and clustering, majority vote, confidence-weighted vote,
      and verifier reranking. Strategies draw from a **shared sample pool** so
      that at equal N they are compared on identical draws, not on luck.
- [ ] **Phase 4 — Verifiers.** `Verifier` interface with four implementations:
      the real PRM, a free logprob/self-certainty score, a prompted LLM judge,
      and a calibrated mock. Measure each one's ranking quality (AUC, and
      best-of-N gain over random selection) on train — a search result is
      uninterpretable without knowing how good its verifier actually is.
- [ ] **Phase 5 — Beam/tree search.** Decompose solutions into steps, expand a
      beam of partial solutions, score each partial with the PRM, prune. Beam
      width and expansion factor as the compute knobs, plus a lookahead-rollout
      variant. Every pruned branch charged to the ledger.
- [ ] **Phase 6 — Adaptive compute budget.** Estimate difficulty **without the
      label** from a cheap probe (sample agreement / answer entropy). Two
      controllers: per-problem sequential early stopping, and global allocation
      of a fixed token budget across a problem set by marginal expected gain.
      Fit on train, select on val.
- [ ] **Phase 7 — Benchmark & report.** Full held-out sweep. Accuracy-vs-tokens
      curves for all four strategies, Pareto frontier, paired bootstrap CIs,
      per-difficulty breakdown. Markdown + self-contained HTML + JSON, with
      findings *derived from* the numbers.

## The central question

Phase 0 measured both candidate policies on 100 GSM8K test problems, one A40,
greedy decoding, 400 max new tokens:

| Model | Greedy accuracy | tok/s @ B=64 | tok/s @ B=256 | GPU mem @ B=256 |
| --- | --- | --- | --- | --- |
| Qwen2.5-0.5B-Instruct | **0.400** | 1941 | 2914 | 4.3 GiB |
| Qwen2.5-1.5B-Instruct | **0.640** | 1113 | 1476 | 8.2 GiB |

That 24-point gap for 3× the parameters is what gives the benchmark a sharp,
falsifiable question:

> **Can Qwen2.5-0.5B plus test-time compute beat Qwen2.5-1.5B answering once —
> and at what token price?**

Both models are then plotted in the same units (accuracy vs. tokens), so the
comparison is not rhetorical: the 1.5B single-shot point either falls inside the
0.5B strategy curves or it does not. This also gives the token axis a meaning
beyond cost — it prices *parameters against search*, which is the actual claim
test-time compute makes.

At 2914 tok/s a 250-problem × N=64 sweep is ~27 min on one GPU, so the 3-hour
budget comfortably covers the full sweep plus verifier passes, with three GPUs
left over for parallelism.

## Evaluation protocol

Three splits, three jobs, no overlap. GSM8K ships train and test; `val` is cut
from the tail of train, so the official test set stays untouched.

- **train** — calibrates the verifier, fits the difficulty predictor, and sets
  the adaptive controller's thresholds.
- **val** — chooses hyperparameters: N, beam width, temperature, thresholds.
- **test** — the held-out GSM8K subset. Read **once**, by the report.

Every strategy is evaluated at several compute budgets, so the deliverable is a
curve per strategy, not a number per strategy.

## Known limitations

*(Populated as phases land — this section is written from results, not hopes.)*

## Layout

```
src/ttc/
  dataset.py     GSM8K loading, splits, answer extraction, exact-match grading
  ledger.py      TokenLedger — the single source of truth for compute spent
  backends/      base.py, hf.py, mock.py, anthropic_backend.py
  verifiers/     base.py, prm.py, logprob.py, judge.py, mock.py
  strategies/    single_shot.py, best_of_n.py, self_consistency.py, beam.py
  adaptive.py    Difficulty estimation and budget allocation
  runner.py      Batched evaluation over a split, caching, resume
  analysis.py    Curves, Pareto frontier, paired bootstrap
  report.py      Markdown + HTML + JSON
  config.py      YAML config
  cli.py         probe | baseline | run | sweep | calibrate | report
```
