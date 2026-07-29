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
- [x] **Phase 1 — Core runtime.** `LLMBackend` interface (batched sampling with
      logprobs), `hf` / `mock` implementations, `TokenLedger`, dataset schema
      and train/val/test splits, answer extraction and exact-match grading.
- [x] **Phase 2 — Baseline.** Single-shot greedy CoT. The origin of every curve:
      one point, at one cost.
- [x] **Phase 3 — Best-of-N & self-consistency.** Temperature sampling, answer
      normalisation and clustering, majority vote, confidence-weighted vote,
      and verifier reranking. Strategies draw from a **shared sample pool** so
      that at equal N they are compared on identical draws, not on luck.
- [x] **Phase 4 — Verifiers.** `Verifier` interface: the real PRM, a free
      logprob/self-certainty family, and a calibrated mock. Ranking quality
      measured by AUC — a search result is uninterpretable without knowing how
      good its verifier actually is.
- [x] **Phase 5 — Beam/tree search.** Step-level expansion of a beam of partial
      solutions scored by the PRM, with width and expansion factor as the
      compute knobs and independent subtrees (DVTS) as a diversity knob. Every
      pruned branch charged to the ledger.
- [x] **Phase 6 — Adaptive compute budget.** Difficulty estimated **without the
      label** from sample agreement. Two controllers: per-problem sequential
      early stopping, and global allocation of a fixed token budget across a
      problem set by marginal expected gain, fit on train.
- [x] **Phase 7 — Benchmark & report.** Full held-out sweep. Accuracy-vs-tokens
      curves for all four strategies, Pareto frontier, paired bootstrap CIs,
      verifier ablation. Markdown + self-contained HTML + JSON, with findings
      *derived from* the numbers. See [runs/report.md](runs/report.md).

## Results

Held-out GSM8K subset, 250 problems, read once. Policy Qwen2.5-0.5B-Instruct,
verifier Qwen2.5-Math-PRM-7B. `compute` prices verifier tokens at 15.4x.

| Strategy | Accuracy | Tokens | Compute-eq |
| --- | --- | --- | --- |
| Qwen2.5-0.5B greedy (baseline) | 0.424 | 428 | 428 |
| Best-of-N, logprob, N=64 | 0.476 | 21,358 | 21,358 |
| Beam search, w4×e4, depth 8 | 0.536 | 21,139 | 281,729 |
| Self-consistency, N=64 | 0.560 | 21,358 | 21,358 |
| Weighted vote, logprob, N=64 | 0.588 | 21,358 | 21,358 |
| **Qwen2.5-1.5B greedy (3× params)** | **0.672** | **397** | **397** |
| Best-of-N, PRM, N=16 | 0.680 | 12,655 | 116,666 |
| **Best-of-N, PRM, N=64** | **0.792** | 50,250 | 466,294 |
| *Coverage ceiling at N=64* | *0.908* | — | — |

**+0.368 over the greedy baseline**, paired bootstrap 95% CI [+0.304, +0.432],
p < 0.0001 over 250 held-out problems.

### What the numbers say

**Search substitutes for parameters, expensively.** A 0.5B model with a PRM and
16 samples (0.680) edges past a 3× larger model answering once (0.672) — for 32×
the tokens and 294× the compute. The substitution is real; the exchange rate is
terrible. Read with the first limitation below, which is not optional.

**The bottleneck is the verifier, not the sampler.** At N=64 a correct solution
is in the pool for 90.8% of problems, and the best rule recovers 79.2%. Every
strategy is competing for that 11.6-point residual, and the free verifier leaves
43 points of it on the table (0.476 vs 0.908).

**Whether to trust a verifier's top pick depends on how good it is.** With the
free logprob verifier (AUC 0.768), weighted voting beats best-of-N by 11 points
(0.588 vs 0.476) — the vote protects against verifier error. With the PRM (AUC
0.954) the tuned vote temperature collapses to 0.02, i.e. near-argmax, and the
two methods converge exactly (0.792 both). A good verifier should simply be
believed; a weak one should be outvoted.

**Ranking quality does not perfectly predict selection quality.** `prm_prod` has
the best AUC (0.959) but `prm_min` gives the better top-1 accuracy (0.792 vs
0.780), which is why both columns are reported.

**Beam search is dominated.** At 0.536 for 21.1k tokens it is beaten by plain
self-consistency at the same price (0.560), and comprehensively by best-of-N with
the same PRM at *half* the cost (0.680 at 12.7k). Its verifier spend — 18.1k of
its 21.1k tokens — goes on scoring partial solutions that are then discarded.
Spending the same verifier on complete solutions buys far more. See the
limitation on its configuration before generalising this.

**Adaptive allocation is the cheapest real win.** Difficulty-keyed stopping
reaches a fixed budget's accuracy for **55% fewer tokens**, because it stops
sampling problems whose vote is already decided. The fitted gain model is
non-monotone in difficulty — per-bucket gains `+0.000, +0.316, +0.110, +0.010,
+0.000` — so a problem the model always gets wrong is as poor an investment as
one it always gets right.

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

## The two-currency problem

The verifier is a 7.6B PRM; the policy is 0.49B. One PRM token therefore costs
roughly **15.4×** the FLOPs of one policy token. Counting both as "a token"
would make PRM-based strategies look far cheaper than they are — and this is not
a rounding error, it is the difference between a verifier being worth running
and not.

So every curve is reported in two currencies:

- **raw tokens** — what an API bills, where a token is a token.
- **policy-token-equivalents** — verifier tokens multiplied by the parameter
  ratio, which tracks actual compute.

Neither alone is the truth. A strategy that wins on one and loses on the other
is reported as exactly that, rather than being quietly plotted in whichever
currency flatters it.

## Engineering notes worth keeping

Two bugs found by running things rather than by reading them, both of which
would have produced plausible-looking numbers:

- **The mock's verifier was accidentally an oracle.** Token logprobs were drawn
  independently, so averaging over ~30 tokens shrank the noise by √30 and
  best-of-N sat exactly on the coverage ceiling at every N. Real solutions have
  strongly correlated per-token logprobs because they share one latent quality.
  Now one draw per sample plus a small residual, pinned by an AUC band test.
- **`score_logprobs` OOMed at scale.** A full-vocabulary float32 `log_softmax`
  over a 256-wide batch is tens of GiB on a 152k vocabulary. Chosen-token
  logprobs are now computed as `logit - logsumexp` over short position slices,
  peaking at 7.3 GiB. Verified against an unpadded batch-1 reference: mean error
  ~0.01, while a one-token shift errs by ~0.4, so alignment is unambiguous. The
  residual is bf16 reduction-order noise, and padding side proved immaterial.

## Known limitations

Written from results, not hopes. The first one is the most important and is not
a detail.

- **The comparison against a larger model runs in one direction only.** The
  headline is "0.5B plus search vs 1.5B answering once". The 1.5B model was
  never given a search budget of its own, and it obviously would improve if it
  were. So this establishes that search can *substitute* for parameters at a
  fixed budget — not that it is competitive with a larger model that is also
  allowed to search. Every honest reading of the headline needs that clause.
- **One dataset, one policy, one seed.** GSM8K only; Qwen2.5-0.5B-Instruct only;
  the sample pool was drawn once at seed 0. Grade-school arithmetic is the
  friendliest possible case for majority voting, because answers are short
  integers that cluster exactly. On a task with free-form answers,
  self-consistency would need an equivalence model and would likely lose ground.
- **12.8% of sampled solutions hit the 512-token cap** without finishing. Those
  grade as wrong, so some of the measured headroom is a length limit rather than
  a reasoning failure.
- **Beam search's configuration was chosen, not swept.** Width 4 × expand 4 at
  depth 8 with 80-token steps is one point in a space that deserved a sweep;
  the budget went to making the four strategies comparable instead. Its numbers
  should be read as "this configuration", not "beam search".
- **The verifier is far larger than the policy**, so PRM-based strategies look
  very different in the two cost currencies — cheap in raw tokens, extremely
  expensive in compute-equivalents. Which currency matters depends on whether
  you are paying an API bill or running the hardware.
- **The adaptive controller reuses a pool drawn at a fixed budget.** Replaying a
  64-sample pool in random order faithfully simulates sequential drawing, but it
  cannot capture a controller that would change *temperature* or *prompt* in
  response to difficulty — only how many samples it takes.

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
