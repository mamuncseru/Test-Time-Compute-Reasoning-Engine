# Concepts

Any test-time compute strategy can look good if you let it spend without limit
or omit part of its bill. This page documents the accounting contract, the
strategies, the diagnostics, and the split discipline that make the curves on
the [results page](results.md) comparable.

---

## The token accounting contract

Every curve has **tokens spent per problem** on the x-axis. The contract is
enforced in `src/ttc/ledger.py`:

- **One shared ledger.** Every `LLMBackend` and `Verifier` writes charges to a
  `TokenLedger` as a side effect of doing work. Strategies never touch the
  ledger and cannot self-report their cost.
- **Every stage is charged.** Charges are tagged `policy`, `verifier`, `probe`,
  or `judge` so you can break down where the tokens went without hiding any of
  them.
- **Prompt tokens count.** A terse zero-shot prompt (`src/ttc/prompts.py`) is
  shared by every strategy so prompt length is neither a confound nor a hidden
  subsidy.
- **Verifier tokens count.** Scoring 64 solutions with a 7.6B PRM takes more
  tokens than generating them. Omitting verifier tokens is the easiest way to
  make verifier-heavy strategies look artificially cheap.
- **Discarded work counts.** Pruned beam branches and adaptive probe samples
  cost real forward passes and stay on the bill.

### Prefix sharing vs. uncached tokens

When a strategy draws $N$ samples from the same prompt, a serving stack with
prefix caching processes the prompt's KV cache once and shares it across all
$N$ completions. An API without prompt caching bills the prompt $N$ times.

Rather than assuming one and hiding the other, `Aggregator.cost` and
`BeamOutcome` track both:

- `mean_tokens` (`share_prefix=True`): prompt charged once + all completion
  tokens + verifier tokens.
- `mean_tokens_naive` (`share_prefix=False`): prompt charged on every
  generation call + all completion tokens + verifier tokens.

For beam search, the distinction is large: re-processing the growing prefix on
every expansion accounts for ~86% of naive generation tokens (22,022 naive vs.
3,042 prefix-cached).

### The two-currency problem

The policy (`Qwen2.5-0.5B-Instruct`) has 0.494B parameters; the verifier
(`Qwen2.5-Math-PRM-7B`) has 7.62B parameters. Because forward-pass FLOPs scale
as $\approx 2 \cdot \text{params} \cdot \text{tokens}$, one PRM token costs
about **15.4×** the compute of one policy token (`COMPUTE_RATIO` in
`src/ttc/verifiers/prm.py`).

Every curve is therefore reported in two currencies:

1. **Raw tokens** (`verifier_weight = 1.0`) — what a per-token API bills.
2. **Policy-token-equivalents** (`verifier_weight = 15.4` for PRM, `1.0` for
   free logprob verifiers) — what the hardware actually executes.

---

## Shared sample pools and paired comparisons

Single-shot, self-consistency, best-of-N and weighted voting all consume the
same kind of temperature-sampled completions. `src/ttc/sampling.py` generates
one pool of $N_{\max}=64$ samples per problem, and `src/ttc/analysis.py`
evaluates every budget $N \in \{1, 2, 4, 8, 16, 32, 64\}$ by averaging over 16
random $N$-subsets of that pool.

Subsets are seeded by a blake2b hash of `(seed, problem_id, n, replicate)`:

- Every aggregator sees **identical draws** at equal $N$. Any accuracy gap is
  the aggregation rule, not sampling luck.
- Per-problem accuracies are **paired**, so `paired_bootstrap` resamples
  per-problem differences and removes shared problem variance.

---

## Strategies

### Aggregation rules (`src/ttc/strategies/aggregate.py`)

| Class | CLI / curve name | Signal used | How it decides |
| --- | --- | --- | --- |
| `FirstSample` | `single_shot` | None | Takes sample 0 (the $N=1$ anchor of sampling curves; greedy is measured separately) |
| `MajorityVote` | `self_consistency` | Extracted answers | Most frequent answer wins; abstentions (`None`) are dropped from the vote but still charged; ties break by earliest occurrence |
| `BestOfN` | `best_of_n[<v>]` | Verifier score | Picks the single highest-scoring candidate |
| `WeightedVote` | `weighted_vote[<v>]` | Answers + verifier | Softmax-normalises scores at temperature $T$, sums weight within each answer cluster, highest cluster mass wins |

Why `WeightedVote` needs a tuned temperature $T$: PRM scores live in $[0, 1]$
and mean logprobs sit around $-0.3$. At the naive default $T = 1.0$, softmax
weights span only ~1.1×, so `WeightedVote` silently collapses into plain
`MajorityVote`. `ttc tune` selects $T$ on the **train** pool.

### Verifier-guided beam search (`src/ttc/strategies/beam.py`)

`BeamSearch` intervenes during generation:

1. Expand each live beam into `expand` candidate continuations of up to
   `step_max_tokens` tokens (default 80 — a fixed token chunk rather than a
   newline stop, because the 0.5B model emits ~30 short lines per solution).
2. Score every partial chain with `score_fn` (`PRMVerifier.score_partials`).
3. Keep the top `width` chains per problem (or `width // n_subtrees` inside
   each independent subtree when `n_subtrees > 1`, implementing DVTS to prevent
   beam collapse).
4. Repeat up to `max_depth` rounds, advancing all problems in lockstep so the
   GPU stays batched.

Every pruned child's generation and verification tokens are charged to the
problem that caused them.

### Adaptive compute (`src/ttc/adaptive.py`)

Fixed-$N$ strategies waste samples on problems the model already solves
unanimously and on hopeless problems where more samples never flip the answer.
Both controllers estimate difficulty **without the gold label**, using the
modal vote share (`agreement`) of the samples drawn so far:

- **`SequentialVoting`** — per-problem early stopping. Draw `min_n` samples,
  then add `step` samples at a time until modal agreement reaches `threshold`
  or `max_n` is hit. Sweeping `threshold` traces a curve.
- **`GlobalAllocator`** — dataset-level budget allocation. Probe every problem
  with `probe_n` samples (charged in full), look up each problem's expected
  marginal accuracy gain from a `GainModel` fit on **train**, and distribute
  the remaining token budget in proportion to positive expected gain.

---

## Verifiers and diagnostics

A best-of-N result cannot be interpreted without knowing how good the verifier
is. Every benchmark run reports two diagnostics beside the accuracy curves:

- **Coverage ceiling** (`coverage_at_n`): the fraction of problems where at
  least one of the $N$ samples is correct. Equivalent to `BestOfN` under
  `OracleVerifier`. The gap between a strategy and coverage is what a better
  verifier could still recover.
- **Verifier AUC** (`roc_auc` / `verifier_auc`): exact Mann-Whitney U rank-sum
  probability that a correct sample outranks an incorrect one across the pool
  (with average ranks for ties).

Verifiers implemented in `src/ttc/verifiers/`:

- `LogprobVerifier("mean")` / `LogprobVerifier("sum")` / `LengthPenalizedVerifier` —
  free, derived from the policy's own token logprobs.
- `PRMVerifier` — `Qwen2.5-Math-PRM-7B` scoring per-step correctness
  probabilities, reduced by `min` (default `prm`), `mean`, `last`, or `prod`.
- `MockPRM` — noisy read of `MockBackend.prefix_is_good` with tunable `noise`,
  for CPU tests and tutorials.
- `OracleVerifier` — diagnostic ceiling only, never a reported strategy.

---

## Grading and split discipline

- **Exact-match grading** (`src/ttc/dataset.py`): extracts the final number
  from explicit markers (`#### N`, `\boxed{N}`, `the answer is N`) with a
  fallback to the last parseable number, normalises commas/currency/decimals
  (`$1,000.00` $\to$ `1000`), and compares strings. There is no LLM judge.
- **Disjoint splits**: `load_gsm8k` carves `train` and `val` from disjoint
  indices of `gsm8k_train.jsonl`, and subsamples `test` deterministically from
  the official 1,319-problem `gsm8k_test.jsonl`. Every CLI entry point routes
  through `bench.load_problems` so split selection cannot drift.
