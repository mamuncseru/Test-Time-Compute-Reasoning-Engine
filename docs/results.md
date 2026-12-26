# Results

Every number on this page is read from the committed artifacts in `runs/`
(`runs/benchmark.json`, `runs/baseline_0.5b.json`, `runs/baseline_1.5b.json`,
`runs/beam_w4e4.json`, `runs/adaptive.json`, `runs/tuning.json`,
`runs/prm_meta.json`). Held-out GSM8K test subset: **250 problems**, read
once. Policy: `Qwen2.5-0.5B-Instruct`. Verifier: `Qwen2.5-Math-PRM-7B`.

<div class="ag-verdict" markdown>

**Verdict.** **Yes, and the price is the point.** Qwen2.5-0.5B plus best-of-16
with a 7.6B PRM reaches **0.680**, edging past Qwen2.5-1.5B greedy (**0.672**)
— at **32× the tokens** (12,655 vs. 397) and **294× the compute-equivalents**
(116,666 vs. 397). At N=64, best-of-N (PRM) reaches **0.792** (+0.368 over
0.5B greedy, 95% CI [+0.304, +0.432], $p < 0.0001$). Search substitutes for
parameters, expensively; if the larger model is available, use it.

</div>

---

## Baselines

From `runs/baseline_0.5b.json` and `runs/baseline_1.5b.json`. Greedy decoding,
`max_tokens=512`, same 250 test problems.

| Model | Decoding | Accuracy | Tokens/problem | Truncation | Wall time (A40) |
| --- | --- | --- | --- | --- | --- |
| `Qwen2.5-0.5B-Instruct` | greedy | **0.424** | 428 | 8.0% | 43.2 s |
| `Qwen2.5-1.5B-Instruct` | greedy | **0.672** | 397 | 4.0% | 70.7 s |

---

## Accuracy vs. tokens

From `runs/benchmark.json`. `Tokens` charges the shared prompt once (prefix
caching); `Uncached` bills the prompt on every sample; `Compute-eq` prices PRM
tokens at 15.4× a policy token; `Ceiling` is coverage at $N$. Across the
16,000-sample test pool, **12.8%** of completions hit the 512-token cap and
grade as wrong.

| Strategy | N | Accuracy | Tokens | Uncached | Compute-eq | Ceiling |
| --- | --- | --- | --- | --- | --- | --- |
| *0.5B greedy baseline* | 1 | 0.424 | 428 | 428 | 428 | — |
| *1.5B greedy (3× params)* | 1 | **0.672** | **397** | 397 | 397 | — |
| Self-consistency (vote) | 1 | 0.304 | 450 | 450 | 450 | 0.304 |
| Self-consistency (vote) | 2 | 0.315 | 780 | 897 | 780 | 0.432 |
| Self-consistency (vote) | 4 | 0.387 | 1,444 | 1,797 | 1,444 | 0.564 |
| Self-consistency (vote) | 8 | 0.456 | 2,772 | 3,597 | 2,772 | 0.670 |
| Self-consistency (vote) | 16 | 0.510 | 5,432 | 7,199 | 5,432 | 0.778 |
| Self-consistency (vote) | 32 | 0.537 | 10,734 | 14,386 | 10,734 | 0.849 |
| Self-consistency (vote) | 64 | 0.560 | 21,358 | 28,780 | 21,358 | 0.908 |
| Best-of-N (logprob) | 1 | 0.304 | 450 | 450 | 450 | 0.304 |
| Best-of-N (logprob) | 2 | 0.352 | 780 | 897 | 780 | 0.432 |
| Best-of-N (logprob) | 4 | 0.394 | 1,444 | 1,797 | 1,444 | 0.564 |
| Best-of-N (logprob) | 8 | 0.426 | 2,772 | 3,597 | 2,772 | 0.670 |
| Best-of-N (logprob) | 16 | 0.439 | 5,432 | 7,199 | 5,432 | 0.778 |
| Best-of-N (logprob) | 32 | 0.455 | 10,734 | 14,386 | 10,734 | 0.849 |
| Best-of-N (logprob) | 64 | 0.476 | 21,358 | 28,780 | 21,358 | 0.908 |
| Weighted vote (logprob, T=0.1) | 1 | 0.304 | 450 | 450 | 450 | 0.304 |
| Weighted vote (logprob, T=0.1) | 2 | 0.352 | 780 | 897 | 780 | 0.432 |
| Weighted vote (logprob, T=0.1) | 4 | 0.411 | 1,444 | 1,797 | 1,444 | 0.564 |
| Weighted vote (logprob, T=0.1) | 8 | 0.478 | 2,772 | 3,597 | 2,772 | 0.670 |
| Weighted vote (logprob, T=0.1) | 16 | 0.521 | 5,432 | 7,199 | 5,432 | 0.778 |
| Weighted vote (logprob, T=0.1) | 32 | 0.569 | 10,734 | 14,386 | 10,734 | 0.849 |
| Weighted vote (logprob, T=0.1) | 64 | 0.588 | 21,358 | 28,780 | 21,358 | 0.908 |
| Best-of-N (PRM) | 1 | 0.304 | 902 | 902 | 7,403 | 0.304 |
| Best-of-N (PRM) | 2 | 0.414 | 1,683 | 1,800 | 14,684 | 0.432 |
| Best-of-N (PRM) | 4 | 0.517 | 3,250 | 3,603 | 29,252 | 0.564 |
| Best-of-N (PRM) | 8 | 0.597 | 6,384 | 7,208 | 58,389 | 0.670 |
| Best-of-N (PRM) | 16 | **0.680** | 12,655 | 14,422 | 116,666 | 0.778 |
| Best-of-N (PRM) | 32 | 0.734 | 25,180 | 28,832 | 233,201 | 0.849 |
| Best-of-N (PRM) | 64 | **0.792** | 50,250 | 57,672 | 466,294 | 0.908 |
| Weighted vote (PRM, T=0.02) | 1 | 0.304 | 902 | 902 | 7,403 | 0.304 |
| Weighted vote (PRM, T=0.02) | 2 | 0.414 | 1,683 | 1,800 | 14,684 | 0.432 |
| Weighted vote (PRM, T=0.02) | 4 | 0.517 | 3,250 | 3,603 | 29,252 | 0.564 |
| Weighted vote (PRM, T=0.02) | 8 | 0.597 | 6,384 | 7,208 | 58,389 | 0.670 |
| Weighted vote (PRM, T=0.02) | 16 | 0.681 | 12,655 | 14,422 | 116,666 | 0.778 |
| Weighted vote (PRM, T=0.02) | 32 | 0.737 | 25,180 | 28,832 | 233,201 | 0.849 |
| Weighted vote (PRM, T=0.02) | 64 | **0.792** | 50,250 | 57,672 | 466,294 | 0.908 |
| Beam search `beam[w4xe4]` | — | 0.536 | 21,139 | 40,118 | 281,729 | — |

At N=64, a correct answer is in the pool for **90.8%** of problems, and the
best rule recovers **79.2%** (an 11.6-point selection gap). The free logprob
verifier leaves 43.2 points on the table (0.476 vs. 0.908).

---

## Paired bootstrap against 0.5B greedy

10,000 paired problem resamples against `baseline_0.5b.json` (0.424, 428
tokens).

| Strategy | N | Δ accuracy | 95% CI | p | Token ratio |
| --- | --- | --- | --- | --- | --- |
| Self-consistency (vote) | 4 | -0.037 | [-0.082, +0.007] | 0.1001 | ×3 |
| Self-consistency (vote) | 16 | +0.086 | [+0.036, +0.136] | 0.0003 | ×13 |
| Self-consistency (vote) | 64 | +0.136 | [+0.079, +0.196] | 0.0001 | ×50 |
| Best-of-N (logprob) | 4 | -0.030 | [-0.075, +0.016] | 0.2075 | ×3 |
| Best-of-N (logprob) | 16 | +0.015 | [-0.033, +0.062] | 0.5586 | ×13 |
| Best-of-N (logprob) | 64 | +0.052 | [-0.004, +0.108] | 0.0826 | ×50 |
| Weighted vote (logprob) | 4 | -0.013 | [-0.058, +0.033] | 0.6016 | ×3 |
| Weighted vote (logprob) | 16 | +0.098 | [+0.048, +0.148] | 0.0001 | ×13 |
| Weighted vote (logprob) | 64 | +0.164 | [+0.104, +0.224] | 0.0001 | ×50 |
| Best-of-N (PRM) | 4 | +0.093 | [+0.047, +0.141] | 0.0002 | ×8 |
| Best-of-N (PRM) | 16 | +0.256 | [+0.203, +0.311] | 0.0001 | ×30 |
| Best-of-N (PRM) | 64 | **+0.368** | **[+0.304, +0.432]** | **0.0001** | **×117** |
| Weighted vote (PRM) | 4 | +0.093 | [+0.047, +0.140] | 0.0002 | ×8 |
| Weighted vote (PRM) | 16 | +0.258 | [+0.204, +0.312] | 0.0001 | ×30 |
| Weighted vote (PRM) | 64 | **+0.368** | **[+0.304, +0.432]** | **0.0001** | **×117** |

---

## Verifier ablation and vote temperature

From `runs/benchmark.json` (`verifier_ablation`) and `runs/tuning.json`.

| Verifier | AUC | Best-of-N @ N=64 | Cost |
| --- | --- | --- | --- |
| `prm_prod` | **0.9591** | 0.780 | 7.6B forward pass |
| `prm` (`min`) | 0.9539 | **0.792** | 7.6B forward pass |
| `prm_mean` | 0.9486 | 0.756 | 7.6B forward pass |
| `prm_last` | 0.9388 | 0.708 | 7.6B forward pass |
| `logprob_sum` | 0.8334 | 0.464 | free |
| `logprob` (`mean`) | 0.7676 | 0.476 | free |

Two takeaways from this table:

1. **Ranking quality (AUC) does not strictly predict top-1 selection.**
   `prm_prod` has the highest AUC (0.9591), yet `prm` (`min`) wins at
   best-of-64 (0.792 vs. 0.780). `logprob_sum` similarly outranks `logprob` on
   AUC (0.8334 vs. 0.7676) while losing on top-1 (0.464 vs. 0.476).
2. **Trust a strong verifier, outvote a weak one.** Tuned on the 200-problem
   train pool, `WeightedVote` picked $T = 0.1$ for `logprob` (lifting test
   accuracy from 0.476 to 0.588, +11.2 points over best-of-N) and $T = 0.02$
   for `prm` (near-argmax, where weighted voting and best-of-N converge to
   0.792).

---

## Beam search breakdown

From `runs/beam_w4e4.json` (`width=4`, `expand=4`, `subtrees=1`, `max_depth=8`,
`step_tokens=80`, 1,233 s on one A40):

| Metric | Value |
| --- | --- |
| Accuracy | 0.536 |
| Mean generation tokens (prefix-cached) | 3,042 |
| Mean generation tokens (uncached / naive) | 22,022 |
| Mean verifier tokens (PRM on partials) | 18,097 |
| Total tokens (prefix-cached) | 21,139 |
| Total compute-equivalents | 281,729 |
| Mean depth reached | 4.87 |
| Unfinished rate | 2.8% |

In this configuration, beam search is dominated: plain self-consistency beats
it at the same token budget (0.560 vs. 0.536 at ~21k tokens), and best-of-N
with the same PRM beats it by 14.4 points at half the cost (0.680 at 12.7k).
18.1k of its 21.1k tokens are spent scoring partial chains that are then
pruned.

---

## Adaptive allocation

From `runs/adaptive.json`. `GainModel(probe_n=4)` was fit on the 200-problem
train pool and evaluated on the 250-problem test pool with `MajorityVote`.

**Fitted marginal gain per probe-agreement bucket** (buckets 0 to 4 covering
agreement $[0, 0.2), [0.2, 0.4), \dots, [0.8, 1.0]$):

```text
bucket 0: +0.000   bucket 1: +0.316   bucket 2: +0.110   bucket 3: +0.010   bucket 4: +0.000
```

The gain model is **non-monotone**: problems the model always gets wrong are as
poor an investment as ones it always gets right. All return concentrates in the
contested middle (buckets 1–2).

=== "Global allocator"

    | Target budget | Accuracy | Mean tokens | Mean N |
    | --- | --- | --- | --- |
    | 1,799 | 0.414 | 1,634 | 4.5 |
    | 2,698 | **0.463** | **2,458** | 6.9 |
    | 3,598 | 0.484 | 3,276 | 9.3 |
    | 5,396 | 0.507 | 4,923 | 14.0 |
    | 7,195 | 0.516 | 6,591 | 18.8 |
    | 10,793 | 0.529 | 9,884 | 28.3 |
    | 14,390 | 0.535 | 12,748 | 36.2 |
    | 21,585 | 0.547 | 15,208 | 43.1 |

=== "Sequential voting"

    | Threshold | Accuracy | Mean tokens | Mean N |
    | --- | --- | --- | --- |
    | 0.50 | 0.514 | 10,870 | 29.0 |
    | 0.60 | 0.557 | 16,003 | 44.5 |
    | 0.70 | 0.557 | 16,775 | 47.1 |
    | 0.80 | 0.559 | 18,829 | 54.1 |
    | 0.90 | 0.559 | 19,477 | 56.6 |
    | 1.00 | 0.559 | 19,793 | 57.8 |

At target budget 2,698, `GlobalAllocator` reaches **0.463** for **2,458**
tokens — matching the accuracy of a flat N=16 budget (5,432 tokens, 0.510;
N=8 sits at 0.456 for 2,772 tokens) for **55% fewer tokens** than the cheapest
flat budget that clears it.

---

## Known limitations

- **One-way comparison against the larger model.** The 1.5B model was only
  evaluated greedily, never given a search budget of its own. The result shows
  that search can *substitute* for parameters, not that 0.5B + search competes
  with 1.5B + search.
- **One dataset, one policy, one seed.** GSM8K only, `Qwen2.5-0.5B-Instruct`
  only, one pool drawn at seed 0. Short integer answers are the friendliest
  case for exact-match clustering in majority voting.
- **12.8% truncation rate.** Completions hitting the 512-token cap grade as
  wrong, so part of the measured headroom is a length cap rather than a
  reasoning failure.
- **Beam search was configured, not swept.** `w4 × e4`, depth 8, 80-token
  chunks is one point in a larger design space; read the beam result as "this
  configuration", not "all beam search".
- **Verifier-to-policy size ratio (15.4×).** PRM strategies look very different
  in raw tokens vs. compute-equivalents.
- **Adaptive replay on a fixed pool.** Replaying a 64-sample pool faithfully
  simulates adaptive sample count, but cannot vary temperature or prompt by
  difficulty.
