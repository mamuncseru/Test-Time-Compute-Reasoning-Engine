# Test-time compute on GSM8K — results

Held-out GSM8K test subset, 250 problems, read once. Policy: Qwen2.5-0.5B-Instruct. Verifier: Qwen2.5-Math-PRM-7B.

## Baselines

| Model | Decoding | Accuracy | Tokens/problem |
| --- | --- | --- | --- |
| Qwen2.5-0.5B-Instruct | greedy | **0.424** | 428 |
| Qwen2.5-1.5B-Instruct | greedy | **0.672** | 397 |

## Findings

- The strongest strategy is **Best-of-N (PRM) at N=64**, reaching **0.792** against a greedy baseline of **0.424** — a gain of **+0.368** for 117x the tokens.

- **A 0.5B model with test-time compute does beat a 3x larger model.** Best-of-N (PRM) at N=16 reaches 0.680 versus Qwen2.5-1.5B greedy at 0.672, costing 12.7k tokens against 397 — 32x more. Parameters are cheaper than search at this operating point unless the larger model is unavailable.

- At N=64 the model produces a correct solution for **0.908** of problems, but the best selection rule recovers only 0.792 — a **0.116 selection gap**. The bottleneck is the verifier, not the sampler: the answer is usually in the pool and gets thrown away.

- Verifier ranking quality (AUC): `prm_prod` 0.959, `prm` 0.954, `prm_mean` 0.949, `prm_last` 0.939, `logprob_sum` 0.833. A best-of-N result is uninterpretable without this — the same method with a 0.55-AUC and a 0.90-AUC verifier is two different methods.

- **Beam search** (beam[w4xe4]) reaches 0.536 at 21.1k tokens per problem (3.0k generation + 18.1k verification). Every pruned branch is charged, which is why its token axis sits where it does.

- **Adaptive allocation reaches the same accuracy for 55% fewer tokens.** Difficulty-keyed stopping at budget 2698 reaches 0.463 for 2.5k tokens; the cheapest flat budget that matches it spends 5.4k (N=16). The saving comes from not re-sampling problems whose vote was already decided.

- The gain model is **not monotone in difficulty**: measured gain per bucket of probe agreement is +0.000, +0.316, +0.110, +0.010, +0.000. Both ends are worth nothing — a problem the model always gets wrong is as poor an investment as one it always gets right — and the return concentrates in bucket 1, where the vote is contested.

- 12.8% of sampled solutions hit the token cap without finishing. Those are graded wrong, so part of the headroom above is a length limit rather than a reasoning failure.

## Accuracy vs. tokens

`tokens` charges a shared prompt **once**, as any server with prefix caching does; `uncached` is what an API without prompt caching would bill. `compute-eq` prices verifier tokens in policy-token-equivalents (x15.4), since the PRM is 15x the policy's size. `ceiling` is the fraction of problems where *some* sample in the budget is correct — the bound every selection rule is chasing.

| Strategy | N | Accuracy | Tokens | Uncached | Compute-eq | Ceiling |
| --- | --- | --- | --- | --- | --- | --- |
| _greedy baseline_ | 1 | 0.424 | 428 | 428 | 428 | — |
| Self-consistency (vote) | 1 | 0.304 | 450 | 450 | 450 | 0.304 |
| Self-consistency (vote) | 2 | 0.315 | 780 | 897 | 780 | 0.432 |
| Self-consistency (vote) | 4 | 0.387 | 1444 | 1797 | 1444 | 0.564 |
| Self-consistency (vote) | 8 | 0.456 | 2772 | 3597 | 2772 | 0.670 |
| Self-consistency (vote) | 16 | 0.510 | 5432 | 7199 | 5432 | 0.778 |
| Self-consistency (vote) | 32 | 0.537 | 10734 | 14386 | 10734 | 0.849 |
| Self-consistency (vote) | 64 | 0.560 | 21358 | 28780 | 21358 | 0.908 |
| Best-of-N (logprob) | 1 | 0.304 | 450 | 450 | 450 | 0.304 |
| Best-of-N (logprob) | 2 | 0.352 | 780 | 897 | 780 | 0.432 |
| Best-of-N (logprob) | 4 | 0.394 | 1444 | 1797 | 1444 | 0.564 |
| Best-of-N (logprob) | 8 | 0.426 | 2772 | 3597 | 2772 | 0.670 |
| Best-of-N (logprob) | 16 | 0.439 | 5432 | 7199 | 5432 | 0.778 |
| Best-of-N (logprob) | 32 | 0.455 | 10734 | 14386 | 10734 | 0.849 |
| Best-of-N (logprob) | 64 | 0.476 | 21358 | 28780 | 21358 | 0.908 |
| Weighted vote (logprob) | 1 | 0.304 | 450 | 450 | 450 | 0.304 |
| Weighted vote (logprob) | 2 | 0.352 | 780 | 897 | 780 | 0.432 |
| Weighted vote (logprob) | 4 | 0.411 | 1444 | 1797 | 1444 | 0.564 |
| Weighted vote (logprob) | 8 | 0.478 | 2772 | 3597 | 2772 | 0.670 |
| Weighted vote (logprob) | 16 | 0.521 | 5432 | 7199 | 5432 | 0.778 |
| Weighted vote (logprob) | 32 | 0.569 | 10734 | 14386 | 10734 | 0.849 |
| Weighted vote (logprob) | 64 | 0.588 | 21358 | 28780 | 21358 | 0.908 |
| Best-of-N (PRM) | 1 | 0.304 | 902 | 902 | 7403 | 0.304 |
| Best-of-N (PRM) | 2 | 0.414 | 1683 | 1800 | 14684 | 0.432 |
| Best-of-N (PRM) | 4 | 0.517 | 3250 | 3603 | 29252 | 0.564 |
| Best-of-N (PRM) | 8 | 0.597 | 6384 | 7208 | 58389 | 0.670 |
| Best-of-N (PRM) | 16 | 0.680 | 12655 | 14422 | 116666 | 0.778 |
| Best-of-N (PRM) | 32 | 0.734 | 25180 | 28832 | 233201 | 0.849 |
| Best-of-N (PRM) | 64 | 0.792 | 50250 | 57672 | 466294 | 0.908 |
| Weighted vote (PRM) | 1 | 0.304 | 902 | 902 | 7403 | 0.304 |
| Weighted vote (PRM) | 2 | 0.414 | 1683 | 1800 | 14684 | 0.432 |
| Weighted vote (PRM) | 4 | 0.517 | 3250 | 3603 | 29252 | 0.564 |
| Weighted vote (PRM) | 8 | 0.597 | 6384 | 7208 | 58389 | 0.670 |
| Weighted vote (PRM) | 16 | 0.681 | 12655 | 14422 | 116666 | 0.778 |
| Weighted vote (PRM) | 32 | 0.737 | 25180 | 28832 | 233201 | 0.849 |
| Weighted vote (PRM) | 64 | 0.792 | 50250 | 57672 | 466294 | 0.908 |
| Beam search `beam[w4xe4]` | — | 0.536 | 21139 | 40118 | 281729 | — |

## Verifier quality

| Verifier | AUC | Cost |
| --- | --- | --- |
| `prm_prod` | 0.9591 | 7.6B forward pass |
| `prm` | 0.9539 | 7.6B forward pass |
| `prm_mean` | 0.9486 | 7.6B forward pass |
| `prm_last` | 0.9388 | 7.6B forward pass |
| `logprob_sum` | 0.8334 | free |
| `logprob` | 0.7676 | free |

## Against the greedy baseline

Paired bootstrap over problems, 10k resamples.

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
| Best-of-N (PRM) | 64 | +0.368 | [+0.304, +0.432] | 0.0001 | ×117 |
| Weighted vote (PRM) | 4 | +0.093 | [+0.047, +0.140] | 0.0002 | ×8 |
| Weighted vote (PRM) | 16 | +0.258 | [+0.204, +0.312] | 0.0001 | ×30 |
| Weighted vote (PRM) | 64 | +0.368 | [+0.304, +0.432] | 0.0001 | ×117 |
