# Roadmap

All seven phases of the project are complete and the held-out benchmark is
committed in `runs/`. The original living plan is kept at
[`ROADMAP.md`](https://github.com/mamuncseru/Test-Time-Compute-Reasoning-Engine/blob/main/ROADMAP.md).

## Phase status

| Phase | Scope | State |
| --- | --- | --- |
| **0 — Scaffold & probe** | Package layout, GSM8K pull, A40 throughput and greedy operating-point probe (`bench/probe.py`) | ✅ Done |
| **1 — Core runtime** | `LLMBackend` (`hf`, `mock`), `TokenLedger`, deterministic train/val/test splits, answer extraction and exact-match grading | ✅ Done |
| **2 — Baseline** | Greedy single-shot CoT for `Qwen2.5-0.5B-Instruct` (0.424) and `Qwen2.5-1.5B-Instruct` (0.672) | ✅ Done |
| **3 — Best-of-N & voting** | Resumable disk-cached sample pools, `FirstSample`, `MajorityVote`, `BestOfN`, `WeightedVote` on identical subsets | ✅ Done |
| **4 — Verifiers** | `Verifier` interface, `PRMVerifier` (`Qwen2.5-Math-PRM-7B`, 4 step aggregations), free `LogprobVerifier` family, `MockPRM`, `OracleVerifier`, exact rank-sum AUC | ✅ Done |
| **5 — Beam / tree search** | Step-level `BeamSearch` with independent subtrees (DVTS), lockstep problem batching, full accounting of pruned branches | ✅ Done |
| **6 — Adaptive compute** | Label-free difficulty via sample agreement, `SequentialVoting`, train-fitted `GainModel`, `GlobalAllocator` | ✅ Done |
| **7 — Benchmark & report** | 250-problem held-out sweep, train tuning, Pareto frontier, paired bootstrap CIs, verifier ablation, Markdown + self-contained HTML + JSON report | ✅ Done |

---

## Locked-in design decisions

| Decision | Choice | Reason |
| --- | --- | --- |
| Policy model | `Qwen2.5-0.5B-Instruct` (0.424 greedy) vs. `Qwen2.5-1.5B-Instruct` (0.672 greedy) | Leaves headroom for search and frames a sharp question: can 0.5B + search beat 1.5B answering once? |
| Verifier | `Qwen2.5-Math-PRM-7B` + free logprob baselines | Canonical large-verifier / small-policy setup; shares Qwen tokenizer family |
| Dataset | GSM8K (`train`/`val` from official train, held-out `test` from official test) | Exact-match numeric grading with no LLM judge in the loop |
| Accounting | One `TokenLedger`, two currencies (raw tokens & 15.4× compute-eq), prefix-cached and uncached both reported | Prevents silent subsidies to verifier-heavy or prefix-heavy strategies |
| Offline development | Deterministic `MockBackend` + `MockPRM` | 137 CPU tests and all four tutorials run in seconds without a GPU |

---

## Engineering lessons captured in code and tests

Four bugs caught during real runs — each now pinned by tests or comments:

1. **The mock verifier was accidentally an oracle.** Drawing independent
   per-token logprobs shrank noise by $\sqrt{L}$, putting best-of-N on the
   coverage ceiling at every $N$. Fixed to a latent sample-level draw plus
   residual, pinned by an AUC band test in `tests/test_ledger_and_mock.py`.
2. **`score_logprobs` OOMed on a 152k vocabulary.** Full-vocabulary float32
   `log_softmax` over a 256-wide batch needed tens of GiB. Now computed as
   `logit - logsumexp` over position chunks (`score_chunk=64`), peaking at
   7.3 GiB and verified against an unpadded batch-1 reference (`bench/diag_logprob.py`).
3. **Newline steps broke beam search.** The 0.5B policy emits ~30 short lines
   per solution, so splitting on `\n` hit `max_depth=8` with no answer on 27 of
   32 problems. Default beam steps are now fixed 80-token chunks (`step_stop=None`).
4. **Split selection drifted across entry points.** Sizing a split differently
   changed the pool cache hash and broke resume. Every CLI command now routes
   through `bench.load_problems`, and `build_pool` refuses to append if a cache
   file contains stray problem IDs.
