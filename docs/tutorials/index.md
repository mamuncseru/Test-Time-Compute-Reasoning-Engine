# Tutorials

All four tutorials run on a laptop CPU against the offline `MockBackend` and
`MockPRM` in seconds. No GPU or model download is required — only GSM8K from
`./scripts/fetch_data.sh` and `export PYTHONPATH=src`.

| # | Tutorial | Time | What you build and inspect |
| --- | --- | --- | --- |
| 01 | [Grading and the token ledger](grading-and-ledger.md) | 10 min | Answer extraction, exact-match grading, disjoint splits, and `TokenLedger` charging by stage |
| 02 | [One pool, every strategy](shared-pool.md) | 15 min | `build_pool`, all four aggregation rules on identical draws, coverage ceiling, Pareto frontier, and paired bootstrap |
| 03 | [How good is the verifier?](verifier-quality.md) | 15 min | `verifier_auc`, `OracleVerifier`, sweeping `MockPRM` noise, and how `WeightedVote` temperature interacts with verifier quality |
| 04 | [Adaptive budgets and beam search](adaptive-and-beam.md) | 20 min | Fitting `GainModel` on train, `SequentialVoting` & `GlobalAllocator`, and `BeamSearch` / DVTS token accounting |

Every code block below was executed verbatim against this repository; the
outputs shown are real outputs from `PYTHONPATH=src python3`.
