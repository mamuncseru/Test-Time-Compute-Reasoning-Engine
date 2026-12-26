# 03 · How good is the verifier?

Best-of-N with a weak verifier and best-of-N with a strong verifier are two
different methods wearing the same name. This tutorial measures verifier
ranking quality with exact rank-sum **AUC**, compares against the
`OracleVerifier` ceiling, and shows how `WeightedVote`'s softmax temperature
behaves across verifier strengths.

---

## 1. Score one pool with seven verifiers

Continuing from the 60-problem, $N=32$ mock pool in Tutorial 02, we attach the
three free logprob verifiers, `OracleVerifier`, and `MockPRM` at three noise
levels (`0.15`, `0.55`, `0.90`):

```python
from ttc.analysis import curve, verifier_auc
from ttc.backends.mock import MockBackend
from ttc.dataset import load_gsm8k
from ttc.sampling import build_pool
from ttc.strategies.aggregate import BestOfN, WeightedVote
from ttc.verifiers.base import OracleVerifier
from ttc.verifiers.logprob import LengthPenalizedVerifier, LogprobVerifier
from ttc.verifiers.mock import MockPRM

problems = load_gsm8k("data", n_test=60)["test"]
backend = MockBackend(problems, seed=0)
pools = build_pool(backend, problems, n=32, seed=0, cache_dir=None, progress=False)

for v in [LogprobVerifier("mean"), LogprobVerifier("sum"), LengthPenalizedVerifier(), OracleVerifier()]:
    v.score_pools(pools)

for noise in [0.15, 0.55, 0.90]:
    v = MockPRM(backend, noise=noise, seed=0)
    v.name = f"mock_prm_{noise:.2f}"
    v.score_pools(pools)

for name in ["oracle", "mock_prm_0.15", "mock_prm_0.55", "mock_prm_0.90", "logprob", "logprob_sum", "logprob_len"]:
    auc = verifier_auc(pools, name)
    bon = curve(pools, BestOfN(name), [32], replicates=16, seed=0)[0].accuracy
    wv = curve(pools, WeightedVote(name, temperature=0.1), [32], replicates=16, seed=0)[0].accuracy
    print(f"{name:<15} AUC={auc:.4f}  BoN@32={bon:.3f}  WVote(T=0.1)@32={wv:.3f}")
```

```text
oracle          AUC=1.0000  BoN@32=0.983  WVote(T=0.1)@32=0.983
mock_prm_0.15   AUC=1.0000  BoN@32=0.983  WVote(T=0.1)@32=0.983
mock_prm_0.55   AUC=0.8937  BoN@32=0.967  WVote(T=0.1)@32=0.950
mock_prm_0.90   AUC=0.7761  BoN@32=0.833  WVote(T=0.1)@32=0.750
logprob         AUC=0.6747  BoN@32=0.641  WVote(T=0.1)@32=0.717
logprob_sum     AUC=0.6754  BoN@32=0.647  WVote(T=0.1)@32=0.683
logprob_len     AUC=0.6746  BoN@32=0.630  WVote(T=0.1)@32=0.717
```

Look at the two regimes:

- With a **weak verifier** (`logprob`, AUC 0.6747), `WeightedVote(T=0.1)` beats
  `BestOfN` by 7.6 points (0.717 vs. 0.641) because the vote cushions verifier
  mistakes. The same pattern holds on real Qwen2.5-0.5B (0.588 vs. 0.476).
- With a **strong verifier** (`mock_prm_0.55`, AUC 0.8937), `BestOfN` (0.967)
  is already within 1.6 points of the oracle ceiling (0.983).

---

## 2. Why `WeightedVote` temperature must be tuned

Softmax temperature $T$ controls how sharply `WeightedVote` trusts the verifier
versus the cluster count. Sweeping $T$ on `mock_prm_0.55`:

```python
for t in [0.02, 0.1, 0.5, 1.0, 2.0]:
    acc = curve(pools, WeightedVote("mock_prm_0.55", temperature=t), [32], replicates=16, seed=0)[0].accuracy
    print(f"  T={t:<4} acc={acc:.3f}")
```

```text
  T=0.02 acc=0.967
  T=0.1  acc=0.950
  T=0.5  acc=0.800
  T=1.0  acc=0.633
  T=2.0  acc=0.567
```

Because PRM scores lie in $[0, 1]$, leaving $T = 1.0$ flattens the softmax
weights and throws away 33 points of accuracy (0.633 vs. 0.967). In the real
benchmark, `ttc tune` selects $T$ on the **train** pool so neither bug nor test
leakage can happen.
