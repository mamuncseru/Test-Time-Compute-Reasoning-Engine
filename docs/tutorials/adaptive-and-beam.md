# 04 · Adaptive budgets and beam search

The first three tutorials gave every problem the same flat sample budget and
only intervened *after* full solutions were generated. This tutorial runs the
other two ideas in the engine:

1. **Adaptive compute** (`src/ttc/adaptive.py`): allocate samples based on
   label-free sample agreement.
2. **Verifier-guided beam search** (`src/ttc/strategies/beam.py`): prune weak
   partial chains mid-solution, with every pruned branch charged.

---

## 1. Fit `GainModel` on train and replay both adaptive controllers

The split rule is strict: `GainModel.fit` runs on a **train** pool, never on
the test pool being evaluated.

```python
from ttc.adaptive import GainModel, global_curve, sequential_curve
from ttc.backends.mock import MockBackend
from ttc.dataset import load_gsm8k
from ttc.sampling import build_pool

splits = load_gsm8k("data", n_train=60, n_test=60)
train_be = MockBackend(splits["train"], seed=0)
test_be = MockBackend(splits["test"], seed=0)
train_pools = build_pool(train_be, splits["train"], n=32, seed=0, cache_dir=None, progress=False)
test_pools = build_pool(test_be, splits["test"], n=32, seed=0, cache_dir=None, progress=False)

gain = GainModel(probe_n=4).fit(train_pools, full_n=32, replicates=8, seed=0)
print("gain buckets:", [round(g, 3) for g in gain.gains])

print("SequentialVoting:")
for pt in sequential_curve(test_pools, [0.5, 0.7, 0.9, 1.0], min_n=4, max_n=32, replicates=8, seed=0):
    print(f"  {pt['strategy']:<20} acc={pt['accuracy']:.3f} tok={pt['mean_tokens']:6.0f} meanN={pt['mean_n']:.1f}")

print("GlobalAllocator:")
per_sample = sum(s.tokens for p in test_pools for s in p.samples) / sum(len(p.samples) for p in test_pools)
budgets = [m * per_sample for m in (4, 8, 16, 24)]
for pt in global_curve(test_pools, budgets, gain, max_n=32, replicates=8, seed=0):
    print(f"  {pt['strategy']:<24} acc={pt['accuracy']:.3f} tok={pt['mean_tokens']:6.0f} meanN={pt['mean_n']:.1f}")
```

```text
gain buckets: [0.0, -0.068, -0.011, 0.008, 0.026]
SequentialVoting:
  adaptive_sc[t0.50]   acc=0.383 tok=   322 meanN=5.2
  adaptive_sc[t0.70]   acc=0.458 tok=  1026 meanN=21.5
  adaptive_sc[t0.90]   acc=0.477 tok=  1422 meanN=30.6
  adaptive_sc[t1.00]   acc=0.477 tok=  1424 meanN=30.7
GlobalAllocator:
  adaptive_global[b555]    acc=0.360 tok=   440 meanN=8.0
  adaptive_global[b1110]   acc=0.373 tok=   623 meanN=12.2
  adaptive_global[b2220]   acc=0.373 tok=   653 meanN=12.9
  adaptive_global[b3330]   acc=0.373 tok=   653 meanN=12.9
```

`SequentialVoting` at `threshold=0.70` reaches 0.458 in 1,026 tokens (`meanN=21.5`),
close to the full $N=32$ accuracy (0.477 at 1,424 tokens) while saving ~28% of
tokens. On the real Qwen2.5-0.5B pools (200 train, 250 test), `GainModel` finds
strong positive gain in the contested middle (`+0.000, +0.316, +0.110, +0.010,
+0.000`) and `GlobalAllocator` cuts token spend by 55% at matched accuracy.

---

## 2. Run beam search and DVTS, and inspect the token bill

`BeamSearch` takes any `LLMBackend` and any `score_fn` returning
`(scores, tokens)`. Passing `n_subtrees=2` splits the width-4 beam into two
independent subtrees (DVTS) that never prune each other:

```python
from ttc.strategies.beam import BeamSearch
from ttc.verifiers.mock import MockPRM

for n_sub in (1, 2):
    be = MockBackend(splits["test"][:30], seed=0)
    prm = MockPRM(be, noise=0.35, seed=0, ledger=be.ledger)
    bs = BeamSearch(be, prm.score_partials, width=4, expand=4, max_depth=6, n_subtrees=n_sub)
    outs = bs.solve(splits["test"][:30])
    acc = sum(o.correct for o in outs) / len(outs)
    gen = sum(o.gen_tokens for o in outs) / len(outs)
    gen_naive = sum(o.gen_tokens_naive for o in outs) / len(outs)
    ver = sum(o.verifier_tokens for o in outs) / len(outs)
    print(f"  {bs.name:<18} acc={acc:.3f} gen={gen:.0f} (naive={gen_naive:.0f}) ver={ver:.0f} total={gen+ver:.0f}")
```

```text
  beam[w4xe4]        acc=0.667 gen=303 (naive=690) ver=880 total=1183
  dvts[w4xe4x2]      acc=0.900 gen=477 (naive=1380) ver=1760 total=2237
```

Look at the three cost columns:

- **`gen` vs. `naive`**: prefix caching saves over half the generation tokens
  here (303 vs. 690), and ~86% on real Qwen2.5-0.5B.
- **`ver`**: verifier tokens dominate the total bill (880 of 1,183 on mock;
  18,097 of 21,139 on real Qwen2.5-0.5B) because every expanded child is scored
  before pruning.
- **DVTS (`n_subtrees=2`)**: splitting into independent subtrees prevents early
  collapse onto one prefix, lifting mock accuracy from 0.667 to 0.900 at
  roughly 2× the token cost.
