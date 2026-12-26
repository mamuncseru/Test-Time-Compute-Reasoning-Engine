# 02 · One pool, every strategy

Single-shot, self-consistency, best-of-N and weighted voting differ only in how
they aggregate samples. Generating **one** pool of $N_{\max}$ samples per
problem and resampling $N$-subsets from it gives you two things:

1. One generation pass produces every point on every curve.
2. Content-seeded subsets guarantee that all strategies see identical draws at
   equal $N$, so comparisons are paired.

---

## 1. Build a pool and curve four strategies

Pass `cache_dir=None` so this tutorial does not write to `runs/pools/`.

```python
from ttc.analysis import curve, paired_bootstrap, pareto_frontier
from ttc.backends.mock import MockBackend
from ttc.dataset import load_gsm8k
from ttc.sampling import build_pool
from ttc.strategies.aggregate import BestOfN, FirstSample, MajorityVote, WeightedVote
from ttc.verifiers.logprob import LogprobVerifier

problems = load_gsm8k("data", n_test=60)["test"]
backend = MockBackend(problems, seed=0)
pools = build_pool(backend, problems, n=32, seed=0, cache_dir=None, progress=False)
LogprobVerifier("mean").score_pools(pools)

budgets = [1, 2, 4, 8, 16, 32]
strats = [FirstSample(), MajorityVote(), BestOfN("logprob"), WeightedVote("logprob")]
all_pts = []
by_name = {}
for s in strats:
    b = [1] if s.name == "single_shot" else budgets
    pts = curve(pools, s, b, replicates=16, seed=0)
    all_pts.extend(pts)
    by_name[s.name] = {p.n: p for p in pts}
    for p in pts:
        print(f"{p.strategy:<24} N={p.n:<2} acc={p.accuracy:.3f} tok={p.mean_tokens:6.0f} cov={p.coverage:.3f}")
```

```text
single_shot              N=1  acc=0.300 tok=   139 cov=0.300
self_consistency         N=1  acc=0.300 tok=   139 cov=0.300
self_consistency         N=2  acc=0.332 tok=   182 cov=0.521
self_consistency         N=4  acc=0.388 tok=   269 cov=0.740
self_consistency         N=8  acc=0.431 tok=   442 cov=0.893
self_consistency         N=16 acc=0.465 tok=   789 cov=0.960
self_consistency         N=32 acc=0.474 tok=  1482 cov=0.983
best_of_n[logprob]       N=1  acc=0.300 tok=   139 cov=0.300
best_of_n[logprob]       N=2  acc=0.395 tok=   182 cov=0.521
best_of_n[logprob]       N=4  acc=0.484 tok=   269 cov=0.740
best_of_n[logprob]       N=8  acc=0.546 tok=   442 cov=0.893
best_of_n[logprob]       N=16 acc=0.593 tok=   789 cov=0.960
best_of_n[logprob]       N=32 acc=0.641 tok=  1482 cov=0.983
weighted_vote[logprob]   N=1  acc=0.300 tok=   139 cov=0.300
weighted_vote[logprob]   N=2  acc=0.395 tok=   182 cov=0.521
weighted_vote[logprob]   N=4  acc=0.427 tok=   269 cov=0.740
weighted_vote[logprob]   N=8  acc=0.490 tok=   442 cov=0.893
weighted_vote[logprob]   N=16 acc=0.518 tok=   789 cov=0.960
weighted_vote[logprob]   N=32 acc=0.533 tok=  1482 cov=0.983
```

Notice `cov` (coverage): at $N=32$, a correct answer is in the pool for
98.3% of problems, while `self_consistency` recovers only 47.4% because the
mock models **attractor errors** (wrong answers that agree with each other).

---

## 2. Paired bootstrap and Pareto frontier

Because every strategy was evaluated on identical subsets, `paired_bootstrap`
resamples per-problem differences, and `pareto_frontier` extracts the
non-dominated points:

```python
cmp = paired_bootstrap(
    by_name["best_of_n[logprob]"][32].per_problem,
    by_name["self_consistency"][32].per_problem,
    seed=0,
)
print(
    f"best_of_n - self_consistency @32: "
    f"delta={cmp['delta']:+.3f} CI=[{cmp['ci'][0]:+.3f}, {cmp['ci'][1]:+.3f}] p={cmp['p']:.4f}"
)

print("Pareto frontier:")
for p in pareto_frontier(all_pts):
    print(f"  {p.strategy:<24} N={p.n:<2} acc={p.accuracy:.3f} tok={p.mean_tokens:.0f}")
```

```text
best_of_n - self_consistency @32: delta=+0.167 CI=[+0.056, +0.280] p=0.0036
Pareto frontier:
  single_shot              N=1  acc=0.300 tok=139
  best_of_n[logprob]       N=2  acc=0.395 tok=182
  best_of_n[logprob]       N=4  acc=0.484 tok=269
  best_of_n[logprob]       N=8  acc=0.546 tok=442
  best_of_n[logprob]       N=16 acc=0.593 tok=789
  best_of_n[logprob]       N=32 acc=0.641 tok=1482
```

Notice why `WeightedVote("logprob")` sat below `BestOfN("logprob")` here: we
left its softmax temperature at the default `1.0`. [Tutorial 03](verifier-quality.md)
explores verifier AUC and vote temperature.
