# Adding a Strategy or Verifier

The engine is split into two small extension points: `Aggregator` (how a pool
of $N$ samples becomes one answer) and `Verifier` (how samples get scored and
charged). Both work identically on `MockBackend` and `HFBackend`.

---

## Adding an aggregation strategy

Subclass `Aggregator` in `src/ttc/strategies/aggregate.py`:

```python
from collections import defaultdict
from typing import Sequence

from ttc.sampling import Sample
from ttc.strategies.aggregate import Aggregator, Decision


class TopKMajorityVote(Aggregator):
    """Filter to the top-k samples by a verifier, then majority-vote."""

    def __init__(self, verifier: str = "logprob", k: int = 4):
        self.verifier = verifier
        self.k = k
        self.name = f"topk_vote[{verifier},k={k}]"

    def aggregate(self, samples: Sequence[Sample]) -> Decision:
        scored = [s for s in samples if s.answer is not None and self.verifier in s.scores]
        if not scored:
            return Decision(None, {"reason": "no scored answers"})
        top = sorted(scored, key=lambda s: s.scores[self.verifier], reverse=True)[: self.k]
        counts: dict[str, int] = defaultdict(int)
        for s in top:
            counts[s.answer] += 1
        best = max(counts, key=lambda a: counts[a])
        return Decision(best, {"votes": counts[best], "k": len(top)})
```

Two rules to follow so accounting stays honest:

1. **Set `self.verifier` to the score key you read** (or `None` if you do not
   use a verifier). `Aggregator.cost` automatically adds
   `verifier_weight * sum(s.score_tokens[self.verifier])` for every sample in
   the subset. You do not need to override `cost`.
2. **Never drop abstentions from the cost.** Ignore `s.answer is None` when
   voting, as above, while letting `Aggregator.cost` charge for every sample in
   `samples`.

Pass your aggregator straight to `ttc.analysis.curve`:

```python
from ttc.analysis import curve

points = curve(pools, TopKMajorityVote("logprob", k=4), [1, 4, 8, 16, 32])
```

To expose it by name, add an entry to `build()` in
`src/ttc/strategies/aggregate.py` or append it in `build_curves()` in
`src/ttc/bench.py`.

---

## Adding a verifier

Subclass `Verifier` in `src/ttc/verifiers/`:

```python
from ttc.ledger import VERIFIER
from ttc.sampling import ProblemPool
from ttc.verifiers.base import Verifier


class StepCountVerifier(Verifier):
    """Toy heuristic: prefer chains that contain explicit 'Step ' markers."""

    name = "step_count"

    def score_pool(self, pool: ProblemPool) -> None:
        for s in pool.samples:
            s.scores[self.name] = float(s.text.count("Step "))
            # Free heuristic: zero extra tokens processed.
            s.score_tokens[self.name] = 0
```

If your verifier runs a model (for example a reward model or a prompted judge):

1. **Charge `self.ledger`** with `stage=VERIFIER` (or `JUDGE`) for every token
   processed.
2. **Record `s.score_tokens[self.name]` per sample** so subsetting the pool to
   $N = k$ charges $k$ verifications rather than the whole pool.
3. **Never read `pool.gold`.** Only `OracleVerifier` is allowed to read gold
   answers, and it is excluded from reported curves.

To use a verifier with `BeamSearch`, provide a callable with the signature
`score_fn(pairs: Sequence[tuple[str, str]]) -> tuple[list[float], int]`
returning `(scores, total_tokens_spent)`, matching
`PRMVerifier.score_partials` and `MockPRM.score_partials`.

---

## Testing your addition

Before running on a GPU, verify three things on the mock backend:

1. `verifier_auc(pools, verifier.name)` is finite and in the expected range.
2. `Aggregator.cost(subset)` increases when `score_tokens[verifier]` is
   non-zero.
3. If your strategy takes a hyperparameter (like `k` or a softmax temperature),
   tune it on the `train` split — never on `test`.
