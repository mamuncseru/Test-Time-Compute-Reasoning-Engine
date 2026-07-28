"""Adaptive compute: spend tokens where they change the answer.

Every strategy so far gives each problem the same budget, which is obviously
wasteful — a problem the model solves identically 32 times running did not need
32 samples, and the tokens saved there could rescue a problem that is genuinely
contested. This module reallocates them.

The hard constraint is that **difficulty must be estimated without the label**.
Anything else is not a method, it is a leak. The signal used here is *sample
agreement*: draw a few samples, look at how much they agree on an answer. That
is free (the samples are needed anyway) and it turns out to be a good proxy for
whether more sampling will change anything.

Two controllers, answering two different questions:

- `SequentialVoting` — "should I stop *this* problem?" Draw in rounds, stop when
  the vote is decisive enough. Per-problem, greedy, no global view.
- `GlobalAllocator` — "given a fixed budget for the whole set, who gets it?"
  Probe every problem cheaply, then hand the remaining tokens to the problems
  where an extra sample is most likely to flip the answer to a correct one.

The second needs a model of marginal gain, and that model is **fit on train** —
never on the split being reported. A crucial subtlety it captures: gain is *not*
monotone in difficulty. A problem the model always gets wrong is as hopeless as
an easy one is safe; both are bad investments. The money is in the middle, where
the vote is close.

Both controllers are evaluated by replaying an existing sample pool in random
order, so they cost no extra generation and see the same draws as every other
strategy.
"""

from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from dataclasses import dataclass, field
from statistics import mean
from typing import Sequence

from .sampling import ProblemPool, Sample
from .strategies.aggregate import Aggregator, MajorityVote


def _rng(seed: int, *parts: object) -> random.Random:
    key = "|".join(str(p) for p in parts).encode()
    return random.Random(int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big"))


def agreement(samples: Sequence[Sample]) -> tuple[str | None, float, int]:
    """Modal answer, its vote share, and how many samples voted.

    Vote share is the label-free difficulty signal the whole module runs on.
    """
    counts: dict[str, int] = defaultdict(int)
    for s in samples:
        if s.answer is not None:
            counts[s.answer] += 1
    if not counts:
        return None, 0.0, 0
    total = sum(counts.values())
    best = max(counts, key=lambda a: counts[a])
    return best, counts[best] / total, total


@dataclass
class AdaptiveResult:
    problem_id: str
    prediction: str | None
    correct: bool
    tokens: float
    n_used: int
    agreement: float


@dataclass
class SequentialVoting:
    """Sample in rounds; stop once the vote is decisive.

    `threshold` is the dial that traces out an accuracy-vs-tokens curve: at 1.0
    it almost never stops early and behaves like fixed-budget self-consistency;
    at 0.5 it stops as soon as any answer leads, which is cheap and sometimes
    wrong. The setting is chosen on validation, never on test.

    `min_n` exists because agreement is meaningless on tiny samples — two
    matching draws is 100% agreement and means very little.
    """

    threshold: float = 0.7
    min_n: int = 4
    max_n: int = 64
    step: int = 4
    aggregator: Aggregator = field(default_factory=MajorityVote)

    @property
    def name(self) -> str:
        return f"adaptive_sc[t{self.threshold:.2f}]"

    def run(self, pool: ProblemPool, seed: int = 0, replicate: int = 0) -> AdaptiveResult:
        order = list(pool.samples)
        _rng(seed, pool.problem_id, replicate, "seq").shuffle(order)
        cap = min(self.max_n, len(order))

        drawn: list[Sample] = []
        n = min(self.min_n, cap)
        while True:
            drawn = order[:n]
            _, share, voted = agreement(drawn)
            if n >= cap or (voted >= self.min_n and share >= self.threshold):
                break
            n = min(n + self.step, cap)

        decision = self.aggregator.aggregate(drawn)
        _, share, _ = agreement(drawn)
        return AdaptiveResult(
            problem_id=pool.problem_id,
            prediction=decision.prediction,
            correct=decision.prediction == pool.gold,
            tokens=self.aggregator.cost(drawn),
            n_used=len(drawn),
            agreement=share,
        )


@dataclass
class GainModel:
    """How much accuracy an extra sample buys, as a function of probe agreement.

    Fit on train by replaying pools: bucket problems by their agreement after
    `probe_n` samples, then measure the accuracy difference between deciding at
    `probe_n` and deciding at the full budget. Buckets where that difference is
    large are where extra compute pays.
    """

    probe_n: int = 4
    n_buckets: int = 5
    gains: list[float] = field(default_factory=list)

    def bucket(self, share: float) -> int:
        return min(self.n_buckets - 1, max(0, int(share * self.n_buckets)))

    def fit(
        self,
        pools: Sequence[ProblemPool],
        *,
        full_n: int = 64,
        aggregator: Aggregator | None = None,
        replicates: int = 8,
        seed: int = 0,
    ) -> "GainModel":
        agg = aggregator or MajorityVote()
        totals = [[] for _ in range(self.n_buckets)]
        for pool in pools:
            for r in range(replicates):
                order = list(pool.samples)
                _rng(seed, pool.problem_id, r, "gain").shuffle(order)
                probe = order[: min(self.probe_n, len(order))]
                _, share, _ = agreement(probe)
                cheap = float(agg.aggregate(probe).prediction == pool.gold)
                rich = float(
                    agg.aggregate(order[: min(full_n, len(order))]).prediction == pool.gold
                )
                totals[self.bucket(share)].append(rich - cheap)
        # An unobserved bucket gets 0 rather than a guess: allocating on an
        # invented number is worse than not allocating.
        self.gains = [mean(v) if v else 0.0 for v in totals]
        return self

    def gain_for(self, share: float) -> float:
        if not self.gains:
            return 1.0
        return self.gains[self.bucket(share)]


@dataclass
class GlobalAllocator:
    """Spend a fixed token budget across a whole problem set.

    Probe every problem, then distribute what remains in proportion to estimated
    marginal gain. Problems whose probe already agrees strongly — and problems
    the model is confidently and consistently wrong about — get nothing extra,
    because in both cases more samples do not move the answer.

    The budget is expressed in mean tokens per problem so it lands on the same
    axis as every fixed-budget strategy, making the comparison direct.
    """

    token_budget_per_problem: float
    gain_model: GainModel
    min_n: int = 4
    max_n: int = 64
    aggregator: Aggregator = field(default_factory=MajorityVote)

    @property
    def name(self) -> str:
        return f"adaptive_global[b{int(self.token_budget_per_problem)}]"

    def run(
        self, pools: Sequence[ProblemPool], seed: int = 0, replicate: int = 0
    ) -> list[AdaptiveResult]:
        orders: dict[str, list[Sample]] = {}
        shares: dict[str, float] = {}
        probe_cost: dict[str, float] = {}
        for pool in pools:
            order = list(pool.samples)
            _rng(seed, pool.problem_id, replicate, "glob").shuffle(order)
            orders[pool.problem_id] = order
            probe = order[: min(self.gain_model.probe_n, len(order))]
            _, share, _ = agreement(probe)
            shares[pool.problem_id] = share
            probe_cost[pool.problem_id] = self.aggregator.cost(probe)

        # What is left after everyone has been probed. The probe is charged in
        # full — a difficulty estimate that pretends to be free is a fiction.
        total = self.token_budget_per_problem * len(pools)
        spent = sum(probe_cost.values())
        remaining = max(0.0, total - spent)

        weights = {pid: max(0.0, self.gain_model.gain_for(s)) for pid, s in shares.items()}
        weight_sum = sum(weights.values())

        results: list[AdaptiveResult] = []
        for pool in pools:
            pid = pool.problem_id
            order = orders[pid]
            n = min(self.gain_model.probe_n, len(order))
            if weight_sum > 0 and weights[pid] > 0:
                extra_tokens = remaining * weights[pid] / weight_sum
                per_sample = probe_cost[pid] / max(1, n)
                n = min(self.max_n, len(order), n + int(extra_tokens / max(per_sample, 1.0)))
            n = max(n, min(self.min_n, len(order)))
            drawn = order[:n]
            decision = self.aggregator.aggregate(drawn)
            _, share, _ = agreement(drawn)
            results.append(
                AdaptiveResult(
                    problem_id=pid,
                    prediction=decision.prediction,
                    correct=decision.prediction == pool.gold,
                    tokens=self.aggregator.cost(drawn),
                    n_used=n,
                    agreement=share,
                )
            )
        return results


def sequential_curve(
    pools: Sequence[ProblemPool],
    thresholds: Sequence[float],
    *,
    aggregator: Aggregator | None = None,
    min_n: int = 4,
    max_n: int = 64,
    step: int = 4,
    replicates: int = 8,
    seed: int = 0,
) -> list[dict]:
    """Trace accuracy vs. tokens by sweeping the stopping threshold."""
    out = []
    for t in thresholds:
        ctrl = SequentialVoting(
            threshold=t, min_n=min_n, max_n=max_n, step=step,
            aggregator=aggregator or MajorityVote(),
        )
        per_problem, tokens, ns = [], [], []
        for pool in pools:
            reps = [ctrl.run(pool, seed=seed, replicate=r) for r in range(replicates)]
            per_problem.append(mean(float(r.correct) for r in reps))
            tokens.append(mean(r.tokens for r in reps))
            ns.append(mean(r.n_used for r in reps))
        out.append({
            "strategy": ctrl.name, "threshold": t,
            "accuracy": mean(per_problem), "mean_tokens": mean(tokens),
            "mean_n": mean(ns), "per_problem": per_problem,
        })
    return out


def global_curve(
    pools: Sequence[ProblemPool],
    budgets: Sequence[float],
    gain_model: GainModel,
    *,
    aggregator: Aggregator | None = None,
    max_n: int = 64,
    replicates: int = 8,
    seed: int = 0,
) -> list[dict]:
    """Trace accuracy vs. tokens by sweeping the global per-problem budget."""
    out = []
    for b in budgets:
        ctrl = GlobalAllocator(
            token_budget_per_problem=b, gain_model=gain_model,
            max_n=max_n, aggregator=aggregator or MajorityVote(),
        )
        acc = [[] for _ in pools]
        tok = [[] for _ in pools]
        ns = [[] for _ in pools]
        for r in range(replicates):
            for i, res in enumerate(ctrl.run(pools, seed=seed, replicate=r)):
                acc[i].append(float(res.correct))
                tok[i].append(res.tokens)
                ns[i].append(res.n_used)
        per_problem = [mean(a) for a in acc]
        out.append({
            "strategy": ctrl.name, "budget": b,
            "accuracy": mean(per_problem), "mean_tokens": mean(mean(t) for t in tok),
            "mean_n": mean(mean(n) for n in ns), "per_problem": per_problem,
        })
    return out
