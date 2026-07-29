"""Turning sample pools into accuracy-vs-tokens curves, with error bars.

Two ideas do the work here.

**Resampling instead of regenerating.** To estimate a strategy at N=8 we draw
many random 8-subsets from the pool of 64 and average. One generation pass then
yields every point on the curve, and each point is an average over subsets
rather than one lucky draw, which cuts variance sharply.

**Shared subsets across strategies.** The subsets at a given (problem, N,
replicate) are seeded by content, so every aggregator sees *identical* draws.
Comparisons are therefore paired: the bootstrap below resamples problems and
takes per-problem differences, so sampling luck cancels instead of adding noise
to the gap between two strategies.

`coverage` is reported alongside, and is the most diagnostic number in the file:
the fraction of problems where *any* of the N samples is right. It is the
ceiling every selection rule is chasing, and the gap between a strategy and
coverage is exactly what a better verifier could still win.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from statistics import mean
from typing import Sequence

from .sampling import ProblemPool
from .strategies.aggregate import Aggregator


def _subset_rng(seed: int, problem_id: str, n: int, replicate: int) -> random.Random:
    key = f"{seed}|{problem_id}|{n}|{replicate}".encode()
    return random.Random(int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big"))


@dataclass
class CurvePoint:
    strategy: str
    n: int
    accuracy: float
    mean_tokens: float
    coverage: float
    #: Same spend priced in policy-token-equivalents, so a 7.6B verifier's
    #: tokens are not counted as if they came from a 0.49B model.
    mean_compute: float = 0.0
    #: Cost if the shared prompt were re-processed for every sample, i.e. what
    #: an API without prompt caching bills. Reported alongside, never instead.
    mean_tokens_naive: float = 0.0
    #: Per-problem mean correctness over replicates, in pool order. The unit of
    #: resampling for the paired bootstrap.
    per_problem: list[float] = field(default_factory=list)
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "strategy": self.strategy,
            "n": self.n,
            "accuracy": self.accuracy,
            "mean_tokens": self.mean_tokens,
            "mean_tokens_naive": self.mean_tokens_naive,
            "mean_compute": self.mean_compute,
            "coverage": self.coverage,
            **self.extra,
        }


def coverage_at_n(pools: Sequence[ProblemPool], n: int, seed: int, replicates: int) -> float:
    """P(at least one of N samples is correct) — the ceiling for any selection rule."""
    hits = []
    for pool in pools:
        k = min(n, len(pool.samples))
        per = []
        for r in range(replicates):
            subset = _subset_rng(seed, pool.problem_id, n, r).sample(pool.samples, k)
            per.append(float(any(s.answer == pool.gold for s in subset)))
        hits.append(mean(per))
    return mean(hits) if hits else 0.0


def curve(
    pools: Sequence[ProblemPool],
    aggregator: Aggregator,
    budgets: Sequence[int],
    *,
    replicates: int = 16,
    seed: int = 0,
    verifier_weight: float = 1.0,
) -> list[CurvePoint]:
    """Evaluate one aggregator across a range of sample budgets.

    `verifier_weight` prices verifier tokens against policy tokens; see
    `Aggregator.cost`. Raw and weighted costs are both carried on the result.
    """
    points: list[CurvePoint] = []
    for n in budgets:
        per_problem: list[float] = []
        per_problem_tokens: list[float] = []
        per_problem_compute: list[float] = []
        per_problem_naive: list[float] = []
        # A single sample is deterministic given the pool, so replicating it
        # only burns time; N >= 2 genuinely varies with the subset drawn.
        reps = 1 if n <= 1 else replicates
        for pool in pools:
            k = min(n, len(pool.samples))
            correct, tokens, compute, naive = [], [], [], []
            for r in range(reps):
                subset = _subset_rng(seed, pool.problem_id, n, r).sample(pool.samples, k)
                decision = aggregator.aggregate(subset)
                correct.append(float(decision.prediction == pool.gold))
                tokens.append(aggregator.cost(subset))
                compute.append(aggregator.cost(subset, verifier_weight))
                naive.append(aggregator.cost(subset, 1.0, share_prefix=False))
            per_problem.append(mean(correct))
            per_problem_tokens.append(mean(tokens))
            per_problem_compute.append(mean(compute))
            per_problem_naive.append(mean(naive))
        points.append(
            CurvePoint(
                strategy=aggregator.name,
                n=n,
                accuracy=mean(per_problem) if per_problem else 0.0,
                mean_tokens=mean(per_problem_tokens) if per_problem_tokens else 0.0,
                mean_compute=mean(per_problem_compute) if per_problem_compute else 0.0,
                mean_tokens_naive=mean(per_problem_naive) if per_problem_naive else 0.0,
                coverage=coverage_at_n(pools, n, seed, reps),
                per_problem=per_problem,
            )
        )
    return points


# --- uncertainty -------------------------------------------------------------


def bootstrap_ci(
    values: Sequence[float], *, n_boot: int = 10000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap CI for a mean, resampling problems."""
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    k = len(values)
    means = sorted(mean(rng.choices(values, k=k)) for _ in range(n_boot))
    lo = means[int((alpha / 2) * n_boot)]
    hi = means[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return (lo, hi)


def paired_bootstrap(
    a: Sequence[float], b: Sequence[float], *, n_boot: int = 10000, seed: int = 0
) -> dict:
    """Test whether strategy `a` beats `b`, pairing on problems.

    Pairing matters more here than usual: both strategies were evaluated on the
    same problems *and* the same sampled subsets, so per-problem differences
    remove essentially all the shared variance. An unpaired test on these
    numbers would be needlessly wide and could easily call a real gap a tie.

    `p` is two-sided, computed by recentering the differences under the null.
    """
    if len(a) != len(b):
        raise ValueError(f"paired comparison needs equal lengths, got {len(a)} and {len(b)}")
    if not a:
        return {"delta": 0.0, "ci": (0.0, 0.0), "p": 1.0, "n": 0}
    diffs = [x - y for x, y in zip(a, b)]
    observed = mean(diffs)
    rng = random.Random(seed)
    k = len(diffs)
    boot = [mean(rng.choices(diffs, k=k)) for _ in range(n_boot)]
    ordered = sorted(boot)
    ci = (ordered[int(0.025 * n_boot)], ordered[min(n_boot - 1, int(0.975 * n_boot))])
    centered = [d - observed for d in boot]
    extreme = sum(abs(c) >= abs(observed) for c in centered)
    return {
        "delta": observed,
        "ci": ci,
        "p": max(extreme / n_boot, 1.0 / n_boot),
        "n": k,
    }


def roc_auc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """P(a correct solution outranks an incorrect one), ties counted as half.

    The one number that says how good a verifier is, and the one that makes a
    search result interpretable: best-of-N with an AUC-0.55 verifier and
    best-of-N with an AUC-0.90 verifier are different methods wearing the same
    name. Computed by rank sum (Mann-Whitney U) so it is exact rather than
    trapezoid-approximated.
    """
    pairs = sorted(zip(scores, labels))
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")  # undefined, and must not be silently reported as 0.5

    # Average ranks within tied score groups, or ties would bias the sum.
    ranks = [0.0] * len(pairs)
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = avg
        i = j + 1

    rank_sum_pos = sum(r for r, (_, lab) in zip(ranks, pairs) if lab)
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def verifier_auc(pools: Sequence[ProblemPool], verifier: str) -> float:
    """AUC of a verifier over every sample in every pool."""
    scores, labels = [], []
    for pool in pools:
        for s in pool.samples:
            if verifier in s.scores:
                scores.append(s.scores[verifier])
                labels.append(int(s.answer == pool.gold))
    return roc_auc(scores, labels)


def pareto_frontier(points: Sequence[CurvePoint]) -> list[CurvePoint]:
    """The points no other point beats on both accuracy and cost.

    This is the honest way to rank strategies: a strategy is only better if it
    is more accurate *and* not more expensive. Everything off the frontier is
    dominated and should not be recommended at any budget.
    """
    ordered = sorted(points, key=lambda p: (p.mean_tokens, -p.accuracy))
    frontier: list[CurvePoint] = []
    best_acc = float("-inf")
    for p in ordered:
        if p.accuracy > best_acc:
            frontier.append(p)
            best_acc = p.accuracy
    return frontier


def tokens_to_reach(points: Sequence[CurvePoint], target: float) -> float | None:
    """Cheapest measured point that reaches `target` accuracy, else None.

    Used to price one strategy against another in the units that matter: how
    many tokens must strategy X spend to match what strategy Y gets for free.
    """
    hits = [p.mean_tokens for p in points if p.accuracy >= target]
    return min(hits) if hits else None
