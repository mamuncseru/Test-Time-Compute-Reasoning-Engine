"""Aggregation rules: how N sampled solutions become one answer.

Three of the four benchmarked strategies live here, because they differ only in
this function. Holding generation fixed and varying only aggregation is what
makes their comparison clean — any accuracy gap is the rule, not the draws.

The rules, in increasing order of what they need:

- `FirstSample` — take one sample. The single-shot baseline.
- `MajorityVote` — self-consistency. Needs nothing but the answers.
- `BestOfN` — take the single sample a verifier ranks highest. Needs a verifier,
  and is fragile in a specific way: it stakes everything on one sample, so one
  confidently-wrong candidate beats fifty right ones.
- `WeightedVote` — sum verifier scores within each answer cluster. Combines both
  signals, and is the rule that usually wins, because agreement and quality are
  partly independent pieces of evidence.

A note on ties. `MajorityVote` breaks them by earliest occurrence rather than by
confidence, deliberately: borrowing the verifier's signal to break ties would
make "self-consistency" quietly verifier-dependent and its comparison against
`BestOfN` meaningless.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence

from ..sampling import Sample


@dataclass(frozen=True)
class Decision:
    """An aggregator's output: the answer, plus why it chose it."""

    prediction: str | None
    meta: dict


class Aggregator(ABC):
    name: str = "base"
    #: Which verifier score this rule consumes, if any. Drives token charging.
    verifier: str | None = None

    @abstractmethod
    def aggregate(self, samples: Sequence[Sample]) -> Decision: ...

    def cost(
        self,
        samples: Sequence[Sample],
        verifier_weight: float = 1.0,
        share_prefix: bool = True,
    ) -> float:
        """Tokens chargeable for deciding from these samples.

        `verifier_weight` prices a verifier token relative to a policy token.
        At 1.0 this counts raw tokens. Set to the parameter ratio (~15.4 for a
        7.6B PRM judging a 0.49B policy) it counts FLOPs-equivalents instead,
        which decides whether a big verifier is worth running at all.

        `share_prefix` decides whether N samples of one prompt pay for that
        prompt once or N times. Once is the default, because every serving stack
        that exposes an `n` parameter computes the prompt's KV cache a single
        time and shares it across the samples. Charging it N times measures how
        the requests happened to be packaged rather than anything about the
        strategy — and it penalises tree search enormously, since beam search
        re-sends a growing prefix on every expansion. Both figures are reported;
        this one is what a competent implementation actually pays.
        """
        if share_prefix and samples:
            # Every sample in a pool continues the same prompt, so one copy.
            generation = samples[0].prompt_tokens + sum(s.completion_tokens for s in samples)
        else:
            generation = sum(s.tokens for s in samples)
        if not self.verifier:
            return float(generation)
        verification = sum(s.score_tokens.get(self.verifier, 0) for s in samples)
        return float(generation + verifier_weight * verification)


class FirstSample(Aggregator):
    """The single-shot baseline: one sample, no aggregation, no verifier."""

    name = "single_shot"

    def aggregate(self, samples: Sequence[Sample]) -> Decision:
        if not samples:
            return Decision(None, {"reason": "no samples"})
        s = samples[0]
        return Decision(s.answer, {"truncated": s.truncated})


class MajorityVote(Aggregator):
    """Self-consistency: the most common answer wins.

    Abstentions (samples with no extractable answer) are dropped from the vote
    but still charged, since generating them cost real tokens. Counting them as
    a vote for `None` would let a pile of degenerate outputs win.
    """

    name = "self_consistency"

    def aggregate(self, samples: Sequence[Sample]) -> Decision:
        counts: dict[str, int] = defaultdict(int)
        first_seen: dict[str, int] = {}
        for i, s in enumerate(samples):
            if s.answer is None:
                continue
            counts[s.answer] += 1
            first_seen.setdefault(s.answer, i)
        if not counts:
            return Decision(None, {"reason": "no parseable answers", "n_voted": 0})
        # Most votes; ties to whichever answer appeared first.
        best = max(counts, key=lambda a: (counts[a], -first_seen[a]))
        n_voted = sum(counts.values())
        return Decision(
            best,
            {
                "votes": counts[best],
                "n_voted": n_voted,
                "n_clusters": len(counts),
                # Vote share doubles as a free confidence signal; Phase 6 uses it
                # as the difficulty estimate.
                "agreement": counts[best] / n_voted,
            },
        )


class BestOfN(Aggregator):
    """Rank every sample with a verifier and answer with the top one."""

    name = "best_of_n"

    def __init__(self, verifier: str = "logprob"):
        self.verifier = verifier
        self.name = f"best_of_n[{verifier}]"

    def aggregate(self, samples: Sequence[Sample]) -> Decision:
        scored = [s for s in samples if self.verifier in s.scores]
        if not scored:
            return Decision(None, {"reason": f"no {self.verifier} scores"})
        best = max(scored, key=lambda s: s.scores[self.verifier])
        return Decision(
            best.answer,
            {
                "score": best.scores[self.verifier],
                "n_scored": len(scored),
                "margin": best.scores[self.verifier]
                - max((s.scores[self.verifier] for s in scored if s is not best), default=float("nan")),
            },
        )


class WeightedVote(Aggregator):
    """Sum verifier scores within each answer cluster; highest total wins.

    Usually the strongest of the three. Agreement and verifier score are partly
    independent evidence, so combining them beats either alone: a cluster of
    three mediocre-scoring samples can rightly outrank one confident outlier.

    Scores are softmax-normalised across the candidate set so the rule is
    invariant to a verifier's scale and offset. Without that, a verifier
    emitting raw logprobs (all negative) and one emitting probabilities in [0,1]
    would behave completely differently under the same code.
    """

    name = "weighted_vote"

    def __init__(self, verifier: str = "logprob", temperature: float = 1.0):
        self.verifier = verifier
        self.temperature = temperature
        self.name = f"weighted_vote[{verifier}]"

    def aggregate(self, samples: Sequence[Sample]) -> Decision:
        scored = [s for s in samples if s.answer is not None and self.verifier in s.scores]
        if not scored:
            return Decision(None, {"reason": f"no scored answers"})
        raw = [s.scores[self.verifier] / max(self.temperature, 1e-6) for s in scored]
        hi = max(raw)
        weights = [math.exp(r - hi) for r in raw]  # softmax, shift-stabilised
        total = sum(weights) or 1.0

        mass: dict[str, float] = defaultdict(float)
        first_seen: dict[str, int] = {}
        for i, (s, w) in enumerate(zip(scored, weights)):
            mass[s.answer] += w / total
            first_seen.setdefault(s.answer, i)
        best = max(mass, key=lambda a: (mass[a], -first_seen[a]))
        return Decision(
            best,
            {"mass": mass[best], "n_clusters": len(mass), "n_scored": len(scored)},
        )


def build(name: str, verifier: str = "logprob") -> Aggregator:
    """Construct an aggregator by name, for config-driven runs."""
    table = {
        "single_shot": lambda: FirstSample(),
        "self_consistency": lambda: MajorityVote(),
        "best_of_n": lambda: BestOfN(verifier),
        "weighted_vote": lambda: WeightedVote(verifier),
    }
    if name not in table:
        raise ValueError(f"unknown aggregator {name!r}; have {sorted(table)}")
    return table[name]()
