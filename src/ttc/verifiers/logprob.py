"""Self-certainty verifiers: rank solutions by the model's own confidence.

These cost **zero** extra tokens, because a serving stack returns logprobs
alongside the tokens it already sampled. That makes them the baseline every
paid verifier has to beat: a 7B PRM that improves on this by two points while
tripling the token bill is not obviously worth running, and the curve is what
settles it.

Two variants, because length interacts with confidence in opposite directions:

- `mean` — average per-token logprob. Length-neutral, and the sane default.
- `sum` — total sequence logprob. Strongly prefers *short* solutions, since
  every additional token subtracts. Included precisely because it is a trap:
  on a task where correct solutions are longer than wrong ones, it ranks
  backwards. Measuring both keeps that visible instead of assumed.
"""

from __future__ import annotations

from ..sampling import ProblemPool
from .base import Verifier


class LogprobVerifier(Verifier):
    """Rank by the policy's own token logprobs. Free."""

    def __init__(self, mode: str = "mean", ledger=None):
        super().__init__(ledger)
        if mode not in {"mean", "sum"}:
            raise ValueError(f"mode must be 'mean' or 'sum', got {mode!r}")
        self.mode = mode
        self.name = "logprob" if mode == "mean" else f"logprob_{mode}"

    def score_pool(self, pool: ProblemPool) -> None:
        for s in pool.samples:
            score = s.mean_logprob if self.mode == "mean" else s.mean_logprob * s.completion_tokens
            s.scores[self.name] = float(score)
            # Free by construction: logprobs accompany the sampled tokens.
            s.score_tokens[self.name] = 0


class LengthPenalizedVerifier(Verifier):
    """Confidence with an explicit length term, to show the axis is real.

    `alpha > 0` rewards longer solutions. Small models on GSM8K often truncate
    or stop reasoning early, so a mild preference for longer chains can act as a
    crude completeness check. Also free.
    """

    name = "logprob_len"

    def __init__(self, alpha: float = 0.001, ledger=None):
        super().__init__(ledger)
        self.alpha = alpha

    def score_pool(self, pool: ProblemPool) -> None:
        for s in pool.samples:
            penalty = -1.0 if s.truncated else 0.0  # a cut-off solution is not a solution
            s.scores[self.name] = float(
                s.mean_logprob + self.alpha * s.completion_tokens + penalty
            )
            s.score_tokens[self.name] = 0
