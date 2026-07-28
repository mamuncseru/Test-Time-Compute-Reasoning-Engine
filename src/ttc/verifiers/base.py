"""The verifier interface: scoring candidate solutions without seeing the answer.

A verifier annotates samples in place with a score and with what that score
cost, so a later curve at N=k can charge exactly k verifications. Verifiers must
never look at `pool.gold` — an oracle verifier is available for analysis, but it
is clearly named and excluded from reported strategies.

Cost is the reason this is an interface rather than a function. A prompted judge
spends more tokens than the policy it is judging; a logprob score spends none.
Those are different methods with different curves, and the only way to see that
is to make every verifier declare its spend to the same ledger.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

from ..ledger import TokenLedger
from ..sampling import ProblemPool


class Verifier(ABC):
    name: str = "base"

    def __init__(self, ledger: TokenLedger | None = None):
        self.ledger = ledger if ledger is not None else TokenLedger()

    @abstractmethod
    def score_pool(self, pool: ProblemPool) -> None:
        """Annotate every sample with `scores[self.name]` and `score_tokens[self.name]`."""

    def score_pools(self, pools: Sequence[ProblemPool], progress: bool = False) -> None:
        for i, pool in enumerate(pools):
            self.score_pool(pool)
            if progress and (i + 1) % 25 == 0:
                print(f"[verify:{self.name}] {i + 1}/{len(pools)}", flush=True)


class OracleVerifier(Verifier):
    """Perfect ranking, for measuring the ceiling. Never a reported strategy.

    Its purpose is to separate two failure modes that look identical in an
    accuracy number: the model never sampled a correct solution, versus it did
    and the verifier failed to find it. Best-of-N under this verifier equals
    coverage, so the gap to a real verifier prices the verifier's weakness.
    """

    name = "oracle"

    def score_pool(self, pool: ProblemPool) -> None:
        for s in pool.samples:
            s.scores[self.name] = 1.0 if s.answer == pool.gold else 0.0
            s.score_tokens[self.name] = 0
