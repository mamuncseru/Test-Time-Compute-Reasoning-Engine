"""The single source of truth for compute spent.

Every strategy in this project shares one ledger and no strategy accounts for
its own cost. That inversion is deliberate: the x-axis of every curve we report
is "tokens spent", so if a strategy could self-report it could also flatter
itself. Instead the backend charges the ledger as a side effect of doing work,
and the strategy never touches it.

What counts as spent is defined in ROADMAP.md's accounting contract. In short:
prompt tokens count, verifier tokens count, and work that gets thrown away —
pruned beam branches, samples a difficulty probe drew before deciding to stop —
counts too.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

# Stages are tracked separately so a curve can be broken down by where the
# compute actually went. `probe` is the adaptive controller's difficulty
# estimate; it is real spend and is never excluded from the total.
POLICY = "policy"
VERIFIER = "verifier"
PROBE = "probe"
JUDGE = "judge"


@dataclass(frozen=True)
class Charge:
    stage: str
    prompt_tokens: int
    completion_tokens: int
    calls: int

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class TokenLedger:
    """Append-only record of compute spent, breakable down by stage."""

    charges: list[Charge] = field(default_factory=list)

    def charge(
        self, stage: str, prompt_tokens: int, completion_tokens: int, calls: int = 1
    ) -> None:
        if prompt_tokens < 0 or completion_tokens < 0:
            raise ValueError(f"negative token charge: {prompt_tokens}/{completion_tokens}")
        self.charges.append(Charge(stage, prompt_tokens, completion_tokens, calls))

    # --- totals -----------------------------------------------------------
    @property
    def prompt_tokens(self) -> int:
        return sum(c.prompt_tokens for c in self.charges)

    @property
    def completion_tokens(self) -> int:
        return sum(c.completion_tokens for c in self.charges)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def calls(self) -> int:
        return sum(c.calls for c in self.charges)

    def weighted(self, prompt_weight: float = 1.0, completion_weight: float = 1.0) -> float:
        """Cost under a pricing model where prompt and completion tokens differ.

        Reported alongside the raw total because the two are not interchangeable:
        prompt tokens are processed in one parallel pass, completion tokens are
        serial. A strategy that looks cheap on raw totals can look expensive here.
        """
        return prompt_weight * self.prompt_tokens + completion_weight * self.completion_tokens

    def by_stage(self) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = defaultdict(
            lambda: {"prompt_tokens": 0, "completion_tokens": 0, "total": 0, "calls": 0}
        )
        for c in self.charges:
            s = out[c.stage]
            s["prompt_tokens"] += c.prompt_tokens
            s["completion_tokens"] += c.completion_tokens
            s["total"] += c.total
            s["calls"] += c.calls
        return dict(out)

    def snapshot(self) -> "TokenLedger":
        """A detached copy, for measuring the cost of one problem inside a run."""
        return TokenLedger(charges=list(self.charges))

    def since(self, mark: int) -> "TokenLedger":
        """The sub-ledger of charges recorded after `mark` (a prior len())."""
        return TokenLedger(charges=self.charges[mark:])

    def __len__(self) -> int:
        return len(self.charges)

    def to_dict(self) -> dict:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "calls": self.calls,
            "by_stage": self.by_stage(),
        }
