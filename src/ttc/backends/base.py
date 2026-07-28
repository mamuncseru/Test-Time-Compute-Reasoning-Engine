"""The backend interface every strategy generates through.

One interface, three implementations (`hf`, `mock`, `anthropic`). Strategies are
written against this and never import a concrete backend, which is what lets the
whole engine be tested on a laptop and then run unchanged on an A40.

Two design choices carry weight:

*Requests carry their own `n`.* Beam search expands different beams by different
amounts, and best-of-N wants many samples of one prompt. Taking a list of
`(prompt, n)` pairs lets a strategy hand the backend *all* the work it needs in
one call, so the backend can pack it into whichever batches the hardware likes.
A `generate(prompts, n)` signature would force beam search into one call per
beam and waste most of the GPU.

*The backend charges the ledger, not the caller.* Token spend is the x-axis of
every result in this project, so it is measured at the only place that knows the
true count — the tokenizer — rather than estimated by the code being measured.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Sequence

from ..ledger import POLICY, TokenLedger


@dataclass(frozen=True)
class GenRequest:
    """Ask for `n` samples of one prompt."""

    prompt: str
    n: int = 1

    def __post_init__(self) -> None:
        if self.n < 1:
            raise ValueError(f"n must be >= 1, got {self.n}")


@dataclass(frozen=True)
class Completion:
    """One sampled continuation, with the accounting needed to price it."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str  # "stop" (EOS) | "length" (hit cap) | "stop_sequence"
    token_logprobs: tuple[float, ...] = field(default=())

    @property
    def cumulative_logprob(self) -> float:
        """log P(sequence). Length-biased: longer solutions always score lower."""
        return float(sum(self.token_logprobs))

    @property
    def mean_logprob(self) -> float:
        """Length-normalised confidence, the usable form of the above.

        Returns 0.0 for an empty completion so it sorts as neutral rather than
        as maximally confident (which -inf or a crash would effectively do).
        """
        if not self.token_logprobs:
            return 0.0
        return float(sum(self.token_logprobs) / len(self.token_logprobs))

    @property
    def perplexity(self) -> float:
        return math.exp(-self.mean_logprob)

    @property
    def truncated(self) -> bool:
        return self.finish_reason == "length"


class LLMBackend(ABC):
    """A source of sampled completions that charges a shared ledger."""

    name: str = "base"

    def __init__(self, ledger: TokenLedger | None = None):
        # A backend always has a ledger; passing one in is how several backends
        # (policy + verifier) come to share a single accounting of a run.
        self.ledger = ledger if ledger is not None else TokenLedger()

    @abstractmethod
    def generate(
        self,
        requests: Sequence[GenRequest],
        *,
        temperature: float = 0.8,
        top_p: float = 0.95,
        max_tokens: int = 512,
        stop: Sequence[str] | None = None,
        seed: int | None = None,
        stage: str = POLICY,
    ) -> list[list[Completion]]:
        """Sample continuations.

        Returns one list per request, in request order, each holding that
        request's `n` completions. Implementations must charge `self.ledger`
        under `stage` for every token processed, including for completions that
        the caller ultimately discards.
        """

    @abstractmethod
    def count_tokens(self, text: str) -> int:
        """Token length under this backend's tokenizer."""

    def greedy(
        self,
        prompts: Sequence[str],
        *,
        max_tokens: int = 512,
        stop: Sequence[str] | None = None,
        stage: str = POLICY,
    ) -> list[Completion]:
        """Convenience wrapper for the single-shot baseline: temperature 0, one sample."""
        out = self.generate(
            [GenRequest(p, 1) for p in prompts],
            temperature=0.0,
            top_p=1.0,
            max_tokens=max_tokens,
            stop=stop,
            stage=stage,
        )
        return [group[0] for group in out]
