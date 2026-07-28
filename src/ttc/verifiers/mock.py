"""A simulated process reward model, for testing search offline.

Reads the mock world's hidden `prefix_is_good` through a noisy channel, so it is
informative but wrong a predictable fraction of the time. `noise` is the dial:
at 0 it is an oracle, and around 0.9 it is nearly useless. Sweeping it is how
the tests establish that beam search's advantage really does come from verifier
quality rather than from some artefact of the search loop.

Unlike a real PRM this charges a *stipulated* per-call token cost rather than a
measured one, so mock-backed cost numbers are only ever used for testing the
accounting plumbing, never reported.
"""

from __future__ import annotations

import hashlib
import random
from typing import Sequence

from ..backends.mock import MockBackend
from ..ledger import VERIFIER, TokenLedger
from ..sampling import ProblemPool
from .base import Verifier


def _noise(seed: int, text: str) -> float:
    key = f"{seed}|{text}".encode()
    return random.Random(int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big")).gauss(0, 1)


class MockPRM(Verifier):
    """Noisy read of the mock world's latent solution quality."""

    name = "prm"

    def __init__(
        self,
        backend: MockBackend,
        *,
        ledger: TokenLedger | None = None,
        noise: float = 0.55,
        seed: int = 0,
        tokens_per_call: int = 220,
    ):
        super().__init__(ledger)
        self.backend = backend
        self.noise = noise
        self.seed = seed
        self.tokens_per_call = tokens_per_call

    def _score(self, question: str, text: str) -> float:
        problem = self.backend._find_problem(question) or self.backend._find_problem(text)
        if problem is None:
            return 0.5
        if "####" in text:  # a finished solution: judge the answer itself
            from ..dataset import extract_answer

            signal = 1.0 if extract_answer(text) == problem.answer else 0.0
        else:
            signal = 1.0 if self.backend.prefix_is_good(question + text, problem) else 0.0
        # Logistic squash keeps the output in (0, 1) like a real PRM's probability.
        z = (signal - 0.5) * 4.0 + _noise(self.seed, question + text) * self.noise * 4.0
        return 1.0 / (1.0 + pow(2.718281828, -z))

    def score_partials(self, pairs: Sequence[tuple[str, str]]) -> tuple[list[float], int]:
        if not pairs:
            return [], 0
        tokens = self.tokens_per_call * len(pairs)
        self.ledger.charge(VERIFIER, prompt_tokens=tokens, completion_tokens=0, calls=len(pairs))
        return [self._score(q, t) for q, t in pairs], tokens

    def score_pool(self, pool: ProblemPool) -> None:
        for s in pool.samples:
            s.scores[self.name] = self._score(pool.question, s.text)
            s.score_tokens[self.name] = self.tokens_per_call
        self.ledger.charge(
            VERIFIER,
            prompt_tokens=self.tokens_per_call * len(pool.samples),
            completion_tokens=0,
            calls=len(pool.samples),
        )
