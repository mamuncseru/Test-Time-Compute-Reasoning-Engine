"""A deterministic, offline simulator of a reasoning model.

Purpose: let every strategy, the adaptive controller, the analysis, and the
report be developed and tested with no GPU and no network, in milliseconds.
None of the reported results come from here — see ROADMAP.md's limitations.

For the mock to be *useful* rather than merely fast, it has to reproduce the
handful of statistical facts that make the four strategies differ. A naive mock
that answered correctly with probability p and otherwise emitted a uniformly
random wrong number would make self-consistency look invincible, because wrong
answers would never agree and the correct answer would win any vote it appeared
in even once. Real models are not like that. So this mock models:

1. **Per-problem difficulty.** A latent p_correct per problem, spread across the
   full range, so difficulty-adaptive allocation has something to find.
2. **Attractor errors.** Wrong answers are drawn from a small per-problem
   distractor set with a skewed distribution, so a model that is wrong is often
   wrong *the same way*. This is what makes majority voting fallible and is the
   single most important property here.
3. **Verifier-detectable quality.** Token logprobs are correlated with
   correctness but noisily, so a logprob-based verifier beats random selection
   without being an oracle.
4. **Step structure.** Output is emitted as numbered steps so tree search has
   real boundaries to expand and prune on, and an early step being wrong makes
   later steps more likely wrong (errors propagate).
"""

from __future__ import annotations

import hashlib
import random
import re
from typing import Iterable, Sequence

from ..dataset import Problem
from ..ledger import POLICY, TokenLedger
from .base import Completion, GenRequest, LLMBackend


def _hash_rng(*parts: object) -> random.Random:
    """A Random seeded by content, so draws are reproducible but decorrelated."""
    key = "|".join(str(p) for p in parts).encode()
    return random.Random(int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big"))


class MockBackend(LLMBackend):
    """Simulated solver over a known problem set."""

    name = "mock"

    def __init__(
        self,
        problems: Iterable[Problem],
        *,
        ledger: TokenLedger | None = None,
        seed: int = 0,
        skill: float = 0.42,
        n_steps: int = 4,
    ):
        super().__init__(ledger)
        self.seed = seed
        self.skill = skill  # mean p_correct at temperature 0; tunes the operating point
        self.n_steps = n_steps
        self._by_question = {p.question: p for p in problems}
        # Longest-first so a question that contains another as a prefix still matches.
        self._questions = sorted(self._by_question, key=len, reverse=True)

    # --- latent problem model -------------------------------------------
    def difficulty(self, problem: Problem) -> float:
        """p(correct) for a single greedy attempt. Spread wide on purpose."""
        rng = _hash_rng("difficulty", self.seed, problem.id)
        # Beta(1.3, 1.6) puts real mass at both ends: some problems are nearly
        # free, some are nearly hopeless, and adaptive allocation must tell them
        # apart from a few samples.
        p = rng.betavariate(1.3, 1.6)
        return max(0.02, min(0.97, p * (2.0 * self.skill)))

    def _distractors(self, problem: Problem) -> list[str]:
        """The wrong answers this problem attracts, most-attractive first."""
        rng = _hash_rng("distractors", self.seed, problem.id)
        try:
            gold = float(problem.answer)
        except ValueError:
            gold = 42.0
        out: list[str] = []
        for _ in range(6):
            # Plausible arithmetic slips: off-by-a-factor, off-by-a-term, sign.
            slip = rng.choice([2.0, 0.5, 1.0, 1.0, 3.0])
            offset = rng.choice([0, 0, 1, -1, 2, -2, 10, -10])
            v = gold * slip + offset
            out.append(str(int(v)) if v == int(v) else f"{v:g}")
        seen, uniq = set(), []
        for v in out:
            if v != problem.answer and v not in seen:
                seen.add(v)
                uniq.append(v)
        return uniq or ["0"]

    def _find_problem(self, prompt: str) -> Problem | None:
        for q in self._questions:
            if q in prompt:
                return self._by_question[q]
        return None

    def prefix_is_good(self, prompt: str, problem: Problem | None = None) -> bool:
        """Whether the partial solution in `prompt` is on a correct track.

        This is the hidden ground truth of the simulated world: generation reads
        it to decide how a continuation fares, and `MockPRM` reads it through a
        noisy channel to produce a fallible verifier. Exposing it as one method
        means the two cannot silently disagree about what a "good prefix" is —
        which is the only reason beam search has anything to find here.
        """
        if "[GOOD]" in prompt:
            return True
        problem = problem or self._find_problem(prompt)
        if problem is None:
            return False
        return _hash_rng("prefix", prompt).random() < self.difficulty(problem)

    # --- generation ------------------------------------------------------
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
        run_seed = self.seed if seed is None else seed
        results: list[list[Completion]] = []
        for req_i, req in enumerate(requests):
            problem = self._find_problem(req.prompt)
            group: list[Completion] = []
            for k in range(req.n):
                group.append(
                    self._one(req.prompt, problem, run_seed, req_i, k, temperature, max_tokens, stop)
                )
            results.append(group)
        # Charge once per request group, as a real batched backend would.
        for req, group in zip(requests, results):
            self.ledger.charge(
                stage,
                prompt_tokens=self.count_tokens(req.prompt) * req.n,
                completion_tokens=sum(c.completion_tokens for c in group),
                calls=req.n,
            )
        return results

    def _one(
        self,
        prompt: str,
        problem: Problem | None,
        run_seed: int,
        req_i: int,
        k: int,
        temperature: float,
        max_tokens: int,
        stop: Sequence[str] | None,
    ) -> Completion:
        if problem is None:  # unknown prompt (e.g. a judge call): benign filler
            return Completion("I am not sure.", self.count_tokens(prompt), 6, "stop", (-1.0,) * 6)

        # A partial solution already in the prompt conditions what follows: this
        # is what makes tree search meaningful, since the backend must reward a
        # good prefix. `already` counts the steps the caller has committed to.
        already = len(re.findall(r"^Step \d+:", prompt, flags=re.M))
        rng = _hash_rng("sample", run_seed, problem.id, req_i, k, already, round(temperature, 3))

        p = self.difficulty(problem)
        if temperature <= 1e-6:
            p_eff = p  # greedy: the model's modal behaviour
        else:
            # Sampling trades reliability for diversity. Slightly below greedy
            # per-sample, which is exactly why best-of-N needs N to pay off.
            p_eff = p * (1.0 - 0.18 * min(temperature, 1.5))

        # A prefix already in the prompt is assumed good, which lifts the odds
        # of finishing correctly — the signal beam search exists to exploit.
        if already:
            p_eff = min(0.97, p_eff * 1.6) if self.prefix_is_good(prompt, problem) else p_eff * 0.35

        correct = rng.random() < p_eff
        if correct:
            answer = problem.answer
        else:
            distractors = self._distractors(problem)
            # Zipf-ish: the first distractor is picked far more often than the
            # last, so wrong answers cluster and majority voting can be fooled.
            weights = [1.0 / (i + 1) ** 1.4 for i in range(len(distractors))]
            answer = rng.choices(distractors, weights=weights, k=1)[0]

        n_steps = max(1, self.n_steps - already)
        lines = [
            f"Step {already + i + 1}: compute intermediate quantity {rng.randint(2, 99)}."
            for i in range(n_steps)
        ]
        text = "\n".join(lines) + f"\n#### {answer}"

        # Logprobs carry correctness signal, corrupted enough that a verifier
        # built on them is useful but far from an oracle.
        #
        # The quality offset is drawn **once per sample**, not once per token.
        # Drawing it per token would make the mean over ~30 tokens concentrate
        # by a factor of sqrt(30), and a logprob verifier would become an
        # oracle — which is exactly what the first end-to-end run showed
        # (best-of-N sat on the ceiling at every N). Within a real solution,
        # token logprobs are strongly correlated because they share one latent
        # quality; only the residual is independent.
        base = -0.25 if correct else -0.45
        quality = rng.gauss(base, 0.30)
        n_tok = max(8, len(text) // 4)
        logprobs = tuple(min(-0.01, rng.gauss(quality, 0.12)) for _ in range(n_tok))
        return Completion(
            text=text,
            prompt_tokens=self.count_tokens(prompt),
            completion_tokens=n_tok,
            finish_reason="stop",
            token_logprobs=logprobs,
        )

    def count_tokens(self, text: str) -> int:
        """~4 chars per token, the usual English rule of thumb."""
        return max(1, len(text) // 4)
