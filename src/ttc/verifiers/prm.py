"""Qwen2.5-Math-PRM-7B: a real process reward model scoring each reasoning step.

This is the verifier the beam search steers with, and the one best-of-N is
supposed to need. It emits a correctness probability for *every step* of a
solution, not just the final answer, which is what makes it usable on a partial
solution — an outcome-only reward model has nothing to say about a half-finished
chain of thought.

**On cost.** The PRM has 7.6B parameters against the policy's 0.49B, so one PRM
token costs roughly 15x the FLOPs of one policy token. Counting both as "a
token" would make PRM-based strategies look far cheaper than they are, which is
the exact failure the accounting contract exists to prevent. Raw token counts
are recorded here; `COMPUTE_RATIO` is what the analysis uses to convert them
into policy-token-equivalents, and curves are reported both ways.

Step-score aggregation is a real modelling choice, so all four common rules are
implemented and measured rather than assumed:

- `min`  — the worst step. A chain is only as good as its weakest link, and this
           is the usual best performer.
- `last` — the final step, closest to an outcome reward model.
- `mean` — average step quality; forgiving of one bad step.
- `prod` — product of step probabilities; harshest, and length-biased.
"""

from __future__ import annotations

import re
from typing import Sequence

import torch

from ..ledger import VERIFIER, TokenLedger
from ..sampling import ProblemPool, Sample
from ..prompts import solve_prompt
from .base import Verifier

PRM_MODEL = "Qwen/Qwen2.5-Math-PRM-7B"
SEP = "<extra_0>"
PRM_SYSTEM = "Please reason step by step, and put your final answer within \\boxed{}."

#: PRM params / policy params. Used to price PRM tokens in policy-token
#: equivalents, since forward-pass FLOPs are ~2 * params * tokens for both.
COMPUTE_RATIO = {
    "Qwen/Qwen2.5-0.5B-Instruct": 7.62e9 / 0.494e9,   # ~15.4x
    "Qwen/Qwen2.5-1.5B-Instruct": 7.62e9 / 1.54e9,    # ~4.9x
}

_STEP_RE = re.compile(r"^\s*Step\s*\d+\s*:", re.M)


def _patch_cache_compat() -> None:
    """Restore `DynamicCache.get_usable_length`, dropped in transformers 4.57.

    Qwen2.5-Math-PRM-7B ships its own modelling code via `trust_remote_code`,
    written against an older API whose attention layers call this method. We
    also pass `use_cache=False` everywhere — a reward model does one forward
    pass and generates nothing, so a KV cache is pure waste — but the shim stays
    because the remote code constructs a cache on some paths regardless.

    The original returned the usable cached length, which for an unbounded
    DynamicCache is just its current sequence length.
    """
    from transformers.cache_utils import DynamicCache

    if not hasattr(DynamicCache, "get_usable_length"):
        DynamicCache.get_usable_length = (
            lambda self, new_seq_length=0, layer_idx=0: self.get_seq_length(layer_idx)
        )


def split_steps(text: str, max_steps: int = 20) -> list[str]:
    """Break a solution into reasoning steps.

    Prefers explicit 'Step N:' markers when the model produced them, and falls
    back to non-empty lines. Always returns at least one step, because a PRM
    call with zero steps has nothing to score and would silently drop a sample
    from the ranking rather than rank it badly.
    """
    if _STEP_RE.search(text):
        parts, last = [], 0
        marks = [m.start() for m in _STEP_RE.finditer(text)]
        for i, start in enumerate(marks):
            if i and start > last:
                parts.append(text[last:start].strip())
            last = start
        parts.append(text[last:].strip())
        steps = [p for p in parts if p]
    else:
        steps = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if not steps:
        steps = [text.strip() or "(empty)"]
    if len(steps) > max_steps:
        # Keep the head and the conclusion; the middle is the least diagnostic.
        steps = steps[: max_steps - 1] + ["\n".join(steps[max_steps - 1 :])]
    return steps


def aggregate_steps(scores: Sequence[float], how: str = "min") -> float:
    if not scores:
        return 0.0
    if how == "min":
        return float(min(scores))
    if how == "last":
        return float(scores[-1])
    if how == "mean":
        return float(sum(scores) / len(scores))
    if how == "prod":
        out = 1.0
        for s in scores:
            out *= s
        return float(out)
    raise ValueError(f"unknown step aggregation {how!r}")


class PRMVerifier(Verifier):
    """Process reward model scoring on a GPU."""

    def __init__(
        self,
        model_id: str = PRM_MODEL,
        *,
        ledger: TokenLedger | None = None,
        how: str = "min",
        device: str = "cuda",
        max_batch: int = 16,
        name: str | None = None,
    ):
        super().__init__(ledger)
        from transformers import AutoModel, AutoTokenizer

        from ..backends.hf import resolve_model_path

        _patch_cache_compat()

        self.how = how
        self.name = name or ("prm" if how == "min" else f"prm_{how}")
        self.device = device
        self.max_batch = max_batch

        path = resolve_model_path(model_id)
        self.tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        self.model = (
            AutoModel.from_pretrained(path, dtype=torch.bfloat16, trust_remote_code=True)
            .to(device)
            .eval()
        )
        self.sep_id = self.tokenizer.encode(SEP)[0]

    # --- prompt construction ---------------------------------------------
    def _render(self, question: str, text: str) -> str:
        steps = split_steps(text)
        messages = [
            {"role": "system", "content": PRM_SYSTEM},
            {"role": "user", "content": question},
            {"role": "assistant", "content": SEP.join(steps) + SEP},
        ]
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )

    def step_scores_pairs(
        self, pairs: Sequence[tuple[str, str]]
    ) -> tuple[list[list[float]], int]:
        """Per-step probabilities for (question, solution) pairs, plus tokens used.

        Pair-based rather than one-question-many-solutions because beam search
        advances many *different* problems in lockstep; batching only within a
        problem would leave the GPU mostly idle at realistic beam widths.
        """
        out: list[list[float]] = []
        total_tokens = 0
        for start in range(0, len(pairs), self.max_batch):
            chunk = pairs[start : start + self.max_batch]
            rendered = [self._render(q, t) for q, t in chunk]
            enc = self.tokenizer(
                rendered, return_tensors="pt", padding=True, add_special_tokens=False
            ).to(self.device)
            total_tokens += int(enc["attention_mask"].sum())

            with torch.no_grad():
                logits = self.model(
                    input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                    use_cache=False,
                )[0]
            probs = torch.softmax(logits.float(), dim=-1)[..., 1]  # P(step correct)
            mask = enc["input_ids"] == self.sep_id
            for row_probs, row_mask in zip(probs, mask):
                out.append(row_probs[row_mask].cpu().tolist())
        return out, total_tokens

    def step_scores(self, question: str, texts: Sequence[str]) -> tuple[list[list[float]], int]:
        """Convenience wrapper: many solutions to one question."""
        return self.step_scores_pairs([(question, t) for t in texts])

    def score_pool(self, pool: ProblemPool) -> None:
        question = solve_prompt(pool.question)
        texts = [s.text for s in pool.samples]
        per_step, total_tokens = self.step_scores(question, texts)

        # Charged as verifier prompt tokens: the PRM does one forward pass and
        # generates nothing. Split evenly across samples so a curve at N=k
        # charges k verifications.
        per_sample = total_tokens // max(1, len(texts))
        self.ledger.charge(VERIFIER, prompt_tokens=total_tokens, completion_tokens=0, calls=len(texts))

        for sample, steps in zip(pool.samples, per_step):
            sample.scores[self.name] = aggregate_steps(steps, self.how)
            sample.score_tokens[self.name] = per_sample
            # Step-level detail is what tree search prunes on; keep it available.
            sample.scores.setdefault(f"{self.name}__n_steps", float(len(steps)))

    def score_partials(self, pairs: Sequence[tuple[str, str]]) -> tuple[list[float], int]:
        """Score incomplete solutions — the operation beam search is built on.

        Returns the scores and the tokens spent, so the caller can attribute
        verification cost per problem rather than only in aggregate.
        """
        if not pairs:
            return [], 0
        per_step, total_tokens = self.step_scores_pairs(pairs)
        self.ledger.charge(
            VERIFIER, prompt_tokens=total_tokens, completion_tokens=0, calls=len(pairs)
        )
        return [aggregate_steps(s, self.how) for s in per_step], total_tokens
