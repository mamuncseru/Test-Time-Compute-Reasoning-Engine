"""Verifier-guided beam search over partial solutions.

The other three strategies sample whole solutions and then choose between them.
This one intervenes *during* reasoning: generate one step, score the partial
chains, throw the weak ones away, and let the survivors continue. The bet is
that catching a wrong step at depth 2 beats discovering at depth 8 that the
whole chain was doomed — so the same token budget buys more.

Three implementation facts shape the code:

**Problems advance in lockstep.** Beam search is sequential within a problem
(depth d needs depth d-1), so batching has to come from running many problems
at once. Every problem's live beams are collected into a single `generate` call
per depth, which is what keeps a GPU near saturation instead of at 1/W of it.

**Pruned work is charged.** Expanding W beams by E children costs W*E
generations and W*E verifications at every depth, and all but W are discarded.
That waste is the method's real price and it goes on the ledger. It is also why
beam search can lose to plain best-of-N on a tokens-spent axis even when it wins
at equal N.

**Diversity is a knob, not an accident.** Plain beam search collapses: high-
scoring children of one strong prefix crowd out every other line of attack, so
at large W it explores less than best-of-N does. `n_subtrees` splits the beam
into independent groups that never compete, which is the DVTS fix and matters
most exactly where plain beam search stalls.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

from ..backends.base import GenRequest, LLMBackend
from ..dataset import Problem, extract_answer
from ..ledger import POLICY
from ..prompts import STEP_SEP, solve_prompt


@dataclass
class Beam:
    """One partial solution under construction."""

    text: str = ""          # accumulated steps, verbatim continuation of the prompt
    score: float = 0.0      # verifier score of the partial chain
    finished: bool = False
    subtree: int = 0        # which independent group this belongs to
    gen_tokens: int = 0     # generation tokens spent along this path
    depth: int = 0


@dataclass
class BeamOutcome:
    """One problem's result, with generation split by kind.

    Prompt and completion tokens are kept apart because beam search is the one
    strategy where the split changes the answer. Every expansion re-sends the
    prompt plus the accumulated prefix, so a naive charge counts that prefix
    once per expansion — measured at ~88% of beam's generation cost here. A
    server with prefix caching processes each prefix once, which is what
    `gen_tokens` reports; `gen_tokens_naive` keeps the uncached figure so the
    difference stays visible rather than assumed away.
    """

    problem_id: str
    prediction: str | None
    correct: bool
    gen_prompt_tokens: int      # prefix re-processing, as issued
    gen_completion_tokens: int  # includes every pruned branch
    initial_prompt_tokens: int
    verifier_tokens: int
    depth: int
    n_finished: int

    @property
    def gen_tokens(self) -> int:
        """Generation cost under prefix caching: the prompt once, plus output."""
        return self.initial_prompt_tokens + self.gen_completion_tokens

    @property
    def gen_tokens_naive(self) -> int:
        return self.gen_prompt_tokens + self.gen_completion_tokens

    @property
    def tokens(self) -> int:
        return self.gen_tokens + self.verifier_tokens

    @property
    def tokens_naive(self) -> int:
        return self.gen_tokens_naive + self.verifier_tokens

    def compute(self, verifier_weight: float) -> float:
        return self.gen_tokens + verifier_weight * self.verifier_tokens

    def to_dict(self) -> dict:
        return {
            "problem_id": self.problem_id, "prediction": self.prediction,
            "correct": self.correct, "gen_tokens": self.gen_tokens,
            "gen_tokens_naive": self.gen_tokens_naive,
            "gen_completion_tokens": self.gen_completion_tokens,
            "verifier_tokens": self.verifier_tokens, "depth": self.depth,
            "n_finished": self.n_finished,
        }


def _is_done(text: str) -> bool:
    return "####" in text or "\\boxed{" in text


class BeamSearch:
    """Step-level beam search steered by a process reward model.

    `score_fn` takes (question_prompt, partial_solution) pairs and returns
    scores plus the tokens it spent. Injecting it rather than importing a PRM
    keeps this testable on the mock, and lets the verifier be swapped to measure
    how much of the result is the search versus the verifier.
    """

    def __init__(
        self,
        backend: LLMBackend,
        score_fn: Callable[[Sequence[tuple[str, str]]], tuple[list[float], int]],
        *,
        width: int = 4,
        expand: int = 4,
        max_depth: int = 10,
        step_max_tokens: int = 80,
        temperature: float = 0.8,
        n_subtrees: int = 1,
        step_stop: Sequence[str] | None = None,
        name: str | None = None,
    ):
        if width % n_subtrees:
            raise ValueError(f"width {width} must divide evenly into {n_subtrees} subtrees")
        self.backend = backend
        self.score_fn = score_fn
        self.width = width
        self.expand = expand
        self.max_depth = max_depth
        self.step_max_tokens = step_max_tokens
        self.temperature = temperature
        self.n_subtrees = n_subtrees
        # A "step" is a fixed-size chunk of tokens by default, not a line.
        # Measured on this policy: solutions run ~30 lines at ~11 tokens each,
        # including blank lines and markdown headers. Splitting on newlines made
        # a step one short line, so a solution needed ~30 depths to finish and
        # 27 of 32 problems reached the depth cap with no answer at all. Depth
        # is a compute knob; it should not be hostage to the model's formatting.
        self.step_stop = list(step_stop) if step_stop else None
        self.name = name or (
            f"beam[w{width}xe{expand}]" if n_subtrees == 1
            else f"dvts[w{width}xe{expand}x{n_subtrees}]"
        )

    def solve(self, problems: Sequence[Problem], progress: bool = False) -> list[BeamOutcome]:
        # Two prompts per problem, deliberately. `prompts` is chat-templated for
        # the policy to continue. `questions` is the bare instruction text for
        # the verifier, which wraps whatever it is given in its *own* chat
        # template — handing it the rendered prompt would nest one template
        # inside another and feed the PRM stray <|im_start|> tokens inside its
        # user turn.
        prompts = {p.id: self._render(p) for p in problems}
        questions = {p.id: solve_prompt(p.question, stepwise=True) for p in problems}
        beams: dict[str, list[Beam]] = {
            p.id: [Beam(subtree=i) for i in range(self.n_subtrees)] for p in problems
        }
        gen_prompt: dict[str, int] = {p.id: 0 for p in problems}
        gen_completion: dict[str, int] = {p.id: 0 for p in problems}
        initial_prompt: dict[str, int] = {
            p.id: self.backend.count_tokens(prompts[p.id]) for p in problems
        }
        ver_spent: dict[str, int] = {p.id: 0 for p in problems}
        depth_reached: dict[str, int] = {p.id: 0 for p in problems}

        for depth in range(self.max_depth):
            # --- expand every live beam of every problem in one batched call ---
            slots: list[tuple[str, Beam]] = [
                (pid, b) for pid, bs in beams.items() for b in bs if not b.finished
            ]
            if not slots:
                break
            requests = [
                GenRequest(prompts[pid] + b.text, self.expand) for pid, b in slots
            ]
            groups = self.backend.generate(
                requests,
                temperature=self.temperature,
                max_tokens=self.step_max_tokens,
                stop=self.step_stop,
                stage=POLICY,
            )

            children: dict[str, list[Beam]] = {pid: [] for pid in beams}
            to_score: list[tuple[str, str]] = []
            score_owner: list[tuple[str, Beam]] = []
            for (pid, parent), comps in zip(slots, groups):
                for c in comps:
                    gen_prompt[pid] += c.prompt_tokens
                    gen_completion[pid] += c.completion_tokens
                    step = c.text.strip()
                    if not step:
                        # An empty step cannot advance the chain; treat the beam
                        # as terminated rather than looping to max_depth on it.
                        parent_done = Beam(parent.text, parent.score, True, parent.subtree,
                                           parent.gen_tokens, parent.depth)
                        children[pid].append(parent_done)
                        continue
                    # Chunks continue the prefix verbatim; a separator would
                    # corrupt a step that stopped mid-sentence.
                    text = parent.text + (f"{step}{STEP_SEP}" if self.step_stop else c.text)
                    child = Beam(
                        text=text, score=parent.score, finished=_is_done(text),
                        subtree=parent.subtree,
                        gen_tokens=parent.gen_tokens + c.completion_tokens,
                        depth=parent.depth + 1,
                    )
                    children[pid].append(child)
                    to_score.append((questions[pid], text))
                    score_owner.append((pid, child))

            # --- score every candidate, finished or not ---
            if to_score:
                scores, tokens = self.score_fn(to_score)
                # Attribute verifier cost to the problem that caused it.
                per_call = tokens / max(1, len(to_score))
                for (pid, child), s in zip(score_owner, scores):
                    child.score = float(s)
                    ver_spent[pid] += per_call

            # --- prune, independently within each subtree ---
            for pid, cands in children.items():
                if not cands:
                    continue
                kept: list[Beam] = []
                per_subtree = max(1, self.width // self.n_subtrees)
                for t in range(self.n_subtrees):
                    group = [c for c in cands if c.subtree == t]
                    group.sort(key=lambda b: b.score, reverse=True)
                    kept.extend(group[:per_subtree])
                beams[pid] = kept
                depth_reached[pid] = depth + 1

            if progress:
                live = sum(1 for bs in beams.values() for b in bs if not b.finished)
                print(f"[beam] depth {depth + 1}: {live} live beams", flush=True)

        # --- pick the best finished chain per problem ---
        outcomes: list[BeamOutcome] = []
        for p in problems:
            bs = beams[p.id]
            done = [b for b in bs if b.finished] or bs
            best = max(done, key=lambda b: b.score) if done else Beam()
            pred = extract_answer(best.text)
            outcomes.append(
                BeamOutcome(
                    problem_id=p.id,
                    prediction=pred,
                    correct=pred == p.answer,
                    gen_prompt_tokens=gen_prompt[p.id],
                    gen_completion_tokens=gen_completion[p.id],
                    initial_prompt_tokens=initial_prompt[p.id],
                    verifier_tokens=int(ver_spent[p.id]),
                    depth=depth_reached[p.id],
                    n_finished=sum(1 for b in bs if b.finished),
                )
            )
        return outcomes

    def _render(self, problem: Problem) -> str:
        text = solve_prompt(problem.question, stepwise=True)
        render = getattr(self.backend, "render_chat", None)
        return render(text) if render else text
