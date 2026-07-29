"""Sample pools: generate once, evaluate every strategy on identical draws.

Single-shot, best-of-N, and self-consistency differ only in how they *aggregate*
samples — not in how they produce them. Exploiting that gives two things at once:

**Fair comparison.** At a given N every strategy sees the same draws, so their
accuracy gap is the aggregation rule, not sampling luck. Comparisons become
paired, which also tightens the bootstrap intervals later.

**Cheap curves.** One pass at N=64 yields every point on the curve, because the
N=8 estimate is computed by resampling 8-subsets from the pool of 64 rather than
by generating afresh. That turns a sweep over 7 budget points into one
generation pass instead of seven.

The pool is cached to disk, so a crashed or extended run resumes instead of
regenerating. Beam search does *not* use this — it needs to steer generation as
it goes, which is exactly what makes it a different kind of method.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

from .backends.base import GenRequest, LLMBackend
from .dataset import Problem, extract_answer
from .ledger import POLICY
from .prompts import solve_prompt


@dataclass
class Sample:
    """One complete solution attempt, with everything needed to price and score it."""

    text: str
    answer: str | None
    prompt_tokens: int
    completion_tokens: int
    truncated: bool
    mean_logprob: float = 0.0
    # Filled in later by verifiers; kept here so a pool round-trips through disk
    # with its scores attached. `score_tokens` is what the verifier spent to
    # produce each score, tracked per sample so that subsetting the pool to N=k
    # charges exactly k verifications rather than a whole-pool average.
    scores: dict[str, float] = field(default_factory=dict)
    score_tokens: dict[str, int] = field(default_factory=dict)

    @property
    def tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def cost(self, verifier: str | None = None) -> int:
        """Total tokens chargeable for this sample under a given verifier."""
        return self.tokens + (self.score_tokens.get(verifier, 0) if verifier else 0)


@dataclass
class ProblemPool:
    """The samples drawn for one problem."""

    problem_id: str
    question: str
    gold: str
    samples: list[Sample]

    def __len__(self) -> int:
        return len(self.samples)


def _cache_key(
    model: str,
    temperature: float,
    max_tokens: int,
    n: int,
    seed: int,
    stepwise: bool,
    problem_ids: Sequence[str] = (),
) -> str:
    """Content hash identifying a pool.

    `problem_ids` is part of the key, and must stay part of it. Without it, a
    train-split run and a test-split run at the same settings resolve to the
    same file: the second run "resumes" the first, finds none of its own
    problems present, and appends to it. That silently mixes splits in one
    cache file — and if anything is concurrently rewriting that file (the PRM
    pass does), the two races. Caught in practice, not in review.
    """
    ids = hashlib.blake2b("|".join(sorted(problem_ids)).encode(), digest_size=8).hexdigest()
    raw = f"{model}|t={temperature}|m={max_tokens}|n={n}|s={seed}|sw={stepwise}|p={ids}"
    return hashlib.blake2b(raw.encode(), digest_size=8).hexdigest()


def pool_path(
    backend_name: str,
    *,
    temperature: float = 0.8,
    max_tokens: int = 512,
    n: int = 64,
    seed: int = 0,
    stepwise: bool = False,
    problem_ids: Sequence[str] = (),
    cache_dir: str | Path = "runs/pools",
) -> Path:
    key = _cache_key(backend_name, temperature, max_tokens, n, seed, stepwise, problem_ids)
    return Path(cache_dir) / f"pool_{key}.jsonl"


def load_pool(path: str | Path) -> list[ProblemPool]:
    """Read a cached pool, including any verifier scores written back into it."""
    pools: list[ProblemPool] = []
    with open(path) as fh:
        for line in fh:
            rec = json.loads(line)
            pools.append(
                ProblemPool(
                    rec["problem_id"], rec["question"], rec["gold"],
                    [Sample(**s) for s in rec["samples"]],
                )
            )
    return pools


def save_pool(pools: Sequence[ProblemPool], path: str | Path) -> None:
    """Rewrite a pool to disk, carrying verifier scores with it.

    Written atomically via a temporary file: a PRM pass over 16k solutions takes
    ~25 GPU-minutes, and a truncated write would silently cost all of it.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as fh:
        for pool in pools:
            fh.write(
                json.dumps(
                    {
                        "problem_id": pool.problem_id,
                        "question": pool.question,
                        "gold": pool.gold,
                        "samples": [asdict(s) for s in pool.samples],
                    }
                )
                + "\n"
            )
    tmp.replace(path)


def build_pool(
    backend: LLMBackend,
    problems: list[Problem],
    *,
    n: int = 64,
    temperature: float = 0.8,
    top_p: float = 0.95,
    max_tokens: int = 512,
    seed: int = 0,
    stepwise: bool = False,
    cache_dir: str | Path | None = "runs/pools",
    batch_problems: int = 16,
    score_logprobs: bool = True,
    progress: bool = True,
) -> list[ProblemPool]:
    """Draw `n` samples for every problem, caching to disk.

    Problems are processed in groups so the backend can fill a wide batch from
    several problems at once; with n=64 and batch_problems=16 that is 1024
    sequences handed over in one call for the backend to bucket as it sees fit.
    """
    path = None
    if cache_dir is not None:
        key = _cache_key(
            backend.name, temperature, max_tokens, n, seed, stepwise, [p.id for p in problems]
        )
        path = Path(cache_dir) / f"pool_{key}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)

    done: dict[str, ProblemPool] = {}
    if path is not None and path.exists():
        for line in path.open():
            rec = json.loads(line)
            done[rec["problem_id"]] = ProblemPool(
                rec["problem_id"], rec["question"], rec["gold"],
                [Sample(**s) for s in rec["samples"]],
            )
        wanted = {p.id for p in problems}
        stray = set(done) - wanted
        if stray:
            raise RuntimeError(
                f"{path} holds {len(stray)} problems outside this run's set "
                f"(e.g. {sorted(stray)[:3]}). Refusing to append and mix splits."
            )
        if progress and done:
            print(f"[pool] resumed {len(done)} problems from {path}", flush=True)

    todo = [p for p in problems if p.id not in done]
    for start in range(0, len(todo), batch_problems):
        group = todo[start : start + batch_problems]
        prompts = [solve_prompt(p.question, stepwise=stepwise) for p in group]
        rendered = [
            backend.render_chat(pr) if hasattr(backend, "render_chat") else pr for pr in prompts
        ]
        groups = backend.generate(
            [GenRequest(r, n) for r in rendered],
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            seed=seed + start,
            stage=POLICY,
        )

        for problem, prompt, comps in zip(group, rendered, groups):
            logprobs: list[float] = []
            if score_logprobs and hasattr(backend, "score_logprobs"):
                # Free by design — see HFBackend.score_logprobs.
                per_token = backend.score_logprobs(prompt, [c.text for c in comps])
                logprobs = [sum(lp) / len(lp) if lp else 0.0 for lp in per_token]
            else:
                logprobs = [c.mean_logprob for c in comps]

            samples = [
                Sample(
                    text=c.text,
                    answer=extract_answer(c.text),
                    prompt_tokens=c.prompt_tokens,
                    completion_tokens=c.completion_tokens,
                    truncated=c.truncated,
                    mean_logprob=lp,
                )
                for c, lp in zip(comps, logprobs)
            ]
            pool = ProblemPool(problem.id, problem.question, problem.answer, samples)
            done[problem.id] = pool
            if path is not None:
                with path.open("a") as fh:
                    fh.write(
                        json.dumps(
                            {
                                "problem_id": pool.problem_id,
                                "question": pool.question,
                                "gold": pool.gold,
                                "samples": [asdict(s) for s in pool.samples],
                            }
                        )
                        + "\n"
                    )
        if progress:
            n_done = min(start + batch_problems, len(todo))
            print(
                f"[pool] {n_done}/{len(todo)} problems  "
                f"({backend.ledger.total_tokens:,} tok spent)",
                flush=True,
            )

    return [done[p.id] for p in problems]
