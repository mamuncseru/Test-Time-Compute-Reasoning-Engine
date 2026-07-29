"""Drive verifier-guided beam search over a split, on real hardware.

Kept apart from `strategies/beam.py` so the search itself stays free of model
loading and slurm concerns and remains testable on the mock.

Problems are handled in chunks rather than all at once. Beam search holds
`batch_problems * width` live prefixes and grows every one of them each depth,
so memory and the per-depth batch both scale with the chunk; 32 problems at
width 4 is 128 concurrent prefixes, which fills an A40 without risking an OOM
eight depths in when the prefixes have grown long.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from .bench import load_problems
from .strategies.beam import BeamSearch


def run_beam(
    *,
    model: str = "Qwen/Qwen2.5-0.5B-Instruct",
    split: str = "test",
    n_problems: int = 250,
    width: int = 4,
    expand: int = 4,
    subtrees: int = 1,
    max_depth: int = 10,
    batch_problems: int = 32,
    step_max_tokens: int = 96,
    temperature: float = 0.8,
    prm_batch: int = 16,
    out: str | Path = "runs/beam.json",
) -> dict:
    from .backends.hf import HFBackend
    from .verifiers.prm import PRMVerifier

    problems = load_problems(split, n_problems)
    backend = HFBackend(model, max_batch=256)
    # One shared ledger: the whole point is that generation and verification
    # land in the same account.
    verifier = PRMVerifier(how="min", max_batch=prm_batch, ledger=backend.ledger)

    search = BeamSearch(
        backend, verifier.score_partials,
        width=width, expand=expand, max_depth=max_depth,
        step_max_tokens=step_max_tokens, temperature=temperature, n_subtrees=subtrees,
    )

    t0 = time.time()
    outcomes = []
    for start in range(0, len(problems), batch_problems):
        chunk = problems[start : start + batch_problems]
        outcomes.extend(search.solve(chunk))
        done = min(start + batch_problems, len(problems))
        acc = sum(o.correct for o in outcomes) / len(outcomes)
        el = time.time() - t0
        print(
            f"[beam] {done}/{len(problems)} acc={acc:.3f} "
            f"gen={sum(o.gen_tokens for o in outcomes):,} "
            f"unfin={sum(o.n_finished == 0 for o in outcomes)} "
            f"ver={sum(o.verifier_tokens for o in outcomes):,} "
            f"{el:.0f}s eta {el / done * (len(problems) - done):.0f}s",
            flush=True,
        )

    n = len(outcomes)
    payload = {
        "strategy": search.name,
        "model": model,
        "split": split,
        "n_problems": n,
        "width": width, "expand": expand, "subtrees": subtrees, "max_depth": max_depth,
        "accuracy": sum(o.correct for o in outcomes) / n,
        "mean_gen_tokens": sum(o.gen_tokens for o in outcomes) / n,
        "mean_gen_tokens_naive": sum(o.gen_tokens_naive for o in outcomes) / n,
        "mean_verifier_tokens": sum(o.verifier_tokens for o in outcomes) / n,
        "mean_tokens": sum(o.tokens for o in outcomes) / n,
        "mean_tokens_naive": sum(o.tokens_naive for o in outcomes) / n,
        "mean_depth": sum(o.depth for o in outcomes) / n,
        "unfinished": sum(o.n_finished == 0 for o in outcomes) / n,
        "wall_seconds": round(time.time() - t0, 1),
        "per_problem": [float(o.correct) for o in outcomes],
        "outcomes": [o.to_dict() for o in outcomes],
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(payload, indent=2))
    print(
        f"[beam] {search.name} acc={payload['accuracy']:.4f} "
        f"tokens={payload['mean_tokens']:.0f} "
        f"(gen {payload['mean_gen_tokens']:.0f} + ver {payload['mean_verifier_tokens']:.0f}) "
        f"-> {out}",
        flush=True,
    )
    return payload
