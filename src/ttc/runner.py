"""Run a sweep: build a sample pool, score it, and produce every strategy's curve.

The order matters and is the point of the module. Generation happens **once**;
verifiers annotate that same pool; every aggregation rule is then evaluated over
identical draws. So the four strategies in the output differ only in what they
did with the samples, which is the comparison the benchmark is trying to make.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

from .analysis import CurvePoint, bootstrap_ci, curve, paired_bootstrap, pareto_frontier
from .backends.base import LLMBackend
from .dataset import Problem
from .sampling import build_pool
from .strategies.aggregate import Aggregator, BestOfN, FirstSample, MajorityVote, WeightedVote
from .verifiers.base import OracleVerifier, Verifier
from .verifiers.logprob import LengthPenalizedVerifier, LogprobVerifier

DEFAULT_BUDGETS = (1, 2, 4, 8, 16, 32, 64)


def default_strategies(verifier: str = "logprob") -> list[Aggregator]:
    return [
        FirstSample(),
        MajorityVote(),
        BestOfN(verifier),
        WeightedVote(verifier),
    ]


def run_sweep(
    backend: LLMBackend,
    problems: Sequence[Problem],
    *,
    n: int = 64,
    temperature: float = 0.8,
    max_tokens: int = 512,
    budgets: Sequence[int] = DEFAULT_BUDGETS,
    verifiers: Sequence[Verifier] | None = None,
    strategies: Sequence[Aggregator] | None = None,
    replicates: int = 16,
    seed: int = 0,
    out_dir: str | Path = "runs",
    tag: str = "sweep",
    cache_dir: str | Path | None = "runs/pools",
) -> dict:
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pools = build_pool(
        backend, list(problems), n=n, temperature=temperature,
        max_tokens=max_tokens, seed=seed, cache_dir=cache_dir,
    )
    gen_ledger = backend.ledger.to_dict()

    # Oracle is scored for the ceiling diagnostic only; it is never a reported
    # strategy, because it reads the gold answer.
    verifiers = list(verifiers) if verifiers is not None else [
        LogprobVerifier("mean"), LogprobVerifier("sum"), LengthPenalizedVerifier(),
    ]
    for v in [*verifiers, OracleVerifier()]:
        v.score_pool_start = time.time()
        v.score_pools(pools, progress=True)

    strategies = list(strategies) if strategies is not None else default_strategies()
    results: list[CurvePoint] = []
    for strat in strategies:
        # Single-shot has no compute knob: it is one sample, by definition.
        b = [1] if strat.name == "single_shot" else list(budgets)
        results.extend(curve(pools, strat, b, replicates=replicates, seed=seed))

    # Ceiling: what a perfect verifier would extract from the same samples.
    ceiling = curve(pools, BestOfN("oracle"), list(budgets), replicates=replicates, seed=seed)

    baseline = next(p for p in results if p.strategy == "single_shot")
    comparisons = []
    for p in results:
        if p is baseline:
            continue
        stat = paired_bootstrap(p.per_problem, baseline.per_problem, seed=seed)
        comparisons.append({
            "strategy": p.strategy, "n": p.n,
            "delta_vs_single_shot": stat["delta"], "ci": list(stat["ci"]), "p": stat["p"],
            "token_ratio": p.mean_tokens / max(baseline.mean_tokens, 1e-9),
        })

    payload = {
        "tag": tag,
        "backend": backend.name,
        "n_problems": len(pools),
        "split": problems[0].split if problems else None,
        "pool_n": n,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
        "replicates": replicates,
        "wall_seconds": round(time.time() - t0, 1),
        "generation_ledger": gen_ledger,
        "truncation_rate": sum(
            s.truncated for pl in pools for s in pl.samples
        ) / max(1, sum(len(pl.samples) for pl in pools)),
        "curves": [p.to_dict() for p in results],
        "ceiling": [p.to_dict() for p in ceiling],
        "pareto": [p.to_dict() for p in pareto_frontier(results)],
        "comparisons": comparisons,
        "baseline_ci": list(bootstrap_ci(baseline.per_problem, seed=seed)),
        "per_problem": {p.strategy + f"@{p.n}": p.per_problem for p in results},
    }
    path = out_dir / f"{tag}.json"
    path.write_text(json.dumps(payload, indent=2))
    print(f"[sweep] wrote {path} in {payload['wall_seconds']}s", flush=True)
    return payload


def summarize(payload: dict) -> str:
    """A compact text table, for reading a run's outcome from a slurm log."""
    lines = [
        f"backend={payload['backend']}  split={payload['split']}  "
        f"n_problems={payload['n_problems']}  pool_n={payload['pool_n']}  "
        f"truncated={payload['truncation_rate']:.1%}",
        "",
        f"{'strategy':<26} {'N':>4} {'acc':>7} {'tokens':>10} {'ceiling':>8}",
        "-" * 60,
    ]
    ceil = {c["n"]: c["accuracy"] for c in payload["ceiling"]}
    for c in payload["curves"]:
        lines.append(
            f"{c['strategy']:<26} {c['n']:>4} {c['accuracy']:>7.3f} "
            f"{c['mean_tokens']:>10.0f} {ceil.get(c['n'], float('nan')):>8.3f}"
        )
    return "\n".join(lines)
