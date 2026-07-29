"""Phase 7: the held-out benchmark.

Stages are separate commands because they have wildly different costs and each
one caches its output. Scoring 16k solutions with a 7.6B PRM takes ~25 GPU-min;
nothing should have to redo that to re-render a plot.

  baseline  measure greedy single-shot for the policy and the reference model
  prm       score a cached pool with the process reward model, write it back
  beam      run verifier-guided tree search
  assemble  read every artifact and emit the final results JSON

**On the baseline.** The first version of this benchmark used "sample 1 of the
pool" as single-shot, which is a sample at temperature 0.8 and scored 0.304. But
nobody deploys a single sample at temperature 0.8 — they decode greedily, which
scores 0.424 on the same 250 problems. Using the sampled draw would have inflated
every reported gain by ~10 points. `greedy` is therefore the headline baseline,
and the sampled point is kept only as the N=1 anchor of the sampling curves,
where it belongs.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Sequence

from .analysis import curve, paired_bootstrap, pareto_frontier, verifier_auc
from .dataset import Problem, extract_answer, load_gsm8k
from .ledger import POLICY
from .prompts import solve_prompt
from .sampling import ProblemPool, load_pool, save_pool
from .strategies.aggregate import BestOfN, FirstSample, MajorityVote, WeightedVote

BUDGETS = (1, 2, 4, 8, 16, 32, 64)


# --- stage: baseline ---------------------------------------------------------
def measure_greedy(model_id: str, problems: Sequence[Problem], max_tokens: int = 512) -> dict:
    """Greedy single-shot accuracy and cost — the honest baseline."""
    from .backends.hf import HFBackend

    backend = HFBackend(model_id, max_batch=64)
    prompts = [backend.render_chat(solve_prompt(p.question)) for p in problems]
    t0 = time.time()
    comps = backend.greedy(prompts, max_tokens=max_tokens, stage=POLICY)
    per_problem = [float(extract_answer(c.text) == p.answer) for c, p in zip(comps, problems)]
    return {
        "model": model_id,
        "accuracy": sum(per_problem) / len(per_problem),
        "mean_tokens": sum(c.prompt_tokens + c.completion_tokens for c in comps) / len(comps),
        "truncation_rate": sum(c.truncated for c in comps) / len(comps),
        "wall_seconds": round(time.time() - t0, 1),
        "per_problem": per_problem,
        "n_problems": len(problems),
    }


# --- stage: prm --------------------------------------------------------------
def score_with_prm(
    pool_file: str | Path,
    *,
    hows: Sequence[str] = ("min", "mean", "last", "prod"),
    max_batch: int = 16,
    progress_every: int = 10,
    progress: bool = True,
) -> dict:
    """Score a cached pool with the PRM under several step-aggregation rules.

    All rules are produced in a single forward pass per solution — they differ
    only in how the per-step probabilities are reduced, so measuring four costs
    the same as measuring one. Which rule is best is then a measurement rather
    than a citation.
    """
    from .verifiers.prm import PRMVerifier, aggregate_steps

    pools = load_pool(pool_file)
    verifier = PRMVerifier(how="min", max_batch=max_batch)
    t0 = time.time()
    total_tokens = 0

    for i, pool in enumerate(pools):
        question = solve_prompt(pool.question)
        per_step, tokens = verifier.step_scores(question, [s.text for s in pool.samples])
        total_tokens += tokens
        per_sample = tokens // max(1, len(pool.samples))
        for sample, steps in zip(pool.samples, per_step):
            for how in hows:
                name = "prm" if how == "min" else f"prm_{how}"
                sample.scores[name] = aggregate_steps(steps, how)
                sample.score_tokens[name] = per_sample
            sample.scores["prm__n_steps"] = float(len(steps))
        if progress and (i + 1) % progress_every == 0:
            el = time.time() - t0
            print(
                f"[prm] {i + 1}/{len(pools)} pools  {total_tokens:,} tok  "
                f"{el:.0f}s  eta {el / (i + 1) * (len(pools) - i - 1):.0f}s",
                flush=True,
            )

    save_pool(pools, pool_file)
    return {
        "pool_file": str(pool_file),
        "prm_tokens": total_tokens,
        "wall_seconds": round(time.time() - t0, 1),
        "auc": {
            name: verifier_auc(pools, name)
            for name in ["logprob"] + [("prm" if h == "min" else f"prm_{h}") for h in hows]
        },
    }



# --- stage: assemble ---------------------------------------------------------
def build_curves(
    pools: Sequence[ProblemPool],
    *,
    verifiers: Sequence[str] = ("logprob", "prm"),
    budgets: Sequence[int] = BUDGETS,
    replicates: int = 16,
    seed: int = 0,
    verifier_weight: float = 15.4,
    vote_temperatures: dict[str, float] | None = None,
) -> list[dict]:
    """Every strategy x every budget, in both cost currencies.

    A verifier with no scores in the pool is *omitted*, not plotted at zero. The
    difference matters: an unscored verifier makes every aggregation return None,
    which grades as 0.000 accuracy and draws a flat line along the bottom of the
    chart that looks like a finding rather than a missing stage.
    """
    present = {name for p in pools for s in p.samples[:1] for name in s.scores}
    strategies = [FirstSample(), MajorityVote()]
    for v in verifiers:
        if v not in present:
            print(f"[curves] skipping {v!r}: no scores in pool", flush=True)
            continue
        t = (vote_temperatures or {}).get(v, 1.0)
        strategies += [BestOfN(v), WeightedVote(v, temperature=t)]

    out: list[dict] = []
    for strat in strategies:
        b = [1] if strat.name == "single_shot" else list(budgets)
        # Only the PRM's tokens are weighted; logprob scores are genuinely free.
        w = verifier_weight if (strat.verifier or "").startswith("prm") else 1.0
        for point in curve(pools, strat, b, replicates=replicates, seed=seed, verifier_weight=w):
            d = point.to_dict()
            d["per_problem"] = point.per_problem
            out.append(d)
    return out


def assemble(
    pool_file: str | Path,
    *,
    baseline_files: Sequence[str | Path] = (),
    beam_file: str | Path | None = None,
    adaptive_file: str | Path | None = None,
    out_file: str | Path = "runs/benchmark.json",
    replicates: int = 16,
    seed: int = 0,
    verifier_weight: float = 15.4,
    tuning_file: str | Path | None = None,
) -> dict:
    pools = load_pool(pool_file)

    # The free verifiers are (re)applied here rather than read from disk. They
    # derive entirely from `mean_logprob`, which the pool already carries, and
    # cost nothing to recompute — whereas the PRM's scores are expensive and are
    # persisted back into the pool by the `prm` stage. Without this, a pool
    # written before any verifier ran has no `scores` at all and every
    # verifier-based strategy is silently dropped from the report.
    from .verifiers.logprob import LengthPenalizedVerifier, LogprobVerifier

    for v in (LogprobVerifier("mean"), LogprobVerifier("sum"), LengthPenalizedVerifier()):
        v.score_pools(pools)

    baselines = [json.loads(Path(f).read_text()) for f in baseline_files]
    policy = baselines[0] if baselines else None

    tuning = json.loads(Path(tuning_file).read_text()) if tuning_file and Path(tuning_file).exists() else {}
    curves = build_curves(
        pools, replicates=replicates, seed=seed, verifier_weight=verifier_weight,
        vote_temperatures=tuning.get("chosen"),
    )
    from .analysis import CurvePoint

    # Keyword-constructed on purpose: this was positional once, and adding a
    # field to CurvePoint silently shifted per_problem into it, leaving every
    # paired comparison with an empty sample.
    points = [
        CurvePoint(
            strategy=c["strategy"],
            n=c["n"],
            accuracy=c["accuracy"],
            mean_tokens=c["mean_tokens"],
            coverage=c["coverage"],
            mean_compute=c["mean_compute"],
            mean_tokens_naive=c.get("mean_tokens_naive", 0.0),
            per_problem=c["per_problem"],
        )
        for c in curves
    ]

    # Every comparison is against the *greedy* baseline, paired on problems.
    comparisons = []
    if policy:
        for p in points:
            stat = paired_bootstrap(p.per_problem, policy["per_problem"], seed=seed)
            comparisons.append({
                "strategy": p.strategy, "n": p.n, "accuracy": p.accuracy,
                "delta_vs_greedy": stat["delta"], "ci": list(stat["ci"]), "p": stat["p"],
                "mean_tokens": p.mean_tokens, "mean_compute": p.mean_compute,
                "token_ratio": p.mean_tokens / max(policy["mean_tokens"], 1e-9),
            })

    # Which step-aggregation rule to believe is a measurement, not a citation:
    # report each rule's ranking quality *and* what best-of-N actually gets with
    # it, since a higher AUC does not automatically mean a better top-1 pick.
    ablation = []
    top_n = max(BUDGETS)
    for name in ("logprob", "logprob_sum", "prm", "prm_mean", "prm_last", "prm_prod"):
        if not any(name in s.scores for s in pools[0].samples):
            continue
        pts = curve(pools, BestOfN(name), [top_n], replicates=replicates, seed=seed)
        ablation.append({
            "verifier": name,
            "auc": verifier_auc(pools, name),
            f"best_of_n@{top_n}": pts[0].accuracy,
            "free": name.startswith("logprob"),
        })

    payload = {
        "n_problems": len(pools),
        "pool_file": str(pool_file),
        "verifier_weight": verifier_weight,
        "baselines": baselines,
        "verifier_ablation": sorted(ablation, key=lambda r: -r["auc"]),
        "vote_tuning": tuning.get("chosen", {}),
        "truncation_rate": sum(s.truncated for p in pools for s in p.samples)
        / max(1, sum(len(p.samples) for p in pools)),
        "auc": {
            name: verifier_auc(pools, name)
            for name in ("logprob", "logprob_sum", "prm", "prm_mean", "prm_last", "prm_prod")
            if any(name in s.scores for p in pools[:1] for s in p.samples[:1])
        },
        "curves": [{k: v for k, v in c.items() if k != "per_problem"} for c in curves],
        "pareto": [p.to_dict() for p in pareto_frontier(points)],
        "comparisons": comparisons,
        "per_problem": {f"{c['strategy']}@{c['n']}": c["per_problem"] for c in curves},
    }
    if beam_file and Path(beam_file).exists():
        payload["beam"] = json.loads(Path(beam_file).read_text())
    if adaptive_file and Path(adaptive_file).exists():
        payload["adaptive"] = json.loads(Path(adaptive_file).read_text())

    Path(out_file).parent.mkdir(parents=True, exist_ok=True)
    Path(out_file).write_text(json.dumps(payload, indent=2))
    print(f"[assemble] wrote {out_file}", flush=True)
    return payload


def load_problems(split: str = "test", n: int = 250) -> list[Problem]:
    """The single way this project selects problems for a split.

    Every entry point must route through here. It used to size the split as
    `max(default, n)` while the CLI used `n` directly, so asking for 200 train
    problems two different ways returned two different sets of 200 — and the
    pool cache key, which hashes problem ids, then pointed at a file that did
    not exist. Same nominal request, different data.
    """
    counts = {"train": 500, "val": 300, "test": 250}
    counts[split] = n
    splits = load_gsm8k("data", n_train=counts["train"], n_val=counts["val"], n_test=counts["test"])
    return splits[split][:n]


# --- stage: adaptive ---------------------------------------------------------
def run_adaptive(
    train_pool_file: str | Path,
    test_pool_file: str | Path,
    *,
    thresholds: Sequence[float] = (0.50, 0.60, 0.70, 0.80, 0.90, 1.00),
    # Never below `probe_n`: the probe is charged, so a budget smaller than the
    # probe's own cost is unsatisfiable by construction and would only produce a
    # point that overshoots its stated budget.
    budget_multiples: Sequence[int] = (4, 6, 8, 12, 16, 24, 32, 48),
    probe_n: int = 4,
    max_n: int = 64,
    replicates: int = 8,
    seed: int = 0,
) -> dict:
    """Fit the difficulty/gain model on train, then apply it to the held-out pool.

    The split discipline is the whole point. The gain model learns which probe
    agreements are worth investing in, and it learns that from *train* problems.
    Fitting it on the pool it is then evaluated over would let it memorise which
    specific problems reward extra sampling, which is not a method — it is a leak.
    """
    from .adaptive import GainModel, global_curve, sequential_curve

    train = load_pool(train_pool_file)
    test = load_pool(test_pool_file)

    gain = GainModel(probe_n=probe_n).fit(train, full_n=max_n, replicates=replicates, seed=seed)

    # Express budgets in tokens so they land on the same axis as fixed-N points.
    per_sample = sum(s.tokens for p in test for s in p.samples) / max(
        1, sum(len(p.samples) for p in test)
    )
    budgets = [m * per_sample for m in budget_multiples]

    return {
        "gain_model": {"probe_n": gain.probe_n, "buckets": gain.gains},
        "mean_sample_tokens": per_sample,
        "n_train_pools": len(train),
        "sequential": sequential_curve(
            test, thresholds, min_n=probe_n, max_n=max_n, replicates=replicates, seed=seed
        ),
        "global": global_curve(
            test, budgets, gain, max_n=max_n, replicates=replicates, seed=seed
        ),
    }


# --- stage: tune -------------------------------------------------------------
def tune_weighted_vote(
    train_pool_file: str | Path,
    *,
    verifiers: Sequence[str] = ("logprob", "prm"),
    temperatures: Sequence[float] = (0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.0, 2.0),
    n: int = 64,
    replicates: int = 8,
    seed: int = 0,
) -> dict:
    """Choose WeightedVote's softmax temperature on **train**, never on test.

    This exists because the default of 1.0 is not scale-free, and the two
    verifiers live on wildly different scales. PRM scores are probabilities in
    [0, 1]; softmax at T=1 over that range produces weights spanning only ~1.1x,
    so weighted voting silently collapses into plain majority voting. Log-probs
    sit around -0.3 and are even more compressed.

    Reporting a method whose one hyperparameter is misconfigured would be
    reporting a bug as a finding, and tuning it on the held-out split would be
    the other kind of dishonesty. So it is fitted here, on train.
    """
    from .verifiers.logprob import LengthPenalizedVerifier, LogprobVerifier

    pools = load_pool(train_pool_file)
    for v in (LogprobVerifier("mean"), LogprobVerifier("sum"), LengthPenalizedVerifier()):
        v.score_pools(pools)

    present = {name for p in pools for s in p.samples[:1] for name in s.scores}
    chosen: dict[str, float] = {}
    trace: dict[str, list] = {}
    for verifier in verifiers:
        if verifier not in present:
            continue
        rows = []
        for t in temperatures:
            pts = curve(
                pools, WeightedVote(verifier, temperature=t), [n],
                replicates=replicates, seed=seed,
            )
            rows.append({"temperature": t, "accuracy": pts[0].accuracy})
        best = max(rows, key=lambda r: r["accuracy"])
        chosen[verifier] = best["temperature"]
        trace[verifier] = rows
        print(
            f"[tune] {verifier}: T={best['temperature']} acc={best['accuracy']:.4f} "
            f"(default T=1.0 acc={[r for r in rows if r['temperature'] == 1.0][0]['accuracy']:.4f})",
            flush=True,
        )
    return {"chosen": chosen, "trace": trace, "n_train_pools": len(pools), "n": n}
