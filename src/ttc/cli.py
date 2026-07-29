"""Command line entry point: `python -m ttc <command>`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .dataset import load_gsm8k
from .runner import DEFAULT_BUDGETS, run_sweep, summarize


def _backend(name: str, problems, model: str, max_batch: int):
    if name == "mock":
        from .backends.mock import MockBackend

        return MockBackend(problems, seed=0)
    if name == "hf":
        from .backends.hf import HFBackend

        return HFBackend(model, max_batch=max_batch)
    raise ValueError(f"unknown backend {name!r}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ttc", description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)

    sw = sub.add_parser("sweep", help="build a sample pool and curve every strategy over it")
    sw.add_argument("--backend", default="mock", choices=["mock", "hf"])
    sw.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    sw.add_argument("--split", default="test", choices=["train", "val", "test"])
    sw.add_argument("--n-problems", type=int, default=250)
    sw.add_argument("--n", type=int, default=64, help="samples drawn per problem")
    sw.add_argument("--temperature", type=float, default=0.8)
    sw.add_argument("--max-tokens", type=int, default=512)
    sw.add_argument("--max-batch", type=int, default=256)
    sw.add_argument("--replicates", type=int, default=16)
    sw.add_argument("--budgets", default=",".join(str(b) for b in DEFAULT_BUDGETS))
    sw.add_argument("--seed", type=int, default=0)
    sw.add_argument("--tag", default=None)
    sw.add_argument("--no-cache", action="store_true")

    sh = sub.add_parser("show", help="print the summary table for a finished run")
    sh.add_argument("path")

    bl = sub.add_parser("baseline", help="greedy single-shot accuracy — the honest baseline")
    bl.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    bl.add_argument("--split", default="test")
    bl.add_argument("--n-problems", type=int, default=250)
    bl.add_argument("--out", required=True)

    pr = sub.add_parser("prm", help="score a cached pool with the process reward model")
    pr.add_argument("--pool", required=True)
    pr.add_argument("--max-batch", type=int, default=16)
    pr.add_argument("--out", default="runs/prm_meta.json")

    bm = sub.add_parser("beam", help="verifier-guided tree search")
    bm.add_argument("--split", default="test")
    bm.add_argument("--n-problems", type=int, default=250)
    bm.add_argument("--width", type=int, default=4)
    bm.add_argument("--expand", type=int, default=4)
    bm.add_argument("--subtrees", type=int, default=1)
    bm.add_argument("--max-depth", type=int, default=8)
    bm.add_argument("--step-tokens", type=int, default=80)
    bm.add_argument("--batch-problems", type=int, default=32)
    bm.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    bm.add_argument("--out", required=True)

    tn = sub.add_parser("tune", help="choose WeightedVote's temperature on the train pool")
    tn.add_argument("--train-pool", required=True)
    tn.add_argument("--out", default="runs/tuning.json")

    ad = sub.add_parser("adaptive", help="difficulty-keyed budget allocation")
    ad.add_argument("--train-pool", required=True)
    ad.add_argument("--test-pool", required=True)
    ad.add_argument("--out", required=True)

    rp = sub.add_parser("report", help="render markdown + self-contained HTML")
    rp.add_argument("--results", default="runs/benchmark.json")
    rp.add_argument("--out-dir", default="runs")

    asm = sub.add_parser("assemble", help="combine artifacts into the final results JSON")
    asm.add_argument("--pool", required=True)
    asm.add_argument("--baseline", action="append", default=[])
    asm.add_argument("--beam", default=None)
    asm.add_argument("--adaptive", default=None)
    asm.add_argument("--out", default="runs/benchmark.json")
    asm.add_argument("--verifier-weight", type=float, default=15.4)
    asm.add_argument("--tuning", default=None)

    args = ap.parse_args(argv)

    if args.command == "show":
        print(summarize(json.loads(open(args.path).read())))
        return 0

    if args.command == "baseline":
        from .bench import load_problems, measure_greedy

        res = measure_greedy(args.model, load_problems(args.split, args.n_problems))
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2))
        print(
            f"[baseline] {res['model']} acc={res['accuracy']:.4f} "
            f"tokens={res['mean_tokens']:.0f} truncated={res['truncation_rate']:.1%} "
            f"({res['wall_seconds']}s) -> {args.out}"
        )
        return 0

    if args.command == "prm":
        from .bench import score_with_prm

        meta = score_with_prm(args.pool, max_batch=args.max_batch)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(meta, indent=2))
        print(f"[prm] {meta['prm_tokens']:,} tokens in {meta['wall_seconds']}s")
        for name, auc in meta["auc"].items():
            print(f"[prm] AUC {name:<12} {auc:.4f}")
        return 0

    if args.command == "beam":
        from .bench import load_problems
        from .run_beam import run_beam

        run_beam(
            model=args.model, split=args.split, n_problems=args.n_problems,
            width=args.width, expand=args.expand, subtrees=args.subtrees,
            max_depth=args.max_depth, batch_problems=args.batch_problems,
            step_max_tokens=args.step_tokens, out=args.out,
        )
        return 0

    if args.command == "tune":
        from .bench import tune_weighted_vote

        res = tune_weighted_vote(args.train_pool)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2))
        print(f"[tune] chosen {res['chosen']} -> {args.out}")
        return 0

    if args.command == "adaptive":
        from .bench import run_adaptive

        res = run_adaptive(args.train_pool, args.test_pool)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2))
        print(f"[adaptive] gain buckets {[round(g, 4) for g in res['gain_model']['buckets']]}")
        for pt in res["sequential"]:
            print(f"[adaptive] seq t={pt['threshold']:.2f} acc={pt['accuracy']:.4f} "
                  f"tok={pt['mean_tokens']:.0f} meanN={pt['mean_n']:.1f}")
        for pt in res["global"]:
            print(f"[adaptive] glob b={pt['budget']:.0f} acc={pt['accuracy']:.4f} "
                  f"tok={pt['mean_tokens']:.0f} meanN={pt['mean_n']:.1f}")
        return 0

    if args.command == "report":
        from .report import write_report

        payload = json.loads(Path(args.results).read_text())
        paths = write_report(payload, args.out_dir)
        for k, v in paths.items():
            print(f"[report] {k}: {v}")
        return 0

    if args.command == "assemble":
        from .bench import assemble

        payload = assemble(
            args.pool, baseline_files=args.baseline, beam_file=args.beam,
            adaptive_file=args.adaptive, out_file=args.out,
            verifier_weight=args.verifier_weight, tuning_file=args.tuning,
        )
        print(f"[assemble] {len(payload['curves'])} curve points, "
              f"{len(payload.get('baselines', []))} baselines")
        return 0

    counts = {"train": 500, "val": 300, "test": 250}
    counts[args.split] = args.n_problems
    splits = load_gsm8k("data", n_train=counts["train"], n_val=counts["val"], n_test=counts["test"])
    problems = splits[args.split][: args.n_problems]

    backend = _backend(args.backend, problems, args.model, args.max_batch)
    tag = args.tag or f"{args.backend}_{args.split}_n{args.n}"
    payload = run_sweep(
        backend,
        problems,
        n=args.n,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        budgets=[int(b) for b in args.budgets.split(",")],
        replicates=args.replicates,
        seed=args.seed,
        tag=tag,
        cache_dir=None if args.no_cache else "runs/pools",
    )
    print()
    print(summarize(payload))
    return 0
