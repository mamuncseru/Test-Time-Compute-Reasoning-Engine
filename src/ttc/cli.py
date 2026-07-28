"""Command line entry point: `python -m ttc <command>`."""

from __future__ import annotations

import argparse
import json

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

    args = ap.parse_args(argv)

    if args.command == "show":
        print(summarize(json.loads(open(args.path).read())))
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
