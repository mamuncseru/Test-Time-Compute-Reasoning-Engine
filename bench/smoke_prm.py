"""Cheap PRM check: does it load, score, and actually discriminate?

Runs on 12 problems before the full 25-minute pass is launched. The decisive
assertion is AUC: a PRM that loads and returns well-formed probabilities but
ranks no better than chance would otherwise be discovered only after the full
run, and would look like a *finding* rather than a bug.
"""

import sys
import time

sys.path.insert(0, "src")

from ttc.analysis import roc_auc
from ttc.prompts import solve_prompt
from ttc.sampling import load_pool
from ttc.verifiers.prm import PRMVerifier, aggregate_steps, split_steps


def main(pool_file: str, n_pools: int = 12):
    pools = load_pool(pool_file)[:n_pools]
    print(f"loaded {len(pools)} pools, {sum(len(p.samples) for p in pools)} samples", flush=True)

    v = PRMVerifier(how="min", max_batch=8)
    print("PRM loaded", flush=True)

    t0 = time.time()
    scores = {h: [] for h in ("min", "mean", "last", "prod")}
    labels, n_steps, total_tokens = [], [], 0
    for pool in pools:
        q = solve_prompt(pool.question)
        per_step, tokens = v.step_scores(q, [s.text for s in pool.samples])
        total_tokens += tokens
        for sample, steps in zip(pool.samples, per_step):
            if not steps:
                continue
            for h in scores:
                scores[h].append(aggregate_steps(steps, h))
            labels.append(int(sample.answer == pool.gold))
            n_steps.append(len(steps))
    el = time.time() - t0

    assert labels, "no samples scored"
    assert any(labels) and not all(labels), "need both correct and incorrect to measure AUC"
    print(
        f"\nscored {len(labels)} solutions in {el:.0f}s "
        f"({total_tokens:,} PRM tok, {total_tokens / el:.0f} tok/s), "
        f"positives {sum(labels) / len(labels):.1%}, mean steps {sum(n_steps) / len(n_steps):.1f}"
    )

    print(f"\n{'rule':<8} {'AUC':>7}  {'mean+':>8} {'mean-':>8}")
    best = 0.0
    for h, vals in scores.items():
        auc = roc_auc(vals, labels)
        pos = [x for x, y in zip(vals, labels) if y]
        neg = [x for x, y in zip(vals, labels) if not y]
        print(f"{h:<8} {auc:>7.4f}  {sum(pos)/len(pos):>8.4f} {sum(neg)/len(neg):>8.4f}")
        best = max(best, auc)

    # Free logprob baseline on the identical samples, for context.
    lp = [s.mean_logprob for p in pools for s in p.samples]
    lp_lab = [int(s.answer == p.gold) for p in pools for s in p.samples]
    print(f"\nlogprob (free) AUC {roc_auc(lp, lp_lab):.4f}")

    assert best > 0.65, f"best PRM AUC {best:.3f} is near chance — the PRM is not working"
    print(f"\nOK: best PRM AUC {best:.4f}")
    # Show one worked example so the step scores can be eyeballed for sanity.
    pool = pools[0]
    steps = split_steps(pool.samples[0].text)
    per_step, _ = v.step_scores(solve_prompt(pool.question), [pool.samples[0].text])
    print(f"\nexample (gold={pool.gold}, got={pool.samples[0].answer}):")
    for s, sc in zip(steps, per_step[0]):
        print(f"  {sc:.3f}  {s[:80]}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs/pools/pool_a5d5a7b006205aa7.jsonl")
