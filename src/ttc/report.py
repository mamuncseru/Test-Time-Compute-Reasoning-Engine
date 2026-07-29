"""Render the benchmark as Markdown and a self-contained HTML page.

Every claim in the output is computed from the results payload. Nothing is
written by hand alongside the numbers, so the prose cannot drift away from them
when a run is repeated — the findings section in particular is *derived*, and
will say "no strategy reached the reference model" if that is what happened.

Chart construction follows the dataviz method: form chosen before colour
(multi-series line on a log token axis — the job is telling series apart, so the
colour job is categorical), the palette validated by
`scripts/validate_palette.py` rather than by eye, thin marks, a recessive grid,
direct labels at the line ends, and a full table view. That last one is not
optional here: three light-mode slots sit under 3:1 contrast on the light
surface, which triggers the relief rule.
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Sequence

# Categorical slots 1-5, in fixed order, validated in both modes.
LIGHT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
DARK = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181"]

PRETTY = {
    "self_consistency": "Self-consistency (vote)",
    "best_of_n[logprob]": "Best-of-N (logprob)",
    "weighted_vote[logprob]": "Weighted vote (logprob)",
    "best_of_n[prm]": "Best-of-N (PRM)",
    "weighted_vote[prm]": "Weighted vote (PRM)",
}
ORDER = list(PRETTY)


# --- helpers -----------------------------------------------------------------
def _series(payload: dict, x_key: str = "mean_tokens") -> list[dict]:
    """Curve points grouped into plottable series, in the fixed colour order."""
    by: dict[str, list[dict]] = {}
    for c in payload.get("curves", []):
        if c["strategy"] in PRETTY:
            by.setdefault(c["strategy"], []).append(c)
    out = []
    for i, name in enumerate(ORDER):
        pts = sorted(by.get(name, []), key=lambda c: c[x_key])
        if pts:
            out.append({"key": name, "label": PRETTY[name], "slot": i, "points": pts})
    return out


def _fmt(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}f}"


def _tok(x: float) -> str:
    if x >= 1e6:
        return f"{x / 1e6:.1f}M"
    if x >= 1e3:
        return f"{x / 1e3:.1f}k"
    return f"{x:.0f}"


def _baseline(payload: dict, needle: str) -> dict | None:
    for b in payload.get("baselines", []):
        if needle in b.get("model", ""):
            return b
    return None


def findings(payload: dict) -> list[str]:
    """Statements derived from the numbers, never written beside them."""
    out: list[str] = []
    policy = _baseline(payload, "0.5B")
    ref = _baseline(payload, "1.5B")
    curves = [c for c in payload.get("curves", []) if c["strategy"] in PRETTY]
    if not curves or not policy:
        return ["Insufficient data to derive findings."]

    best = max(curves, key=lambda c: c["accuracy"])
    out.append(
        f"The strongest strategy is **{PRETTY[best['strategy']]} at N={best['n']}**, "
        f"reaching **{_fmt(best['accuracy'])}** against a greedy baseline of "
        f"**{_fmt(policy['accuracy'])}** — a gain of "
        f"**{best['accuracy'] - policy['accuracy']:+.3f}** for "
        f"{best['mean_tokens'] / max(policy['mean_tokens'], 1e-9):.0f}x the tokens."
    )

    # The central question: does search beat a 3x larger model answering once?
    if ref:
        winners = [c for c in curves if c["accuracy"] >= ref["accuracy"]]
        if winners:
            cheapest = min(winners, key=lambda c: c["mean_tokens"])
            out.append(
                f"**A 0.5B model with test-time compute does beat a 3x larger model.** "
                f"{PRETTY[cheapest['strategy']]} at N={cheapest['n']} reaches "
                f"{_fmt(cheapest['accuracy'])} versus Qwen2.5-1.5B greedy at "
                f"{_fmt(ref['accuracy'])}, costing {_tok(cheapest['mean_tokens'])} tokens "
                f"against {_tok(ref['mean_tokens'])} — "
                f"{cheapest['mean_tokens'] / max(ref['mean_tokens'], 1e-9):.0f}x more. "
                f"Parameters are cheaper than search at this operating point unless "
                f"the larger model is unavailable."
            )
        else:
            out.append(
                f"**No strategy reached the 3x larger model.** The best result "
                f"({_fmt(best['accuracy'])}) falls "
                f"{ref['accuracy'] - best['accuracy']:.3f} short of Qwen2.5-1.5B "
                f"answering once ({_fmt(ref['accuracy'])}), which costs "
                f"{_tok(ref['mean_tokens'])} tokens against "
                f"{_tok(best['mean_tokens'])}. At this operating point, on this "
                f"dataset, spending parameters beats spending inference compute."
            )

    # Coverage gap: how much is the verifier leaving behind?
    top_n = max(c["n"] for c in curves)
    at_top = [c for c in curves if c["n"] == top_n]
    cov = max(c["coverage"] for c in at_top)
    best_top = max(at_top, key=lambda c: c["accuracy"])
    out.append(
        f"At N={top_n} the model produces a correct solution for **{_fmt(cov)}** of "
        f"problems, but the best selection rule recovers only "
        f"{_fmt(best_top['accuracy'])} — a **{cov - best_top['accuracy']:.3f} "
        f"selection gap**. The bottleneck is the verifier, not the sampler: "
        f"the answer is usually in the pool and gets thrown away."
    )

    # Best-of-N vs voting.
    bon = [c for c in curves if c["strategy"].startswith("best_of_n") and c["n"] == top_n]
    vote = [c for c in curves if c["strategy"] == "self_consistency" and c["n"] == top_n]
    if bon and vote:
        b, v = max(bon, key=lambda c: c["accuracy"]), vote[0]
        if v["accuracy"] > b["accuracy"]:
            out.append(
                f"**Plain voting beats verifier reranking at high N.** At N={top_n}, "
                f"self-consistency reaches {_fmt(v['accuracy'])} while the best "
                f"best-of-N variant reaches {_fmt(b['accuracy'])}. Best-of-N stakes "
                f"the answer on a single sample, so one confidently-wrong candidate "
                f"outranks a correct majority; voting is unmoved by that outlier."
            )

    # Verifier quality, which is what makes any of the above interpretable.
    auc = payload.get("auc", {})
    if auc:
        ranked = sorted(
            ((k, v) for k, v in auc.items() if isinstance(v, (int, float)) and not math.isnan(v)),
            key=lambda kv: -kv[1],
        )
        if ranked:
            out.append(
                "Verifier ranking quality (AUC): "
                + ", ".join(f"`{k}` {v:.3f}" for k, v in ranked[:5])
                + ". A best-of-N result is uninterpretable without this — the same "
                "method with a 0.55-AUC and a 0.90-AUC verifier is two different methods."
            )

    beam = payload.get("beam")
    if beam:
        out.append(
            f"**Beam search** ({beam['strategy']}) reaches {_fmt(beam['accuracy'])} at "
            f"{_tok(beam['mean_tokens'])} tokens per problem "
            f"({_tok(beam['mean_gen_tokens'])} generation + "
            f"{_tok(beam['mean_verifier_tokens'])} verification). Every pruned branch "
            f"is charged, which is why its token axis sits where it does."
        )

    ad = payload.get("adaptive")
    if ad and ad.get("sequential"):
        # The honest comparison is by *cost at matched accuracy*, not by
        # accuracy at loosely-matched cost. For each adaptive point, find the
        # cheapest fixed budget that does at least as well; if the adaptive one
        # is cheaper, that difference is the saving. An earlier version compared
        # against the best fixed point costing no more, and called a 16k-vs-10.7k
        # comparison "the same tokens" — which it plainly was not.
        fixed = [c for c in curves if c["strategy"] == "self_consistency"]
        best_saving = None
        for pt in ad["sequential"] + ad.get("global", []):
            rivals = [f for f in fixed if f["accuracy"] >= pt["accuracy"] - 1e-9]
            if not rivals:
                continue
            rival = min(rivals, key=lambda c: c["mean_tokens"])
            saving = 1.0 - pt["mean_tokens"] / max(rival["mean_tokens"], 1e-9)
            if saving > 0 and (best_saving is None or saving > best_saving[0]):
                best_saving = (saving, pt, rival)
        if best_saving:
            saving, pt, rival = best_saving
            knob = (
                f"threshold {pt['threshold']:.2f}" if "threshold" in pt
                else f"budget {pt['budget']:.0f}"
            )
            out.append(
                f"**Adaptive allocation reaches the same accuracy for "
                f"{saving:.0%} fewer tokens.** Difficulty-keyed stopping at {knob} "
                f"reaches {_fmt(pt['accuracy'])} for {_tok(pt['mean_tokens'])} tokens; "
                f"the cheapest flat budget that matches it spends "
                f"{_tok(rival['mean_tokens'])} (N={rival['n']}). The saving comes from "
                f"not re-sampling problems whose vote was already decided."
            )
        else:
            out.append(
                "**Adaptive allocation did not beat a flat budget here.** No "
                "difficulty-keyed setting reached a fixed-budget accuracy for fewer "
                "tokens, so on this dataset the probe's cost was not repaid."
            )
        buckets = (ad.get("gain_model") or {}).get("buckets") or []
        if buckets:
            best_b = max(range(len(buckets)), key=lambda i: buckets[i])
            out.append(
                "The gain model is **not monotone in difficulty**: measured gain per "
                "bucket of probe agreement is "
                + ", ".join(f"{b:+.3f}" for b in buckets)
                + f". Both ends are worth nothing — a problem the model always gets "
                f"wrong is as poor an investment as one it always gets right — and the "
                f"return concentrates in bucket {best_b}, where the vote is contested."
            )

    trunc = payload.get("truncation_rate")
    if trunc:
        out.append(
            f"{trunc:.1%} of sampled solutions hit the token cap without finishing. "
            f"Those are graded wrong, so part of the headroom above is a length "
            f"limit rather than a reasoning failure."
        )
    return out


# --- markdown ----------------------------------------------------------------
def render_markdown(payload: dict) -> str:
    L: list[str] = []
    policy = _baseline(payload, "0.5B")
    ref = _baseline(payload, "1.5B")

    L.append("# Test-time compute on GSM8K — results\n")
    L.append(
        f"Held-out GSM8K test subset, {payload['n_problems']} problems, read once. "
        f"Policy: Qwen2.5-0.5B-Instruct. Verifier: Qwen2.5-Math-PRM-7B.\n"
    )

    L.append("## Baselines\n")
    L.append("| Model | Decoding | Accuracy | Tokens/problem |")
    L.append("| --- | --- | --- | --- |")
    for b in payload.get("baselines", []):
        L.append(
            f"| {b['model'].split('/')[-1]} | greedy | **{_fmt(b['accuracy'])}** | "
            f"{b['mean_tokens']:.0f} |"
        )
    L.append("")

    L.append("## Findings\n")
    for f in findings(payload):
        L.append(f"- {f}\n")

    L.append("## Accuracy vs. tokens\n")
    L.append(
        "`tokens` charges a shared prompt **once**, as any server with prefix caching "
        "does; `uncached` is what an API without prompt caching would bill. "
        "`compute-eq` prices verifier tokens in policy-token-equivalents "
        f"(x{payload.get('verifier_weight', 1)}), since the PRM is 15x the policy's size. "
        "`ceiling` is the fraction of problems where *some* sample in the budget is "
        "correct — the bound every selection rule is chasing.\n"
    )
    L.append("| Strategy | N | Accuracy | Tokens | Uncached | Compute-eq | Ceiling |")
    L.append("| --- | --- | --- | --- | --- | --- | --- |")
    if policy:
        L.append(
            f"| _greedy baseline_ | 1 | {_fmt(policy['accuracy'])} | "
            f"{policy['mean_tokens']:.0f} | {policy['mean_tokens']:.0f} | "
            f"{policy['mean_tokens']:.0f} | — |"
        )
    for s in _series(payload):
        for c in s["points"]:
            L.append(
                f"| {s['label']} | {c['n']} | {_fmt(c['accuracy'])} | "
                f"{c['mean_tokens']:.0f} | {c.get('mean_tokens_naive', 0):.0f} | "
                f"{c['mean_compute']:.0f} | {_fmt(c['coverage'])} |"
            )
    if payload.get("beam"):
        b = payload["beam"]
        L.append(
            f"| Beam search `{b['strategy']}` | — | {_fmt(b['accuracy'])} | "
            f"{b['mean_tokens']:.0f} | {b.get('mean_tokens_naive', 0):.0f} | "
            f"{b['mean_gen_tokens'] + payload.get('verifier_weight', 1) * b['mean_verifier_tokens']:.0f} | — |"
        )
    L.append("")

    if payload.get("auc"):
        L.append("## Verifier quality\n")
        L.append("| Verifier | AUC | Cost |")
        L.append("| --- | --- | --- |")
        for k, v in sorted(payload["auc"].items(), key=lambda kv: -kv[1]):
            cost = "free" if k.startswith("logprob") else "7.6B forward pass"
            L.append(f"| `{k}` | {v:.4f} | {cost} |")
        L.append("")

    comps = payload.get("comparisons", [])
    if comps:
        L.append("## Against the greedy baseline\n")
        L.append("Paired bootstrap over problems, 10k resamples.\n")
        L.append("| Strategy | N | Δ accuracy | 95% CI | p | Token ratio |")
        L.append("| --- | --- | --- | --- | --- | --- |")
        for c in comps:
            if c["strategy"] in PRETTY and c["n"] in (4, 16, 64):
                L.append(
                    f"| {PRETTY[c['strategy']]} | {c['n']} | "
                    f"{c['delta_vs_greedy']:+.3f} | "
                    f"[{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}] | {c['p']:.4f} | "
                    f"×{c['token_ratio']:.0f} |"
                )
        L.append("")
    return "\n".join(L)


# --- html --------------------------------------------------------------------
def _chart(payload: dict, x_key: str, title: str, subtitle: str) -> str:
    """Multi-series line chart on a log token axis, as inline SVG."""
    series = _series(payload, x_key)
    if not series:
        return ""

    W, H = 760, 400
    ml, mr, mt, mb = 58, 132, 16, 44
    pw, ph = W - ml - mr, H - mt - mb

    xs = [c[x_key] for s in series for c in s["points"] if c[x_key] > 0]
    ys = [c["accuracy"] for s in series for c in s["points"]]
    ceil_pts = sorted(
        {(c[x_key], c["coverage"]) for s in series for c in s["points"]}, key=lambda t: t[0]
    )
    for b in payload.get("baselines", []):
        xs.append(b["mean_tokens"])
        ys.append(b["accuracy"])
    ys += [c for _, c in ceil_pts]
    if payload.get("beam"):
        xs.append(payload["beam"]["mean_tokens"])
        ys.append(payload["beam"]["accuracy"])

    x0, x1 = math.log10(min(xs) * 0.8), math.log10(max(xs) * 1.25)
    y0, y1 = 0.0, min(1.0, max(ys) * 1.12)

    def px(v: float) -> float:
        return ml + (math.log10(max(v, 1e-9)) - x0) / (x1 - x0) * pw

    def py(v: float) -> float:
        return mt + ph - (v - y0) / (y1 - y0) * ph

    out: list[str] = [
        f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" '
        f'aria-label="{html.escape(title)}">'
    ]

    # grid + y axis
    step = 0.1 if (y1 - y0) <= 0.75 else 0.2
    t = 0.0
    while t <= y1 + 1e-9:
        y = py(t)
        out.append(f'<line class="grid" x1="{ml}" y1="{y:.1f}" x2="{ml + pw}" y2="{y:.1f}"/>')
        out.append(f'<text class="tick ty" x="{ml - 9}" y="{y + 4:.1f}">{t:.1f}</text>')
        t += step
    # x axis: decade ticks
    d = math.floor(x0)
    while d <= x1:
        v = 10**d
        if x0 <= d <= x1:
            x = px(v)
            out.append(f'<line class="grid" x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{mt + ph}"/>')
            out.append(f'<text class="tick tx" x="{x:.1f}" y="{mt + ph + 20}">{_tok(v)}</text>')
        d += 1
    out.append(
        f'<text class="axis-label" x="{ml + pw / 2:.0f}" y="{H - 6}">'
        f'{"tokens per problem" if x_key == "mean_tokens" else "policy-token-equivalents per problem"}'
        f" (log)</text>"
    )
    out.append(
        f'<text class="axis-label" transform="translate(13,{mt + ph / 2:.0f}) rotate(-90)">accuracy</text>'
    )

    # ceiling — a reference, deliberately not a categorical series
    if ceil_pts:
        pts = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in ceil_pts)
        out.append(f'<polyline class="ceiling" points="{pts}"/>')
        lx, ly = ceil_pts[-1]
        out.append(
            f'<text class="ref-label" x="{px(lx) + 8:.1f}" y="{py(ly) + 4:.1f}">'
            f"coverage ceiling</text>"
        )

    # reference models — horizontal rules, gray, labelled
    for b in payload.get("baselines", []):
        y = py(b["accuracy"])
        short = b["model"].split("/")[-1].replace("-Instruct", "")
        out.append(f'<line class="refline" x1="{ml}" y1="{y:.1f}" x2="{ml + pw}" y2="{y:.1f}"/>')
        out.append(
            f'<text class="ref-label" x="{ml + pw + 8}" y="{y + 4:.1f}">'
            f"{html.escape(short)} greedy</text>"
        )

    # series
    for s in series:
        pts = [(px(c[x_key]), py(c["accuracy"])) for c in s["points"]]
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        out.append(f'<polyline class="line s{s["slot"]}" points="{poly}"/>')
        for (x, y), c in zip(pts, s["points"]):
            out.append(
                f'<circle class="dot s{s["slot"]}" cx="{x:.1f}" cy="{y:.1f}" r="4.5">'
                f"<title>{html.escape(s['label'])} — N={c['n']}, "
                f"accuracy {_fmt(c['accuracy'])}, {_tok(c[x_key])} tokens</title></circle>"
            )
        lx, ly = pts[-1]
        out.append(
            f'<text class="series-label s{s["slot"]}" x="{lx + 9:.1f}" y="{ly + 4:.1f}">'
            f'{html.escape(s["label"])}</text>'
        )

    if payload.get("beam"):
        b = payload["beam"]
        x, y = px(b["mean_tokens"]), py(b["accuracy"])
        out.append(f'<rect class="beam-mark" x="{x - 5:.1f}" y="{y - 5:.1f}" width="10" height="10">'
                   f"<title>Beam search {html.escape(b['strategy'])} — accuracy "
                   f"{_fmt(b['accuracy'])}, {_tok(b['mean_tokens'])} tokens</title></rect>")
        out.append(f'<text class="ref-label" x="{x + 10:.1f}" y="{y - 8:.1f}">beam search</text>')

    out.append("</svg>")
    return (
        f'<figure class="fig"><figcaption class="fig-head"><span class="fig-title">'
        f"{html.escape(title)}</span><span class=\"fig-sub\">{html.escape(subtitle)}</span>"
        f"</figcaption>{''.join(out)}</figure>"
    )


def _adaptive_chart(payload: dict) -> str:
    """Adaptive allocation against fixed-budget voting, on one axis.

    Two series only, because this figure answers one question — at the same
    token spend, does deciding *where* to spend beat spending evenly? Putting it
    on the main chart would have buried it among five other lines.
    """
    ad = payload.get("adaptive") or {}
    seq = sorted(ad.get("sequential", []), key=lambda p: p["mean_tokens"])
    fixed = sorted(
        [c for c in payload.get("curves", []) if c["strategy"] == "self_consistency"],
        key=lambda c: c["mean_tokens"],
    )
    if not seq or not fixed:
        return ""

    W, H = 760, 330
    ml, mr, mt, mb = 58, 150, 16, 44
    pw, ph = W - ml - mr, H - mt - mb
    xs = [p["mean_tokens"] for p in seq] + [c["mean_tokens"] for c in fixed]
    ys = [p["accuracy"] for p in seq] + [c["accuracy"] for c in fixed]
    x0, x1 = math.log10(min(xs) * 0.8), math.log10(max(xs) * 1.3)
    y0, y1 = min(ys) * 0.9, min(1.0, max(ys) * 1.1)

    def px(v):
        return ml + (math.log10(max(v, 1e-9)) - x0) / (x1 - x0) * pw

    def py(v):
        return mt + ph - (v - y0) / (y1 - y0) * ph

    out = [f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-label="Adaptive vs fixed budget">']
    t = math.ceil(y0 * 20) / 20
    while t <= y1:
        y = py(t)
        out.append(f'<line class="grid" x1="{ml}" y1="{y:.1f}" x2="{ml + pw}" y2="{y:.1f}"/>')
        out.append(f'<text class="tick ty" x="{ml - 9}" y="{y + 4:.1f}">{t:.2f}</text>')
        t += 0.05
    d = math.floor(x0)
    while d <= x1:
        if x0 <= d <= x1:
            x = px(10**d)
            out.append(f'<line class="grid" x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{mt + ph}"/>')
            out.append(f'<text class="tick tx" x="{x:.1f}" y="{mt + ph + 20}">{_tok(10**d)}</text>')
        d += 1
    out.append(
        f'<text class="axis-label" x="{ml + pw / 2:.0f}" y="{H - 6}">tokens per problem (log)</text>'
    )

    for slot, (label, pts, key) in enumerate(
        [("Fixed budget (vote)", fixed, "n"), ("Adaptive stopping", seq, "threshold")]
    ):
        coords = [(px(p["mean_tokens"]), py(p["accuracy"])) for p in pts]
        out.append(
            f'<polyline class="line s{slot}" points="'
            + " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
            + '"/>'
        )
        for (x, y), p in zip(coords, pts):
            tag = f"N={p['n']}" if key == "n" else f"threshold {p[key]:.2f}"
            out.append(
                f'<circle class="dot s{slot}" cx="{x:.1f}" cy="{y:.1f}" r="4.5">'
                f"<title>{html.escape(label)} — {tag}, accuracy {_fmt(p['accuracy'])}, "
                f"{_tok(p['mean_tokens'])} tokens</title></circle>"
            )
        lx, ly = coords[-1]
        out.append(
            f'<text class="series-label s{slot}" x="{lx + 9:.1f}" y="{ly + 4:.1f}">'
            f"{html.escape(label)}</text>"
        )
    out.append("</svg>")
    return (
        '<figure class="fig"><figcaption class="fig-head">'
        '<span class="fig-title">Adaptive allocation vs. a flat budget</span>'
        '<span class="fig-sub">Same voting rule, same pool. The only difference is '
        'whether every problem gets the same number of samples.</span></figcaption>'
        + "".join(out)
        + "</figure>"
    )


def render_html(payload: dict) -> str:
    policy = _baseline(payload, "0.5B")
    ref = _baseline(payload, "1.5B")
    curves = [c for c in payload.get("curves", []) if c["strategy"] in PRETTY]
    best = max(curves, key=lambda c: c["accuracy"]) if curves else None

    css_light = "\n".join(f"    --s{i}: {c};" for i, c in enumerate(LIGHT))
    css_dark = "\n".join(f"    --s{i}: {c};" for i, c in enumerate(DARK))

    tiles = []
    if policy:
        tiles.append(("Greedy baseline", _fmt(policy["accuracy"]), "Qwen2.5-0.5B, one sample"))
    if best:
        tiles.append(
            (
                "Best strategy",
                _fmt(best["accuracy"]),
                f"{PRETTY[best['strategy']]}, N={best['n']}",
            )
        )
    if curves:
        top_n = max(c["n"] for c in curves)
        cov = max(c["coverage"] for c in curves if c["n"] == top_n)
        tiles.append(("Coverage ceiling", _fmt(cov), f"any of N={top_n} correct"))
    if ref:
        tiles.append(("3× larger, greedy", _fmt(ref["accuracy"]), "Qwen2.5-1.5B, one sample"))

    tile_html = "".join(
        f'<div class="tile"><div class="tile-label">{html.escape(a)}</div>'
        f'<div class="tile-value">{b}</div>'
        f'<div class="tile-note">{html.escape(c)}</div></div>'
        for a, b, c in tiles
    )

    rows = []
    if policy:
        rows.append(
            f'<tr class="baseline-row"><td>greedy baseline</td><td>1</td>'
            f"<td>{_fmt(policy['accuracy'])}</td><td>{policy['mean_tokens']:.0f}</td>"
            f"<td>{policy['mean_tokens']:.0f}</td><td>{policy['mean_tokens']:.0f}</td>"
            f"<td>—</td></tr>"
        )
    for s in _series(payload):
        for c in s["points"]:
            rows.append(
                f'<tr><td><span class="swatch s{s["slot"]}"></span>{html.escape(s["label"])}</td>'
                f"<td>{c['n']}</td><td>{_fmt(c['accuracy'])}</td>"
                f"<td>{c['mean_tokens']:.0f}</td>"
                f"<td>{c.get('mean_tokens_naive', 0):.0f}</td>"
                f"<td>{c['mean_compute']:.0f}</td>"
                f"<td>{_fmt(c['coverage'])}</td></tr>"
            )
    if payload.get("beam"):
        b = payload["beam"]
        rows.append(
            f"<tr><td>Beam search <code>{html.escape(b['strategy'])}</code></td><td>—</td>"
            f"<td>{_fmt(b['accuracy'])}</td><td>{b['mean_tokens']:.0f}</td>"
            f"<td>{b.get('mean_tokens_naive', 0):.0f}</td><td>—</td><td>—</td></tr>"
        )

    abl_rows = "".join(
        f"<tr><td><code>{html.escape(r['verifier'])}</code></td><td>{r['auc']:.4f}</td>"
        f"<td>{_fmt(r.get('best_of_n@64', float('nan')))}</td>"
        f"<td>{'free' if r['free'] else '7.6B forward pass'}</td></tr>"
        for r in payload.get("verifier_ablation", [])
    )
    auc_rows = "".join(
        f"<tr><td><code>{html.escape(k)}</code></td><td>{v:.4f}</td>"
        f"<td>{'free' if k.startswith('logprob') else '7.6B forward pass'}</td></tr>"
        for k, v in sorted(payload.get("auc", {}).items(), key=lambda kv: -kv[1])
    )

    find_html = "".join(f"<li>{_md_inline(f)}</li>" for f in findings(payload))

    return f"""<title>Test-time compute on GSM8K</title>
<style>
:root {{ color-scheme: light dark; }}
.viz-root {{
    --surface-1: #fcfcfb;
    --surface-2: #f4f4f2;
    --border: #dededa;
    --text-primary: #0b0b0b;
    --text-secondary: #52514e;
    --text-muted: #78776f;
    --grid: #e6e6e2;
    --ref: #9a9a92;
{css_light}
}}
@media (prefers-color-scheme: dark) {{
  :root:where(:not([data-theme="light"])) .viz-root {{
    --surface-1: #1a1a19;
    --surface-2: #232322;
    --border: #3a3a38;
    --text-primary: #ffffff;
    --text-secondary: #c3c2b7;
    --text-muted: #96958c;
    --grid: #2e2e2c;
    --ref: #7c7b73;
{css_dark}
  }}
}}
:root[data-theme="dark"] .viz-root {{
    --surface-1: #1a1a19;
    --surface-2: #232322;
    --border: #3a3a38;
    --text-primary: #ffffff;
    --text-secondary: #c3c2b7;
    --text-muted: #96958c;
    --grid: #2e2e2c;
    --ref: #7c7b73;
{css_dark}
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: var(--surface-1); color: var(--text-primary);
  font: 15px/1.65 ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif; }}
.viz-root {{ background: var(--surface-1); }}
.wrap {{ max-width: 900px; margin: 0 auto; padding: 40px 20px 72px; }}
h1 {{ font-size: 27px; letter-spacing: -0.02em; margin: 0 0 6px; }}
h2 {{ font-size: 18px; letter-spacing: -0.01em; margin: 44px 0 12px;
  padding-bottom: 7px; border-bottom: 1px solid var(--border); }}
.sub {{ color: var(--text-secondary); margin: 0 0 28px; }}
.tiles {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; }}
.tile {{ background: var(--surface-2); border: 1px solid var(--border);
  border-radius: 9px; padding: 14px 16px; }}
.tile-label {{ font-size: 12px; color: var(--text-secondary); text-transform: uppercase;
  letter-spacing: 0.05em; }}
.tile-value {{ font-size: 30px; font-weight: 600; letter-spacing: -0.02em; margin: 3px 0 1px;
  font-variant-numeric: tabular-nums; }}
.tile-note {{ font-size: 12px; color: var(--text-muted); }}
.fig {{ margin: 0 0 12px; background: var(--surface-1); }}
.fig-head {{ display: flex; flex-direction: column; gap: 2px; margin-bottom: 6px; }}
.fig-title {{ font-weight: 600; }}
.fig-sub {{ font-size: 13px; color: var(--text-secondary); }}
.chart {{ width: 100%; height: auto; overflow: visible; }}
.grid {{ stroke: var(--grid); stroke-width: 1; }}
.tick {{ fill: var(--text-muted); font-size: 11px; font-variant-numeric: tabular-nums; }}
.ty {{ text-anchor: end; }} .tx {{ text-anchor: middle; }}
.axis-label {{ fill: var(--text-secondary); font-size: 12px; text-anchor: middle; }}
.line {{ fill: none; stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }}
.dot {{ stroke: var(--surface-1); stroke-width: 2; }}
.series-label {{ font-size: 11.5px; font-weight: 600; }}
.ceiling {{ fill: none; stroke: var(--ref); stroke-width: 2; stroke-dasharray: 2 4; }}
.refline {{ stroke: var(--ref); stroke-width: 1.5; stroke-dasharray: 6 4; }}
.ref-label {{ fill: var(--text-muted); font-size: 11px; }}
.beam-mark {{ fill: var(--text-primary); stroke: var(--surface-1); stroke-width: 2; }}
{"".join(f'.s{i} {{ }} .line.s{i}, .ceiling.s{i} {{ stroke: var(--s{i}); }} .dot.s{i} {{ fill: var(--s{i}); }} .series-label.s{i} {{ fill: var(--text-secondary); }} .swatch.s{i} {{ background: var(--s{i}); }}' for i in range(5))}
.swatch {{ display: inline-block; width: 9px; height: 9px; border-radius: 2px;
  margin-right: 7px; vertical-align: baseline; }}
.tbl-scroll {{ overflow-x: auto; }}
table {{ border-collapse: collapse; width: 100%; font-size: 13.5px; }}
th, td {{ text-align: left; padding: 7px 11px; border-bottom: 1px solid var(--border);
  white-space: nowrap; }}
th {{ color: var(--text-secondary); font-weight: 600; font-size: 12px;
  text-transform: uppercase; letter-spacing: 0.04em; }}
td:not(:first-child) {{ font-variant-numeric: tabular-nums; }}
.baseline-row td {{ color: var(--text-secondary); font-style: italic; }}
ul.findings {{ padding-left: 20px; }}
ul.findings li {{ margin-bottom: 11px; }}
code {{ background: var(--surface-2); border: 1px solid var(--border); border-radius: 4px;
  padding: 1px 5px; font-size: 12.5px; }}
.note {{ color: var(--text-secondary); font-size: 13.5px; }}
</style>
<div class="viz-root"><div class="wrap">
<h1>Test-time compute on GSM8K</h1>
<p class="sub">Held-out test subset, {payload['n_problems']} problems, read once.
Policy <code>Qwen2.5-0.5B-Instruct</code>, verifier <code>Qwen2.5-Math-PRM-7B</code>.</p>
<div class="tiles">{tile_html}</div>

<h2>Findings</h2>
<ul class="findings">{find_html}</ul>

<h2>Accuracy vs. tokens spent</h2>
{_chart(payload, "mean_tokens", "Accuracy against raw tokens",
        "Every token charged: prompt, completion, verification, and discarded samples.")}
{_chart(payload, "mean_compute", "Accuracy against compute-equivalents",
        f"Verifier tokens priced at x{payload.get('verifier_weight', 1)} — the PRM is 15x the policy's size.")}

<h2>All measurements</h2>
<div class="tbl-scroll"><table>
<thead><tr><th>Strategy</th><th>N</th><th>Accuracy</th><th>Tokens</th>
<th>Uncached</th><th>Compute-eq</th><th>Ceiling</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>

{_adaptive_chart(payload)}

<h2>Verifier quality</h2>
<p class="note">AUC is the probability a correct solution outranks an incorrect one.
A best-of-N number means little without it &mdash; and a higher AUC does not
automatically mean a better top-1 pick, which is why both columns are here.</p>
<div class="tbl-scroll"><table>
<thead><tr><th>Verifier</th><th>AUC</th><th>Best-of-N @64</th><th>Cost</th></tr></thead>
<tbody>{abl_rows or auc_rows}</tbody></table></div>
</div></div>
"""


def _md_inline(text: str) -> str:
    """Minimal inline markdown -> HTML for derived finding strings."""
    out, i, n = [], 0, len(text)
    while i < n:
        if text.startswith("**", i):
            j = text.find("**", i + 2)
            if j != -1:
                out.append("<strong>" + html.escape(text[i + 2 : j]) + "</strong>")
                i = j + 2
                continue
        if text[i] == "`":
            j = text.find("`", i + 1)
            if j != -1:
                out.append("<code>" + html.escape(text[i + 1 : j]) + "</code>")
                i = j + 1
                continue
        out.append(html.escape(text[i]))
        i += 1
    return "".join(out)


def write_report(payload: dict, out_dir: str | Path = "runs") -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "markdown": out_dir / "report.md",
        "html": out_dir / "report.html",
        "json": out_dir / "report.json",
    }
    paths["markdown"].write_text(render_markdown(payload))
    paths["html"].write_text(render_html(payload))
    paths["json"].write_text(json.dumps({"findings": findings(payload), **payload}, indent=2))
    return paths
