"""Python port of the dataviz skill's palette validator (no node on this cluster).

Same thresholds, same OKLab math, same Machado-Oliveira-Fernandes (2009) CVD
transforms at severity 1.0. Ported rather than skipped because the rule is to
compute colourblind-safety, not to eyeball it.

    python3 scripts/validate_palette.py "#2a78d6,#eb6834,..." --mode light
"""

from __future__ import annotations

import argparse
import math
import sys

BAND = {"light": (0.43, 0.77), "dark": (0.48, 0.67)}  # OKLCH L
CHROMA_FLOOR = 0.10
CVD_TARGET, CVD_FLOOR = 8.0, 6.0   # OKLab dE x100, min(protan, deutan)
NORMAL_FLOOR = 15.0                # hard gate, unsimulated vision
CONTRAST_MIN = 3.0                 # WCAG vs surface
DEFAULT_SURFACE = {"light": "#fcfcfb", "dark": "#1a1a19"}

MACHADO = {
    "protan": [[0.152286, 1.052583, -0.204868],
               [0.114503, 0.786281, 0.099216],
               [-0.003882, -0.048116, 1.051998]],
    "deutan": [[0.367322, 0.860646, -0.227968],
               [0.280085, 0.672501, 0.047413],
               [-0.011820, 0.042940, 0.968881]],
    "tritan": [[1.255528, -0.076749, -0.178779],
               [-0.078411, 0.930809, 0.147602],
               [0.004733, 0.691367, 0.303900]],
}


def hex2srgb(h: str) -> list[float]:
    h = h.strip().lstrip("#")
    return [int(h[i : i + 2], 16) / 255 for i in (0, 2, 4)]


def s2lin(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def lin(h: str) -> list[float]:
    return [s2lin(c) for c in hex2srgb(h)]


def rel_lum(h: str) -> float:
    r, g, b = lin(h)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: str, b: str) -> float:
    hi, lo = sorted((rel_lum(a), rel_lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def oklab_from_lin(rgb) -> tuple[float, float, float]:
    r, g, b = rgb
    l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b) ** (1 / 3)
    m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b) ** (1 / 3)
    s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b) ** (1 / 3)
    return (
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
    )


def oklch(h: str) -> tuple[float, float]:
    L, a, b = oklab_from_lin(lin(h))
    return L, math.hypot(a, b)


def simulate(h: str, kind: str) -> list[float]:
    r, g, b = lin(h)
    M = MACHADO[kind]
    return [min(1.0, max(0.0, M[i][0] * r + M[i][1] * g + M[i][2] * b)) for i in range(3)]


def delta_e(h1: str, h2: str, kind: str | None = None) -> float:
    a = oklab_from_lin(simulate(h1, kind) if kind else lin(h1))
    b = oklab_from_lin(simulate(h2, kind) if kind else lin(h2))
    return 100 * math.dist(a, b)


def validate(palette: list[str], mode: str = "light", surface: str | None = None,
             pairs: str = "adjacent") -> bool:
    surface = surface or DEFAULT_SURFACE[mode]
    lo, hi = BAND[mode]
    ok = True
    rows: list[tuple[str, str, str]] = []

    off = [(c, round(oklch(c)[0], 3)) for c in palette if not (lo <= oklch(c)[0] <= hi)]
    ok &= not off
    rows.append(("Lightness band", "FAIL" if off else "pass",
                 f"outside: {off}" if off else f"all {len(palette)} inside L {lo}-{hi}"))

    lowc = [(c, round(oklch(c)[1], 3)) for c in palette if oklch(c)[1] < CHROMA_FLOOR]
    ok &= not lowc
    rows.append(("Chroma floor", "FAIL" if lowc else "pass",
                 f"under {CHROMA_FLOOR}: {lowc}" if lowc else f"all >= {CHROMA_FLOOR}"))

    n = len(palette)
    if pairs == "all":
        pairlist = [(i, j) for i in range(n) for j in range(i + 1, n)]
    else:
        pairlist = [(i, i + 1) for i in range(n - 1)]

    cvd = [(min(delta_e(palette[i], palette[j], "protan"),
                delta_e(palette[i], palette[j], "deutan")), palette[i], palette[j])
           for i, j in pairlist]
    worst_cvd = min(cvd) if cvd else (99.0, "", "")
    state = "pass" if worst_cvd[0] >= CVD_TARGET else ("WARN" if worst_cvd[0] >= CVD_FLOOR else "FAIL")
    ok &= state != "FAIL"
    rows.append((f"CVD dE ({pairs})", state,
                 f"worst {worst_cvd[0]:.1f} [{worst_cvd[1]} vs {worst_cvd[2]}] target>={CVD_TARGET}"))

    tri = min((delta_e(palette[i], palette[j], "tritan") for i, j in pairlist), default=99.0)
    rows.append(("Tritan dE", "pass" if tri >= CVD_FLOOR else "WARN", f"worst {tri:.1f}"))

    nrm = [(delta_e(palette[i], palette[j]), palette[i], palette[j]) for i, j in pairlist]
    worst_nrm = min(nrm) if nrm else (99.0, "", "")
    ok &= worst_nrm[0] >= NORMAL_FLOOR
    rows.append(("Normal-vision floor", "pass" if worst_nrm[0] >= NORMAL_FLOOR else "FAIL",
                 f"worst {worst_nrm[0]:.1f} [{worst_nrm[1]} vs {worst_nrm[2]}] floor>={NORMAL_FLOOR}"))

    low = [(c, round(contrast(c, surface), 2)) for c in palette if contrast(c, surface) < CONTRAST_MIN]
    rows.append(("Contrast vs surface", "WARN" if low else "pass",
                 f"relief rule applies (direct labels or table): {low}" if low
                 else f"all >= {CONTRAST_MIN}:1 on {surface}"))

    print(f"\n=== {mode} mode, surface {surface}, pairs={pairs} ===")
    for name, state, detail in rows:
        print(f"  {state:<4} {name:<22} {detail}")
    print(f"  => {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("palette")
    ap.add_argument("--mode", default="light", choices=["light", "dark"])
    ap.add_argument("--surface", default=None)
    ap.add_argument("--pairs", default="adjacent", choices=["adjacent", "all"])
    a = ap.parse_args()
    colors = [c.strip() for c in a.palette.split(",") if c.strip()]
    sys.exit(0 if validate(colors, a.mode, a.surface, a.pairs) else 1)
