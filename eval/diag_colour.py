"""
Colour fidelity by garment type. No GPU itself; two modes:

    python -m eval.diag_colour --select 5
        prints pair numbers for a colour study: pairs the multi-person bugs
        do not touch (needs eval/results/diag_dp/stats_mainpose.json), up to N
        per bucket - dark neutral (black), dark coloured (navy/teal/wine),
        mid saturated, light.
    python -m eval.diag_colour --analyse colour
        reads a diag_run experiment (eval/results/diag_colour/<cfg>/<pair>/) and
        prints, per config and bucket, colour dE and the signed Lab shift of
        the repainted core relative to the garment (dL < 0 = came out darker,
        dC < 0 = less saturated), plus hue error in degrees for coloured ones.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from eval import diag_lib as L


def bucket(lab) -> str:
    Lv, c = lab[0], float(np.hypot(lab[1], lab[2]))
    if Lv < 35:
        return "dark-colour" if c > 8 else "dark-neutral"
    if Lv >= 72 and c < 15:
        return "light"
    return "mid-saturated" if c > 20 else "mid-neutral"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", type=int, default=0)
    ap.add_argument("--analyse", default="")
    ap.add_argument("--pairs", default="")
    args = ap.parse_args()
    P = L.pairs()
    if args.select:
        stats = json.loads((L.OUT / "diag_dp" / "stats_mainpose.json").read_text())
        clean = [s["n"] for s in stats if s["dp_n"] == 1 and s["bodies"] <= 1 and s["new"] < 20]
        groups: dict[str, list] = {}
        for n in clean:
            lab = L.garment_lab(P[n])
            groups.setdefault(bucket(lab), []).append((n, [round(float(v), 1) for v in lab]))
        chosen = []
        for b, items in sorted(groups.items()):
            print(b, len(items), items[: args.select])
            chosen += [n for n, _ in items[: args.select]]
        print(",".join(str(n) for n in chosen))
        return

    root = L.OUT / f"diag_{args.analyse}"
    cfgs = sorted(d.name for d in root.iterdir() if d.is_dir())
    rows = {}
    for c in cfgs:
        for d in sorted((root / c).iterdir()):
            if not (d / "result.png").exists():
                continue
            n = int(d.name)
            g = L.garment_lab(P[n])
            r = L.result_lab((d / "result.png").read_bytes(), (d / "mask.png").read_bytes())
            cg, cr = np.hypot(g[1], g[2]), np.hypot(r[1], r[2])
            hue = np.degrees(np.arctan2(r[2], r[1]) - np.arctan2(g[2], g[1]))
            hue = (hue + 180) % 360 - 180
            rows.setdefault(c, []).append({"n": n, "bucket": bucket(g), "de": float(np.linalg.norm(g - r)),
                                           "dL": float(r[0] - g[0]), "dC": float(cr - cg),
                                           "dab": float(np.hypot(r[1] - g[1], r[2] - g[2])),
                                           "hue": float(hue) if cg > 8 else None})
    keep = {int(x) for x in args.pairs.split(",")} if args.pairs else None
    buckets = ["all", "dark-neutral", "dark-colour", "mid-saturated", "mid-neutral", "light"]
    for b in buckets:
        print(f"\n== {b} ==")
        for c in cfgs:
            sel = [r for r in rows[c] if (b == "all" or r["bucket"] == b) and (keep is None or r["n"] in keep)]
            if not sel:
                continue
            f = lambda k: np.array([r[k] for r in sel])  # noqa: E731
            hues = [abs(r["hue"]) for r in sel if r["hue"] is not None]
            print(f"{c:>10} n={len(sel):2d}  dE median {np.median(f('de')):5.1f} mean {f('de').mean():5.1f} max {f('de').max():5.1f} | "
                  f"dL {f('dL').mean():+5.1f}  dChroma {f('dC').mean():+5.1f}  d(a,b) {f('dab').mean():4.1f}"
                  + (f"  |hue err| {np.mean(hues):4.1f} deg" if hues else ""))
    (root / "colour.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
