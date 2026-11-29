"""
Generic experiment runner: chosen Fashionpedia pairs x named configurations.

    python -m eval.diag_run --name dp --pairs 96,10,52 \
        --cfg 'base={}' --cfg 'main={"knobs":{"dp":"main"}}' \
        --cfg 's50={"steps":50}' --cfg 'g35={"scale":3.5}'

A config is JSON: "knobs" goes to the diagnostics loop (eval/diag_app.py),
"mask_from" names a function in eval/diag_masks.py that builds a custom mask,
everything else is a Leffa.generate keyword (steps defaults to 30, the
website's value). --pairs also takes "all", "first:N" or "worst:N".

Writes eval/results/diag_<name>/<cfg>/<pair>/..., sheet_*.jpg (person | garment
| baseline | one column per config, colour dE in the corner) and summary.json;
prints dE per pair and per-config median / mean / share > 20.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from eval import diag_lib as L


def pick(spec: str) -> list[int]:
    P = L.pairs()
    if spec == "all":
        return sorted(P)
    if spec.startswith("first:"):
        return sorted(P)[: int(spec[6:])]
    if spec.startswith("worst:"):
        return [r["n"] for r in sorted(P.values(), key=lambda r: -(r["colour_de"] or 0))[: int(spec[6:])]]
    return [int(n) for n in spec.split(",") if n]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--cfg", action="append", required=True)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--no-sheets", action="store_true")
    ap.add_argument("--tag", default="", help="suffix for summary/sheet file names, to keep an earlier set")
    args = ap.parse_args()
    P = L.pairs()
    nums = pick(args.pairs)
    cfgs = {}
    for c in args.cfg:
        label, _, body = c.partition("=")
        cfgs[label] = json.loads(body or "{}")

    jobs = []
    for label, cfg in cfgs.items():
        cfg = dict(cfg)
        knobs = cfg.pop("knobs", None)
        mask_from = cfg.pop("mask_from", None)
        cfg.setdefault("steps", 30)
        for n in nums:
            kw = dict(cfg)
            if mask_from:
                from eval import diag_masks

                kw["mask"] = getattr(diag_masks, mask_from)(n)
            jobs.append({"key": f"{label}/{n}", "cfg": label, "n": n, "person": L.person_bytes(P[n]),
                         "cloth": L.cloth_bytes(P[n]), "kwargs": kw, "knobs": knobs})
    name = f"diag_{args.name}"
    L.run_jobs(name, jobs, args.concurrency)

    de = {label: {} for label in cfgs}
    for j in jobs:
        if "result" in j:
            de[j["cfg"]][j["n"]] = L.colour_de(P[j["n"]], j["result"].read_bytes(), j["mask"].read_bytes())
    print("pair  base  " + "  ".join(f"{c:>8}" for c in cfgs))
    for n in nums:
        print(f"#{n:<4} {P[n]['colour_de']:5.1f} " + "  ".join(f"{de[c].get(n, float('nan')):8.1f}" for c in cfgs))
    summary = {}
    base = np.array([P[n]["colour_de"] for n in nums])
    print(f"{'baseline':>10}: median {np.median(base):5.1f}  mean {base.mean():5.1f}  >20: {(base > 20).mean():.0%}")
    for c in cfgs:
        v = np.array([de[c][n] for n in nums if n in de[c]])
        if len(v):
            summary[c] = {"n": len(v), "median": float(np.median(v)), "mean": float(v.mean()),
                          "over20": float((v > 20).mean()), "per_pair": de[c]}
            print(f"{c:>10}: median {np.median(v):5.1f}  mean {v.mean():5.1f}  >20: {(v > 20).mean():.0%}  (n={len(v)})")
    (L.OUT / name / f"summary{args.tag}.json").write_text(json.dumps(summary, indent=1))

    if args.no_sheets:
        return
    size = (240, 320)
    for page, start in enumerate(range(0, len(nums), 6), 1):
        rows = []
        for n in nums[start : start + 6]:
            r = P[n]
            row = [L.tile(L.imread(L.person_bytes(r)), f"#{n}", size), L.tile(L.imread(L.cloth_bytes(r)), "", size),
                   L.tile(L.imread(L.BASE / r["dir"] / "result.png"), f"baseline {r['colour_de']:.0f}", size)]
            for c in cfgs:
                p = L.OUT / name / c / str(n) / "result.png"
                row.append(L.tile(L.imread(p) if p.exists() else None, f"{c} {de[c].get(n, float('nan')):.0f}", size))
            rows.append(row)
        print(L.grid(rows, L.OUT / name / f"sheet{args.tag}_{page:02d}.jpg"))


if __name__ == "__main__":
    main()
