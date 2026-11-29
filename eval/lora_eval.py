"""
Evaluate a LoRA checkpoint from modal_app/train_lora.py on both test sets:

  fashionpedia  everyday photos, colour_de (eval/street_eval.py) - what the
                colour-aug run is meant to improve
  viton         VITON-HD studio pairs, paired SSIM / LPIPS (eval/leffa_eval.py)
                - the regression check

    python -m eval.lora_eval --lora colour-aug/step_3750 --n 30
    python -m eval.lora_eval --lora colour-aug --n 100 --sets fashionpedia
    python -m eval.lora_eval --lora "" --n 30          # no LoRA, same pairs

Why not street_eval directly: Leffa.run grows the mask below the hips whenever
a LoRA is set (LORA_EXTEND, for the mask-aug adapter), and street_eval has no
way to turn that off. An adapter trained without mask extension - colour-aug -
must be run with the mask as stock Leffa builds it, so this script passes
extend=--extend (default 0) on every call. Nothing else about either eval
changes: same pairs, same steps, same metrics, same output layout.

Results go to eval/results/<name>_fashionpedia/ and eval/results/<name>_viton/
(<name> defaults to the LoRA name with / replaced by _), and a table of the
run against the no-LoRA baselines over the same pairs is printed and written
to eval/results/<name>_summary.json. Baselines: the --lora "" run of this
script (no_lora_fashionpedia, no_lora_viton) if it has been made, else
eval/results/fashionpedia_eval and eval/results/leffa_eval.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from eval import leffa_eval, street_eval

RESULTS = Path("eval/results")


def with_extend(leffa_cls, extend: float):
    """Stands in for the Leffa class inside street_eval: Leffa(lora=...) as
    usual, but every .run.remote(...) also gets extend=."""

    def make(**kwargs):
        leffa = leffa_cls(**kwargs)

        def remote(*args, **kw):
            return leffa.run.remote(*args, **{"extend": extend, **kw})

        return SimpleNamespace(run=SimpleNamespace(remote=remote))

    return make


def load(*paths: Path) -> dict | None:
    """The first of `paths` that exists."""
    return next((json.loads(p.read_text()) for p in paths if p.exists()), None)


def colour_summary(metrics: dict | None, pairs: set | None = None) -> dict | None:
    """Colour delta E over `pairs` ((person, cloth) keys; None = all)."""
    if metrics is None:
        return None
    rows = [r for r in metrics["per_pair"] if r["colour_de"] is not None
            and (pairs is None or (r["person"], r["cloth"]) in pairs)]
    if not rows:
        return None
    de = np.array([r["colour_de"] for r in rows])
    return {"pairs": len(rows), "de_median": float(np.median(de)), "de_mean": float(de.mean()),
            "off_share": float((de > 20).mean()), "de_p90": float(np.percentile(de, 90))}


def paired_summary(metrics: dict | None, people: set | None = None) -> dict | None:
    if metrics is None:
        return None
    rows = [r for r in metrics["per_pair"] if people is None or r["person"] in people]
    if not rows:
        return None
    return {"pairs": len(rows), "ssim": float(np.mean([r["ssim"] for r in rows])),
            "lpips": float(np.mean([r["lpips"] for r in rows]))}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Colour + regression eval of a LoRA checkpoint.")
    parser.add_argument("--lora", required=True, help='e.g. colour-aug/step_3750, colour-aug (latest), "" (none)')
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--extend", type=float, default=0.0,
                        help="mask growth below the hips; 0 = the mask stock Leffa uses")
    parser.add_argument("--name", default="", help="results prefix (default: the LoRA name)")
    parser.add_argument("--sets", default="fashionpedia,viton")
    parser.add_argument("--baseline-fashionpedia", default="no_lora_fashionpedia,fashionpedia_eval",
                        help="results dirs to compare with, first one that exists")
    parser.add_argument("--baseline-viton", default="no_lora_viton,leffa_eval")
    args = parser.parse_args(argv)
    name = args.name or (args.lora.replace("/", "_") if args.lora else "no_lora")
    sets = args.sets.split(",")
    summary = {"lora": args.lora, "extend": args.extend}

    if "fashionpedia" in sets:
        leffa_cls = street_eval.Leffa
        street_eval.Leffa = with_extend(leffa_cls, args.extend)
        try:
            street_eval.main(["--dataset", "fashionpedia", "--n", str(args.n),
                              "--lora", args.lora, "--name", f"{name}_fashionpedia"])
        finally:
            street_eval.Leffa = leffa_cls
        run = load(RESULTS / f"{name}_fashionpedia" / "metrics.json")
        pairs = {(r["person"], r["cloth"]) for r in run["per_pair"] if r["colour_de"] is not None}
        base = load(*(RESULTS / b / "metrics.json" for b in args.baseline_fashionpedia.split(",")))
        summary["fashionpedia"] = {"run": colour_summary(run), "baseline": colour_summary(base, pairs)}

    if "viton" in sets:
        leffa_eval.main(["--n", str(args.n), "--lora", args.lora, "--extend", str(args.extend),
                         "--name", f"{name}_viton"])
        run = load(RESULTS / f"{name}_viton" / "metrics.json")
        people = {r["person"] for r in run["per_pair"]}
        base = load(*(RESULTS / b / "metrics.json" for b in args.baseline_viton.split(",")))
        summary["viton"] = {"run": paired_summary(run), "baseline": paired_summary(base, people)}

    (RESULTS / f"{name}_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n{args.lora or 'no LoRA'}, extend {args.extend}  (baseline = no LoRA, same pairs)")
    for key, fmt in (("fashionpedia", "dE median {de_median:.1f}  mean {de_mean:.1f}  p90 {de_p90:.1f}  "
                                      "off (>20) {off_share:.0%}  [{pairs} pairs]"),
                     ("viton", "SSIM {ssim:.3f}  LPIPS {lpips:.3f}  [{pairs} pairs]")):
        for who in ("run", "baseline"):
            row = summary.get(key, {}).get(who)
            if key in summary:
                print(f"  {key:13s} {who:9s} " + (fmt.format(**row) if row else "not found"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
