"""
Seed variance and what "generate k seeds, keep the best colour match" would
buy. Reads diag_run experiments that have the same pairs under several seed
configs. No GPU.

    python -m eval.diag_seeds --name colour --cfgs base,seed2,seed3
"""

from __future__ import annotations

import argparse
import itertools

import numpy as np

from eval import diag_lib as L


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="colour")
    ap.add_argument("--cfgs", default="base,seed2,seed3")
    args = ap.parse_args()
    P = L.pairs()
    cfgs = args.cfgs.split(",")
    root = L.OUT / f"diag_{args.name}"
    nums = sorted(int(d.name) for d in (root / cfgs[0]).iterdir() if all((root / c / d.name / "result.png").exists() for c in cfgs))
    de = np.array([[L.colour_de(P[n], (root / c / str(n) / "result.png").read_bytes(), (root / c / str(n) / "mask.png").read_bytes())
                    for c in cfgs] for n in nums])
    print(f"{len(nums)} pairs x {len(cfgs)} seeds")
    for n, row in zip(nums, de):
        print(f"  #{n:<3} " + "  ".join(f"{v:5.1f}" for v in row) + f"   range {row.max() - row.min():4.1f}")
    print(f"per-pair range across seeds: median {np.median(de.max(1) - de.min(1)):.1f}, mean {(de.max(1) - de.min(1)).mean():.1f}, "
          f"max {(de.max(1) - de.min(1)).max():.1f}")
    print(f"one seed       : mean dE {de.mean():.2f}, share > 20: {(de > 20).mean():.0%}")
    for k in range(2, len(cfgs) + 1):
        best = np.array([[row[list(c)].min() for c in itertools.combinations(range(len(cfgs)), k)] for row in de])
        print(f"best of {k} seeds: mean dE {best.mean():.2f}, share > 20: {(best > 20).mean():.0%}  (cost x{k})")


if __name__ == "__main__":
    main()
