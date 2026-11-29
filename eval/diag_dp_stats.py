"""
After `diag_run --name dp --pairs all --cfg mainpose=...`: how often the
multi-person bugs fire on the 100 Fashionpedia pairs, and what fixing them
does to colour dE, split by whether the pair was affected. No GPU.

    python -m eval.diag_dp_stats [--cfg mainpose] [--name dp]
"""

from __future__ import annotations

import argparse
import json

import cv2
import numpy as np

from eval import diag_lib as L


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="dp")
    ap.add_argument("--cfg", default="mainpose")
    args = ap.parse_args()
    P = L.pairs()
    root = L.OUT / f"diag_{args.name}"
    de = json.loads((root / "summary.json").read_text())[args.cfg]["per_pair"]
    rows = []
    for n, r in sorted(P.items()):
        d = root / args.cfg / str(n)
        if not (d / "stats.json").exists():
            continue
        info = json.loads((d / "stats.json").read_text())["info"]
        areas = info.get("dp_areas", [])
        # upstream keeps only the LAST detection: wrong whenever that is not the biggest one
        dp_wrong = len(areas) > 1 and info["dp_pick"] != len(areas) - 1
        new = cv2.imread(str(d / "mask.png"), 0) > 127
        old = cv2.resize(cv2.imread(str(L.BASE / r["dir"] / "mask.png"), 0), (new.shape[1], new.shape[0])) > 127
        iou = (new & old).sum() / max((new | old).sum(), 1)
        rows.append({"n": n, "dp_n": len(areas), "dp_wrong": dp_wrong, "dp_none": len(areas) == 0,
                     "bodies": info.get("op_bodies", 0), "mask_iou": float(iou),
                     "base": r["colour_de"], "new": de[str(n)]})

    def show(label, sel):
        if not sel:
            return
        b, w = np.array([x["base"] for x in sel]), np.array([x["new"] for x in sel])
        print(f"{label:<46} n={len(sel):3d}  dE median {np.median(b):5.1f} -> {np.median(w):5.1f}   "
              f"mean {b.mean():5.1f} -> {w.mean():5.1f}   >20: {(b > 20).sum():2d} -> {(w > 20).sum():2d}")

    show("all pairs", rows)
    show("DensePose: wrong person was used (bug fired)", [x for x in rows if x["dp_wrong"]])
    show("DensePose: >1 detection but last = biggest", [x for x in rows if x["dp_n"] > 1 and not x["dp_wrong"]])
    show("DensePose: exactly one detection", [x for x in rows if x["dp_n"] == 1])
    show("DensePose: nobody detected", [x for x in rows if x["dp_none"]])
    show("OpenPose: >1 body", [x for x in rows if x["bodies"] > 1])
    show("OpenPose: >1 body and mask changed (IoU<0.9)", [x for x in rows if x["bodies"] > 1 and x["mask_iou"] < 0.9])
    show("neither bug (1 detection, 1 body)", [x for x in rows if x["dp_n"] <= 1 and x["bodies"] <= 1])
    print("\npairs where the wrong DensePose person was used:", [x["n"] for x in rows if x["dp_wrong"]])
    print("pairs with >1 OpenPose body and a changed mask:",
          [(x["n"], round(x["mask_iou"], 2)) for x in rows if x["bodies"] > 1 and x["mask_iou"] < 0.9])
    print("biggest gains:", [(x["n"], round(x["base"]), round(x["new"])) for x in sorted(rows, key=lambda x: x["new"] - x["base"])[:12]])
    print("regressions:  ", [(x["n"], round(x["base"]), round(x["new"])) for x in sorted(rows, key=lambda x: x["base"] - x["new"])[:8]])
    print("still > 20:   ", [(x["n"], round(x["new"])) for x in sorted(rows, key=lambda x: -x["new"]) if x["new"] > 20])
    (root / f"stats_{args.cfg}.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
