"""
Look at the baseline Fashionpedia run: person | repaint mask over person |
garment | result, for chosen pair numbers (default: the 16 worst by colour dE
plus a spread of mid-range ones). No GPU.

    python -m eval.diag_baseline_montage [--pairs 96,10,61]
"""

from __future__ import annotations

import argparse

from eval import diag_lib as L


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="")
    ap.add_argument("--name", default="")
    args = ap.parse_args()
    P = L.pairs()
    by_de = sorted(P.values(), key=lambda r: -(r["colour_de"] or 0))
    if args.pairs:
        sets = {args.name or "picked": [P[int(n)] for n in args.pairs.split(",")]}
    else:
        sets = {"worst": by_de[:16], "mid": by_de[16:60:3], "good": by_de[60::5]}
    for name, rows in sets.items():
        for page, start in enumerate(range(0, len(rows), 4), 1):
            cells = []
            for r in rows[start : start + 4]:
                person = L.fit(L.imread(L.person_bytes(r)))
                d = L.BASE / r["dir"]
                mask = L.imread(d / "mask.png", 0) > 127
                cells.append([
                    L.tile(person, f"#{r['n']} dE {r['colour_de']:.0f}"),
                    L.tile(L.overlay(person, mask), (d / "applied.json").read_text()[:40]),
                    L.tile(L.imread(L.cloth_bytes(r))),
                    L.tile(L.imread(d / "result.png")),
                ])
            print(L.grid(cells, L.OUT / "diag_baseline" / f"{name}_{page}.jpg"))


if __name__ == "__main__":
    main()
