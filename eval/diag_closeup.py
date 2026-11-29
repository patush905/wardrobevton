"""
Full-resolution close-up of baseline pairs: person with the mask outline |
masked input the model saw (grey inside the mask) | result. No GPU.

    python -m eval.diag_closeup --pairs 96,10
"""

from __future__ import annotations

import argparse

import cv2
import numpy as np

from eval import diag_lib as L


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    args = ap.parse_args()
    P = L.pairs()
    for n in args.pairs.split(","):
        r = P[int(n)]
        d = L.BASE / r["dir"]
        person = L.fit(L.imread(L.person_bytes(r)))
        mask = L.imread(d / "mask.png", 0) > 127
        res = cv2.resize(L.imread(d / "result.png"), (L.W, L.H))
        outline = person.copy()
        cnt, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(outline, cnt, -1, (0, 0, 255), 2)
        masked = person.copy()
        masked[mask] = 127
        # crop to the mask's bounding box plus a margin
        ys, xs = np.where(mask)
        y0, y1 = max(ys.min() - 60, 0), min(ys.max() + 60, L.H)
        x0, x1 = max(xs.min() - 60, 0), min(xs.max() + 60, L.W)
        row = [im[y0:y1, x0:x1] for im in (outline, masked, res)]
        print(L.grid([row], L.OUT / "diag_baseline" / f"closeup_{n}.jpg"))


if __name__ == "__main__":
    main()
