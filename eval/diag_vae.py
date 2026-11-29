"""
Does the VAE round trip shift garment colour? Encode + decode each store
garment alone (exactly as the reference branch sees it: cropped, fitted to
768x1024, fp16 VAE) and measure CIE76 dE between the garment pixels before
and after. Also takes extra image files (e.g. the user's own garment photo).

    python -m eval.diag_vae --pairs first:40 [--extra top.jpg]

Prints dE of the median colour (what colour_de measures) and the mean
per-pixel dE, split by garment lightness. Writes eval/results/diag_vae/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from eval import diag_lib as L
from eval.diag_run import pick

OUT = L.OUT / "diag_vae"


def lab(img):
    x = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    return np.stack([x[..., 0] * 100 / 255, x[..., 1] - 128, x[..., 2] - 128], -1)


def fg_mask(img):
    """Garment = what differs from the border colour, eroded so edges don't count."""
    b = 8
    border = np.concatenate([img[:b].reshape(-1, 3), img[-b:].reshape(-1, 3), img[:, :b].reshape(-1, 3), img[:, -b:].reshape(-1, 3)])
    m = (np.abs(img.astype(np.int16) - np.median(border, 0)).sum(2) > 40).astype(np.uint8)
    return cv2.erode(m, np.ones((9, 9), np.uint8)) > 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="first:40")
    ap.add_argument("--extra", action="append", default=[])
    args = ap.parse_args()
    P = L.pairs()
    items = {f"cloth_{n}": L.cloth_bytes(P[n]) for n in pick(args.pairs)}
    items.update({Path(e).stem: Path(e).read_bytes() for e in args.extra})
    todo = [k for k in items if not (OUT / k / "mode.png").exists()]
    if todo:
        import modal

        from eval.diag_app import Diag
        from modal_app.leffa_app import app

        with modal.enable_output(), app.run():
            for k, res in zip(todo, Diag().vae_roundtrip.map([items[k] for k in todo])):
                (OUT / k).mkdir(parents=True, exist_ok=True)
                for name in ("input", "mode", "sample"):
                    (OUT / k / f"{name}.png").write_bytes(res[name])
    rows = []
    for k in items:
        a, b, c = (cv2.imread(str(OUT / k / f"{n}.png")) for n in ("input", "mode", "sample"))
        m = fg_mask(a)
        if m.mean() < 0.02:
            continue
        la, lb, lc = lab(a), lab(b), lab(c)
        med = lambda x: np.median(x[m], 0)  # noqa: E731
        rows.append({"k": k, "L": float(med(la)[0]), "chroma": float(np.hypot(*med(la)[1:])),
                     "de_median_mode": float(np.linalg.norm(med(la) - med(lb))),
                     "de_median_sample": float(np.linalg.norm(med(la) - med(lc))),
                     "de_pixel_mode": float(np.linalg.norm(la - lb, axis=-1)[m].mean()),
                     "dL": float(med(lb)[0] - med(la)[0]), "da": float(med(lb)[1] - med(la)[1]),
                     "db": float(med(lb)[2] - med(la)[2])})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "vae.json").write_text(json.dumps(rows, indent=1))

    def show(label, sel):
        if sel:
            f = lambda key: np.array([r[key] for r in sel])  # noqa: E731
            print(f"{label:<24} n={len(sel):3d}  dE of median colour: median {np.median(f('de_median_mode')):.2f} "
                  f"max {f('de_median_mode').max():.2f} (sampled latent: median {np.median(f('de_median_sample')):.2f})   "
                  f"per-pixel dE mean {f('de_pixel_mode').mean():.2f}   shift dL {f('dL').mean():+.2f} da {f('da').mean():+.2f} db {f('db').mean():+.2f}")

    show("all garments", rows)
    show("dark (L < 30)", [r for r in rows if r["L"] < 30])
    show("mid (30-70)", [r for r in rows if 30 <= r["L"] < 70])
    show("light (L >= 70)", [r for r in rows if r["L"] >= 70])
    show("saturated (chroma>25)", [r for r in rows if r["chroma"] > 25])
    for r in rows:
        if not r["k"].startswith("cloth_"):
            print(r)


if __name__ == "__main__":
    main()
