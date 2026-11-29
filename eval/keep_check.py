"""
One try-on with a user keep mask, to check keep + hands still line up.

    python -m eval.keep_check                       # person.jpg + top.jpg from the repo root
    python -m eval.keep_check --box 0.42,0.28,0.60,0.40

Paints a keep rectangle (fractions of the photo: x0,y0,x1,y1) over the chest,
runs the try-on with the fixes on and with hands_clean off, and writes to
eval/results/keep_check/: the results, the masks, and sheet.jpg (person with
keep outlined | garment | hands_clean off | on | on, 3x zoom on the keep box).
Prints how far the result is from the photo inside keep, on its rim and just
outside it (mean absolute difference, 0-255).
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import cv2
import modal
import numpy as np
from PIL import Image

from modal_app.leffa_app import Leffa, app

OUT = Path("eval/results/keep_check")
W, H = 768, 1024


def fit(img: np.ndarray, fill: int) -> np.ndarray:
    """Leffa's resize_and_center."""
    h, w = img.shape[:2]
    s = min(W / w, H / h)
    nw, nh = int(w * s), int(h * s)
    out = np.full((H, W) + img.shape[2:], fill, np.uint8)
    x, y = (W - nw) // 2, (H - nh) // 2
    out[y : y + nh, x : x + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--person", default="person.jpg")
    parser.add_argument("--cloth", default="top.jpg")
    parser.add_argument("--box", default="0.42,0.28,0.60,0.40")
    parser.add_argument("--set", default="", dest="switches", help="extra generate() switches for both runs")
    args = parser.parse_args(argv)
    switches = {k: v.lower() in ("on", "true", "1", "yes")
                for k, v in (kv.split("=") for kv in args.switches.split(",") if kv)}
    OUT.mkdir(parents=True, exist_ok=True)
    person, cloth = Path(args.person).read_bytes(), Path(args.cloth).read_bytes()
    pw, ph = Image.open(io.BytesIO(person)).size
    x0, y0, x1, y1 = (float(v) for v in args.box.split(","))
    keep = np.zeros((ph, pw), np.uint8)
    keep[int(y0 * ph) : int(y1 * ph), int(x0 * pw) : int(x1 * pw)] = 255
    cv2.imwrite(str(OUT / "keep.png"), keep)
    keep_png = (OUT / "keep.png").read_bytes()

    runs = {"clean_off": {"hands_clean": False}, "clean_on": {}}
    with modal.enable_output(), app.run():
        leffa = Leffa()
        for name, kw in runs.items():
            res = leffa.run.remote(person, cloth, steps=30, keep=keep_png, **switches, **kw)
            (OUT / f"{name}.png").write_bytes(res["image"])
            (OUT / f"{name}_mask.png").write_bytes(res["mask"])
            (OUT / f"{name}_applied.json").write_text(json.dumps(res["applied"]))

    src = fit(cv2.imread(args.person), 255)
    k = fit(keep, 0) > 127
    inner = cv2.erode(k.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
    ring = (cv2.dilate(k.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0) & ~k
    ys, xs = np.where(k)
    by0, by1, bx0, bx1 = max(ys.min() - 40, 0), ys.max() + 40, max(xs.min() - 40, 0), xs.max() + 40
    outline = src.copy()
    cv2.rectangle(outline, (xs.min(), ys.min()), (xs.max(), ys.max()), (0, 255, 0), 2)
    cells = [outline, fit(cv2.imread(args.cloth), 255)]
    for name in runs:
        img = cv2.resize(cv2.imread(str(OUT / f"{name}.png")), (W, H))
        mask = cv2.resize(cv2.imread(str(OUT / f"{name}_mask.png"), 0), (W, H)) > 127
        diff = np.abs(img.astype(int) - src.astype(int)).mean(2)
        print(f"{name}: applied {json.loads((OUT / f'{name}_applied.json').read_text())}")
        print(f"  |result - photo|: inside keep {diff[inner].mean():.2f}, keep's rim {diff[k & ~inner].mean():.2f}, "
              f"just outside {diff[ring].mean():.2f}; mask covers {mask[k].mean():.1%} of keep, "
              f"{mask[ring].mean():.0%} of the ring around it")
        cells.append(cv2.putText(img.copy(), name, (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2))
    zoom = cv2.resize(cells[-1][by0:by1, bx0:bx1], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    canvas = np.full((H, max(W, zoom.shape[1]), 3), 255, np.uint8)[:, : max(W, min(zoom.shape[1], 2 * W))]
    zh, zw = min(H, zoom.shape[0]), min(canvas.shape[1], zoom.shape[1])
    canvas[:zh, :zw] = zoom[:zh, :zw]
    cv2.imwrite(str(OUT / "sheet.jpg"), np.hstack(cells + [canvas]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print((OUT / "sheet.jpg").resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
