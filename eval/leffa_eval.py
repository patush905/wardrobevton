"""
Leffa (its own agnostic mask) on N VITON-HD test pairs, two ways:

  unpaired - person + someone else's shirt (test_pairs.txt). The real use case.
             No ground truth, so these go into rating sheets for a human.
  paired   - person + their own shirt. The original photo is the right answer,
             so these get SSIM (higher = better) and LPIPS (lower = better),
             the standard VITON-HD paired metrics.

    python -m eval.leffa_eval --n 100

Writes eval/results/leffa_eval/:
  <person>__<cloth>/{unpaired,unpaired_mask,paired}.png
  sheet_01.jpg ...  20 numbered cells per page: person | cloth | result
  ratings.csv       one row per number, fill in ok (y/n) and the failure tag
  metrics.json      paired SSIM / LPIPS, mean and per pair

Reruns skip pairs that already have outputs, so a crash halfway resumes.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

from modal_app.leffa_app import Leffa, app

# The helper functions below run in containers that import this module, so
# local-only packages (OpenCV, NumPy) must not load at import time there.
if modal.is_local():
    import cv2
    import numpy as np

ROOT = "/data/viton-hd/zalando-hd-resized"
OUT = Path("eval/results/leffa_eval")
CELL = (192, 256)  # one tile in the rating sheets
PER_PAGE, COLS = 20, 4
CONCURRENCY = 4  # parallel Leffa calls; Modal scales containers to match

data = modal.Volume.from_name("wardrobe-data")

metrics_image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install("torch==2.4.0", "torchvision==0.19.0", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("lpips==0.1.4", "scikit-image==0.24.0", "numpy==1.26.4", "pillow")
    .add_local_python_source("modal_app")
)


@app.function(
    image=modal.Image.debian_slim(python_version="3.10").add_local_python_source("modal_app"),
    volumes={"/data": data},
)
def read_files(paths: list[str]) -> list[bytes]:
    return [open(f"{ROOT}/{p}", "rb").read() for p in paths]


@app.function(image=metrics_image, cpu=8, memory=8192, timeout=1800)
def score(items: list[tuple[bytes, bytes]]) -> list[dict]:
    """(ground truth, generated) image bytes -> SSIM and LPIPS for each."""
    import lpips
    import numpy as np
    import torch
    from PIL import Image
    from skimage.metrics import structural_similarity

    net = lpips.LPIPS(net="alex")
    load = lambda b: np.array(Image.open(io.BytesIO(b)).convert("RGB").resize((768, 1024)))  # noqa: E731
    tensor = lambda a: torch.from_numpy(a).permute(2, 0, 1)[None].float() / 127.5 - 1  # noqa: E731

    out = []
    for gt_bytes, gen_bytes in items:
        gt, gen = load(gt_bytes), load(gen_bytes)
        with torch.no_grad():
            lp = net(tensor(gt), tensor(gen)).item()
        ssim = structural_similarity(gt, gen, channel_axis=2, data_range=255)
        out.append({"ssim": float(ssim), "lpips": float(lp)})
    return out


def tile(img: "np.ndarray | None", label: str = "") -> "np.ndarray":
    img = np.full((CELL[1], CELL[0], 3), 40, np.uint8) if img is None else cv2.resize(img, CELL)
    if label:
        cv2.rectangle(img, (0, 0), (CELL[0], 30), (0, 0, 0), -1)
        cv2.putText(img, label, (6, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    return img


def write_sheets(rows: list[dict]) -> None:
    pad = np.full((CELL[1], 12, 3), 255, np.uint8)
    blank = np.hstack([tile(None)] * 3 + [pad])
    for start in range(0, len(rows), PER_PAGE):
        cells = []
        for r in rows[start : start + PER_PAGE]:
            d = OUT / r["dir"]
            read = lambda p: cv2.imread(str(p)) if p.exists() else None  # noqa: E731
            cells.append(np.hstack([
                tile(read(OUT / "_inputs" / "image" / r["person"]), f"#{r['n']}"),
                tile(read(OUT / "_inputs" / "cloth" / r["cloth"])),
                tile(read(d / "unpaired.png"), "" if (d / "unpaired.png").exists() else "FAILED"),
                pad,
            ]))
        cells += [blank] * (-len(cells) % COLS)
        grid = np.vstack([np.hstack(cells[i : i + COLS]) for i in range(0, len(cells), COLS)])
        cv2.imwrite(str(OUT / f"sheet_{start // PER_PAGE + 1:02d}.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Leffa eval on VITON-HD test pairs.")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--steps", type=int, default=50)
    args = parser.parse_args(argv)

    with modal.enable_output(), app.run():
        (pairs_txt,) = read_files.remote(["test_pairs.txt"])
        pairs = [line.split() for line in pairs_txt.decode().splitlines() if line.strip()][: args.n]
        rows = [
            {"n": i, "person": p, "cloth": c, "dir": f"{Path(p).stem}__{Path(c).stem}"}
            for i, (p, c) in enumerate(pairs, 1)
        ]

        # Inputs: the person, their own shirt (paired), the assigned shirt (unpaired).
        need = sorted({f"image/{r['person']}" for r in rows}
                      | {f"cloth/{r['person']}" for r in rows}
                      | {f"cloth/{r['cloth']}" for r in rows})
        need = [p for p in need if not (OUT / "_inputs" / p).exists()]
        for start in range(0, len(need), 50):
            chunk = need[start : start + 50]
            for p, b in zip(chunk, read_files.remote([f"test/{p}" for p in chunk])):
                (OUT / "_inputs" / p).parent.mkdir(parents=True, exist_ok=True)
                (OUT / "_inputs" / p).write_bytes(b)

        leffa = Leffa()

        def run_one(r: dict) -> None:
            d = OUT / r["dir"]
            d.mkdir(parents=True, exist_ok=True)
            person = (OUT / "_inputs" / "image" / r["person"]).read_bytes()
            for name, cloth in (("unpaired", r["cloth"]), ("paired", r["person"])):
                if (d / f"{name}.png").exists():
                    continue
                try:
                    res = leffa.run.remote(person, (OUT / "_inputs" / "cloth" / cloth).read_bytes(),
                                           steps=args.steps)
                except Exception as e:  # one bad pair shouldn't sink the run
                    print(f"#{r['n']} {name} failed: {e}", flush=True)
                    continue
                (d / f"{name}.png").write_bytes(res["image"])
                if name == "unpaired":
                    (d / "unpaired_mask.png").write_bytes(res["mask"])
            print(f"done #{r['n']}/{len(rows)} {r['dir']}", flush=True)

        with ThreadPoolExecutor(CONCURRENCY) as pool:
            list(pool.map(run_one, rows))

        scored = [r for r in rows if (OUT / r["dir"] / "paired.png").exists()]
        results = score.remote([
            ((OUT / "_inputs" / "image" / r["person"]).read_bytes(), (OUT / r["dir"] / "paired.png").read_bytes())
            for r in scored
        ])

    per_pair = [{"n": r["n"], "person": r["person"], **m} for r, m in zip(scored, results)]
    ssim = np.array([m["ssim"] for m in per_pair])
    lp = np.array([m["lpips"] for m in per_pair])
    summary = {
        "pairs": len(rows),
        "unpaired_generated": sum((OUT / r["dir"] / "unpaired.png").exists() for r in rows),
        "paired_scored": len(per_pair),
        "ssim_mean": float(ssim.mean()), "ssim_std": float(ssim.std()),
        "lpips_mean": float(lp.mean()), "lpips_std": float(lp.std()),
        "per_pair": per_pair,
    }
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2))

    write_sheets(rows)
    ratings = OUT / "ratings.csv"
    if not ratings.exists():  # don't clobber ratings already filled in
        with ratings.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["n", "person", "cloth", "ok", "failure", "notes"])
            w.writerows([r["n"], r["person"], r["cloth"], "", "", ""] for r in rows)

    print(f"SSIM {summary['ssim_mean']:.3f} ± {summary['ssim_std']:.3f}   "
          f"LPIPS {summary['lpips_mean']:.3f} ± {summary['lpips_std']:.3f}   "
          f"({len(per_pair)} paired, {summary['unpaired_generated']}/{len(rows)} unpaired)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
