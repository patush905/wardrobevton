"""
Leffa (its own agnostic mask) on N VITON-HD test pairs, two ways:

  unpaired - person + someone else's shirt (test_pairs.txt). The real use case.
             No ground truth, so these go into rating sheets for a human.
  paired   - person + their own shirt. The original photo is the right answer,
             so these get SSIM (higher = better) and LPIPS (lower = better),
             the standard VITON-HD paired metrics.

    python -m eval.leffa_eval --n 100
    python -m eval.leffa_eval --n 100 --name lora_mask_aug --lora mask-aug

Writes eval/results/<name>/ (default leffa_eval):
  <person>__<cloth>/{unpaired,unpaired_mask,paired}.png
  sheet_01.jpg ...  20 numbered cells per page: person | cloth | result
  ratings.csv       one row per number, fill in ok (y/n) and the failure tag
  metrics.json      paired SSIM / LPIPS, mean and per pair

Reruns skip pairs that already have outputs, so a crash halfway resumes.
Use a new --name whenever the pipeline changes, then compare runs side by
side with `python -m eval.rating_page --name <new> --baseline <old>`.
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
RESULTS = Path("eval/results")
INPUTS = RESULTS / "_inputs"  # dataset images, shared by every run
OUT = RESULTS / "leffa_eval"  # this run's outputs; main() points it at --name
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
                tile(read(INPUTS / "image" / r["person"]), f"#{r['n']}"),
                tile(read(INPUTS / "cloth" / r["cloth"])),
                tile(read(d / "unpaired.png"), "" if (d / "unpaired.png").exists() else "FAILED"),
                pad,
            ]))
        cells += [blank] * (-len(cells) % COLS)
        grid = np.vstack([np.hstack(cells[i : i + COLS]) for i in range(0, len(cells), COLS)])
        cv2.imwrite(str(OUT / f"sheet_{start // PER_PAGE + 1:02d}.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])


def write_ratings(rows: list[dict]) -> None:
    """One row per pair, keeping any ok/failure/notes already filled in."""
    ratings = OUT / "ratings.csv"
    filled = {}
    if ratings.exists():
        with ratings.open() as f:
            filled = {(r["person"], r["cloth"]): r for r in csv.DictReader(f)}
    with ratings.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "person", "cloth", "ok", "failure", "notes"])
        for r in rows:
            old = filled.get((r["person"], r["cloth"]), {})
            w.writerow([r["n"], r["person"], r["cloth"], old.get("ok", ""), old.get("failure", ""), old.get("notes", "")])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Leffa eval on VITON-HD test pairs.")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--name", default="leffa_eval", help="results go to eval/results/<name>/")
    parser.add_argument("--lora", default="", help="LoRA from modal_app/train_lora.py to apply")
    parser.add_argument("--extend", type=float, default=None, help="mask growth below the hips (see Leffa.run)")
    parser.add_argument("--fit", default="",
                        help="fit options, e.g. length=longer,tuck=on (see modal_app/masks.py "
                             "FIT_OPTIONS). Unpaired only: the paired test has no fit to choose")
    parser.add_argument("--only", default="", help="comma-separated pair numbers to run, e.g. 1,12,33")
    parser.add_argument("--set", default="", dest="switches",
                        help="generate() switches, e.g. person_crop=off,colour_mode=single")
    args = parser.parse_args(argv)
    # On/off switches, and colour_mode=palette|single|off by name.
    switches = {k: v if k == "colour_mode" else v.lower() in ("on", "true", "1", "yes")
                for k, v in (kv.split("=") for kv in args.switches.split(",") if kv)}
    global OUT
    OUT = RESULTS / args.name

    with modal.enable_output(), app.run():
        (pairs_txt,) = read_files.remote(["test_pairs.txt"])
        pairs = [line.split() for line in pairs_txt.decode().splitlines() if line.strip()][: args.n]
        rows = [
            {"n": i, "person": p, "cloth": c, "dir": f"{Path(p).stem}__{Path(c).stem}"}
            for i, (p, c) in enumerate(pairs, 1)
        ]
        if args.only:
            keep = {int(n) for n in args.only.split(",")}
            rows = [r for r in rows if r["n"] in keep]

        # Inputs: the person, their own shirt (paired), the assigned shirt (unpaired).
        need = sorted({f"image/{r['person']}" for r in rows}
                      | {f"cloth/{r['person']}" for r in rows}
                      | {f"cloth/{r['cloth']}" for r in rows})
        need = [p for p in need if not (INPUTS / p).exists()]
        for start in range(0, len(need), 50):
            chunk = need[start : start + 50]
            for p, b in zip(chunk, read_files.remote([f"test/{p}" for p in chunk])):
                (INPUTS / p).parent.mkdir(parents=True, exist_ok=True)
                (INPUTS / p).write_bytes(b)

        leffa = Leffa(lora=args.lora)
        fit = dict(kv.split("=") for kv in args.fit.split(",")) if args.fit else None
        kinds = (("unpaired", "cloth"),) if fit else (("unpaired", "cloth"), ("paired", "person"))

        def run_one(r: dict) -> None:
            d = OUT / r["dir"]
            d.mkdir(parents=True, exist_ok=True)
            person = (INPUTS / "image" / r["person"]).read_bytes()
            for name, cloth in ((name, r[key]) for name, key in kinds):
                if (d / f"{name}.png").exists():
                    continue
                try:
                    res = leffa.run.remote(person, (INPUTS / "cloth" / cloth).read_bytes(),
                                           steps=args.steps, extend=args.extend, fit=fit, **switches)
                except Exception as e:  # one bad pair shouldn't sink the run
                    print(f"#{r['n']} {name} failed: {e}", flush=True)
                    continue
                (d / f"{name}.png").write_bytes(res["image"])
                (d / f"{name}_applied.json").write_text(json.dumps(res["applied"]))
                if name == "unpaired":
                    (d / "unpaired_mask.png").write_bytes(res["mask"])
            print(f"done #{r['n']}/{len(rows)} {r['dir']}", flush=True)

        with ThreadPoolExecutor(CONCURRENCY) as pool:
            list(pool.map(run_one, rows))

        scored = [r for r in rows if (OUT / r["dir"] / "paired.png").exists()]
        results = score.remote([
            ((INPUTS / "image" / r["person"]).read_bytes(), (OUT / r["dir"] / "paired.png").read_bytes())
            for r in scored
        ]) if scored else []

    per_pair = [{"n": r["n"], "person": r["person"], **m} for r, m in zip(scored, results)]
    ssim = np.array([m["ssim"] for m in per_pair] or [np.nan])
    lp = np.array([m["lpips"] for m in per_pair] or [np.nan])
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
    write_ratings(rows)

    print(f"SSIM {summary['ssim_mean']:.3f} ± {summary['ssim_std']:.3f}   "
          f"LPIPS {summary['lpips_mean']:.3f} ± {summary['lpips_std']:.3f}   "
          f"({len(per_pair)} paired, {summary['unpaired_generated']}/{len(rows)} unpaired)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
