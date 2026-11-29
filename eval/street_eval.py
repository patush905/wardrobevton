"""
Leffa on everyday photos of people: a store photo of a top (VITON-HD test
cloth) onto a person photographed outside a studio. Two datasets:
  street        StreetTryOn's Shop2Street test (DeepFashion2 street photos)
  fashionpedia  Fashionpedia validation photos with a top as the main garment Closer to what
the website gets - phone photos, real backgrounds, poses that aren't a studio
stance - than the VITON-HD eval, where every person is a studio model.

    python -m eval.street_eval --dataset fashionpedia --n 100
    python -m eval.street_eval --n 100                      # StreetTryOn
    python -m eval.street_eval --n 100 --name street_lora_x --lora x
    python -m eval.street_eval --dataset fashionpedia --name fp_plain --set person_crop=off,colour_fix=off
    python -m eval.street_eval --dataset fashionpedia --model fashn      # FASHN v1.5, the deployed app

Needs the StreetTryOn data in the wardrobe-street Volume
(download_data.py::download_street_annotations, then download_street.py).

There is no ground truth (nobody was photographed in the new top), so no
SSIM/LPIPS. Instead, per pair:
  colour_de   how far the new top's colour is from the store photo's: CIE76
              delta E between the median colour of the garment (its cloth-mask)
              and of the core of the repainted area (its edges are background). ~10 is a visibly different shade, 20+
              a different colour. Shading alone keeps it above 0, so compare
              runs, not against 0.
  no_person   the pose detector found nobody - a photo the site would reject.
Plus rating sheets and ratings.csv to fill in by eye, as in leffa_eval.

Writes eval/results/<name>/ (default <dataset>_eval). Reruns resume.
"""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

from modal_app.leffa_app import Leffa, app

if modal.is_local():
    import cv2
    import numpy as np

    from eval.leffa_eval import CELL, COLS, PER_PAGE, tile

VITON = "/data/viton-hd/zalando-hd-resized/test"
# Where each dataset's person photos and pair list live in the wardrobe-street
# Volume. Pair lists are "index,garment,person" with a header.
DATASETS = {
    "street": ("/street/street_tryon/validation/image",
               "/street/street_tryon/annotations/shop2street_test_pairs_top.csv",
               "modal run modal_app/download_street.py (needs the DeepFashion2 password)"),
    "fashionpedia": ("/street/fashionpedia/images",
                     "/street/fashionpedia/pairs_top.csv",
                     "modal run modal_app/download_data.py::download_fashionpedia"),
}
RESULTS = Path("eval/results")
CONCURRENCY = 4

data = modal.Volume.from_name("wardrobe-data")  # VITON-HD: the store photos
street = modal.Volume.from_name("wardrobe-street")  # StreetTryOn: the people


@app.function(
    image=modal.Image.debian_slim(python_version="3.10").add_local_python_source("modal_app"),
    volumes={"/data": data, "/street": street},
)
def read_street_files(paths: list[str]) -> list[bytes | None]:
    """Absolute Volume paths -> bytes, None for a missing file."""
    import os

    return [open(p, "rb").read() if os.path.exists(p) else None for p in paths]


def colour_de(garment: bytes, garment_mask: bytes | None, result: bytes, mask: bytes) -> float | None:
    """CIE76 delta E between the median Lab colour of the garment and of the repainted area."""
    def lab(b, flag=cv2.IMREAD_COLOR):
        return cv2.imdecode(np.frombuffer(b, np.uint8), flag)

    g = lab(garment)
    gm = lab(garment_mask, cv2.IMREAD_GRAYSCALE) > 127 if garment_mask else None
    if gm is None or gm.shape != g.shape[:2] or gm.mean() < 0.02:
        # No usable cloth-mask: garment = whatever differs from the border colour
        # (store photos sit on white or light grey, not always pure white).
        b = max(2, int(0.02 * min(g.shape[:2])))
        border = np.concatenate([g[:b].reshape(-1, 3), g[-b:].reshape(-1, 3),
                                 g[:, :b].reshape(-1, 3), g[:, -b:].reshape(-1, 3)])
        gm = np.abs(g.astype(np.int16) - np.median(border, 0)).sum(2) > 40
    r, rm = lab(result), lab(mask, cv2.IMREAD_GRAYSCALE) > 127
    if rm.shape != r.shape[:2]:
        rm = cv2.resize(rm.astype(np.uint8), (r.shape[1], r.shape[0])) > 0
    if not gm.any() or not rm.any():
        return None
    # The repainted area runs well past the body (Leffa's mask is generous), so
    # its edges are mostly background. Measure only its core - pixels at least
    # half the deepest distance from the mask edge - which is the torso.
    dist = cv2.distanceTransform(rm.astype(np.uint8), cv2.DIST_L2, 5)
    rm = dist >= 0.5 * dist.max()

    def median_lab(img, m):
        # OpenCV 8-bit Lab: L scaled to 0-255, a/b offset by 128.
        px = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[m].astype(np.float32)
        med = np.median(px, 0)
        return np.array([med[0] * 100 / 255, med[1] - 128, med[2] - 128])

    return float(np.linalg.norm(median_lab(g, gm) - median_lab(r, rm)))


def write_sheets(out: Path, inputs: Path, rows: list[dict]) -> None:
    pad = np.full((CELL[1], 12, 3), 255, np.uint8)
    blank = np.hstack([tile(None)] * 3 + [pad])
    read = lambda p: cv2.imread(str(p)) if p.exists() else None  # noqa: E731
    for start in range(0, len(rows), PER_PAGE):
        cells = []
        for r in rows[start : start + PER_PAGE]:
            res = out / r["dir"] / "result.png"
            label = "" if res.exists() else ("NO PERSON" if r.get("no_person") else "FAILED")
            de = f"  dE {r['colour_de']:.0f}" if r.get("colour_de") is not None else ""
            cells.append(np.hstack([
                tile(read(inputs / "person" / r["person"]), f"#{r['n']}{de}"),
                tile(read(inputs / "cloth" / r["cloth"])),
                tile(read(res), label),
                pad,
            ]))
        cells += [blank] * (-len(cells) % COLS)
        grid = np.vstack([np.hstack(cells[i : i + COLS]) for i in range(0, len(cells), COLS)])
        cv2.imwrite(str(out / f"sheet_{start // PER_PAGE + 1:02d}.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])


def write_ratings(out: Path, rows: list[dict]) -> None:
    """One row per pair, keeping any ok/failure/notes already filled in."""
    ratings = out / "ratings.csv"
    filled = {}
    if ratings.exists():
        with ratings.open() as f:
            filled = {(r["person"], r["cloth"]): r for r in csv.DictReader(f)}
    with ratings.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "person", "cloth", "colour_de", "ok", "failure", "notes"])
        for r in rows:
            old = filled.get((r["person"], r["cloth"]), {})
            de = "" if r.get("colour_de") is None else f"{r['colour_de']:.1f}"
            w.writerow([r["n"], r["person"], r["cloth"], de, old.get("ok", ""), old.get("failure", ""), old.get("notes", "")])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Leffa on StreetTryOn Shop2Street pairs.")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--steps", type=int, default=30, help="30 = what the website uses")
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="street",
                        help="street = StreetTryOn Shop2Street, fashionpedia = Fashionpedia everyday photos")
    parser.add_argument("--name", default="", help="results go to eval/results/<name>/ (default <dataset>_eval)")
    parser.add_argument("--lora", default="", help="LoRA from modal_app/train_lora.py to apply")
    parser.add_argument("--model", choices=("leffa", "fashn"), default="leffa",
                        help="fashn = FASHN VTON v1.5, the deployed wardrobe-fashn app (modal_app/fashn_app.py)")
    parser.add_argument("--gpu", default="", help="with --model fashn: run on this GPU instead of the deployed one's")
    parser.add_argument("--only", default="", help="comma-separated pair numbers to run, e.g. 1,12,33")
    parser.add_argument("--set", default="", dest="switches",
                        help="generate() switches, e.g. person_crop=off,colour_mode=single")
    args = parser.parse_args(argv)
    # On/off switches, and colour_mode=palette|single|off by name.
    switches = {k: v if k in ("colour_mode", "garment_photo") else v.lower() in ("on", "true", "1", "yes")
                for k, v in (kv.split("=") for kv in args.switches.split(",") if kv)}
    out = RESULTS / (args.name or f"{args.dataset}_{'eval' if args.model == 'leffa' else args.model}")
    person_dir, pairs_path, how = DATASETS[args.dataset]
    inputs = RESULTS / "_inputs" / args.dataset

    with modal.enable_output(), app.run():
        (pairs_csv,) = read_street_files.remote([pairs_path])
        if pairs_csv is None:
            raise SystemExit(f"no {args.dataset} pairs in the wardrobe-street Volume: run {how}")
        # Header, then "index,garment,person" (the benchmark's dataset.py drops column 0).
        lines = [ln.split(",") for ln in pairs_csv.decode().splitlines()[1:] if ln.strip()]
        rows = [
            {"n": i, "cloth": c.strip(), "person": p.strip(), "dir": f"{Path(p.strip()).stem}__{Path(c.strip()).stem}"}
            for i, (_, c, p) in enumerate(lines[: args.n], 1)
        ]
        if args.only:
            keep = {int(n) for n in args.only.split(",")}
            rows = [r for r in rows if r["n"] in keep]

        # Inputs, cached locally and shared by every run.
        want = ([("person", r["person"], f"{person_dir}/{r['person']}") for r in rows]
                + [("cloth", r["cloth"], f"{VITON}/cloth/{r['cloth']}") for r in rows]
                + [("cloth-mask", r["cloth"], f"{VITON}/cloth-mask/{r['cloth']}") for r in rows])
        want = list({(k, n): src for k, n, src in want if not (inputs / k / n).exists()}.items())
        for start in range(0, len(want), 50):
            chunk = want[start : start + 50]
            for ((kind, name), _), b in zip(chunk, read_street_files.remote([src for _, src in chunk])):
                if b is not None:
                    (inputs / kind / name).parent.mkdir(parents=True, exist_ok=True)
                    (inputs / kind / name).write_bytes(b)

        if args.model == "fashn":
            fashn = modal.Cls.from_name("wardrobe-fashn", "Fashn")
            leffa = (fashn.with_options(gpu=args.gpu) if args.gpu else fashn)()
        else:
            leffa = Leffa(lora=args.lora)

        def run_one(r: dict) -> None:
            d = out / r["dir"]
            d.mkdir(parents=True, exist_ok=True)
            if (d / "result.png").exists() or (d / "no_person").exists():
                return
            person, cloth = inputs / "person" / r["person"], inputs / "cloth" / r["cloth"]
            if not person.exists() or not cloth.exists():
                print(f"#{r['n']} missing input, skipped", flush=True)
                return
            try:
                extra = {"keep_raw": True} if args.model == "fashn" else {}
                res = leffa.run.remote(person.read_bytes(), cloth.read_bytes(), steps=args.steps, **switches, **extra)
            except Exception as e:  # one bad pair shouldn't sink the run
                if "couldn't find a person" in str(e):
                    (d / "no_person").touch()
                print(f"#{r['n']} failed: {e}", flush=True)
                return
            (d / "result.png").write_bytes(res["image"])
            (d / "mask.png").write_bytes(res["mask"])
            (d / "applied.json").write_text(json.dumps(res["applied"]))
            if res.get("timings"):  # FASHN: seconds per stage on the GPU
                (d / "timings.json").write_text(json.dumps({**res["timings"], "gpu": res.get("gpu", "")}))
            if res.get("raw"):  # FASHN: the model's output before colour correction and paste-back
                (d / "raw.png").write_bytes(res["raw"])
            print(f"done #{r['n']}/{len(rows)} {r['dir']}", flush=True)

        with ThreadPoolExecutor(CONCURRENCY) as pool:
            list(pool.map(run_one, rows))

    for r in rows:
        d = out / r["dir"]
        r["no_person"] = (d / "no_person").exists()
        r["colour_de"] = None
        r["applied"] = json.loads((d / "applied.json").read_text()) if (d / "applied.json").exists() else {}
        if (d / "result.png").exists():
            gm = inputs / "cloth-mask" / r["cloth"]
            r["colour_de"] = colour_de((inputs / "cloth" / r["cloth"]).read_bytes(),
                                       gm.read_bytes() if gm.exists() else None,
                                       (d / "result.png").read_bytes(), (d / "mask.png").read_bytes())
            if (d / "raw.png").exists():
                r["colour_de_raw"] = colour_de((inputs / "cloth" / r["cloth"]).read_bytes(),
                                               gm.read_bytes() if gm.exists() else None,
                                               (d / "raw.png").read_bytes(), (d / "mask.png").read_bytes())

    de = np.array([r["colour_de"] for r in rows if r["colour_de"] is not None] or [np.nan])
    summary = {
        "pairs": len(rows),
        "generated": int(np.isfinite(de).sum()),
        "no_person": sum(r["no_person"] for r in rows),
        "colour_de_median": float(np.median(de)),
        "colour_de_mean": float(de.mean()),
        "colour_off_share": float((de > 20).mean()),  # visibly a different colour
        "person_cropped": sum("person_crop" in r["applied"] for r in rows),
        "colour_corrected": sum("colour" in r["applied"] for r in rows),
        "switches": switches,
        "model": args.model,
        "per_pair": [{k: r[k] for k in ("n", "person", "cloth", "colour_de", "no_person", "applied")} for r in rows],
    }
    raw = np.array([r["colour_de_raw"] for r in rows if r.get("colour_de_raw") is not None])
    if len(raw):  # the same pairs before colour correction
        summary["raw"] = {"colour_de_median": float(np.median(raw)), "colour_de_mean": float(raw.mean()),
                          "colour_off_share": float((raw > 20).mean())}
        for p, r in zip(summary["per_pair"], rows):
            p["colour_de_raw"] = r.get("colour_de_raw")
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    write_sheets(out, inputs, rows)
    write_ratings(out, rows)
    print(f"{summary['generated']}/{len(rows)} generated, {summary['no_person']} no person found. "
          f"Colour dE median {summary['colour_de_median']:.1f}, "
          f"{summary['colour_off_share']:.0%} visibly off (dE > 20)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
