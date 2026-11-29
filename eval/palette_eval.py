"""
Colour per colour group, for eval.street_eval runs. Local, no GPU.

street_eval's colour_de compares one median colour, which says nothing about
a striped or printed garment (and is the very number the one-colour
correction pulls toward). group_de compares palettes instead:

  group_de   the garment's colour groups (preprocessing.garment_palette on the
             dataset's cloth-mask) paired one-to-one with the colour groups in
             the core of the repainted area (preprocessing.pair_groups, no
             pair refused), then the area-weighted mean over the garment's
             groups of the distance between partners: a/b, plus lightness
             relative to the other groups (the scene's light, the mean
             lightness difference over the pairs, is not an error).
  group_ab   the same, a/b only.
  groups     how many garment groups were compared.

It is still circular for the palette correction, which moves exactly these
groups: use it to see what moved, and look at the montages to judge.

    python -m eval.palette_eval --score fp_off fp_fixes fp_palette
    python -m eval.palette_eval --simulate fp_off --mode palette --name fp_palette_sim
    python -m eval.palette_eval --montage fp_off fp_fixes fp_palette --pairs 5,12 --out multi

--score     prints a summary per run, writes <run>/palette_metrics.json
--simulate  applies the correction locally to an uncorrected run (--set
            colour_fix=off) - the whole frame at once, where the service
            corrects the person crop, so close to but not the service's output.
            Palette mode wants the parser's view of each result: --parse first
--parse     fetches that from the service's parser (Modal, no try-ons)
--montage   rows of person | garment | one result per run, labelled with
            group_de, into eval/results/_montage/<out>_NN.jpg
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from modal_app import preprocessing as pp

RESULTS = Path("eval/results")
CELL = (384, 512)
ROWS_PER_SHEET = 5


def rows_of(name: str) -> dict[int, dict]:
    rows = json.loads((RESULTS / name / "metrics.json").read_text())["per_pair"]
    for r in rows:
        r["dir"] = f"{Path(r['person']).stem}__{Path(r['cloth']).stem}"
    return {r["n"]: r for r in rows}


def eval_palette(inputs: Path, cloth: str) -> dict | None:
    """The garment's palette, from the cloth-mask when the dataset has one."""
    img = Image.open(inputs / "cloth" / cloth).convert("RGB")
    gm = inputs / "cloth-mask" / cloth
    fg = np.asarray(Image.open(gm).convert("L")) > 127 if gm.exists() else None
    if fg is not None and fg.mean() < 0.02:
        fg = None
    return pp.garment_palette(img, fg)


def group_de(palette: dict | None, result: np.ndarray, mask: np.ndarray) -> dict | None:
    """result: RGB uint8, mask: bool. {"group_de", "group_ab", "groups", "pairs"} or None."""
    if palette is None or not mask.any():
        return None
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    px = pp._lab(result)[dist >= 0.2 * dist.max()]
    found = pp._groups(px, pp.RESULT_K, pp.RESULT_MERGE_L, pp.RESULT_MIN_SHARE)
    garment = palette["groups"]
    light = float(np.clip(np.median(px[:, 0]) - palette["L"], -15, 15))
    pairs = pp.pair_groups(garment, found, light, strict=False)
    if not pairs:
        return None
    g = np.array([garment[i]["lab"] for i, _ in pairs])
    r = np.array([found[j]["lab"] for _, j in pairs])
    w = np.array([garment[i]["share"] for i, _ in pairs])
    w = w / w.sum()
    gap = g - r
    gap[:, 0] -= (w * gap[:, 0]).sum()  # the scene's light
    return {
        "group_de": float((w * np.linalg.norm(gap, axis=1)).sum()),
        "group_ab": float((w * np.linalg.norm(gap[:, 1:], axis=1)).sum()),
        "groups": len(pairs),
        "pairs": [{"garment": garment[i]["lab"], "result": found[j]["lab"], "share": garment[i]["share"]} for i, j in pairs],
    }


def read(d: Path) -> tuple[np.ndarray, np.ndarray] | None:
    if not (d / "result.png").exists():
        return None
    res = np.asarray(Image.open(d / "result.png").convert("RGB"))
    m = np.asarray(Image.open(d / "mask.png").convert("L").resize((res.shape[1], res.shape[0]))) > 127
    return res, m


def cloth_of(d: Path, shape: tuple[int, int]) -> np.ndarray | None:
    """The parser's clothing for a result (parse.png, written by --parse), or None."""
    from modal_app import masks

    if not (d / "parse.png").exists():
        return None
    return masks.clothing(np.asarray(Image.open(d / "parse.png")), (shape[1], shape[0]))


def fetch_parses(name: str) -> None:
    """Run the service's human parser on every result of a run -> <pair>/parse.png."""
    from concurrent.futures import ThreadPoolExecutor

    import modal

    from modal_app.leffa_app import Leffa, app

    todo = [RESULTS / name / r["dir"] for r in rows_of(name).values()]
    todo = [d for d in todo if (d / "result.png").exists() and not (d / "parse.png").exists()]
    with modal.enable_output(), app.run():
        leffa = Leffa()

        def one(d: Path) -> None:
            try:
                (d / "parse.png").write_bytes(leffa.preprocess.remote((d / "result.png").read_bytes())["parse"])
            except Exception as e:
                print(f"{d.name}: {e}", flush=True)

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(one, todo))


def score(name: str, inputs: Path) -> dict[int, dict]:
    out = {}
    for n, r in rows_of(name).items():
        got = read(RESULTS / name / r["dir"])
        s = group_de(eval_palette(inputs, r["cloth"]), *got) if got else None
        if s:
            out[n] = {"n": n, "colour_de": r["colour_de"], "applied": r["applied"].get("colour"), **s}
    de = np.array([s["group_de"] for s in out.values()])
    ab = np.array([s["group_ab"] for s in out.values()])
    multi = np.array([s["groups"] > 1 for s in out.values()])
    line = lambda v: f"median {np.median(v):.1f} mean {v.mean():.1f} >20: {(v > 20).mean():.0%}" if len(v) else "-"  # noqa: E731
    print(f"{name}: {len(out)} scored | group_de {line(de)} | group_ab {line(ab)}\n"
          f"    one group ({int((~multi).sum())}): {line(de[~multi])} | several ({int(multi.sum())}): {line(de[multi])}")
    (RESULTS / name / "palette_metrics.json").write_text(json.dumps(
        {"group_de_median": float(np.median(de)), "group_de_mean": float(de.mean()),
         "group_ab_median": float(np.median(ab)), "group_ab_mean": float(ab.mean()),
         "per_pair": list(out.values())}, indent=2))
    return out


def simulate(raw: str, mode: str, name: str, inputs: Path) -> None:
    from eval.street_eval import colour_de

    rows = rows_of(raw)
    for r in rows.values():
        src, dst = RESULTS / raw / r["dir"], RESULTS / name / r["dir"]
        got = read(src)
        if got is None:
            continue
        dst.mkdir(parents=True, exist_ok=True)
        cloth_bytes = (inputs / "cloth" / r["cloth"]).read_bytes()
        cloth, _ = pp.crop_garment(Image.open(inputs / "cloth" / r["cloth"]).convert("RGB"))
        if mode == "palette":
            img, done = pp.match_palette(*got, pp.garment_palette(cloth), cloth_of(src, got[1].shape))
        else:
            img, done = pp.match_colour(*got, pp.garment_colour(cloth))
        Image.fromarray(img).save(dst / "result.png")
        shutil.copy(src / "mask.png", dst / "mask.png")
        r["applied"] = {**r["applied"], **({"colour": done} if done else {})}
        gm = inputs / "cloth-mask" / r["cloth"]
        r["colour_de"] = colour_de(cloth_bytes, gm.read_bytes() if gm.exists() else None,
                                   (dst / "result.png").read_bytes(), (dst / "mask.png").read_bytes())
    de = np.array([r["colour_de"] for r in rows.values() if r["colour_de"] is not None])
    per_pair = [{k: r[k] for k in ("n", "person", "cloth", "colour_de", "no_person", "applied")} for r in rows.values()]
    (RESULTS / name / "metrics.json").write_text(json.dumps({"per_pair": per_pair}, indent=2))
    print(f"{name}: colour_de median {np.median(de):.1f} mean {de.mean():.1f} >20: {(de > 20).mean():.0%}, "
          f"corrected {sum('colour' in r['applied'] for r in rows.values())}")


def tile(img: np.ndarray | None, text: str = "", zoom: tuple[int, int, int, int] | None = None) -> np.ndarray:
    """img: RGB. zoom: (x0, y0, x1, y1) of the image to show instead of all of it."""
    cell = np.full((CELL[1], CELL[0], 3), 255, np.uint8)
    if img is None:
        cell[:] = 200
    else:
        if zoom:
            img = img[zoom[1] : zoom[3], zoom[0] : zoom[2]]
        s = min(CELL[0] / img.shape[1], CELL[1] / img.shape[0])
        r = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        y, x = (CELL[1] - r.shape[0]) // 2, (CELL[0] - r.shape[1]) // 2
        cell[y : y + r.shape[0], x : x + r.shape[1]] = r
    for i, line in enumerate(text.split("\n") if text else []):
        cv2.putText(cell, line, (6, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 4, cv2.LINE_AA)
        cv2.putText(cell, line, (6, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return cell


def mask_box(mask: np.ndarray, pad: float = 0.08) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    py, px = int(pad * h), int(pad * w)
    return max(xs.min() - px, 0), max(ys.min() - py, 0), min(xs.max() + px, w), min(ys.max() + py, h)


def montage(runs: list[str], numbers: list[int], out: str, inputs: Path, scores: dict[str, dict], zoom: bool) -> list[Path]:
    tables = {name: rows_of(name) for name in runs}
    rgb = lambda p: np.asarray(Image.open(p).convert("RGB")) if p.exists() else None  # noqa: E731
    (RESULTS / "_montage").mkdir(exist_ok=True)
    paths = []
    for start in range(0, len(numbers), ROWS_PER_SHEET):
        sheet = []
        for n in numbers[start : start + ROWS_PER_SHEET]:
            r = tables[runs[-1]][n]
            first = read(RESULTS / runs[0] / r["dir"])
            box = mask_box(first[1]) if zoom and first and first[1].any() else None
            cells = [tile(rgb(inputs / "person" / r["person"]), f"#{n}"), tile(rgb(inputs / "cloth" / r["cloth"]))]
            for name in runs:
                s = scores.get(name, {}).get(n)
                label = f"{name}\n" + (f"group dE {s['group_de']:.0f} ({s['groups']})" if s else "")
                done = tables[name].get(n, {}).get("applied", {}).get("colour")
                cells.append(tile(rgb(RESULTS / name / r["dir"] / "result.png"), label + (f"\n{done}" if done else ""), box))
            sheet.append(np.hstack(cells))
        path = RESULTS / "_montage" / f"{out}_{start // ROWS_PER_SHEET + 1:02d}.jpg"
        Image.fromarray(np.vstack(sheet)).save(path, quality=90)
        paths.append(path)
    return paths


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Per-colour-group colour error, local simulation and montages.")
    p.add_argument("--score", nargs="+", default=[], metavar="RUN")
    p.add_argument("--parse", default="", metavar="RUN", help="fetch the parser's label map for each result (GPU app, no try-ons)")
    p.add_argument("--simulate", default="", metavar="RAW_RUN")
    p.add_argument("--mode", choices=("palette", "single"), default="palette")
    p.add_argument("--name", default="")
    p.add_argument("--montage", nargs="+", default=[], metavar="RUN")
    p.add_argument("--pairs", default="", help="pair numbers for --montage; default: the --top biggest group_de changes each way between the first and last run")
    p.add_argument("--top", type=int, default=15)
    p.add_argument("--out", default="palette")
    p.add_argument("--zoom", action="store_true", help="montage results cropped to the repainted area")
    p.add_argument("--dataset", default="fashionpedia")
    args = p.parse_args(argv)
    inputs = RESULTS / "_inputs" / args.dataset

    if args.parse:
        fetch_parses(args.parse)
    if args.simulate:
        simulate(args.simulate, args.mode, args.name or f"{args.simulate}_{args.mode}_sim", inputs)
    scores = {name: score(name, inputs) for name in dict.fromkeys(args.score + args.montage)}
    if args.montage:
        if args.pairs:
            for path in montage(args.montage, [int(n) for n in args.pairs.split(",")], args.out, inputs, scores, args.zoom):
                print(path)
        else:
            a, b = scores[args.montage[0]], scores[args.montage[-1]]
            delta = sorted((b[n]["group_de"] - a[n]["group_de"], n) for n in a if n in b)
            for stem, picked in (("better", delta[: args.top]), ("worse", delta[::-1][: args.top])):
                print(stem, " ".join(f"#{n}:{d:+.1f}" for d, n in picked))
                for path in montage(args.montage, [n for _, n in picked], f"{args.out}_{stem}", inputs, scores, args.zoom):
                    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
