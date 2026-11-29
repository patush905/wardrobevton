"""
Compare two eval.street_eval runs pair by pair: numbers, and montages to look at.

    python -m eval.fixes_compare --before fp_crop_colour --after fp_fixes
    python -m eval.fixes_compare --before fp_crop_colour --after fp_fixes --pairs 96,10,52

Prints the summary of each run (and of --baseline, default fashionpedia_eval),
the pairs whose colour dE moved most each way, and writes to
eval/results/<after>/compare_<before>/:
  listed_*.jpg     the --pairs given (default: the ones docs/diagnostics.md names)
  better_*.jpg     the --top pairs whose dE fell most
  worse_*.jpg      the --top pairs whose dE rose most
Each row: person | garment | before | after, labelled with the pair number and dE.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

RESULTS = Path("eval/results")
DOC_PAIRS = "96,10,52,26,46,61,5,76,55,48,75,73"
CELL = (384, 512)
ROWS_PER_SHEET = 5


def load(name: str) -> dict[int, dict]:
    rows = json.loads((RESULTS / name / "metrics.json").read_text())["per_pair"]
    for r in rows:
        r["dir"] = f"{Path(r['person']).stem}__{Path(r['cloth']).stem}"
    return {r["n"]: r for r in rows}


def summary(run: dict[int, dict]) -> str:
    de = np.array([r["colour_de"] for r in run.values() if r["colour_de"] is not None])
    return f"median {np.median(de):.1f}  mean {de.mean():.1f}  >20: {(de > 20).mean():.0%} ({int((de > 20).sum())}/{len(de)})"


def tile(path: Path, text: str = "") -> np.ndarray:
    img = cv2.imread(str(path)) if path.exists() else None
    cell = np.full((CELL[1], CELL[0], 3), 255, np.uint8)
    if img is None:
        cell[:] = 200
    else:
        s = min(CELL[0] / img.shape[1], CELL[1] / img.shape[0])
        r = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
        y, x = (CELL[1] - r.shape[0]) // 2, (CELL[0] - r.shape[1]) // 2
        cell[y : y + r.shape[0], x : x + r.shape[1]] = r
    if text:
        cv2.putText(cell, text, (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 5, cv2.LINE_AA)
        cv2.putText(cell, text, (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    return cell


def sheets(out: Path, stem: str, numbers: list[int], before: dict, after: dict, names: tuple[str, str], inputs: Path):
    def de(r):
        return "-" if r is None or r["colour_de"] is None else f"{r['colour_de']:.0f}"

    paths = []
    for start in range(0, len(numbers), ROWS_PER_SHEET):
        rows = []
        for n in numbers[start : start + ROWS_PER_SHEET]:
            b, a = before.get(n), after[n]
            rows.append(np.hstack([
                tile(inputs / "person" / a["person"], f"#{n}"),
                tile(inputs / "cloth" / a["cloth"]),
                tile(RESULTS / names[0] / a["dir"] / "result.png", f"before dE {de(b)}"),
                tile(RESULTS / names[1] / a["dir"] / "result.png", f"after dE {de(a)}"),
            ]))
        path = out / f"{stem}_{start // ROWS_PER_SHEET + 1:02d}.jpg"
        cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
        paths.append(path)
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare two street_eval runs.")
    parser.add_argument("--before", default="fp_crop_colour")
    parser.add_argument("--after", default="fp_fixes")
    parser.add_argument("--baseline", default="fashionpedia_eval", help="a third run, numbers only")
    parser.add_argument("--dataset", default="fashionpedia")
    parser.add_argument("--pairs", default=DOC_PAIRS)
    parser.add_argument("--top", type=int, default=15)
    args = parser.parse_args(argv)

    before, after = load(args.before), load(args.after)
    if (RESULTS / args.baseline / "metrics.json").exists():
        print(f"{args.baseline:>18}: {summary(load(args.baseline))}")
    print(f"{args.before:>18}: {summary(before)}")
    print(f"{args.after:>18}: {summary(after)}")

    both = [n for n in after if n in before and after[n]["colour_de"] is not None and before[n]["colour_de"] is not None]
    delta = {n: after[n]["colour_de"] - before[n]["colour_de"] for n in both}
    order = sorted(both, key=delta.get)
    better, worse = order[: args.top], order[::-1][: args.top]
    unchanged = sum(abs(d) < 1 for d in delta.values())
    print(f"dE moved by < 1 on {unchanged}/{len(both)} pairs; fell on {sum(d <= -1 for d in delta.values())}, "
          f"rose on {sum(d >= 1 for d in delta.values())}")
    for title, numbers in (("better", better), ("worse", worse)):
        print(title + ": " + ", ".join(f"#{n} {before[n]['colour_de']:.0f}->{after[n]['colour_de']:.0f}" for n in numbers))
    listed = [int(n) for n in args.pairs.split(",") if n and int(n) in after]
    print("listed: " + ", ".join(
        f"#{n} {before[n]['colour_de']:.0f}->{after[n]['colour_de']:.0f} {after[n]['applied']}" for n in listed if n in delta))

    out = RESULTS / args.after / f"compare_{args.before}"
    out.mkdir(parents=True, exist_ok=True)
    inputs = RESULTS / "_inputs" / args.dataset
    for stem, numbers in (("listed", listed), ("better", better), ("worse", worse)):
        for p in sheets(out, stem, numbers, before, after, (args.before, args.after), inputs):
            print(p.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
