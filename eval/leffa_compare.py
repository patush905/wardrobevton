"""
Leffa's own agnostic mask vs. our MediaPipe mask + pose, on VITON-HD test pairs.

    python -m eval.leffa_compare --n 20

Takes the first N lines of test_pairs.txt (unpaired: each person gets someone
else's shirt, so the original garment's outline can't help), pulls the images
from the wardrobe-data Volume, builds our mask locally with garment_mask.py,
then runs both modes through the Leffa Modal app with the same seed.

Writes eval/results/leffa_compare/<person>__<cloth>/ with every input/output,
a per-pair strip (person | cloth | leffa mask | leffa | ours mask | ours) and
contact_sheet.jpg with all strips stacked.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import modal
import numpy as np

from modal_app.leffa_app import Leffa, app
from server.mapping.garment_mask import PoseError, write_outputs

VOLUME = "wardrobe-data"
ROOT = "/viton-hd/zalando-hd-resized"
OUT = Path("eval/results/leffa_compare")
TILE = (384, 512)  # half of Leffa's 768x1024, for the strips


def fetch(remote: str, local: Path) -> Path:
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["modal", "volume", "get", VOLUME, remote, str(local), "--force"],
                       check=True, capture_output=True)
    return local


def tile(path: Path, label: str) -> np.ndarray:
    img = cv2.imread(str(path)) if path.exists() else None
    if img is None:
        img = np.full((TILE[1], TILE[0], 3), 40, np.uint8)
    img = cv2.resize(img, TILE)
    cv2.rectangle(img, (0, 0), (TILE[0], 28), (0, 0, 0), -1)
    cv2.putText(img, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return img


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--steps", type=int, default=50)
    args = parser.parse_args(argv)

    cache = OUT / "_inputs"
    pairs_file = fetch(f"{ROOT}/test_pairs.txt", cache / "test_pairs.txt")
    pairs = [line.split() for line in pairs_file.read_text().splitlines() if line.strip()][: args.n]

    summary = []
    with modal.enable_output(), app.run():
        leffa = Leffa()
        for i, (person_name, cloth_name) in enumerate(pairs, 1):
            pid, cid = Path(person_name).stem, Path(cloth_name).stem
            d = OUT / f"{pid}__{cid}"
            d.mkdir(parents=True, exist_ok=True)
            person = fetch(f"{ROOT}/test/image/{person_name}", cache / "image" / person_name)
            cloth = fetch(f"{ROOT}/test/cloth/{cloth_name}", cache / "cloth" / cloth_name)
            print(f"[{i}/{len(pairs)}] {pid} + {cid}", flush=True)
            row = {"person": person_name, "cloth": cloth_name}

            res = leffa.run.remote(person.read_bytes(), cloth.read_bytes(), steps=args.steps)
            (d / "leffa.png").write_bytes(res["image"])
            (d / "leffa_mask.png").write_bytes(res["mask"])

            try:
                write_outputs(person, d)
                res = leffa.run.remote(
                    person.read_bytes(),
                    cloth.read_bytes(),
                    mask=(d / f"{pid}_upper_mask.png").read_bytes(),
                    pose=json.loads((d / f"{pid}_pose.json").read_text()),
                    steps=args.steps,
                )
                (d / "ours.png").write_bytes(res["image"])
                (d / "ours_mask.png").write_bytes(res["mask"])
                row["ours"] = "ok"
            except PoseError as e:
                row["ours"] = f"rejected: {e}"
                print(f"    ours: {row['ours']}", flush=True)

            strip = np.hstack([
                tile(person, f"{i}. person {pid}"),
                tile(cloth, f"cloth {cid}"),
                tile(d / "leffa_mask.png", "leffa mask"),
                tile(d / "leffa.png", "leffa"),
                tile(d / "ours_mask.png", "mediapipe mask"),
                tile(d / "ours.png", "leffa + mediapipe"),
            ])
            cv2.imwrite(str(d / "strip.jpg"), strip, [cv2.IMWRITE_JPEG_QUALITY, 90])
            summary.append(row)

    strips = [cv2.imread(str(OUT / f"{Path(r['person']).stem}__{Path(r['cloth']).stem}" / "strip.jpg"))
              for r in summary]
    cv2.imwrite(str(OUT / "contact_sheet.jpg"), np.vstack(strips), [cv2.IMWRITE_JPEG_QUALITY, 85])
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"wrote {OUT}/contact_sheet.jpg and summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
