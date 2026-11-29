"""
What the mask is built from, for chosen Fashionpedia pairs: parse labels with
OpenPose keypoints | DensePose conditioning image | baseline mask with the
old garment that was LEFT OUTSIDE it painted yellow (parse says upper_clothes
or dress, mask says keep) and DensePose hands in green.

    python -m eval.diag_inspect --pairs 96,10,61,66

Writes eval/results/diag_inspect/<n>/{parse,densepose,parts,agnostic}.png,
keypoints.json and sheet_<n>.jpg; prints, per pair, how much old garment is
outside the mask and how many keypoints OpenPose found.
"""

from __future__ import annotations

import argparse
import json

import cv2
import numpy as np

from eval import diag_lib as L

OUT = L.OUT / "diag_inspect"
PALETTE = np.array([
    (0, 0, 0), (128, 0, 0), (255, 128, 0), (0, 85, 0), (255, 0, 0), (0, 200, 200), (0, 0, 255), (255, 0, 255),
    (85, 85, 0), (0, 85, 85), (85, 51, 0), (255, 220, 180), (0, 128, 0), (0, 170, 0), (160, 160, 255),
    (200, 120, 255), (120, 120, 120), (255, 255, 0), (220, 180, 140)], np.uint8)[:, ::-1]  # label -> BGR
NAMES = ["bg", "hat", "hair", "glasses", "UPPER", "skirt", "pants", "DRESS", "belt", "lshoe", "rshoe", "head",
         "lleg", "rleg", "larm", "rarm", "bag", "scarf", "neck"]


def fetch(nums: list[int]) -> None:
    P = L.pairs()
    todo = [n for n in nums if not (OUT / str(n) / "parse.png").exists()]
    if not todo:
        return
    import modal

    from eval.diag_app import Diag
    from modal_app.leffa_app import app

    with modal.enable_output(), app.run():
        d = Diag()
        for n, res in zip(todo, d.inspect.map([L.person_bytes(P[n]) for n in todo])):
            o = OUT / str(n)
            o.mkdir(parents=True, exist_ok=True)
            for k in ("parse", "densepose", "parts", "agnostic"):
                (o / f"{k}.png").write_bytes(res[k])
            (o / "keypoints.json").write_text(json.dumps(res["keypoints"]))


def load(n: int) -> dict:
    o = OUT / str(n)
    return {
        "parse": cv2.imread(str(o / "parse.png"), 0),
        "densepose": cv2.imread(str(o / "densepose.png")),
        "parts": cv2.imread(str(o / "parts.png"), 0),
        "agnostic": cv2.imread(str(o / "agnostic.png"), 0),
        "keypoints": json.loads((o / "keypoints.json").read_text()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    args = ap.parse_args()
    nums = [int(n) for n in args.pairs.split(",")]
    fetch(nums)
    P = L.pairs()
    for n in nums:
        r, x = P[n], load(n)
        person = L.fit(L.imread(L.person_bytes(r)))
        parse = cv2.resize(x["parse"], (L.W, L.H), interpolation=cv2.INTER_NEAREST)
        pv = (0.6 * PALETTE[parse] + 0.4 * person).astype(np.uint8)
        kp = x["keypoints"]
        for i, (px, py) in enumerate(kp):
            if px > 1 or py > 1:
                cv2.circle(pv, (int(px * 2), int(py * 2)), 7, (255, 255, 255), -1)
                cv2.putText(pv, str(i), (int(px * 2) - 5, int(py * 2) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
        mask = L.imread(L.BASE / r["dir"] / "mask.png", 0) > 127
        old = np.isin(parse, (4, 7))
        left = old & ~mask
        hands = np.isin(x["parts"], (3, 4))
        mv = L.overlay(person, mask)
        mv[left] = (0, 255, 255)
        mv[hands] = (0.5 * mv[hands] + 0.5 * np.array((0, 255, 0))).astype(np.uint8)
        found = sum(1 for px, py in kp if px > 1 or py > 1)
        labels = {NAMES[v]: round(float((parse == v).mean()) * 100, 1) for v in np.unique(parse) if v}
        print(f"#{n}: old garment {old.mean():.1%} of frame, {left.sum() / max(old.sum(), 1):.1%} of it outside the mask "
              f"({left.sum()} px); keypoints {found}/18, missing {[i for i, (a, b) in enumerate(kp) if a <= 1 and b <= 1]}; "
              f"labels% {labels}")
        row = [L.tile(person, f"#{n}", (384, 512)), L.tile(pv, "parse+openpose", (384, 512)),
               L.tile(x["densepose"], "densepose", (384, 512)), L.tile(mv, "mask / yellow=old garment kept", (384, 512)),
               L.tile(L.imread(L.BASE / r["dir"] / "result.png"), "baseline", (384, 512))]
        L.grid([row], OUT / f"sheet_{n}.jpg")


if __name__ == "__main__":
    main()
