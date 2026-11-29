"""
Hand-made repaint masks for the `mask=` argument, built from the baseline mask
and the eval/diag_inspect.py outputs (run that first for the pair). Each
function takes a pair number and returns PNG bytes with the person photo's
aspect ratio, white = repaint. Use with protect_hands=false so nothing else
is cut out of them.

  tight      baseline mask + every pixel the parser calls upper_clothes/dress
             (grown 6 px), keeping only hand *skin*: DensePose hand pixels the
             parser does not call clothing, not grown. Removes the scraps of
             old garment that the grown hand cut-out leaves beside the hands.
  nohands    baseline mask with the hand cut-outs filled back in.
  garment    only what the parser calls upper_clothes/dress, grown 6 px (no
             arm strokes, no generous dilation): a deliberately small mask.
"""

from __future__ import annotations

import cv2
import numpy as np

from eval import diag_lib as L
from eval.diag_inspect import load


def _unfit(canvas: np.ndarray, n: int) -> bytes:
    """Cut the 768x1024 canvas back to the person photo's own frame."""
    r = L.pairs()[n]
    h0, w0 = L.imread(L.person_bytes(r)).shape[:2]
    s = min(L.W / w0, L.H / h0)
    nw, nh = int(w0 * s), int(h0 * s)
    x, y = (L.W - nw) // 2, (L.H - nh) // 2
    return cv2.imencode(".png", canvas[y : y + nh, x : x + nw])[1].tobytes()


def _parts(n: int):
    r = L.pairs()[n]
    x = load(n)
    base = L.imread(L.BASE / r["dir"] / "mask.png", 0) > 127
    parse = cv2.resize(x["parse"], (L.W, L.H), interpolation=cv2.INTER_NEAREST)
    old = cv2.dilate(np.isin(parse, (4, 7)).astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
    hands = np.isin(x["parts"], (3, 4))
    return base, parse, old, hands


def tight(n: int) -> bytes:
    base, parse, old, hands = _parts(n)
    skin = hands & ~old
    grown = cv2.dilate(hands.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))) > 0
    m = (base | old | (grown & ~np.isin(parse, (5, 6)))) & ~skin
    return _unfit(m.astype(np.uint8) * 255, n)


def nohands(n: int) -> bytes:
    base, parse, old, hands = _parts(n)
    grown = cv2.dilate(hands.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))) > 0
    return _unfit((base | grown).astype(np.uint8) * 255, n)


def garment(n: int) -> bytes:
    base, parse, old, hands = _parts(n)
    return _unfit((old & ~(hands & ~np.isin(parse, (4, 7)))).astype(np.uint8) * 255, n)
