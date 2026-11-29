"""
What the hosted Spaces were doing for you, and now you own.

Leffa needs more than two photos. From the person image, produce:
  - human parsing (SCHP) -> which pixels are hair, face, arms, upper clothes
  - DensePose            -> body surface map
  - an agnostic mask     -> the region to regenerate, with face, hair and
                            hands preserved

This is the fiddliest part of the whole project and the real cost of
self-hosting. Budget more time here than for the Leffa call itself.

Useful side effect: if parsing finds no complete person, reject the job here
and skip generation. That is your photo quality gate now that there is no
on-device check - it costs a couple of GPU-seconds instead of a full run.

"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


class NoPersonFound(ValueError):
    """OpenPose found no body in the person photo. A ValueError, so the web
    endpoint answers 422 with this message instead of a bare 500."""

    def __init__(self):
        super().__init__(
            "couldn't find a person in your photo. Use a photo of you standing, "
            "facing the camera, head to at least the hips in frame"
        )


def crop_garment(img: Image.Image, pad: float = 0.04, max_fill: float = 0.85) -> tuple[Image.Image, bool]:
    """Crop a product shot down to the garment.

    Leffa copies the garment's features through attention, and a garment that
    fills only part of the frame gives it fewer, blurrier features to copy -
    on a small store thumbnail the colour drifts (eval: teal came out sage).
    Only for plain, even backgrounds, which the border tells us: on a busy
    one (a bed, a floor) the "background" can't be trusted, so leave it.
    The largest blob is the garment, which drops store logos and tags.
    Returns (image, whether it was cropped).
    """
    a = np.asarray(img.convert("RGB")).astype(np.int16)
    h, w, _ = a.shape
    b = max(2, int(0.02 * min(h, w)))
    border = np.concatenate([a[:b].reshape(-1, 3), a[-b:].reshape(-1, 3), a[:, :b].reshape(-1, 3), a[:, -b:].reshape(-1, 3)])
    if border.std(0).max() > 12:  # not a plain background
        return img, False
    fg = (np.abs(a - np.median(border, 0)).sum(2) > 40).astype(np.uint8)
    k = max(3, int(0.01 * min(h, w)) | 1)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(fg)
    if n < 2:
        return img, False
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, bw, bh, area = stats[i]
    if area < 0.02 * h * w or bw * bh > max_fill * h * w:
        return img, False  # nothing found, or already fills the frame
    px, py = int(pad * bw), int(pad * bh)
    box = (max(x - px, 0), max(y - py, 0), min(x + bw + px, w), min(y + bh + py, h))
    return img.crop(box), True
