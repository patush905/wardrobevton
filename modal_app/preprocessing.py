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


def fit_crop(img: Image.Image, box: tuple[int, int, int, int], size: tuple[int, int], fill: int) -> Image.Image:
    """A box of the fitted frame, cut from the full-resolution photo.

    The pipeline fits a photo into size (W x H) by scaling it down and padding
    (Leffa's resize_and_center). box is a rectangle of that frame with the same
    aspect; this returns it at W x H, resampled from the original so a crop
    keeps all the detail the photo has. Frame padding inside the box is `fill`.
    """
    (w, h), (w0, h0) = size, img.size
    s = min(w / w0, h / h0)
    nw, nh = int(w0 * s), int(h0 * s)
    left, top = (w - nw) // 2, (h - nh) // 2
    x0, y0, x1, y1 = box
    z = w / (x1 - x0)
    out = Image.new(img.mode, size, fill if img.mode == "L" else (fill,) * 3)
    # The part of the box that is photo, in frame pixels.
    ix0, iy0, ix1, iy1 = max(x0, left), max(y0, top), min(x1, left + nw), min(y1, top + nh)
    if ix1 <= ix0 or iy1 <= iy0:
        return out
    dx0, dy0, dx1, dy1 = (round((v - o) * z) for v, o in ((ix0, x0), (iy0, y0), (ix1, x0), (iy1, y0)))
    source = ((ix0 - left) * w0 / nw, (iy0 - top) * h0 / nh, (ix1 - left) * w0 / nw, (iy1 - top) * h0 / nh)
    out.paste(img.resize((dx1 - dx0, dy1 - dy0), Image.BICUBIC, box=source), (dx0, dy0))
    return out


# --- Colour correction --------------------------------------------------------
#
# Leffa copies the garment's look through attention, and the colour drifts on
# the way: a dark blue-teal tee comes out forest green. For a garment that is
# essentially one colour the fix is cheap and safe - measure the colour in the
# store photo, measure it in the result, and shift the result by the
# difference. Anything with a print, stripes or several colours has no single
# colour to match, so it is left alone.

PLAIN_SPREAD = 10.0  # garment counts as one colour below this (see garment_colour)
COLOUR_MIN_GAP = 2.5  # closer than this there is nothing worth correcting
COLOUR_MAX_GAP = 32.0  # further than this the try-on failed; a tint won't fix it
COLOUR_MAX_SHIFT = 18.0  # largest a/b shift applied (delta E units)
COLOUR_MAX_L_GAP = 30.0  # lightness this far off: that isn't the new garment
BACKGROUND_GAP = 10.0  # garment this close to the backdrop can't be measured


def _lab(rgb: np.ndarray) -> np.ndarray:
    """uint8 RGB -> float32 CIE Lab (L 0-100, a/b around 0)."""
    return cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)


def garment_colour(img: Image.Image) -> dict | None:
    """The colour of a garment in a product shot, and whether it is one colour.

    Returns {"lab": median Lab, "spread": float, "plain": bool}, or None when
    the garment can't be told from the background (busy background, or white
    on white). spread is the 90th percentile of each garment pixel's distance
    from the median colour, lightness counted half (folds and shading move L,
    prints and stripes move everything): ~3-7 for plain fabric, 15+ for prints.
    """
    img = img.convert("RGB")
    img.thumbnail((384, 384))
    a = np.asarray(img)
    h, w, _ = a.shape
    b = max(2, int(0.02 * min(h, w)))
    border = np.concatenate([a[:b].reshape(-1, 3), a[-b:].reshape(-1, 3), a[:, :b].reshape(-1, 3), a[:, -b:].reshape(-1, 3)])
    if border.astype(np.int16).std(0).max() > 12:
        return None
    lab = _lab(a)
    bg = np.median(_lab(border[None])[0], 0)
    # Foreground in Lab so that a pale garment on white still separates.
    fg = (np.linalg.norm(lab - bg, axis=2) > 6).astype(np.uint8)
    k = max(3, int(0.02 * min(h, w)) | 1)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg)
    if n < 2:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    blob = (labels == i).astype(np.uint8)
    x, y, bw, bh, area = stats[i]
    # A garment is a solid shape. A sparse blob is shading on a white top.
    if area < 0.05 * h * w or area < 0.45 * bw * bh:
        return None
    core = cv2.erode(blob, np.ones((2 * k + 1, 2 * k + 1), np.uint8)) > 0  # edges are shadow
    if core.sum() < 200:
        return None
    px = lab[core]
    med = np.median(px, 0)
    if np.linalg.norm(med - bg) < BACKGROUND_GAP:
        return None  # white on white: the "garment" pixels are mostly its shadows
    d = (px - med) * np.array([0.5, 1.0, 1.0], np.float32)
    spread = float(np.percentile(np.linalg.norm(d, axis=1), 90))
    return {"lab": [float(v) for v in med], "spread": spread, "plain": spread < PLAIN_SPREAD}


def match_colour(generated: np.ndarray, mask: np.ndarray, colour: dict | None) -> tuple[np.ndarray, str | None]:
    """Shift the new garment's colour toward the store photo's.

    generated: HxWx3 uint8 RGB; mask: HxW bool, the repainted area; colour:
    garment_colour() of the garment photo. Returns (image, what was done or
    None). The shift is one constant offset in a and b (up to COLOUR_MAX_SHIFT);
    lightness is left alone - it belongs to the scene's light, and folds and
    shading live there. It is weighted
    by how close each pixel is to the garment's colour in the result, so skin,
    trousers and background inside the mask barely move, and feathered to
    nothing at the mask edge.
    """
    if colour is None or not colour["plain"] or not mask.any():
        return generated, None
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    core = dist >= 0.5 * dist.max()  # the torso; the mask's edges are background
    lab = _lab(generated)
    px = lab[core]
    now = np.median(px, 0)
    ab_off = np.linalg.norm(px[:, 1:] - now[1:], axis=1)
    if np.percentile(ab_off, 75) > 12:
        return generated, None  # the core isn't one colour: not (only) the new garment
    want = np.array(colour["lab"], np.float32)
    gap = want - now
    ab_gap = float(np.linalg.norm(gap[1:]))
    if ab_gap > COLOUR_MAX_GAP or abs(float(gap[0])) > COLOUR_MAX_L_GAP or ab_gap < COLOUR_MIN_GAP:
        return generated, None
    shift = np.array([0, *(gap[1:] * min(1.0, COLOUR_MAX_SHIFT / ab_gap))], np.float32)

    # Only pixels that look like the garment, fading out with colour distance.
    sigma = max(8.0, 2.0 * float(np.percentile(ab_off, 75)))
    near = np.exp(-0.5 * (np.linalg.norm(lab[:, :, 1:] - now[1:], axis=2) / sigma) ** 2)
    near *= np.exp(-0.5 * ((lab[:, :, 0] - now[0]) / 35.0) ** 2)
    f = max(5, int(0.012 * mask.shape[0]) | 1)
    edge = np.clip(dist / (2.0 * f), 0, 1)
    weight = cv2.GaussianBlur((near * edge).astype(np.float32), (f, f), 0)
    lab = lab + weight[..., None] * shift
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    out = (np.clip(out, 0, 1) * 255).round().astype(np.uint8)
    out[~mask] = generated[~mask]
    return out, f"dE {float(np.linalg.norm(shift)):.0f}"
