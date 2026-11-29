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


# --- Palette colour correction -----------------------------------------------
#
# The same idea for garments of several colours: find the garment's colour
# groups in the store photo, find the colour groups in the result, pair them,
# and move each result group toward its partner. Every pixel takes the shift
# of the group(s) it looks like, so a stripe is corrected as its own colour
# and the print next to it as its own. Result groups with no partner (skin,
# background, trousers inside the mask) are anchors that hold their pixels
# still.

PALETTE_K = 6  # most colour groups looked for in a garment
PALETTE_MIN_SHARE = 0.03  # a garment group smaller than this is not matched
RESULT_K = 8  # the repainted area also holds skin and background
RESULT_MIN_SHARE = 0.02
MERGE_AB = 8.0  # clusters closer than this in a/b ...
MERGE_L = 25.0  # ... and this in lightness are one group (folds, shading)
RESULT_MERGE_L = 35.0  # a person photo has harder shadows than a store photo
ASSIGN_L = 0.25  # lightness counts this much when telling groups apart
PAIR_L = 0.3  # ... and this much when pairing a garment group with a result group
PAIR_SHARE = 30.0  # cost of a 100% difference in area share, in delta E units
PALETTE_L_SHARE = 0.5  # share of a group's lightness error corrected ...
PALETTE_MAX_L = 3.0  # ... and the most lightness moved: shading must stay


def _groups(px: np.ndarray, k: int, merge_l: float, min_share: float) -> list[dict]:
    """Colour groups of Lab pixels (N x 3): [{"lab", "share", "spread"}], largest first.

    K-means over-segments (lightness counted half), then clusters whose
    centres are close in a/b and not far in lightness are joined, chained: the
    bands a fold or a shadow cuts one fabric into end up as one group. lab is
    the group's median, share its part of all the pixels, spread the 75th
    percentile of its pixels' a/b distance from the median.
    """
    if len(px) > 20000:
        px = px[np.random.default_rng(0).choice(len(px), 20000, replace=False)]
    k = max(1, min(k, len(px) // 50))
    feat = np.ascontiguousarray(px * np.array([0.5, 1.0, 1.0], np.float32), np.float32)
    cv2.setRNGSeed(0)
    _, labels, centres = cv2.kmeans(
        feat, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.2), 3, cv2.KMEANS_PP_CENTERS
    )
    labels = labels.ravel()
    centres = centres / np.array([0.5, 1.0, 1.0], np.float32)
    root = list(range(k))

    def find(i):
        while root[i] != i:
            i = root[i]
        return i

    for i in range(k):
        for j in range(i + 1, k):
            if np.linalg.norm(centres[i, 1:] - centres[j, 1:]) < MERGE_AB and abs(centres[i, 0] - centres[j, 0]) < merge_l:
                root[find(j)] = find(i)
    merged = np.array([find(i) for i in range(k)])[labels]
    out = []
    for g in np.unique(merged):
        sel = px[merged == g]
        if len(sel) < min_share * len(px):
            continue
        med = np.median(sel, 0)
        spread = float(np.percentile(np.linalg.norm(sel[:, 1:] - med[1:], axis=1), 75))
        out.append({"lab": [float(v) for v in med], "share": len(sel) / len(px), "spread": spread})
    return sorted(out, key=lambda g: -g["share"])


def garment_palette(img: Image.Image, fg: np.ndarray | None = None) -> dict | None:
    """The colour groups of a garment in a product shot.

    Returns {"groups": [{"lab", "share", "spread"}, ...], "L": median
    lightness}, or None when the garment can't be told from the background
    (as garment_colour). Groups the colour of the backdrop are left out: a
    white stripe on a white backdrop can't be measured, and whites are not
    what drifts. fg: the garment's pixels when known (eval: the dataset's
    cloth-mask), H x W bool for img; then the backdrop is not consulted.
    """
    img = img.convert("RGB")
    if fg is not None:
        fg = np.asarray(Image.fromarray(fg.astype(np.uint8) * 255).resize(img.size)) > 127
    scale = min(1.0, 384 / max(img.size))
    if scale < 1:
        size = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
        img = img.resize(size, Image.BILINEAR)
        if fg is not None:
            fg = np.asarray(Image.fromarray(fg.astype(np.uint8) * 255).resize(size)) > 127
    a = np.asarray(img)
    h, w, _ = a.shape
    lab = _lab(a)
    k = max(3, int(0.02 * min(h, w)) | 1)
    bg = None
    if fg is None:
        b = max(2, int(0.02 * min(h, w)))
        border = np.concatenate([a[:b].reshape(-1, 3), a[-b:].reshape(-1, 3), a[:, :b].reshape(-1, 3), a[:, -b:].reshape(-1, 3)])
        if border.astype(np.int16).std(0).max() > 12:
            return None
        bg = np.median(_lab(border[None])[0], 0)
        m = (np.linalg.norm(lab - bg, axis=2) > 6).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m)
        if n < 2:
            return None
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        x, y, bw, bh, area = stats[i]
        if area < 0.05 * h * w or area < 0.45 * bw * bh:
            return None
        # Backdrop-coloured parts inside the outline (a white stripe) belong to it.
        blob = np.zeros((h, w), np.uint8)
        contours, _ = cv2.findContours((labels == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(blob, contours, -1, 1, -1)
    else:
        blob = fg.astype(np.uint8)
    core = cv2.erode(blob, np.ones((2 * k + 1, 2 * k + 1), np.uint8)) > 0  # edges are shadow
    if core.sum() < 200:
        return None
    px = lab[core]
    groups = _groups(px, PALETTE_K, MERGE_L, PALETTE_MIN_SHARE)
    if bg is not None:
        groups = [g for g in groups if np.linalg.norm(np.array(g["lab"]) - bg) >= BACKGROUND_GAP]
    if not groups:
        return None
    return {"groups": groups, "L": float(np.median(px[:, 0]))}


def pair_groups(garment: list[dict], result: list[dict], l_offset: float = 0.0, strict: bool = True) -> list[tuple[int, int]]:
    """Which result group is each garment group: [(garment i, result j), ...].

    One-to-one, the cheapest overall by a/b distance, a little lightness
    (after removing l_offset, the scene's light: result minus garment) and
    the difference in area share - so a colour that drifted a long way still
    finds the group of its own size rather than a nearer stranger. strict
    drops pairs that can't be the same fabric: those pixels are left alone.
    """
    from scipy.optimize import linear_sum_assignment

    if not garment or not result:
        return []
    g = np.array([x["lab"] for x in garment], np.float32)
    r = np.array([x["lab"] for x in result], np.float32)
    ab = np.linalg.norm(g[:, None, 1:] - r[None, :, 1:], axis=2)
    dl = r[None, :, 0] - g[:, None, 0]
    gs, rs = np.array([x["share"] for x in garment]), np.array([x["share"] for x in result])
    cost = ab + PAIR_L * np.abs(dl - l_offset) + PAIR_SHARE * np.abs(gs[:, None] - rs[None, :])
    pairs = []
    for i, j in zip(*linear_sum_assignment(cost)):
        ratio = rs[j] / gs[i]
        if strict and (
            ab[i, j] > COLOUR_MAX_GAP
            or abs(dl[i, j]) > COLOUR_MAX_L_GAP
            or (ab[i, j] > 20 and not 1 / 2 < ratio < 2)
        ):
            continue
        pairs.append((int(i), int(j)))
    return pairs


def palette_region(mask: np.ndarray, cloth: np.ndarray | None) -> tuple[np.ndarray | None, np.ndarray]:
    """Where the new garment's colours are measured: (pixels or None, mask distance).

    With the parser's clothing: clothing inside the mask, a few pixels in from
    its edge (None when there is too little to measure). Without: the core of
    the mask, whose rim is background.
    """
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    if cloth is None:
        return dist >= 0.2 * dist.max(), dist
    k = max(3, int(0.006 * mask.shape[0]) | 1)
    core = cv2.erode((cloth & mask).astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    return (core if core.sum() >= max(500, 0.1 * mask.sum()) else None), dist


def match_palette(
    generated: np.ndarray, mask: np.ndarray, palette: dict | None, cloth: np.ndarray | None = None
) -> tuple[np.ndarray, str | None]:
    """Shift each colour group of the new garment toward the store photo's.

    generated: HxWx3 uint8 RGB; mask: HxW bool, the repainted area; palette:
    garment_palette() of the garment photo; cloth: HxW bool, where the human
    parser sees clothing in `generated` (masks.clothing). Returns (image, what
    was done or None).

    Only clothing moves. Skin is the hue of a tan or brown top and a dark
    backdrop the hue of a black one, so colour alone can't keep them out; the
    parser can. Without cloth (no parser to hand) the core of the mask stands
    in for it and colour is all that protects skin.

    Each paired group gets one offset: a/b toward the garment's (up to
    COLOUR_MAX_SHIFT, the cap the one-colour correction has always had - past
    it the try-on is wrong, not tinted) and, with two or more pairs, at most
    PALETTE_MAX_L of lightness to restore the contrast between the groups.
    Lightness is otherwise the scene's: an offset per group moves a fold and
    its shadow together, nothing is flattened. Each pixel takes the offsets of
    the groups it resembles (soft, so an edge between two colours blends), less
    the further it is from all of them; unpaired groups hold theirs at zero.
    """
    if palette is None or not mask.any():
        return generated, None
    core, dist = palette_region(mask, cloth)
    if core is None:
        return generated, None
    lab = _lab(generated)
    px = lab[core]
    result = _groups(px, RESULT_K, RESULT_MERGE_L, RESULT_MIN_SHARE)
    garment = palette["groups"]
    light = float(np.clip(np.median(px[:, 0]) - palette["L"], -15, 15))
    pairs = pair_groups(garment, result, light)
    if not pairs:
        return generated, None
    g = np.array([x["lab"] for x in garment], np.float32)
    r = np.array([x["lab"] for x in result], np.float32)
    shifts = np.zeros((len(result), 3), np.float32)
    share = sum(garment[i]["share"] for i, _ in pairs)
    # What the scene's light did to lightness, judged over all the pairs.
    light = sum(garment[i]["share"] * (r[j, 0] - g[i, 0]) for i, j in pairs) / share
    moved = 0.0
    for i, j in pairs:
        gap = g[i] - r[j]
        ab_gap = float(np.linalg.norm(gap[1:]))
        if ab_gap >= COLOUR_MIN_GAP:
            shifts[j, 1:] = gap[1:] * min(1.0, COLOUR_MAX_SHIFT / ab_gap)
        if len(pairs) > 1:
            shifts[j, 0] = np.clip(PALETTE_L_SHARE * (gap[0] + light), -PALETTE_MAX_L, PALETTE_MAX_L)
        moved += garment[i]["share"] / share * float(np.linalg.norm(shifts[j]))
    if not np.abs(shifts).max() > 0:
        return generated, None
    # The same fabric in shadow, split off as its own group: it moves with the lit part.
    paired = {j for _, j in pairs}
    lit = r[:, 0].copy()  # the lightness at which a group takes its whole shift
    for u in set(range(len(result))) - paired:
        near = min(paired, key=lambda j: np.linalg.norm(r[u, 1:] - r[j, 1:]))
        if np.linalg.norm(r[u, 1:] - r[near, 1:]) < MERGE_AB:
            shifts[u, 1:] = shifts[near, 1:]
            lit[u] = max(lit[u], r[near, 0])

    num = np.zeros(lab.shape, np.float32)
    den = np.full(lab.shape[:2], 1e-6, np.float32)
    best = np.zeros(lab.shape[:2], np.float32)
    for j, grp in enumerate(result):
        d2 = ((lab[:, :, 1:] - r[j, 1:]) ** 2).sum(2) + (ASSIGN_L * (lab[:, :, 0] - r[j, 0])) ** 2
        w = np.exp(-0.5 * d2 / max(6.0, 1.5 * grp["spread"]) ** 2)
        # A shadow on a fabric lowers its chroma with its lightness, so a pixel
        # darker than its group takes less of the a/b shift: the full shift on a
        # near-black fold would paint it a colour no shadow has.
        dark = np.clip(lab[:, :, 0] / max(lit[j], 3.0), 0, 1.25)
        num += w[..., None] * shifts[j] * np.dstack([np.ones_like(dark), dark, dark])
        den += w
        best = np.maximum(best, w)
    field = num / den[..., None] * best[..., None]
    # A light blur so neighbours move together; wider would carry one stripe's
    # shift into the next.
    field = cv2.GaussianBlur(field, (5, 5), 0)
    # Near-black can't hold much colour, whatever group claimed it.
    size = np.linalg.norm(field[:, :, 1:], axis=2)
    field[:, :, 1:] *= np.minimum(1.0, (lab[:, :, 0] + 2.0) / np.maximum(size, 1e-6))[..., None]
    f = max(5, int(0.012 * mask.shape[0]) | 1)
    field *= np.clip(dist / (2.0 * f), 0, 1)[..., None]
    if cloth is not None:
        # Fades out over the last few pixels inside the clothing's edge - few,
        # or the garment keeps a rim of its old colour.
        inside = cv2.distanceTransform(cloth.astype(np.uint8), cv2.DIST_L2, 5)
        field *= np.clip(inside / 4.0, 0, 1)[..., None]
    out = cv2.cvtColor(lab + field, cv2.COLOR_LAB2RGB)
    out = (np.clip(out, 0, 1) * 255).round().astype(np.uint8)
    # Pixels given no shift keep their exact values (the trip through Lab rounds).
    still = ~mask | (np.abs(field).max(2) < 0.05)
    out[still] = generated[still]
    return out, f"palette {len(pairs)} group{'s' if len(pairs) > 1 else ''}, dE {moved:.0f}"
