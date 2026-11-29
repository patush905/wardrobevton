"""
Corrections on top of Leffa's agnostic mask.

Leffa builds the mask (the region it repaints) only from what the person is
wearing now, never from the garment going on, and the model fills whatever
region it is given. That is where most try-on failures come from, so these
functions reshape the mask after get_agnostic_mask_hd/dc has made it.

Everything here works at the parse resolution (384x512): `mask` is an HxW bool
array, `parse` the label map from Leffa's human parser (leffa_utils.utils
label_map), `keypoints` OpenPose's 18 [x, y] points, [0, 0] where missed.
Only NumPy and OpenCV, so it runs the same in the Modal containers, in
training and on a laptop.
"""

from __future__ import annotations

import cv2
import numpy as np

# Leffa parse labels (leffa_utils.utils.label_map).
HAT, HAIR, SUNGLASSES, UPPER, SKIRT, PANTS, DRESS, HEAD = 1, 2, 3, 4, 5, 6, 7, 11
LEFT_ARM, RIGHT_ARM = 14, 15
BELT, SCARF = 8, 17

# OpenPose (COCO-18) indices: (shoulder, elbow, wrist) per arm, and the hips.
ARMS = ((2, 3, 4), (5, 6, 7))
SHOULDERS, HIPS = (2, 5), (8, 11)

ARM_WIDTH = 60  # Leffa's arm stroke width for the VITON-HD model, at 512 px tall


def _seen(point) -> bool:
    return point[0] > 1 or point[1] > 1


def body_lines(keypoints) -> tuple[float, float] | None:
    """(hip y, torso length) in pixels, or None if shoulders or hips were missed.

    Torso length (shoulder line to hip line) is the unit every margin below is
    measured in, so the rules mean the same for near and far subjects.
    """
    hips = [keypoints[i][1] for i in HIPS if _seen(keypoints[i])]
    shoulders = [keypoints[i][1] for i in SHOULDERS if _seen(keypoints[i])]
    if not hips or not shoulders:
        return None
    hip = float(np.mean(hips))
    return hip, hip - float(np.mean(shoulders))


def arm_strokes(keypoints, shape: tuple[int, int]) -> np.ndarray:
    """The shoulder -> elbow -> wrist strokes Leffa adds so sleeves can change."""
    h, _ = shape
    width = int(ARM_WIDTH / 512 * h)
    m = np.zeros(shape, np.uint8)
    for shoulder, elbow, wrist in ARMS:
        if not _seen(keypoints[wrist]):
            continue
        a, b, c = (np.array(keypoints[i], float) for i in (shoulder, elbow, wrist))
        c = b + 1.2 * (c - b)  # Leffa runs the stroke a little past the wrist
        cv2.polylines(m, [np.array([a, b, c]).astype(np.int32)], False, 255, width)
        cv2.circle(m, tuple(int(v) for v in a), width // 2, 255, -1)
    return cv2.dilate(m, np.ones((5, 5), np.uint8), iterations=4) > 0


def hands(parse: np.ndarray, keypoints) -> np.ndarray:
    """Arm pixels outside the strokes: the hands, which always stay."""
    return np.isin(parse, (LEFT_ARM, RIGHT_ARM)) & ~arm_strokes(keypoints, parse.shape)


def keep_lower_garment(mask: np.ndarray, parse: np.ndarray) -> np.ndarray:
    """Take skirt and pants back out of an upper-body mask.

    Leffa erodes the "keep" region before subtracting it, which leaves a thin
    ring of mask around a skirt or shorts. When the whole garment is in frame
    the ring closes, and Leffa's hole filling then floods the skirt into the
    mask - the top comes out as a dress.
    """
    label = np.isin(parse, (SKIRT, PANTS))
    mask = mask & ~(cv2.erode(label.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    # That still leaves the ring itself. Keep it only where it touches the rest
    # of the mask (the waist, where a little overlap blends the seam).
    rest = cv2.dilate((mask & ~label).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    mask = mask & (~label | rest)
    # Opening drops the last 1-2 px slivers of ring without moving real edges.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel) > 0


def cap_at_hips(mask: np.ndarray, parse: np.ndarray, keypoints, margin: float = 0.10) -> np.ndarray:
    """Stop the mask a little below the hips when the parser saw one long dress.

    A top and skirt of the same colour parse as a single dress, so the mask
    runs to the hem and a T-shirt is painted as a dress. Only applied when
    there is no skirt or pants in the parse: a long tunic over jeans keeps its
    full mask, or its hem would be left behind. Sleeves stay masked.
    """
    lines = body_lines(keypoints)
    if lines is None or np.isin(parse, (SKIRT, PANTS)).sum() > 0.01 * parse.size:
        return mask
    hip, torso = lines
    if not (parse[int(min(hip + margin * torso, parse.shape[0] - 1)) :] == DRESS).any():
        return mask
    rows = np.arange(parse.shape[0])[:, None]
    return mask & ((rows < hip + margin * torso) | arm_strokes(keypoints, parse.shape))


def extend_down(mask: np.ndarray, parse: np.ndarray, keypoints, margin: float = 0.15) -> np.ndarray:
    """Grow the mask down the body to `margin` torso lengths below the hips.

    Covers whatever is there - midriff, waistband, the top of a skirt - so the
    garment going on is free to be longer than the one coming off. Hands stay.
    """
    lines = body_lines(keypoints)
    if lines is None or not mask.any():
        return mask
    hip, torso = lines
    h, w = parse.shape
    rows = np.arange(h)[:, None]
    band = (rows > np.where(mask.any(1))[0].min()) & (rows < hip + margin * torso)

    body = (parse > 0) & ~np.isin(parse, (HAT, HAIR, SUNGLASSES, HEAD, LEFT_ARM, RIGHT_ARM))
    # The parser sometimes calls bare midriff background; the columns between
    # the hips (widened to the body's edge) are covered either way.
    xs = [keypoints[i][0] for i in HIPS if _seen(keypoints[i])]
    pad = 0.35 * (max(xs) - min(xs)) if len(xs) == 2 else 0
    cols = np.arange(w)[None, :]
    body |= (cols > min(xs) - pad) & (cols < max(xs) + pad) & (rows > hip - 0.5 * torso)
    body = cv2.dilate(body.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0

    return (mask | (body & band)) & ~hands(parse, keypoints)


def upper_body(mask: np.ndarray, parse: np.ndarray, keypoints, extend: float = 0.0) -> np.ndarray:
    """All the corrections for an upper-body try-on, in order.

    extend: how far below the hips to grow the mask, in torso lengths; 0 leaves
    it at the hem of the current top. Only worth using with a model tuned on
    extended masks (train_lora.py) - stock Leffa fills the extra with fabric.
    """
    mask = keep_lower_garment(mask, parse)
    mask = cap_at_hips(mask, parse, keypoints)
    if extend > 0:
        mask = extend_down(mask, parse, keypoints, margin=extend)
    return mask


# --- Fit options chosen by the user -----------------------------------------
#
# Leffa has no text input, so "how should this fit" can only be said through
# the mask: it paints the garment into exactly the region it is given. Each
# option below reshapes that region. All measured in torso lengths / hip
# widths so they mean the same at any distance from the camera.

FIT_OPTIONS = {
    "length": ("as_worn", "longer", "long"),
    "width": ("regular", "fitted", "loose"),
    "tuck": ("off", "on"),
    "crop": ("off", "on"),
}
FIT_DEFAULT = {k: v[0] for k, v in FIT_OPTIONS.items()}

LENGTH_MARGIN = {"as_worn": 0.0, "longer": 0.15, "long": 0.30}
TUCK_AT = -0.12  # waistband: a little above the OpenPose hip points
CROP_AT = 0.75  # crop hem, in torso lengths below the shoulder line


def check_fit(fit: dict | None) -> dict:
    """Fill in defaults and reject unknown options or values."""
    fit = {**FIT_DEFAULT, **(fit or {})}
    for k, v in fit.items():
        if k not in FIT_OPTIONS:
            raise ValueError(f"unknown fit option: {k}")
        if v not in FIT_OPTIONS[k]:
            raise ValueError(f"fit {k} must be one of {', '.join(FIT_OPTIONS[k])}, not {v!r}")
    return fit


def cut_below(mask: np.ndarray, keypoints, y: float) -> np.ndarray:
    """Drop the mask below row y, keeping the sleeves (arm strokes)."""
    rows = np.arange(mask.shape[0])[:, None]
    return mask & ((rows < y) | arm_strokes(keypoints, mask.shape))


def fit_width(mask: np.ndarray, parse: np.ndarray, keypoints, width: str) -> np.ndarray:
    """fitted: no further out than the person's outline. loose: wider at the sides."""
    if width == "regular" or not mask.any():
        return mask
    h, _ = parse.shape
    if width == "fitted":
        body = (parse > 0).astype(np.uint8)
        pad = max(3, int(0.012 * h))
        return mask & (cv2.dilate(body, np.ones((pad, pad), np.uint8)) > 0)
    # loose: grow sideways only, from the armpits down, never over head or hands
    xs = [keypoints[i][0] for i in HIPS if _seen(keypoints[i])]
    lines = body_lines(keypoints)
    if len(xs) < 2 or lines is None:
        return mask
    hip, torso = lines
    grow = max(3, int(0.25 * abs(xs[1] - xs[0])))
    wide = cv2.dilate(mask.astype(np.uint8), np.ones((1, 2 * grow + 1), np.uint8)) > 0
    rows = np.arange(h)[:, None]
    torso_rows = rows > hip - 0.75 * torso
    keep_out = np.isin(parse, (HAT, HAIR, SUNGLASSES, HEAD)) | hands(parse, keypoints)
    return mask | (wide & torso_rows & ~keep_out)


def apply_fit(mask: np.ndarray, parse: np.ndarray, keypoints, fit: dict | None) -> tuple[np.ndarray, dict]:
    """Reshape an upper-body mask for the chosen fit.

    Returns the mask and the options that changed it. Crop wins over tuck,
    and either one wins over length, since a cut hem leaves nothing to grow.
    """
    fit = check_fit(fit)
    lines = body_lines(keypoints)
    applied = {}
    if lines is None:
        return mask, applied  # no shoulders or hips found: leave Leffa's mask alone
    hip, torso = lines
    shoulder = hip - torso

    if fit["crop"] == "on":
        mask = cut_below(mask, keypoints, shoulder + CROP_AT * torso)
        applied["crop"] = "on"
    elif fit["tuck"] == "on":
        mask = cut_below(mask, keypoints, hip + TUCK_AT * torso)
        applied["tuck"] = "on"
    elif fit["length"] != "as_worn":
        mask = extend_down(mask, parse, keypoints, margin=LENGTH_MARGIN[fit["length"]])
        applied["length"] = fit["length"]

    if fit["width"] != "regular":
        mask = fit_width(mask, parse, keypoints, fit["width"])
        applied["width"] = fit["width"]
    return mask, applied


# --- Regions that must come through untouched --------------------------------
#
# Anything inside the mask is repainted, and an upper-body mask covers the
# whole torso plus arm strokes that run past the wrists. A hand held over the
# chest - a mirror selfie with the phone in front - sits inside it and is
# painted over, phone and all. These work at full resolution (H x W).

# DensePose part index (the I channel of predict_iuv): 3 right hand, 4 left hand.
DP_HANDS = (3, 4)
HAND_CLEAR = 11  # px (at 1024 tall) kept free between a protected hand and clothing


def densepose_hands(part_index: np.ndarray, grow: float = 0.012, parse: np.ndarray | None = None) -> np.ndarray:
    """Hand pixels from DensePose, grown a little so the new sleeve stops short of them.

    DensePose finds hands wherever they are, unlike the arm-stroke rule in
    hands() above, which only keeps hands that stick out past the stroke.
    grow is a fraction of the image height.

    parse: the parser's label map for the same frame (any resolution). With
    it, whatever the parser calls top or dress, plus HAND_CLEAR px, is taken
    back out. Growing a hand that rests on the hip or ends a long sleeve
    otherwise keeps a rim of the old garment beside it, and the model
    continues that fabric into the new one (a black top came out grey). The
    price: something held against a long sleeve is no longer kept by this
    alone - that is what the user's keep brush is for.
    """
    found = np.isin(part_index, DP_HANDS).astype(np.uint8)
    k = max(3, int(grow * part_index.shape[0]) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    grown = cv2.dilate(found, kernel) > 0
    if parse is None:
        return grown
    h, w = part_index.shape
    clothes = cv2.resize(np.isin(parse, (UPPER, DRESS)).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    clear = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (HAND_CLEAR, HAND_CLEAR))
    return grown & ~(cv2.dilate(clothes, clear) > 0)


def clothing(parse: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Where the parser sees clothing, at size (W, H): H x W bool.

    Every garment label, not only the one being tried on - the parser calls a
    long top a dress or its hem a skirt, and a seam through the new garment is
    worse than including the trousers. Skin, hair, bags and background are out.
    """
    cloth = np.isin(parse, (UPPER, SKIRT, PANTS, DRESS, BELT, SCARF)).astype(np.uint8)
    return cv2.resize(cloth, size, interpolation=cv2.INTER_LINEAR) > 0


def protect(mask: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Take keep out of mask, then drop slivers of mask the cut leaves behind."""
    mask = mask & ~keep
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel) > 0


def keep_alpha(keep: np.ndarray, feather: int = 7, inward: bool = True) -> np.ndarray:
    """How much of the original to show per pixel (float32, 0-1) when pasting keep back.

    inward: the soft edge lies inside keep - 0 at its border, 1 a few pixels
    in, 0 everywhere outside - so nothing that was not asked for comes back.
    Otherwise keep is fully original and the fade runs `feather` px outward,
    which next to a hand brings back a rim of the old sleeve.
    """
    k = feather | 1
    if inward:
        blur = cv2.GaussianBlur(keep.astype(np.float32), (2 * k + 1, 2 * k + 1), 0)
        return np.clip((blur - 0.5) * 2, 0, 1) * keep
    alpha = cv2.dilate(keep.astype(np.uint8) * 255, np.ones((k, k), np.uint8))
    alpha = cv2.GaussianBlur(alpha, (2 * k + 1, 2 * k + 1), 0).astype(np.float32) / 255
    return np.maximum(alpha, keep.astype(np.float32))


def paste_back(
    generated: np.ndarray, original: np.ndarray, keep: np.ndarray, feather: int = 7, inward: bool = True
) -> np.ndarray:
    """Put the original pixels back over keep, with a soft edge.

    The model reconstructs unmasked areas through its latent space, which
    blurs small detail - text on a phone screen, fingers. Pasting back makes
    kept regions pixel-exact, apart from the soft edge: see keep_alpha for
    which side of keep's border it falls on.
    """
    if not keep.any():
        return generated
    alpha = keep_alpha(keep, feather, inward)[..., None]
    return (original * alpha + generated * (1 - alpha)).round().astype(np.uint8)


# --- Person crop --------------------------------------------------------------
#
# Leffa works at 768x1024 and was trained on studio photos framed head to
# mid-thigh. Fit a full-body runway or event shot into that and the torso is
# a couple of hundred pixels tall: the new top is barely painted, or the old
# one shows through. So when the person is small in the frame, the try-on runs
# on a 3:4 crop around them and the result is pasted back into the full photo.

CROP_MIN_ZOOM = 1.25  # below this the person already fills the frame
CROP_MAX_ZOOM = 4.0  # beyond this the crop is mostly upscaling blur


def crop_box(
    parse: np.ndarray, keypoints, garment: str = "upper_body", margin: float = 0.10
) -> tuple[tuple[int, int, int, int], float] | None:
    """The 3:4 box to run the try-on in, or None to use the whole frame.

    parse and keypoints come from a first pass over the whole photo. Returns
    ((x0, y0, x1, y1), zoom) in parse pixels: the box is exactly 3:4, inside
    the frame, and holds the person from the top of the head down to - for
    tops - half a torso length below the hips, the framing the VITON-HD model
    knows. Other garments keep the whole person. None when the zoom would be
    under CROP_MIN_ZOOM.

    The person is the parser's largest blob, not OpenPose's skeleton: in event
    photos OpenPose often returns someone in the audience (Leffa's wrapper
    takes the first body it lists), while the parser stays on the subject. The
    keypoints are only trusted for the hip line when they sit on that blob.
    """
    h, w = parse.shape
    if w * 4 != h * 3:
        return None
    n, labels, stats, _ = cv2.connectedComponentsWithStats((parse > 0).astype(np.uint8))
    if n < 2:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    person = labels == i
    if stats[i, cv2.CC_STAT_AREA] < 0.004 * h * w:
        return None  # specks, not a person
    rows = np.where(person.any(1))[0]
    top, bottom = rows[0], rows[-1] + 1

    if garment == "upper_body":
        upper = np.where((person & np.isin(parse, (UPPER, LEFT_ARM, RIGHT_ARM))).any(1))[0]
        shirt = np.where((person & (parse == UPPER)).any(1))[0]
        near = cv2.dilate(person.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        torso_points = [keypoints[j] for j in SHOULDERS + HIPS]
        on_person = all(
            _seen(pt) and 0 <= int(pt[1]) < h and 0 <= int(pt[0]) < w and near[int(pt[1]), int(pt[0])]
            for pt in torso_points
        )
        lines = body_lines(keypoints) if on_person else None
        if lines is not None and lines[1] > 0:
            hip, torso = lines
            end = hip + 0.5 * torso
            if len(shirt):  # a long top stays whole
                end = max(end, shirt[-1] + 0.1 * torso)
            bottom = min(bottom, int(end))
        elif len(upper):
            # No usable skeleton: top and arms from the parser, plus a little.
            bottom = min(bottom, int(upper[-1] + 0.15 * (upper[-1] - top)))
    cols = np.where(person[top:bottom].any(0))[0]
    if bottom - top < 8 or len(cols) == 0:
        return None
    left, right = cols[0], cols[-1] + 1
    pad = margin * (bottom - top)
    bw, bh = right - left + 2 * pad, bottom - top + 2 * pad
    unit = h // 4  # the box is (3k, 4k); the frame is (3 unit, 4 unit)
    k = int(np.ceil(max(bw / 3, bh / 4, unit / CROP_MAX_ZOOM)))
    if unit / k < CROP_MIN_ZOOM:
        return None
    x0 = int(np.clip(round((left + right) / 2 - 1.5 * k), 0, w - 3 * k))
    y0 = int(np.clip(round((top + bottom) / 2 - 2 * k), 0, h - 4 * k))
    return (x0, y0, x0 + 3 * k, y0 + 4 * k), unit / k


def paste_crop(
    base: np.ndarray,
    generated: np.ndarray,
    mask: np.ndarray,
    kept: np.ndarray,
    box: tuple[int, int, int, int],
    inward: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Put a try-on made on a crop back into the full frame.

    base: the full frame (HxWx3 uint8). generated, mask, kept: the result, the
    repaint mask and the protected regions, all at the crop's resolution. box:
    where the crop sits in base. Only the repainted area and a feathered margin
    around it change; everything else in base, kept regions included, stays
    pixel-exact. Where the mask runs into the crop's edge inside the photo the
    blend fades out, so the box never shows as a seam. inward: kept regions
    were pasted into `generated` with paste_back(inward=True), so follow the
    same soft edge here instead of a hard cut at their border.
    Returns (image, mask in the full frame).
    """
    x0, y0, x1, y1 = box
    bh, bw = y1 - y0, x1 - x0
    ch, cw = mask.shape
    f = max(5, int(0.012 * ch) | 1)
    alpha = cv2.dilate(mask.astype(np.uint8) * 255, np.ones((f, f), np.uint8))
    alpha = cv2.GaussianBlur(alpha, (2 * f + 1, 2 * f + 1), 0).astype(np.float32) / 255
    if inward:
        alpha *= 1 - keep_alpha(kept)
    else:
        alpha[kept] = 0
    ramp = np.ones((ch, cw), np.float32)
    r = 3 * f
    edge = np.clip(np.arange(r, dtype=np.float32) / r, 0, 1)
    H, W = base.shape[:2]
    if x0 > 0:
        ramp[:, :r] *= edge[None, :]
    if x1 < W:
        ramp[:, -r:] *= edge[None, ::-1]
    if y0 > 0:
        ramp[:r] *= edge[:, None]
    if y1 < H:
        ramp[-r:] *= edge[::-1, None]
    alpha *= ramp
    small = lambda a: cv2.resize(a, (bw, bh), interpolation=cv2.INTER_AREA)  # noqa: E731
    a = small(alpha)[..., None]
    out = base.copy()
    out[y0:y1, x0:x1] = (small(generated) * a + base[y0:y1, x0:x1] * (1 - a)).round().astype(np.uint8)
    full = np.zeros((H, W), bool)
    full[y0:y1, x0:x1] = small(mask.astype(np.float32)) > 0.5
    return out, full
