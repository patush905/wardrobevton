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


def densepose_hands(part_index: np.ndarray, grow: float = 0.012) -> np.ndarray:
    """Hand pixels from DensePose, grown a little so the new sleeve stops short of them.

    DensePose finds hands wherever they are, unlike the arm-stroke rule in
    hands() above, which only keeps hands that stick out past the stroke.
    grow is a fraction of the image height.
    """
    found = np.isin(part_index, DP_HANDS).astype(np.uint8)
    k = max(3, int(grow * part_index.shape[0]) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.dilate(found, kernel) > 0


def protect(mask: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Take keep out of mask, then drop slivers of mask the cut leaves behind."""
    mask = mask & ~keep
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel) > 0


def paste_back(generated: np.ndarray, original: np.ndarray, keep: np.ndarray, feather: int = 7) -> np.ndarray:
    """Put the original pixels back over keep, with a soft edge.

    The model reconstructs unmasked areas through its latent space, which
    blurs small detail - text on a phone screen, fingers. Pasting back makes
    kept regions pixel-exact. The feather grows outward from keep, so keep
    itself is fully original.
    """
    if not keep.any():
        return generated
    k = feather | 1
    alpha = cv2.dilate(keep.astype(np.uint8) * 255, np.ones((k, k), np.uint8))
    alpha = cv2.GaussianBlur(alpha, (2 * k + 1, 2 * k + 1), 0).astype(np.float32) / 255
    alpha = np.maximum(alpha, keep.astype(np.float32))[..., None]
    return (original * alpha + generated * (1 - alpha)).round().astype(np.uint8)
