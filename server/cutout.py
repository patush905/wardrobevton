"""
Garment background removal: cut the garment out of whatever it was photographed
on (a bed, a floor) and put it on plain white, which is what Leffa was trained
on and what the GPU side's garment crop and colour correction need.

Never applied silently: the add-garment dialog shows the original and the
cut-out side by side and the user picks which one becomes the garment image.
`cutout()` returns None when the result looks wrong, so the page only offers
the original.

u2net via rembg, on the CPU. Chosen over isnet-general-use on the user's own
photo (a top on a patterned bedsheet): u2net cut it cleanly and kept the sleeve
print readable; isnet kept a ghost of the sheet and washed out the sleeves.
~0.3-0.8 s per photo.
"""

import io
import logging
from functools import lru_cache

import numpy as np
from PIL import Image, ImageFilter

log = logging.getLogger("cutout")

MODEL = "u2net"
WORK_SIZE = 1024  # the mask is computed at this size, then scaled up

# Sanity limits for the mask, as shares of the image.
MIN_FOREGROUND = 0.03  # less: it found a speck, not a garment
MAX_FOREGROUND = 0.92  # more: it kept the background too
MIN_MAIN_PART = 0.85  # the biggest connected piece must hold this share of the foreground

# Shadow evening (even_light). Tuned on a cream top half in shadow (shadow
# 53 L, evened cleanly) and checked to leave a black top (median L 13) and an
# evenly lit teal tee (shadow 1 L) alone.
SHADOW_SIGMA = 0.06  # blur for the lighting field, as a share of the image size
MIN_GARMENT_L = 35  # darker garments are left alone (L*, 0-100)
MIN_SHADOW_DL = 12  # smaller brightness spread across the garment isn't a shadow
MAX_GAIN = 2.3  # never brighten anything more than this

# Photo checks (photo_checks): advice shown in the add-garment dialog.
EDGE_SHARE = 0.02  # garment on more than this share of a border strip = runs off that edge
STRONG_SHADOW_DL = 25  # shadow worth telling the user about (the cream top had 56)
MAX_UNSURE = 0.12  # uncertain outline pixels, as a share of the garment area (the cream top: ~5%)


@lru_cache
def _session():
    from rembg import new_session  # heavy import: only when first used

    return new_session(MODEL)


def _main_part_share(mask: np.ndarray) -> float:
    from scipy import ndimage

    labels, n = ndimage.label(mask)
    if n == 0:
        return 0.0
    sizes = np.bincount(labels.ravel())[1:]
    return float(sizes.max() / sizes.sum())


def even_light(small_rgb: np.ndarray, small_alpha: np.ndarray, full_rgb: np.ndarray,
               full_alpha: np.ndarray) -> np.ndarray | None:
    """Brighten shadowed parts of the garment and take out their cool shadow tint.

    A shadow across a garment photo is part of the garment's pixels, so
    background removal keeps it, and the try-on model copies it: a cream top
    half in shadow came out beige-grey. The correction is a smooth field (the
    garment's own brightness and tint, blurred a lot), so prints, folds and
    texture ride along unchanged. Computed at work size, applied at full size.

    None when there's nothing to fix: a dark garment (brightening it would turn
    black into grey) or no real shadow.
    """
    import cv2

    lab = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    m = (small_alpha > 0.5).astype(np.float32)
    if m.sum() < 100:
        return None
    s = SHADOW_SIGMA * max(m.shape)

    def field(x):  # blur inside the garment only
        return cv2.GaussianBlur(x * m, (0, 0), s) / np.maximum(cv2.GaussianBlur(m, (0, 0), s), 1e-3)

    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    illum = field(L)
    v = illum[m > 0]
    median_L = float(np.median(L[m > 0])) * 100 / 255
    shadow = float(np.percentile(v, 95) - np.percentile(v, 5)) * 100 / 255
    if median_L < MIN_GARMENT_L or shadow < MIN_SHADOW_DL:
        return None

    target = np.percentile(v, 90)
    gain = np.clip(target / np.maximum(illum, 1), 1.0, MAX_GAIN)
    depth = np.clip((target - illum) / max(target - np.percentile(v, 5), 1), 0, 1)  # 0 lit, 1 darkest
    lit = (illum >= np.percentile(v, 75)) & (m > 0)
    da = (np.median(A[lit]) - field(A)) * depth
    db = (np.median(B[lit]) - field(B)) * depth

    h, w = full_rgb.shape[:2]
    up = lambda x: cv2.resize(x.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)  # noqa: E731
    big = cv2.cvtColor(full_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    a = full_alpha.astype(np.float32)
    big[..., 0] = big[..., 0] * (1 + (up(gain) - 1) * a)
    big[..., 1] += up(da) * a
    big[..., 2] += up(db) * a
    return cv2.cvtColor(np.clip(big, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


def photo_checks(small_rgb: np.ndarray, alpha: np.ndarray) -> list[dict]:
    """What about this garment photo will hurt the try-on, as [{"code", "message"}].

    Advice, never a refusal. Found on a real case: a cream top photographed
    with both sleeves off the frame and a shadow across it came out khaki -
    the colour correction couldn't measure it and the model copied the shadow.
    """
    import cv2

    checks = []
    a = alpha.astype(np.float32)
    garment = a > 0.5
    b = max(2, int(0.004 * max(a.shape)))
    sides = {"top": a[:b], "bottom": a[-b:], "left": a[:, :b], "right": a[:, -b:]}
    off = [name for name, strip in sides.items() if (strip > 0.5).mean() > EDGE_SHARE]
    if off:
        checks.append({"code": "edge", "message": (
            f"The garment runs off the {' and '.join(off)} edge of the photo, so its true colour "
            "can't be measured. Retake it with some space around the whole garment.")})

    lab = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0] * 100 / 255
    m = garment.astype(np.float32)
    s = SHADOW_SIGMA * max(m.shape)
    illum = cv2.GaussianBlur(L * m, (0, 0), s) / np.maximum(cv2.GaussianBlur(m, (0, 0), s), 1e-3)
    v = illum[garment]
    if v.size and np.median(L[garment]) >= MIN_GARMENT_L:
        shadow = float(np.percentile(v, 95) - np.percentile(v, 5))
        if shadow >= STRONG_SHADOW_DL:
            checks.append({"code": "shadow", "message": (
                "There's a strong shadow across the garment. It has been evened out, but the "
                "colour is most accurate from a photo in even light with no shadow on it.")})

    unsure = ((a > 0.1) & (a < 0.9)).sum() / max(garment.sum(), 1)
    if unsure > MAX_UNSURE:
        checks.append({"code": "outline", "message": (
            "The garment's outline is hard to tell from the background. Check the cut-out, "
            "or photograph it on a plain surface that contrasts with it.")})
    return checks


def cutout(jpeg: bytes) -> tuple[bytes | None, str, bool, list[dict]]:
    """(JPEG of the garment on white, "", shadows evened?, photo checks) or
    (None, why not offered, False, []). Blocking."""
    from rembg import remove

    img = Image.open(io.BytesIO(jpeg)).convert("RGB")
    small = img.copy()
    small.thumbnail((WORK_SIZE, WORK_SIZE))
    alpha = remove(small, session=_session(), only_mask=True)

    hard = np.asarray(alpha) > 127
    share = float(hard.mean())
    if share < MIN_FOREGROUND:
        return None, "couldn't find the garment in the photo", False, []
    if share > MAX_FOREGROUND:
        return None, "couldn't separate the garment from the background", False, []
    if _main_part_share(hard) < MIN_MAIN_PART:
        return None, "the garment came out in pieces", False, []

    # Scale the mask to full size; a 1 px blur hides the stair-steps.
    full_alpha = alpha.resize(img.size, Image.BILINEAR).filter(ImageFilter.GaussianBlur(1))
    evened = even_light(np.asarray(small), np.asarray(alpha) / 255.0,
                        np.asarray(img), np.asarray(full_alpha) / 255.0)
    garment = Image.fromarray(evened) if evened is not None else img
    out = Image.new("RGB", img.size, (255, 255, 255))
    out.paste(garment, mask=full_alpha)
    buf = io.BytesIO()
    out.save(buf, "JPEG", quality=95)
    return buf.getvalue(), "", evened is not None, photo_checks(np.asarray(small), np.asarray(alpha) / 255.0)
