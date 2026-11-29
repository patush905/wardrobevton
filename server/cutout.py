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


def cutout(jpeg: bytes) -> tuple[bytes | None, str]:
    """(JPEG of the garment on white, "") or (None, why it was not offered). Blocking."""
    from rembg import remove

    img = Image.open(io.BytesIO(jpeg)).convert("RGB")
    small = img.copy()
    small.thumbnail((WORK_SIZE, WORK_SIZE))
    alpha = remove(small, session=_session(), only_mask=True)

    hard = np.asarray(alpha) > 127
    share = float(hard.mean())
    if share < MIN_FOREGROUND:
        return None, "couldn't find the garment in the photo"
    if share > MAX_FOREGROUND:
        return None, "couldn't separate the garment from the background"
    if _main_part_share(hard) < MIN_MAIN_PART:
        return None, "the garment came out in pieces"

    # Scale the mask to full size; a 1 px blur hides the stair-steps.
    alpha = alpha.resize(img.size, Image.BILINEAR).filter(ImageFilter.GaussianBlur(1))
    out = Image.new("RGB", img.size, (255, 255, 255))
    out.paste(img, mask=alpha)
    buf = io.BytesIO()
    out.save(buf, "JPEG", quality=95)
    return buf.getvalue(), ""
