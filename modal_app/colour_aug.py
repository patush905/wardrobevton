"""
Paired colour augmentation for train_lora.py.

Leffa drifts on colour: a dark teal tee comes out forest green, because the
model partly paints "a plausible top" from its prior instead of copying the
garment image. In VITON-HD the prior is rarely punished - the garment photo
and the person photo always agree, and most tops are black, white or grey.

So recolour both, the same way: one random colour transform per sample,
applied to the garment in the store photo (its cloth-mask) and to the top the
person is wearing in the target photo (the upper-clothes labels of the parse
map). Skin, hair, trousers and background stay as they are. The target is
still consistent with the reference, the colour is now one the prior would
never guess, and the only way to get it right is to read it off the garment.

The transform, in order:
  dye     multiply by a tint colour. Hue rotation does nothing to a white or
          grey top, and this is what gives those a colour: usual for pale
          tops, occasional for the rest. Multiplying keeps the shading.
  lift    for black and near-black tops, which neither of the above changes:
          add a little of a tint, more where the pixel is darker. Black turns
          into dark navy, bottle green, aubergine - the dark colours Leffa
          gets wrong - and a light print on it barely moves.
  hue     rotate over the full circle (HSV, so the result is always in gamut)
  sat     scale saturation
  val     scale brightness; mostly down, up would clip the highlights
Folds and shadows live in V and survive all of them (lift flattens them a
little). Black, white and grey tops are most of VITON-HD; without dye and lift
only about a third of the recoloured samples would look any different.

Two styles (sample_params(style=...)):
  full       the above: any hue, wide saturation and brightness. What the
             colour-aug run trained on. Many of its samples are colours no
             shop sells (a neon-green knit, a magenta denim jacket).
  realistic  a nudge, not a new garment: hue within +-40 degrees, saturation
             x0.8-1.25, brightness x0.85-1.1. A pale top is tinted to a pastel
             about half the time and a black one lifted to a very dark colour
             about half the time (weaker than in "full"); a top that already
             has a colour is never dyed. Every sample should pass for a photo
             of a real garment.

Only NumPy and OpenCV, so it runs the same in the training workers and on a
laptop.
"""

from __future__ import annotations

import colorsys
import math

import cv2
import numpy as np

# VITON-HD's image-parse-v3 (LIP labels): upper-clothes, dress, coat. The
# dataset is tops only, so all three are "the top" (same set HR-VITON uses).
GARMENT_LIP = (5, 6, 7)

DYE_PROB, DYE_PROB_PALE = 0.2, 0.75
LIFT_PROB_DARK = 0.7
SAT_RANGE = (0.6, 1.5)
VAL_RANGE = (0.6, 1.15)
# Below this share of the frame there is no top to speak of (parse failure):
# recolouring the garment photo alone would break the pairing.
MIN_REGION = 0.02

# The "realistic" style. Dye: (probability for a pale top, tint saturation);
# lift: (probability for a dark top, strength).
REAL_HUE = 40.0
REAL_SAT_RANGE = (0.8, 1.25)
REAL_VAL_RANGE = (0.85, 1.1)
REAL_DYE_PROB_PALE, REAL_DYE_SAT = 0.5, (0.08, 0.35)
REAL_LIFT_PROB_DARK, REAL_LIFT_STRENGTH = 0.5, (0.05, 0.18)
STYLES = ("full", "realistic")


def sample_params(rng, saturation: float = 0.5, value: float = 0.5, style: str = "full") -> dict:
    """One random transform. rng: a random.Random. saturation, value: the
    garment's median HSV S and V (0..1), which decide whether it needs a dye
    or a lift to change at all. style: "full" or "realistic" (module docstring)."""
    log_uniform = lambda lo, hi: math.exp(rng.uniform(math.log(lo), math.log(hi)))  # noqa: E731
    dark = value < 0.25
    pale = saturation < 0.15 and value > 0.55
    dye = lift = None
    if style == "realistic":
        if pale and rng.random() < REAL_DYE_PROB_PALE:
            dye = colorsys.hsv_to_rgb(rng.random(), rng.uniform(*REAL_DYE_SAT), 1.0)
        if dark and rng.random() < REAL_LIFT_PROB_DARK:
            strength = rng.uniform(*REAL_LIFT_STRENGTH)
            lift = tuple(strength * c for c in colorsys.hsv_to_rgb(rng.random(), rng.uniform(0.4, 0.9), 1.0))
        return {
            "dye": dye,
            "lift": lift,
            "hue": rng.uniform(-REAL_HUE, REAL_HUE),
            "sat": log_uniform(*REAL_SAT_RANGE),
            "val": log_uniform(0.95, REAL_VAL_RANGE[1]) if lift else log_uniform(*REAL_VAL_RANGE),
        }
    if style != "full":
        raise ValueError(f"unknown colour style: {style} (one of {', '.join(STYLES)})")
    if rng.random() < (DYE_PROB_PALE if pale else DYE_PROB):
        dye = colorsys.hsv_to_rgb(rng.random(), rng.uniform(0.25, 0.8), 1.0)
    if dark and rng.random() < LIFT_PROB_DARK:
        strength = rng.uniform(0.1, 0.35)
        lift = tuple(strength * c for c in colorsys.hsv_to_rgb(rng.random(), rng.uniform(0.5, 1.0), 1.0))
    return {
        "dye": dye,
        "lift": lift,
        "hue": rng.uniform(0.0, 360.0),
        "sat": log_uniform(*SAT_RANGE),
        # A lifted black is already as dark as a colour can be and still show.
        "val": log_uniform(0.85, VAL_RANGE[1]) if lift else log_uniform(*VAL_RANGE),
    }


def soft_alpha(region: np.ndarray, rgb: np.ndarray, band: int = 7, window: int = 31) -> np.ndarray:
    """A hard region -> a 0..1 matte whose edge follows the photo's edges.

    The parse maps and cloth-masks are a few pixels off in places: a rim of
    neck or studio backdrop labelled "top", or a rim of top left out. Used as
    they are, that rim is recoloured skin (or un-recoloured fabric) with a
    hard seam - a halo the model would learn to paint.

    So only the region's interior (eroded by `band`) and the clear outside
    are trusted. Pixels in the strip between are assigned by colour: closer
    to the fabric nearby or to what lies outside nearby (local mean and
    variance of each over `window` px, so a plaid's light squares still count
    as fabric). The label is the prior, and wins where the two look alike -
    white top on a white backdrop. A 1 px blur softens the result.
    """
    x = rgb.astype(np.float32) / 255.0
    r = region.astype(np.uint8)
    inside = cv2.erode(r, np.ones((2 * band + 1, 2 * band + 1), np.uint8)).astype(np.float32)
    outside = 1.0 - cv2.dilate(r, np.ones((7, 7), np.uint8)).astype(np.float32)
    k = (window, window)

    def distance(weight):
        """Squared colour distance to the weighted local mean, in local variances."""
        n = cv2.blur(weight, k)
        safe = np.maximum(n, 1e-6)
        mean = cv2.blur(x * weight[..., None], k) / safe[..., None]
        var = np.maximum(cv2.blur((x * x).sum(2) * weight, k) / safe - (mean * mean).sum(2), 0.0)
        return ((x - mean) ** 2).sum(2) / (var + 0.006), n

    d_in, n_in = distance(inside)
    d_out, n_out = distance(outside)
    prior = np.where(region, 2.0, -2.0)
    logit = np.clip(0.5 * (d_out - d_in) + prior, -30.0, 30.0)
    alpha = 1.0 / (1.0 + np.exp(-logit))
    # Nothing to compare with nearby (a strap thinner than the band): keep the label.
    alpha = np.where((n_in < 0.02) | (n_out < 0.02), region, alpha)
    alpha = np.where(inside > 0, 1.0, np.where(outside > 0, 0.0, alpha)).astype(np.float32)
    return cv2.GaussianBlur(alpha, (0, 0), 1.0)


def recolour(rgb: np.ndarray, alpha: np.ndarray, params: dict) -> np.ndarray:
    """Apply `params` to an HxWx3 uint8 RGB image where alpha (HxW, 0..1) is set."""
    x = rgb.astype(np.float32) / 255.0
    y = x * np.array(params["dye"], np.float32) if params["dye"] else x
    if params.get("lift"):
        y = y + (1.0 - y) * np.array(params["lift"], np.float32)
    hsv = cv2.cvtColor(y, cv2.COLOR_RGB2HSV)  # float: H 0..360, S and V 0..1
    hsv[..., 0] = (hsv[..., 0] + params["hue"]) % 360.0
    hsv[..., 1] = np.clip(hsv[..., 1] * params["sat"], 0.0, 1.0)
    hsv[..., 2] = np.clip(hsv[..., 2] * params["val"], 0.0, 1.0)
    y = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    a = alpha[..., None].astype(np.float32)
    return np.clip((x * (1 - a) + y * a) * 255.0 + 0.5, 0, 255).astype(np.uint8)


def recolour_pair(person: np.ndarray, parse_lip: np.ndarray, cloth: np.ndarray, cloth_mask: np.ndarray, rng,
                  style: str = "full"):
    """The same random transform on the person's top and on the garment photo.

    person, cloth: HxWx3 uint8 RGB. parse_lip: HxW LIP label map of the person.
    cloth_mask: HxW, > 127 on the garment. All four the same size.
    Returns (person, cloth, params); params is None when nothing was changed.
    """
    worn = np.isin(parse_lip, GARMENT_LIP)
    garment = cloth_mask > 127
    if worn.mean() < MIN_REGION or garment.mean() < MIN_REGION:
        return person, cloth, None
    # The garment's own colour, from the store photo (clean, evenly lit).
    core = cv2.erode(garment.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    hsv = cv2.cvtColor(cloth, cv2.COLOR_RGB2HSV)[core if core.any() else garment]
    params = sample_params(rng, float(np.median(hsv[:, 1])) / 255.0, float(np.median(hsv[:, 2])) / 255.0, style)
    return (
        recolour(person, soft_alpha(worn, person), params),
        recolour(cloth, soft_alpha(garment, cloth), params),
        params,
    )
