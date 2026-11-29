"""Garment background removal: the endpoint and the checks that keep a bad cut-out from being offered."""

import io
import json

import numpy as np
from PIL import Image

from server import cutout


def _jpeg(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "JPEG")
    return buf.getvalue()


def _fake_mask(mask: np.ndarray):
    """Stand in for rembg.remove(..., only_mask=True) with a fixed mask."""
    def remove(img, session=None, only_mask=False):
        return Image.fromarray(mask).resize(img.size)
    return remove


def _run(monkeypatch, mask):
    import rembg
    monkeypatch.setattr(rembg, "remove", _fake_mask(mask))
    monkeypatch.setattr(cutout, "_session", lambda: None)
    return cutout.cutout(_jpeg(Image.new("RGB", (300, 400), (200, 30, 30))))


def test_good_mask_gives_garment_on_white(monkeypatch):
    m = np.zeros((400, 300), np.uint8)
    m[100:300, 75:225] = 255
    out, why, evened, checks = _run(monkeypatch, m)
    assert why == "" and out is not None
    img = np.asarray(Image.open(io.BytesIO(out)).convert("RGB"))
    assert img[5, 5].min() > 245  # background is white
    assert img[200, 150][0] > 150 and img[200, 150][1] < 80  # garment kept


def test_speck_is_not_offered(monkeypatch):
    m = np.zeros((400, 300), np.uint8)
    m[10:15, 10:15] = 255
    out, why, _, _ = _run(monkeypatch, m)
    assert out is None and "find" in why


def test_everything_kept_is_not_offered(monkeypatch):
    out, why, _, _ = _run(monkeypatch, np.full((400, 300), 255, np.uint8))
    assert out is None and "separate" in why


def test_pieces_are_not_offered(monkeypatch):
    m = np.zeros((400, 300), np.uint8)
    m[50:150, 30:120] = 255
    m[250:350, 180:270] = 255
    out, why, _, _ = _run(monkeypatch, m)
    assert out is None and "pieces" in why


async def test_endpoint_returns_jpeg_or_422(client, monkeypatch):
    monkeypatch.setattr(cutout, "cutout", lambda data: (data, "", True, [{"code": "edge", "message": "runs off the left edge"}]))
    files = {"image": ("g.jpg", _jpeg(Image.new("RGB", (64, 64), "navy")), "image/jpeg")}
    r = await client.post("/api/garments/cutout", files=files)
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert r.headers["x-shadows-evened"] == "1"
    assert json.loads(r.headers["x-photo-checks"])[0]["code"] == "edge"

    monkeypatch.setattr(cutout, "cutout", lambda data: (None, "the garment came out in pieces", False, []))
    r = await client.post("/api/garments/cutout", files=files)
    assert r.status_code == 422 and "original photo will be used" in r.json()["detail"]


def _garment(colour, shadow):
    """A 200x300 garment of `colour`, its top half darkened by `shadow` (0..1), mask covering it."""
    rgb = np.full((300, 200, 3), colour, np.uint8)
    ramp = np.linspace(1 - shadow, 1, 150)[:, None, None]
    rgb[:150] = (rgb[:150] * ramp).astype(np.uint8)
    return rgb, np.ones((300, 200))


def test_even_light_brightens_a_shadow():
    rgb, a = _garment((235, 228, 210), shadow=0.45)
    out = cutout.even_light(rgb, a, rgb, a)
    assert out is not None
    assert out[10].mean() - rgb[10].mean() > 40   # the shadowed top got much brighter
    assert abs(int(out[250].mean()) - int(rgb[250].mean())) < 6  # the lit part barely moved


def test_even_light_leaves_dark_and_even_garments_alone():
    rgb, a = _garment((25, 25, 28), shadow=0.45)
    assert cutout.even_light(rgb, a, rgb, a) is None  # black stays black
    rgb, a = _garment((40, 90, 100), shadow=0.0)
    assert cutout.even_light(rgb, a, rgb, a) is None  # no shadow, nothing to do


def _codes(rgb, alpha):
    return {c["code"] for c in cutout.photo_checks(rgb, alpha)}


def test_checks_flag_a_garment_off_the_edge():
    rgb = np.full((300, 200, 3), 230, np.uint8)
    a = np.zeros((300, 200))
    a[60:240, 0:150] = 1  # runs off the left edge, like sleeves out of frame
    assert "edge" in _codes(rgb, a)


def test_checks_flag_a_strong_shadow():
    rgb, a = _garment((235, 228, 210), shadow=0.7)
    a = np.zeros_like(a); a[40:260, 30:170] = 1  # inside the frame
    assert _codes(rgb, a) == {"shadow"}


def test_clean_photo_gets_no_advice():
    rgb = np.full((300, 200, 3), 255, np.uint8)
    rgb[40:260, 30:170] = (40, 90, 100)
    a = np.zeros((300, 200)); a[40:260, 30:170] = 1
    assert _codes(rgb, a) == set()
