"""Garment background removal: the endpoint and the checks that keep a bad cut-out from being offered."""

import io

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
    out, why = _run(monkeypatch, m)
    assert why == "" and out is not None
    img = np.asarray(Image.open(io.BytesIO(out)).convert("RGB"))
    assert img[5, 5].min() > 245  # background is white
    assert img[200, 150][0] > 150 and img[200, 150][1] < 80  # garment kept


def test_speck_is_not_offered(monkeypatch):
    m = np.zeros((400, 300), np.uint8)
    m[10:15, 10:15] = 255
    out, why = _run(monkeypatch, m)
    assert out is None and "find" in why


def test_everything_kept_is_not_offered(monkeypatch):
    out, why = _run(monkeypatch, np.full((400, 300), 255, np.uint8))
    assert out is None and "separate" in why


def test_pieces_are_not_offered(monkeypatch):
    m = np.zeros((400, 300), np.uint8)
    m[50:150, 30:120] = 255
    m[250:350, 180:270] = 255
    out, why = _run(monkeypatch, m)
    assert out is None and "pieces" in why


async def test_endpoint_returns_jpeg_or_422(client, monkeypatch):
    monkeypatch.setattr(cutout, "cutout", lambda data: (data, ""))
    files = {"image": ("g.jpg", _jpeg(Image.new("RGB", (64, 64), "navy")), "image/jpeg")}
    r = await client.post("/api/garments/cutout", files=files)
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"

    monkeypatch.setattr(cutout, "cutout", lambda data: (None, "the garment came out in pieces"))
    r = await client.post("/api/garments/cutout", files=files)
    assert r.status_code == 422 and "original photo will be used" in r.json()["detail"]
