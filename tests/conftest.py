"""
Pytest fixtures: the app in memory mode with the mock provider, HTTP clients
for two different users, and tiny images. No GPU, no network, no Supabase.
"""

import asyncio
import io
import os

# Before anything imports the settings: a developer's .env may point at a real
# Supabase project, and environment variables win over .env. Empty = memory mode.
for _name in ("SUPABASE_URL", "SUPABASE_SERVICE_KEY", "SUPABASE_SECRET_KEY",
              "SUPABASE_ANON_KEY", "SUPABASE_PUBLISHABLE_KEY", "SUPABASE_JWT_SECRET"):
    os.environ[_name] = ""
os.environ["VTON_PROVIDER"] = "mock"
os.environ["MAX_USER_JOBS"] = "2"

import httpx  # noqa: E402
import pytest  # noqa: E402
from PIL import Image  # noqa: E402


def clear_caches():
    from server import auth, deps
    from server.config import get_settings
    from server.vton import registry

    for cached in (get_settings, deps.get_supabase, deps.get_repo, deps.get_storage,
                   registry.get_provider, auth._jwks_client):
        cached.cache_clear()


@pytest.fixture(autouse=True)
async def fresh_state(monkeypatch):
    """Empty memory repo and storage, and a fast mock provider, for every test."""
    from server.services import tryons
    from server.vton.mock import MockProvider

    clear_caches()
    tryons._submit_locks.clear()  # asyncio locks belong to one test's event loop
    provider = MockProvider(delay_s=0.05)
    monkeypatch.setattr(tryons, "get_provider", lambda model="leffa": provider)
    yield provider
    # Let jobs still running finish against this test's repo, not the next one's.
    if tryons._tasks:
        await asyncio.wait(list(tryons._tasks), timeout=5)
    clear_caches()


def _client(headers=None):
    from server.main import app

    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test",
                             headers=headers)


@pytest.fixture
async def client():
    """The default dev user."""
    async with _client() as c:
        yield c


@pytest.fixture
async def client_b():
    """A second user, to check that one user can't reach another's things."""
    async with _client({"X-Dev-User": "bea"}) as c:
        yield c


def image_bytes(color="red", size=(60, 80), fmt="PNG", mode="RGB") -> bytes:
    buf = io.BytesIO()
    Image.new(mode, size, color).save(buf, fmt)
    return buf.getvalue()


def png(color="red", **kw):
    """A multipart file tuple for httpx."""
    return ("p.png", image_bytes(color, **kw), "image/png")


async def add_avatar(client, color="red") -> dict:
    r = await client.post("/api/avatars", files={"photo": png(color)})
    assert r.status_code == 201, r.text
    return r.json()


async def add_garment(client, category="upper_body", name=None, color="blue") -> dict:
    data = {"category": category} | ({"name": name} if name else {})
    r = await client.post("/api/garments", files={"image": png(color)}, data=data)
    assert r.status_code == 201, r.text
    return r.json()


async def submit(client, garment_id, **data) -> httpx.Response:
    return await client.post("/api/tryons", data={"garment_id": garment_id, **data})


async def wait(client, tryon_id, timeout=5.0) -> dict:
    for _ in range(int(timeout / 0.02)):
        job = (await client.get(f"/api/tryons/{tryon_id}")).json()
        if job["status"] in ("COMPLETED", "FAILED"):
            return job
        await asyncio.sleep(0.02)
    raise AssertionError("job never finished")


async def fetch_image(client, url) -> Image.Image:
    r = await client.get(url)
    assert r.status_code == 200, url
    return Image.open(io.BytesIO(r.content))
