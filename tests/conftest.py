"""
Pytest fixtures: an HTTP client on the app with the mock provider, and a pair
of tiny photos. The mock provider is what makes the pipeline testable with no
GPU and no network.
"""

import io

import httpx
import pytest
from PIL import Image


@pytest.fixture(autouse=True)
def mock_provider(monkeypatch):
    monkeypatch.setenv("VTON_PROVIDER", "mock")
    from server.config import get_settings
    from server.services import tryons
    from server.vton import registry
    from server.vton.mock import MockProvider

    get_settings.cache_clear()
    registry.get_provider.cache_clear()
    monkeypatch.setattr(registry, "get_provider", lambda: _provider)
    monkeypatch.setattr(tryons, "get_provider", lambda: _provider)
    _provider = MockProvider(delay_s=0.1)
    tryons.JOBS.clear()
    yield _provider


@pytest.fixture
async def client():
    from server.main import app

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
        yield c


@pytest.fixture
def photos():
    def png(color):
        buf = io.BytesIO()
        Image.new("RGB", (60, 80), color).save(buf, "PNG")
        return buf.getvalue()

    return {"person": ("p.png", png("red"), "image/png"), "garment": ("g.png", png("blue"), "image/png")}
