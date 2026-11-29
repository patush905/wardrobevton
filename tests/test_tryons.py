"""
The try-on API against the mock provider: no GPU, no network.

Still to write once the jobs table exists:
  - submitting twice with the same Idempotency-Key creates ONE job
  - a user cannot submit a try-on against another user's avatar
  - a retryable failure is requeued, a fatal one is not
"""

import asyncio

from server.services import tryons
from server.vton.base import VtonError


async def wait(client, job_id, timeout=5.0):
    for _ in range(int(timeout / 0.05)):
        job = (await client.get(f"/api/tryons/{job_id}")).json()
        if job["status"] in ("COMPLETED", "FAILED"):
            return job
        await asyncio.sleep(0.05)
    raise AssertionError("job never finished")


async def test_submit_then_poll_to_completed(client, photos):
    r = await client.post("/api/tryons", files=photos, data={"length": "longer", "width": "loose"})
    assert r.status_code == 202
    assert r.json()["status"] == "QUEUED"

    job = await wait(client, r.json()["id"])
    assert job["status"] == "COMPLETED"
    assert job["image"].startswith("data:image/png;base64,")
    assert job["applied"] == {"length": "longer", "width": "loose"}


async def test_bad_fit_value_is_rejected(client, photos):
    r = await client.post("/api/tryons", files=photos, data={"length": "knee"})
    assert r.status_code == 422


async def test_not_an_image_is_rejected(client, photos):
    photos["garment"] = ("g.png", b"not an image", "image/png")
    r = await client.post("/api/tryons", files=photos)
    assert r.status_code == 422


async def test_provider_error_ends_failed(client, photos, monkeypatch):
    async def boom(request):
        raise VtonError("provider_error", "GPU fell over", retryable=True)

    monkeypatch.setattr(tryons.get_provider(), "try_on", boom)
    r = await client.post("/api/tryons", files=photos)
    job = await wait(client, r.json()["id"])
    assert job["status"] == "FAILED"
    assert job["error_code"] == "provider_error"


async def test_unknown_job_is_404(client):
    assert (await client.get("/api/tryons/nope")).status_code == 404
