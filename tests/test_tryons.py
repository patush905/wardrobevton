"""The try-on API against the mock provider and the in-memory backend."""

import asyncio

from server.deps import get_repo, get_storage
from server.services import tryons
from server.vton.base import VtonError
from tests.conftest import add_avatar, add_garment, fetch_image, image_bytes, png, submit, wait


async def test_submit_then_poll_to_completed(client):
    avatar = await add_avatar(client, "red")
    garment = await add_garment(client, "upper_body")
    r = await submit(client, garment["id"], length="longer", width="loose", seed=5)
    assert r.status_code == 202
    assert r.json()["status"] == "QUEUED"

    job = await wait(client, r.json()["id"])
    assert job["status"] == "COMPLETED"
    assert (job["garment_id"], job["avatar_id"]) == (garment["id"], avatar["id"])
    assert job["category"] == "upper_body"
    assert job["fit"] == {"length": "longer", "width": "loose", "tuck": "off", "crop": "off"}
    assert job["applied"] == {"length": "longer", "width": "loose"}
    assert job["seed"] == 5 and job["model_version"] == "mock-0.1"
    assert job["duration_ms"] is not None and job["completed_at"] and job["elapsed_s"] >= 0
    assert job["error_code"] is None and job["error_detail"] is None
    assert job["garment_image_url"] == garment["image_url"]
    assert job["person_image_url"] == avatar["image_url"]
    assert job["result_url"].endswith(f"/tryons/{job['id']}/result.png")
    assert job["mask_url"].endswith(f"/tryons/{job['id']}/mask.png")
    result = await fetch_image(client, job["result_url"])
    assert result.format == "PNG" and result.size == (60, 80)  # the mock echoes the person
    assert (await fetch_image(client, job["mask_url"])).format == "PNG"


async def test_running_job_has_no_result_yet(client, fresh_state):
    await add_avatar(client)
    g = await add_garment(client)
    fresh_state.delay_s = 0.3
    job_id = (await submit(client, g["id"])).json()["id"]
    await asyncio.sleep(0.05)
    job = (await client.get(f"/api/tryons/{job_id}")).json()
    assert job["status"] == "RUNNING"
    assert job["result_url"] is None and job["mask_url"] is None and job["completed_at"] is None
    assert (await wait(client, job_id))["status"] == "COMPLETED"


async def test_uses_the_current_avatar_unless_told_otherwise(client):
    old = await add_avatar(client, "red")
    new = await add_avatar(client, "green")
    g = await add_garment(client)
    assert (await wait(client, (await submit(client, g["id"])).json()["id"]))["avatar_id"] == new["id"]
    job = await wait(client, (await submit(client, g["id"], avatar_id=old["id"])).json()["id"])
    assert job["avatar_id"] == old["id"]
    assert (await fetch_image(client, job["result_url"])).convert("RGB").getpixel((5, 5))[0] > 200


async def test_keep_mask_and_protect_hands_reach_the_provider(client, fresh_state):
    await add_avatar(client)
    g = await add_garment(client, "dresses")
    seen = []
    real = fresh_state.try_on

    async def spy(request):
        seen.append(request)
        return await real(request)

    fresh_state.try_on = spy
    r = await client.post(
        "/api/tryons", data={"garment_id": g["id"], "protect_hands": "false"},
        files={"keep": ("keep.png", image_bytes("white", mode="L"), "image/png")})
    job = await wait(client, r.json()["id"])
    assert job["status"] == "COMPLETED"
    (req,) = seen
    assert req.category == "dresses" and req.protect_hands is False
    assert req.keep[:8] == b"\x89PNG\r\n\x1a\n"
    assert any(p.endswith(f"/tryons/{job['id']}/keep.png") for p in get_storage().files)


async def test_no_avatar_is_409(client):
    g = await add_garment(client)
    r = await submit(client, g["id"])
    assert r.status_code == 409
    assert r.json() == {"detail": "Add a photo of yourself before trying something on."}


async def test_bad_requests(client):
    await add_avatar(client)
    g = await add_garment(client)
    assert (await submit(client, g["id"], length="knee")).status_code == 422
    assert (await client.post("/api/tryons", data={})).status_code == 422  # garment_id required
    assert (await submit(client, "nope")).status_code == 404
    assert (await submit(client, g["id"], avatar_id="nope")).status_code == 404
    r = await client.post("/api/tryons", data={"garment_id": g["id"]},
                          files={"keep": ("k.png", b"junk", "image/png")})
    assert r.status_code == 422
    assert (await client.get("/api/tryons")).json() == []


async def test_third_running_tryon_is_429(client, client_b, fresh_state):
    await add_avatar(client)
    g = await add_garment(client)
    fresh_state.delay_s = 0.3
    first = await submit(client, g["id"])
    second = await submit(client, g["id"])
    third = await submit(client, g["id"])
    assert (first.status_code, second.status_code, third.status_code) == (202, 202, 429)
    assert "2 try-ons running" in third.json()["detail"]

    # the limit is per user
    await add_avatar(client_b)
    gb = await add_garment(client_b)
    assert (await submit(client_b, gb["id"])).status_code == 202

    # and a finished job frees a slot
    await wait(client, first.json()["id"])
    await wait(client, second.json()["id"])
    assert (await submit(client, g["id"])).status_code == 202


async def test_simultaneous_submits_cannot_beat_the_limit(client, fresh_state):
    await add_avatar(client)
    g = await add_garment(client)
    fresh_state.delay_s = 0.3
    codes = [r.status_code for r in await asyncio.gather(*(submit(client, g["id"]) for _ in range(5)))]
    assert sorted(codes) == [202, 202, 429, 429, 429]


async def test_provider_error_ends_failed_with_its_message(client, fresh_state):
    await add_avatar(client)
    g = await add_garment(client)
    message = "We couldn't find a person in your photo. Try one that shows you from head to hips."

    async def boom(request):
        raise VtonError("bad_request", message, retryable=False)

    fresh_state.try_on = boom
    job = await wait(client, (await submit(client, g["id"])).json()["id"])
    assert job["status"] == "FAILED"
    assert (job["error_code"], job["error_detail"]) == ("bad_request", message)
    assert job["result_url"] is None and job["completed_at"]


async def test_a_crash_in_the_job_still_ends_it(client, fresh_state):
    await add_avatar(client)
    g = await add_garment(client)

    async def bug(request):
        raise RuntimeError("secret internals")

    fresh_state.try_on = bug
    job = await wait(client, (await submit(client, g["id"])).json()["id"])
    assert (job["status"], job["error_code"]) == ("FAILED", "internal")
    assert "secret" not in job["error_detail"]


async def test_history_newest_first_and_by_garment(client):
    await add_avatar(client)
    g1, g2 = await add_garment(client), await add_garment(client, "lower_body")
    t1 = await wait(client, (await submit(client, g1["id"])).json()["id"])
    t2 = await wait(client, (await submit(client, g2["id"])).json()["id"])
    t3 = await wait(client, (await submit(client, g1["id"])).json()["id"])

    history = (await client.get("/api/tryons")).json()
    assert [t["id"] for t in history] == [t3["id"], t2["id"], t1["id"]]
    assert history[1]["garment_image_url"] == g2["image_url"] and history[1]["result_url"]
    only_g1 = (await client.get("/api/tryons", params={"garment_id": g1["id"]})).json()
    assert [t["id"] for t in only_g1] == [t3["id"], t1["id"]]
    assert (await client.get("/api/tryons", params={"garment_id": "nope"})).json() == []


async def test_history_is_capped_at_100(client):
    repo = get_repo()
    user = (await client.get("/api/me")).json()["id"]
    await add_avatar(client)
    g = await add_garment(client)
    job = await wait(client, (await submit(client, g["id"])).json()["id"])
    row = await repo.tryon(user, job["id"])
    for i in range(120):
        await repo.add_tryon({**row, "id": f"copy-{i}"})
    assert len((await client.get("/api/tryons")).json()) == 100


async def test_delete_tryon_removes_its_files(client):
    await add_avatar(client)
    g = await add_garment(client)
    job = await wait(client, (await submit(client, g["id"])).json()["id"])
    assert (await client.delete(f"/api/tryons/{job['id']}")).status_code == 204
    assert (await client.get(f"/api/tryons/{job['id']}")).status_code == 404
    assert (await client.get(job["result_url"])).status_code == 404
    assert (await client.delete(f"/api/tryons/{job['id']}")).status_code == 404
    assert (await client.get(g["image_url"])).status_code == 200  # the garment is untouched


async def test_deleting_a_running_tryon_leaves_nothing_behind(client, fresh_state):
    await add_avatar(client)
    g = await add_garment(client)
    fresh_state.delay_s = 0.2
    job_id = (await submit(client, g["id"])).json()["id"]
    await asyncio.sleep(0.05)
    assert (await client.delete(f"/api/tryons/{job_id}")).status_code == 204
    await asyncio.wait(list(tryons._tasks), timeout=5)
    assert not [p for p in get_storage().files if job_id in p]
    assert (await client.get("/api/tryons")).json() == []


async def test_tryon_survives_its_photo_being_deleted(client):
    a = await add_avatar(client)
    g = await add_garment(client)
    job = await wait(client, (await submit(client, g["id"])).json()["id"])
    await client.delete(f"/api/avatars/{a['id']}")
    after = (await client.get(f"/api/tryons/{job['id']}")).json()
    assert after["person_image_url"] is None and after["avatar_id"] == a["id"]
    assert after["result_url"] == job["result_url"]
    assert (await client.get("/api/tryons")).json()[0]["person_image_url"] is None


async def test_tryons_belong_to_their_user(client, client_b):
    a = await add_avatar(client)
    g = await add_garment(client)
    job = await wait(client, (await submit(client, g["id"])).json()["id"])

    assert (await client_b.get("/api/tryons")).json() == []
    assert (await client_b.get("/api/tryons", params={"garment_id": g["id"]})).json() == []
    assert (await client_b.get(f"/api/tryons/{job['id']}")).status_code == 404
    assert (await client_b.delete(f"/api/tryons/{job['id']}")).status_code == 404

    # B can't try on A's garment, nor use A's photo with a garment of their own
    await add_avatar(client_b)
    assert (await submit(client_b, g["id"])).status_code == 404
    gb = await add_garment(client_b)
    assert (await submit(client_b, gb["id"], avatar_id=a["id"])).status_code == 404
    assert (await client_b.get("/api/tryons")).json() == []
    assert (await client.get(f"/api/tryons/{job['id']}")).status_code == 200


async def test_startup_marks_stale_jobs_interrupted(client):
    from server.main import app

    repo = get_repo()
    user = (await client.get("/api/me")).json()["id"]
    await add_avatar(client)
    g = await add_garment(client)
    done = await wait(client, (await submit(client, g["id"])).json()["id"])
    row = await repo.tryon(user, done["id"])
    blank = {"result_path": None, "mask_path": None, "completed_at": None}
    await repo.add_tryon({**row, **blank, "id": "stale-queued", "status": "QUEUED"})
    await repo.add_tryon({**row, **blank, "id": "stale-running", "status": "RUNNING"})
    assert (await submit(client, g["id"])).status_code == 429  # they hold both slots

    async with app.router.lifespan_context(app):  # what a restart runs
        pass

    for stale in ("stale-queued", "stale-running"):
        job = (await client.get(f"/api/tryons/{stale}")).json()
        assert (job["status"], job["error_code"]) == ("FAILED", "interrupted")
        assert job["error_detail"] and job["completed_at"]
    assert (await client.get(f"/api/tryons/{done['id']}")).json()["status"] == "COMPLETED"
    assert (await submit(client, g["id"])).status_code == 202


async def test_preview_still_works(client):
    r = await client.post("/api/tryons/preview", files={"photo": png()})
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"


async def test_model_switch_routes_to_that_model(client, monkeypatch):
    from server.vton import registry
    from server.vton.mock import MockProvider

    asked = []

    def provider_for(model="leffa"):
        asked.append(model)
        p = MockProvider(delay_s=0.01)
        p.model_version = f"mock-{model}"
        return p

    monkeypatch.setattr(tryons, "get_provider", provider_for)
    await add_avatar(client)
    garment = await add_garment(client)

    fashn = await wait(client, (await submit(client, garment["id"], model="fashn")).json()["id"])
    plain = await wait(client, (await submit(client, garment["id"])).json()["id"])
    assert asked == ["fashn", "leffa"]  # no model field = the default, Leffa
    assert (fashn["model"], fashn["model_version"]) == ("fashn", "mock-fashn")
    assert plain["model"] == "leffa"

    cfg = (await client.get("/api/config")).json()
    assert [m["id"] for m in cfg["models"]] == ["leffa", "fashn"] and cfg["default_model"] == "leffa"
    assert registry.model_of(None) is None


async def test_unavailable_or_unknown_model_is_422(client, monkeypatch):
    from server.vton import registry

    await add_avatar(client)
    garment = await add_garment(client)
    monkeypatch.setattr(registry, "available_models", lambda: ["leffa"])
    for model in ("fashn", "nonsense"):
        r = await submit(client, garment["id"], model=model)
        assert r.status_code == 422 and "isn't available" in r.json()["detail"]
    assert [m["id"] for m in (await client.get("/api/config")).json()["models"]] == ["leffa"]
