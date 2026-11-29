"""Avatars and garments: upload, list, edit, delete, and who can see what."""

import io

from PIL import Image

from tests.conftest import add_avatar, add_garment, fetch_image, image_bytes, png, submit, wait

# ── avatars ─────────────────────────────────────────────────────────────────


async def test_avatar_upload_becomes_current_and_is_served(client):
    a = await add_avatar(client)
    assert a["is_current"] is True
    assert a["image_url"].startswith("/dev-storage/users/")
    assert a["image_url"].endswith(f"/avatars/{a['id']}.jpg")
    img = await fetch_image(client, a["image_url"])
    assert img.format == "JPEG" and img.size == (60, 80)


async def test_new_avatar_takes_over_as_current_and_list_is_newest_first(client):
    a1 = await add_avatar(client)
    a2 = await add_avatar(client, "green")
    listed = (await client.get("/api/avatars")).json()
    assert [a["id"] for a in listed] == [a2["id"], a1["id"]]
    assert [a["is_current"] for a in listed] == [True, False]


async def test_set_current(client):
    a1 = await add_avatar(client)
    a2 = await add_avatar(client)
    r = await client.post(f"/api/avatars/{a1['id']}/current")
    assert r.status_code == 200 and r.json()["is_current"] is True
    current = {a["id"]: a["is_current"] for a in (await client.get("/api/avatars")).json()}
    assert current == {a1["id"]: True, a2["id"]: False}


async def test_deleting_the_current_avatar_promotes_the_newest_remaining(client):
    a1 = await add_avatar(client)
    a2 = await add_avatar(client)
    a3 = await add_avatar(client)
    assert (await client.delete(f"/api/avatars/{a3['id']}")).status_code == 204
    listed = (await client.get("/api/avatars")).json()
    assert [(a["id"], a["is_current"]) for a in listed] == [(a2["id"], True), (a1["id"], False)]
    assert (await client.get(a3["image_url"])).status_code == 404  # the file went too

    # deleting one that isn't current leaves the current one alone
    assert (await client.delete(f"/api/avatars/{a1['id']}")).status_code == 204
    assert [(a["id"], a["is_current"]) for a in (await client.get("/api/avatars")).json()] == [
        (a2["id"], True)]


async def test_transparent_png_is_stored_on_white(client):
    # transparent *black*, the way background removers save it
    data = image_bytes((0, 0, 0, 0), mode="RGBA")
    r = await client.post("/api/avatars", files={"photo": ("cut.png", data, "image/png")})
    assert r.status_code == 201
    img = await fetch_image(client, r.json()["image_url"])
    assert img.format == "JPEG"
    assert min(img.convert("RGB").getpixel((5, 5))) > 240


async def test_heic_is_stored_as_jpeg(client):
    buf = io.BytesIO()
    Image.new("RGB", (64, 96), "red").save(buf, "HEIF")
    r = await client.post("/api/avatars", files={"photo": ("me.heic", buf.getvalue(), "image/heic")})
    assert r.status_code == 201
    img = await fetch_image(client, r.json()["image_url"])
    assert img.format == "JPEG" and img.size == (64, 96)


async def test_exif_rotation_is_applied(client):
    img = Image.new("RGB", (80, 40), "red")
    exif = img.getexif()
    exif[0x0112] = 6  # "rotate 90 to show upright"
    buf = io.BytesIO()
    img.save(buf, "JPEG", exif=exif)
    r = await client.post("/api/avatars", files={"photo": ("r.jpg", buf.getvalue(), "image/jpeg")})
    assert (await fetch_image(client, r.json()["image_url"])).size == (40, 80)


async def test_bad_uploads(client, monkeypatch):
    r = await client.post("/api/avatars", files={"photo": ("x.png", b"not an image", "image/png")})
    assert r.status_code == 422 and isinstance(r.json()["detail"], str)

    from server.routers import tryons

    monkeypatch.setattr(tryons, "MAX_BYTES", 100)
    r = await client.post("/api/avatars", files={"photo": png()})
    assert r.status_code == 413 and "20 MB" in r.json()["detail"]
    assert (await client.get("/api/avatars")).json() == []


async def test_avatars_belong_to_their_user(client, client_b):
    a = await add_avatar(client)
    assert (await client_b.get("/api/avatars")).json() == []
    assert (await client_b.post(f"/api/avatars/{a['id']}/current")).status_code == 404
    assert (await client_b.delete(f"/api/avatars/{a['id']}")).status_code == 404
    assert len((await client.get("/api/avatars")).json()) == 1
    r = await client.delete("/api/avatars/not-an-id")
    assert r.status_code == 404 and r.json() == {"detail": "Photo not found."}


# ── garments ────────────────────────────────────────────────────────────────


async def test_garment_create_defaults_and_list(client):
    top = await add_garment(client)
    assert top["name"] == "Top" and top["category"] == "upper_body"
    assert top["tryon_count"] == 0 and top["latest_result_url"] is None
    assert top["image_url"].endswith(f"/garments/{top['id']}.jpg")
    assert (await fetch_image(client, top["image_url"])).format == "JPEG"

    jeans = await add_garment(client, "lower_body", "  Blue jeans ")
    dress = await add_garment(client, "dresses")
    assert (jeans["name"], dress["name"]) == ("Blue jeans", "Dress")

    everything = (await client.get("/api/garments")).json()
    assert [g["id"] for g in everything] == [dress["id"], jeans["id"], top["id"]]
    lower = (await client.get("/api/garments", params={"category": "lower_body"})).json()
    assert [g["id"] for g in lower] == [jeans["id"]]
    assert (await client.get("/api/garments", params={"category": "hats"})).status_code == 422


async def test_garment_create_rejects_bad_input(client):
    r = await client.post("/api/garments", files={"image": png()}, data={"category": "hats"})
    assert r.status_code == 422
    r = await client.post("/api/garments", files={"image": png()})  # category is required
    assert r.status_code == 422
    r = await client.post("/api/garments", files={"image": ("g.png", b"nope", "image/png")},
                          data={"category": "dresses"})
    assert r.status_code == 422 and r.json()["detail"] == "garment photo is not an image"
    r = await client.post("/api/garments", files={"image": png()},
                          data={"category": "dresses", "name": "x" * 81})
    assert r.status_code == 422
    assert (await client.get("/api/garments")).json() == []


async def test_garment_patch(client):
    g = await add_garment(client)
    r = await client.patch(f"/api/garments/{g['id']}", json={"name": " Teal tee "})
    assert r.status_code == 200 and r.json()["name"] == "Teal tee"
    r = await client.patch(f"/api/garments/{g['id']}", json={"category": "dresses"})
    assert (r.json()["name"], r.json()["category"]) == ("Teal tee", "dresses")
    assert (await client.patch(f"/api/garments/{g['id']}", json={})).json()["name"] == "Teal tee"
    assert (await client.patch(f"/api/garments/{g['id']}", json={"name": " "})).status_code == 422
    assert (await client.patch(f"/api/garments/{g['id']}", json={"category": "x"})).status_code == 422


async def test_garment_counts_completed_tryons_and_shows_the_latest(client, fresh_state):
    await add_avatar(client)
    g, other = await add_garment(client), await add_garment(client, "dresses")
    first = await wait(client, (await submit(client, g["id"])).json()["id"])
    second = await wait(client, (await submit(client, g["id"], seed=7)).json()["id"])

    async def boom(request):
        from server.vton.base import VtonError
        raise VtonError("provider_error", "GPU fell over")

    fresh_state.try_on = boom
    failed = await wait(client, (await submit(client, g["id"])).json()["id"])
    assert failed["status"] == "FAILED"

    by_id = {x["id"]: x for x in (await client.get("/api/garments")).json()}
    assert by_id[g["id"]]["tryon_count"] == 2  # the failed one doesn't count
    assert by_id[g["id"]]["latest_result_url"] == second["result_url"] != first["result_url"]
    assert by_id[other["id"]]["tryon_count"] == 0
    assert by_id[other["id"]]["latest_result_url"] is None


async def test_deleting_a_garment_deletes_its_tryons_and_files(client):
    await add_avatar(client)
    g, kept = await add_garment(client), await add_garment(client)
    gone = await wait(client, (await submit(client, g["id"])).json()["id"])
    stays = await wait(client, (await submit(client, kept["id"])).json()["id"])

    assert (await client.delete(f"/api/garments/{g['id']}")).status_code == 204
    assert [x["id"] for x in (await client.get("/api/garments")).json()] == [kept["id"]]
    assert [t["id"] for t in (await client.get("/api/tryons")).json()] == [stays["id"]]
    assert (await client.get(f"/api/tryons/{gone['id']}")).status_code == 404
    for url in (g["image_url"], gone["result_url"], gone["mask_url"]):
        assert (await client.get(url)).status_code == 404
    assert (await client.get(stays["result_url"])).status_code == 200


async def test_garments_belong_to_their_user(client, client_b):
    g = await add_garment(client)
    assert (await client_b.get("/api/garments")).json() == []
    assert (await client_b.patch(f"/api/garments/{g['id']}", json={"name": "mine"})).status_code == 404
    assert (await client_b.delete(f"/api/garments/{g['id']}")).status_code == 404
    assert (await client.get("/api/garments")).json()[0]["name"] == "Top"
