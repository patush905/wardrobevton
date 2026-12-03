"""
The Supabase implementations against a fake HTTP transport.

There is no real project to test against here, so this checks the next best
thing: that every SupabaseRepo / SupabaseStorage method runs against the
installed supabase-py without error, sends the request we mean (table, verb,
filters - above all the user_id filter), and reads the answer correctly. It
cannot tell us whether a real PostgREST or Storage server agrees.
"""

import json
import uuid

import httpx
import pytest
from supabase import create_client
from supabase.lib.client_options import SyncClientOptions

from server.db import SupabaseRepo
from server.storage import SupabaseStorage

U, A, G, T = (str(uuid.uuid4()) for _ in range(4))


class Fake:
    """Records every request; answers PostgREST with `rows`, Storage with something plausible."""

    def __init__(self):
        self.drops = 0  # this many requests fail as if Supabase closed the connection
        self.requests: list[httpx.Request] = []
        self.rows = [{"id": A}]
        transport = httpx.MockTransport(self.handle)
        client = create_client(
            "https://proj.supabase.co", "sb_secret_test",
            SyncClientOptions(httpx_client=httpx.Client(transport=transport),
                              auto_refresh_token=False, persist_session=False))
        self.repo = SupabaseRepo(client)
        self.storage = SupabaseStorage(client, "wardrobe", 3600)

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.drops:
            self.drops -= 1
            raise httpx.RemoteProtocolError("Server disconnected", request=request)
        path = request.url.path
        if path.startswith("/rest/v1/"):
            return httpx.Response(200, json=self.rows,
                                  headers={"content-range": f"0-0/{len(self.rows)}"})
        if path.startswith("/storage/v1/object/sign/"):
            paths = json.loads(request.content)["paths"]
            return httpx.Response(200, json=[
                {"path": p, "error": None, "signedURL": f"/object/sign/wardrobe/{p}?token=t"}
                if "missing" not in p else {"path": p, "error": "Either the object does not exist",
                                            "signedURL": None}
                for p in paths])
        if request.method == "GET" and "missing" in path:
            return httpx.Response(400, json={"statusCode": "404", "error": "not_found",
                                             "message": "Object not found"})
        if request.method == "GET":
            return httpx.Response(200, content=b"bytes")
        if request.method == "POST":
            return httpx.Response(200, json={"Key": "wardrobe/x", "Id": "1"})
        return httpx.Response(200, json=[])

    @property
    def last(self) -> httpx.Request:
        return self.requests[-1]

    def sent(self) -> tuple[str, str, dict]:
        r = self.last
        return r.method, r.url.path, dict(r.url.params)


@pytest.fixture
def fake():
    return Fake()


def test_service_key_is_sent_as_apikey_and_bearer(fake):
    import asyncio

    asyncio.run(fake.repo.avatars(U))
    assert fake.last.headers["apikey"] == "sb_secret_test"
    assert fake.last.headers["authorization"] == "Bearer sb_secret_test"


async def test_reads_filter_by_user(fake):
    assert await fake.repo.avatars(U) == [{"id": A}]
    assert fake.sent() == ("GET", "/rest/v1/avatars", {
        "select": "*", "user_id": f"eq.{U}", "order": "created_at.desc"})

    assert await fake.repo.avatar(U, A) == {"id": A}
    assert fake.sent() == ("GET", "/rest/v1/avatars", {
        "select": "*", "user_id": f"eq.{U}", "id": f"eq.{A}", "limit": "1"})

    await fake.repo.garments(U)
    assert fake.sent() == ("GET", "/rest/v1/garments", {
        "select": "*", "user_id": f"eq.{U}", "order": "created_at.desc"})
    await fake.repo.garments(U, "dresses")
    assert fake.sent()[2]["category"] == "eq.dresses"
    await fake.repo.garment(U, G)
    assert fake.sent()[2] == {"select": "*", "user_id": f"eq.{U}", "id": f"eq.{G}", "limit": "1"}

    await fake.repo.tryons(U)
    assert fake.sent() == ("GET", "/rest/v1/tryon_jobs", {
        "select": "*", "user_id": f"eq.{U}", "order": "created_at.desc", "limit": "100"})
    await fake.repo.tryons(U, G, limit=1000)
    assert fake.sent()[2] == {"select": "*", "user_id": f"eq.{U}", "garment_id": f"eq.{G}",
                              "order": "created_at.desc", "limit": "1000"}
    await fake.repo.tryon(U, T)
    assert fake.sent()[2] == {"select": "*", "user_id": f"eq.{U}", "id": f"eq.{T}", "limit": "1"}

    await fake.repo.completed_tryons(U)
    assert fake.sent()[2] == {"select": "garment_id,result_path,created_at", "user_id": f"eq.{U}",
                              "status": "eq.COMPLETED", "order": "created_at.desc"}

    fake.rows = [{"id": "1"}, {"id": "2"}]
    assert await fake.repo.active_tryon_count(U) == 2
    assert fake.sent()[2] == {"select": "id", "user_id": f"eq.{U}",
                              "status": 'in.("QUEUED","RUNNING")'} or fake.sent()[2] == {
        "select": "id", "user_id": f"eq.{U}", "status": "in.(QUEUED,RUNNING)"}
    assert "count=exact" in fake.last.headers["prefer"]

    fake.rows = []
    assert await fake.repo.avatar(U, A) is None and await fake.repo.avatars(U) == []


async def test_writes_filter_by_user(fake):
    row = {"id": A, "user_id": U, "storage_path": "p", "is_current": False}
    assert await fake.repo.add_avatar(row) == {"id": A}
    assert fake.sent()[:2] == ("POST", "/rest/v1/avatars")
    assert json.loads(fake.last.content) == row
    assert "return=representation" in fake.last.headers["prefer"]

    assert await fake.repo.set_current_avatar(U, A) == {"id": A}
    first, second = fake.requests[-2:]
    assert (first.method, dict(first.url.params), json.loads(first.content)) == (
        "PATCH", {"user_id": f"eq.{U}", "id": f"eq.{A}"}, {"is_current": True})
    assert (second.method, dict(second.url.params), json.loads(second.content)) == (
        "PATCH", {"user_id": f"eq.{U}", "is_current": "eq.true", "id": f"neq.{A}"},
        {"is_current": False})

    await fake.repo.delete_avatar(U, A)
    assert fake.sent() == ("DELETE", "/rest/v1/avatars", {"user_id": f"eq.{U}", "id": f"eq.{A}"})

    await fake.repo.add_garment({"id": G})
    assert fake.sent()[:2] == ("POST", "/rest/v1/garments")
    await fake.repo.update_garment(U, G, {"name": "Tee"})
    assert fake.sent() == ("PATCH", "/rest/v1/garments", {"user_id": f"eq.{U}", "id": f"eq.{G}"})
    assert json.loads(fake.last.content) == {"name": "Tee"}
    await fake.repo.delete_garment(U, G)
    assert fake.sent() == ("DELETE", "/rest/v1/garments", {"user_id": f"eq.{U}", "id": f"eq.{G}"})

    await fake.repo.add_tryon({"id": T, "fit": {"length": "long"}, "applied": None})
    assert fake.sent()[:2] == ("POST", "/rest/v1/tryon_jobs")
    assert json.loads(fake.last.content) == {"id": T, "fit": {"length": "long"}, "applied": None}
    await fake.repo.update_tryon(T, {"status": "RUNNING"})
    assert fake.sent() == ("PATCH", "/rest/v1/tryon_jobs", {"id": f"eq.{T}"})
    await fake.repo.delete_tryon(U, T)
    assert fake.sent() == ("DELETE", "/rest/v1/tryon_jobs", {"user_id": f"eq.{U}", "id": f"eq.{T}"})

    fake.rows = [{"id": "1"}, {"id": "2"}, {"id": "3"}]
    assert await fake.repo.fail_stale_tryons() == 3
    assert fake.last.method == "PATCH" and "QUEUED" in fake.last.url.params["status"]
    body = json.loads(fake.last.content)
    assert (body["status"], body["error_code"]) == ("FAILED", "interrupted") and body["completed_at"]

    fake.rows = []
    assert await fake.repo.update_garment(U, G, {"name": "x"}) is None
    assert await fake.repo.update_tryon(T, {"status": "RUNNING"}) is None  # row deleted
    assert await fake.repo.set_current_avatar(U, A) is None


async def test_ids_that_are_not_uuids_never_reach_postgres(fake):
    """uuid = 'nope' is a Postgres error, i.e. a 500 where the contract wants a 404."""
    repo = fake.repo
    assert await repo.avatar(U, "nope") is None
    assert await repo.set_current_avatar(U, "nope") is None
    assert await repo.delete_avatar(U, "nope") is None
    assert await repo.garment(U, "nope") is None
    assert await repo.update_garment(U, "nope", {"name": "x"}) is None
    assert await repo.delete_garment(U, "nope") is None
    assert await repo.tryon(U, "nope") is None
    assert await repo.delete_tryon(U, "nope") is None
    assert await repo.tryons(U, "nope") == []
    assert fake.requests == []


async def test_storage(fake):
    s = fake.storage
    await s.upload(f"users/{U}/avatars/{A}.jpg", b"jpeg")
    r = fake.last
    assert (r.method, r.url.path) == ("POST", f"/storage/v1/object/wardrobe/users/{U}/avatars/{A}.jpg")
    assert r.headers["x-upsert"] == "true" and b"image/jpeg" in r.content and b"jpeg" in r.content

    await s.upload("users/u/tryons/t/result.png", b"png")
    assert b"image/png" in fake.last.content

    assert await s.download("users/u/a.jpg") == b"bytes"
    assert fake.sent()[:2] == ("GET", "/storage/v1/object/wardrobe/users/u/a.jpg")
    with pytest.raises(FileNotFoundError):
        await s.download("users/u/missing.jpg")

    await s.remove(["a/1.jpg", "a/2.png"])
    assert fake.sent()[:2] == ("DELETE", "/storage/v1/object/wardrobe")
    assert json.loads(fake.last.content) == {"prefixes": ["a/1.jpg", "a/2.png"]}

    before = len(fake.requests)
    await s.remove([])
    assert await s.urls([]) == {}
    assert len(fake.requests) == before  # nothing to do, nothing sent

    urls = await s.urls(["a/1.jpg", "a/missing.png", "a/1.jpg", "a/2.png"])
    assert len(fake.requests) == before + 1  # one call for the batch
    assert fake.sent()[:2] == ("POST", "/storage/v1/object/sign/wardrobe")
    assert json.loads(fake.last.content) == {
        "paths": ["a/1.jpg", "a/missing.png", "a/2.png"], "expiresIn": "3600"}
    assert urls == {
        "a/1.jpg": "https://proj.supabase.co/storage/v1/object/sign/wardrobe/a/1.jpg?token=t",
        "a/missing.png": None,
        "a/2.png": "https://proj.supabase.co/storage/v1/object/sign/wardrobe/a/2.png?token=t",
    }

    many = [f"a/{i}.jpg" for i in range(1200)]
    assert len(await s.urls(many)) == 1200
    await s.remove(many)
    assert [len(json.loads(r.content).get("paths") or json.loads(r.content)["prefixes"])
            for r in fake.requests[-6:]] == [500, 500, 200, 500, 500, 200]


async def test_storage_retries_a_dropped_connection(fake, monkeypatch):
    """A real try-on lost its result: the GPU finished, then the upload hit
    "Server disconnected". A dropped call is tried again; one that keeps
    failing still raises, so the job is marked FAILED rather than hanging."""
    monkeypatch.setattr("server.storage.RETRY_DELAYS", (0, 0))
    fake.drops = 2
    await fake.storage.upload("users/u/tryons/t/result.png", b"png")
    assert len(fake.requests) == 3 and fake.last.method == "POST"

    fake.drops = 1
    assert await fake.storage.download("users/u/a.jpg") == b"bytes"

    fake.drops = 3
    with pytest.raises(httpx.RemoteProtocolError):
        await fake.storage.urls(["a/1.jpg"])


def test_deps_build_the_supabase_backend_from_settings(monkeypatch):
    from server import deps
    from server.config import get_settings

    monkeypatch.setenv("SUPABASE_URL", "https://proj.supabase.co/")
    monkeypatch.setenv("SUPABASE_SECRET_KEY", "sb_secret_alias")  # the new-style name works too
    monkeypatch.setenv("SUPABASE_PUBLISHABLE_KEY", "sb_publishable_alias")
    get_settings.cache_clear()
    s = get_settings()
    assert s.supabase_mode and s.supabase_url == "https://proj.supabase.co"
    assert (s.supabase_service_key, s.supabase_anon_key) == ("sb_secret_alias", "sb_publishable_alias")
    assert isinstance(deps.get_repo(), SupabaseRepo)
    assert isinstance(deps.get_storage(), SupabaseStorage)
    assert deps.get_supabase() is deps.get_supabase()
