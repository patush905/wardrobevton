"""
Auth: the dev-mode endpoints, token verification (JWKS and HS256) with keys
made here, and the cookie flow in Supabase mode. Nothing leaves the machine:
the JWKS fetch is monkeypatched.
"""

import json
import time
import uuid

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec, rsa

from server import auth
from server.config import Settings, get_settings

URL = "https://proj.supabase.co"
SECRET = "legacy-jwt-secret-that-is-long-enough-for-hs256"
USER_ID = str(uuid.uuid4())


def claims(**over):
    base = {"sub": USER_ID, "email": "a@b.c", "aud": "authenticated", "role": "authenticated",
            "iat": int(time.time()), "exp": int(time.time()) + 3600}
    return {k: v for k, v in (base | over).items() if v is not None}


def hs_token(secret=SECRET, **over):
    return jwt.encode(claims(**over), secret, algorithm="HS256")


@pytest.fixture
def jwks(monkeypatch):
    """A project with one ES256 and one RS256 signing key; returns a token maker."""
    keys = {"ES256": ec.generate_private_key(ec.SECP256R1()),
            "RS256": rsa.generate_private_key(public_exponent=65537, key_size=2048)}
    published, fetched = [], []
    for alg, key in keys.items():
        algo = jwt.get_algorithm_by_name(alg)
        published.append(json.loads(algo.to_jwk(key.public_key()))
                         | {"kid": f"kid-{alg}", "alg": alg, "use": "sig"})

    def fetch_data(self):
        fetched.append(self.uri)
        return {"keys": published}

    monkeypatch.setattr(jwt.PyJWKClient, "fetch_data", fetch_data)
    auth._jwks_client.cache_clear()

    def token(alg="ES256", key=None, kid=None, **over):
        return jwt.encode(claims(**over), key or keys[alg], algorithm=alg,
                          headers={"kid": kid or f"kid-{alg}"})

    token.fetched = fetched
    return token


SETTINGS = Settings(supabase_url=URL + "/", supabase_service_key="sb_secret_x", _env_file=None)
WITH_SECRET = SETTINGS.model_copy(update={"supabase_jwt_secret": SECRET})


# ── verify_token ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("alg", ["ES256", "RS256"])
def test_jwks_token_is_accepted(jwks, alg):
    got = auth.verify_token(jwks(alg), SETTINGS)
    assert (got["sub"], got["email"]) == (USER_ID, "a@b.c")
    assert jwks.fetched == [URL + "/auth/v1/.well-known/jwks.json"]
    auth.verify_token(jwks(alg), SETTINGS)
    assert len(jwks.fetched) == 1  # the key set is cached


def test_jwks_rejects_expired_wrong_audience_and_forgeries(jwks):
    bad = {
        "expired": jwks(exp=int(time.time()) - 60),
        "wrong audience": jwks(aud="anon"),
        "no audience": jwks(aud=None),
        "no expiry": jwks(exp=None),
        "no subject": jwks(sub=None),
        "subject not a uuid": jwks(sub="admin"),
        "signed by someone else": jwks(key=ec.generate_private_key(ec.SECP256R1())),
        "unknown key id": jwks(kid="kid-nobody"),
        "garbage": "not.a.token",
        "empty": "",
        "alg none": jwt.encode(claims(), None, algorithm="none"),
    }
    for why, token in bad.items():
        with pytest.raises(auth.AuthError):
            auth.verify_token(token, SETTINGS)
            pytest.fail(f"accepted a token that is {why}")


def test_hs256_needs_the_secret_to_be_configured(jwks):
    with pytest.raises(auth.AuthError):
        auth.verify_token(hs_token(), SETTINGS)
    assert auth.verify_token(hs_token(), WITH_SECRET)["sub"] == USER_ID
    assert auth.verify_token(jwks("ES256"), WITH_SECRET)["sub"] == USER_ID  # both at once


def test_hs256_rejects_expired_wrong_audience_and_wrong_secret():
    for token in (hs_token(exp=int(time.time()) - 60), hs_token(aud="other"),
                  hs_token(secret="another-secret-of-a-respectable-length-123")):
        with pytest.raises(auth.AuthError):
            auth.verify_token(token, WITH_SECRET)


def test_unreachable_jwks_is_not_reported_as_a_bad_token(monkeypatch, jwks):
    def down(self):
        raise jwt.exceptions.PyJWKClientConnectionError("no route")

    token = jwks()
    monkeypatch.setattr(jwt.PyJWKClient, "fetch_data", down)
    auth._jwks_client.cache_clear()
    with pytest.raises(auth.AuthUnavailable):
        auth.verify_token(token, SETTINGS)


# ── dev (memory) mode ───────────────────────────────────────────────────────


async def test_dev_mode_endpoints(client, client_b):
    cfg = (await client.get("/api/config")).json()
    assert {k: cfg[k] for k in ("auth", "supabase_url", "supabase_anon_key")} == {
        "auth": "dev", "supabase_url": None, "supabase_anon_key": None}
    me = await client.get("/api/me")
    assert me.status_code == 200
    assert me.json() == {"id": auth.DEV_USER.id, "email": "dev@localhost"}
    assert me.headers["cache-control"] == "no-store"

    r = await client.post("/auth/session", json={"access_token": "x", "refresh_token": "y"})
    assert r.status_code == 204 and "set-cookie" not in r.headers
    assert (await client.post("/auth/session")).status_code == 204
    assert (await client.post("/auth/logout")).status_code == 204

    other = (await client_b.get("/api/me")).json()
    assert other["email"] == "bea@localhost" and other["id"] != me.json()["id"]
    uuid.UUID(other["id"])
    assert (await client.get("/healthz")).json()["backend"] == "memory"


# ── Supabase mode: the cookie ───────────────────────────────────────────────


@pytest.fixture
def supabase_app(monkeypatch):
    """The app as it is built when Supabase is configured. Auth never touches the database,
    so these tests need no project behind the URL."""
    monkeypatch.setenv("SUPABASE_URL", URL)
    monkeypatch.setenv("SUPABASE_SERVICE_KEY", "sb_secret_abc")
    monkeypatch.setenv("SUPABASE_ANON_KEY", "sb_publishable_abc")
    monkeypatch.setenv("SUPABASE_JWT_SECRET", SECRET)
    get_settings.cache_clear()
    from server.main import create_app

    return create_app()


def browser(app, base_url="https://wardrobe.example"):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=base_url)


async def test_supabase_mode_session_cookie(supabase_app, jwks):
    async with browser(supabase_app) as c:
        cfg = (await c.get("/api/config")).json()
        assert {k: cfg[k] for k in ("auth", "supabase_url", "supabase_anon_key")} == {
            "auth": "supabase", "supabase_url": URL, "supabase_anon_key": "sb_publishable_abc"}
        r = await c.get("/api/me")
        assert r.status_code == 401 and r.json() == {"detail": "You are not signed in."}
        for path in ("/api/avatars", "/api/garments", "/api/tryons"):
            assert (await c.get(path)).status_code == 401
        assert (await c.post("/api/tryons", data={"garment_id": "x"})).status_code == 401

        # the dev-user header means nothing here
        assert (await c.get("/api/me", headers={"X-Dev-User": "bea"})).status_code == 401
        # nor is there any /dev-storage
        assert (await c.get("/dev-storage/users/x/avatars/y.jpg")).status_code == 404

        r = await c.post("/auth/session", json={"access_token": jwks(), "refresh_token": "r"})
        assert r.status_code == 204
        cookie = r.headers["set-cookie"]
        assert cookie.startswith(f"{auth.COOKIE}=")
        for attribute in ("HttpOnly", "SameSite=lax", "Secure", "Path=/", "Max-Age="):
            assert attribute in cookie
        assert (await c.get("/api/me")).json() == {"id": USER_ID, "email": "a@b.c"}

        # a refreshed token replaces it; the legacy HS256 kind works as well
        other = str(uuid.uuid4())
        r = await c.post("/auth/session", json={"access_token": hs_token(sub=other, email="z@y.x")})
        assert r.status_code == 204
        assert (await c.get("/api/me")).json() == {"id": other, "email": "z@y.x"}

        r = await c.post("/auth/logout")
        assert r.status_code == 204 and f'{auth.COOKIE}=""' in r.headers["set-cookie"]
        assert (await c.get("/api/me")).status_code == 401


async def test_supabase_mode_rejects_bad_sessions(supabase_app, jwks):
    async with browser(supabase_app) as c:
        for token in (jwks(exp=int(time.time()) - 60), jwks(aud="anon"), "junk"):
            r = await c.post("/auth/session", json={"access_token": token})
            assert r.status_code == 401 and "set-cookie" not in r.headers
        assert (await c.post("/auth/session")).status_code == 422
        assert (await c.post("/auth/session", json={})).status_code == 422

        # a cookie that has expired since it was set
        c.cookies.set(auth.COOKIE, jwks(exp=int(time.time()) - 60))
        r = await c.get("/api/me")
        assert r.status_code == 401 and "sign in again" in r.json()["detail"]


@pytest.mark.parametrize("host", ["localhost:8001", "127.0.0.1:8001"])
async def test_cookie_is_not_secure_on_localhost(supabase_app, jwks, host):
    async with browser(supabase_app, f"http://{host}") as c:
        r = await c.post("/auth/session", json={"access_token": jwks()})
        assert "Secure" not in r.headers["set-cookie"] and "HttpOnly" in r.headers["set-cookie"]
        assert (await c.get("/api/me")).status_code == 200


async def test_config_never_hands_out_a_secret_key(supabase_app, monkeypatch):
    service_role = jwt.encode({"role": "service_role", "iss": "supabase"}, SECRET, algorithm="HS256")
    anon = jwt.encode({"role": "anon", "iss": "supabase"}, SECRET, algorithm="HS256")
    async with browser(supabase_app) as c:
        for configured, sent in (("sb_secret_oops", None), (service_role, None), (anon, anon)):
            monkeypatch.setenv("SUPABASE_ANON_KEY", configured)
            get_settings.cache_clear()
            assert (await c.get("/api/config")).json()["supabase_anon_key"] == sent
