"""
Who is calling.

Supabase Auth signs the user in (in the browser, with supabase-js) and issues
an access token, a JWT. The browser posts it to /auth/session; we verify it
and keep it in an httpOnly cookie; `current_user` verifies that cookie again
on every API call. The user id is the token's `sub` claim.

Verification follows the token's own `alg` header:
  - ES256 / RS256 / EdDSA: the project's public keys, fetched from
    {SUPABASE_URL}/auth/v1/.well-known/jwks.json and cached. This is what
    projects on the current signing keys issue.
  - HS256: the legacy shared secret, only if SUPABASE_JWT_SECRET is set.
Either way the token must be unexpired and have aud == "authenticated".

Memory mode (no Supabase configured) has no sign-in: every request is the one
fixed dev user. So tests can check ownership with two users, an X-Dev-User
header picks a different dev user there. In Supabase mode that header is
never read.
"""

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass
from functools import lru_cache

import jwt
from fastapi import APIRouter, Depends, HTTPException, Request, Response

from server.config import Settings, get_settings
from server.schemas import Config, ModelOption, SessionIn
from server.schemas import User as UserOut

log = logging.getLogger("auth")

COOKIE = "wardrobe_session"
AUDIENCE = "authenticated"
ASYMMETRIC = ("ES256", "RS256", "EdDSA")
LOCAL_HOSTS = ("localhost", "127.0.0.1")


@dataclass(frozen=True)
class User:
    id: str
    email: str


DEV_USER = User(id="00000000-0000-4000-8000-000000000001", email="dev@localhost")


class AuthError(Exception):
    """The token is missing, malformed, expired, or not signed by this project."""


class AuthUnavailable(Exception):
    """The project's signing keys could not be fetched, so nothing can be verified."""


@lru_cache
def _jwks_client(supabase_url: str) -> jwt.PyJWKClient:
    # PyJWKClient keeps the key set for `lifespan` seconds and refetches when a
    # token names a key id it hasn't seen (key rotation).
    return jwt.PyJWKClient(f"{supabase_url}/auth/v1/.well-known/jwks.json",
                           cache_keys=True, lifespan=600, timeout=10)


def verify_token(token: str, settings: Settings | None = None) -> dict:
    """The token's claims, or AuthError. Blocking (may fetch JWKS): call in a thread."""
    s = settings or get_settings()
    try:
        alg = jwt.get_unverified_header(token).get("alg")
        if alg == "HS256":
            if not s.supabase_jwt_secret:
                log.warning("got an HS256 session token but SUPABASE_JWT_SECRET is not set")
                raise AuthError("HS256 tokens are not accepted")
            key = s.supabase_jwt_secret
        elif alg in ASYMMETRIC:
            key = _jwks_client(s.supabase_url).get_signing_key_from_jwt(token).key
        else:
            raise AuthError(f"unsupported alg {alg!r}")
        claims = jwt.decode(token, key, algorithms=[alg], audience=AUDIENCE, leeway=10,
                            options={"require": ["exp", "sub", "aud"]})
    except jwt.exceptions.PyJWKClientConnectionError as e:
        raise AuthUnavailable(str(e)) from e
    except jwt.PyJWTError as e:  # bad signature, expired, wrong audience, unknown key id...
        raise AuthError(str(e)) from e
    try:
        uuid.UUID(str(claims["sub"]))
    except ValueError:
        raise AuthError("sub is not a user id") from None
    return claims


async def _verify(token: str) -> dict:
    try:
        return await asyncio.to_thread(verify_token, token)
    except AuthError:
        raise HTTPException(401, "Your session has expired. Please sign in again.") from None
    except AuthUnavailable:
        log.exception("could not fetch the Supabase signing keys")
        raise HTTPException(503, "Sign-in is temporarily unavailable. Please try again.") from None


def _dev_user(request: Request) -> User:
    name = request.headers.get("x-dev-user", "").strip()
    if not name:
        return DEV_USER
    return User(id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"wardrobe-dev:{name}")),
                email=f"{name}@localhost")


async def current_user(request: Request) -> User:
    """FastAPI dependency: the signed-in user, or 401."""
    if not get_settings().supabase_mode:
        return _dev_user(request)
    token = request.cookies.get(COOKIE)
    if not token:
        raise HTTPException(401, "You are not signed in.")
    claims = await _verify(token)
    return User(id=str(claims["sub"]), email=claims.get("email") or "")


# ── endpoints ───────────────────────────────────────────────────────────────

router = APIRouter(tags=["auth"])


def _browser_safe(key: str) -> str | None:
    """The anon/publishable key, unless what's configured is actually a secret key."""
    secret = key.startswith("sb_secret_")
    if not secret and key.count(".") == 2:  # legacy keys are JWTs with a role claim
        try:
            secret = jwt.decode(key, options={"verify_signature": False}).get("role") != "anon"
        except jwt.PyJWTError:
            pass
    if secret:
        log.error("SUPABASE_ANON_KEY holds a secret/service_role key; not sending it to browsers")
        return None
    return key or None


@router.get("/api/config", response_model=Config)
async def config():
    """What the browser needs to start supabase-js. Public."""
    from server.vton import registry

    s = get_settings()
    models = [ModelOption(id=m, label=registry.LABELS[m]) for m in registry.available_models()]
    common = {"models": models, "default_model": models[0].id}
    if not s.supabase_mode:
        return Config(auth="dev", **common)
    return Config(auth="supabase", supabase_url=s.supabase_url,
                  supabase_anon_key=_browser_safe(s.supabase_anon_key), **common)


@router.post("/auth/session", status_code=204)
async def set_session(request: Request, body: SessionIn | None = None):
    """Verify the access token supabase-js got, then keep it in the session cookie."""
    response = Response(status_code=204)
    if not get_settings().supabase_mode:
        return response  # dev mode: there is no session to keep
    if body is None:
        raise HTTPException(422, "Send the session's access_token.")
    claims = await _verify(body.access_token)
    response.set_cookie(
        COOKIE, body.access_token,
        max_age=max(1, int(claims["exp"] - time.time())),
        httponly=True, samesite="lax", path="/",
        secure=request.url.hostname not in LOCAL_HOSTS,
    )
    return response


@router.post("/auth/logout", status_code=204)
async def logout(request: Request):
    response = Response(status_code=204)
    response.delete_cookie(COOKIE, path="/", httponly=True, samesite="lax",
                           secure=request.url.hostname not in LOCAL_HOSTS)
    return response


@router.get("/api/me", response_model=UserOut)
async def me(user: User = Depends(current_user)):
    return UserOut(id=user.id, email=user.email)
