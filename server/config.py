"""
Settings, read from the environment and .env.

pydantic-settings validates values at startup instead of on first use, and
lru_cache parses them once.

Two modes, decided here and nowhere else (see `supabase_mode`):
  - SUPABASE_URL and SUPABASE_SERVICE_KEY both set -> data, files and sign-in
    live in Supabase.
  - otherwise -> everything in memory, one fixed dev user. Local dev and tests.
"""

from functools import lru_cache
from typing import Literal

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # ── Supabase ────────────────────────────────────────────────────────────
    # https://<ref>.supabase.co
    supabase_url: str = ""
    # Publishable key (sb_publishable_...) or the legacy "anon" JWT. Safe in
    # the browser: /api/config hands it to supabase-js.
    supabase_anon_key: str = ""
    # Secret key (sb_secret_...) or the legacy "service_role" JWT. Bypasses row
    # level security: server only, never sent anywhere.
    supabase_service_key: str = ""
    # The same two under Supabase's newer names; used when the ones above are empty.
    supabase_publishable_key: str = ""
    supabase_secret_key: str = ""
    # Only for projects that still sign sessions with the legacy shared secret
    # (HS256). Projects on asymmetric signing keys are verified through JWKS.
    supabase_jwt_secret: str = ""
    storage_bucket: str = "wardrobe"
    signed_url_ttl: int = 3600  # seconds; the contract promises at least an hour

    # ── Try-on provider ─────────────────────────────────────────────────────
    vton_provider: Literal["mock", "modal_leffa"] = "mock"
    # e.g. https://<workspace>--wardrobe-leffa-leffa-tryon.modal.run
    modal_endpoint_url: str = ""
    # Same value as TRYON_TOKEN in the Modal secret "wardrobe-endpoint".
    modal_token: str = ""
    modal_timeout_s: float = 300.0
    # FASHN VTON v1.5 (modal_app/fashn_app.py), the second model users can pick.
    # Same request/response contract and token as the Leffa endpoint. Empty =
    # FASHN isn't offered (except with VTON_PROVIDER=mock, where both are fake).
    modal_fashn_url: str = ""
    # The model a try-on uses when the request doesn't name one.
    default_model: Literal["leffa", "fashn"] = "leffa"
    # Try-ons one user may have QUEUED or RUNNING at once (429 beyond it).
    max_user_jobs: int = 2

    @field_validator("supabase_url", "supabase_anon_key", "supabase_service_key",
                     "supabase_publishable_key", "supabase_secret_key", "supabase_jwt_secret")
    @classmethod
    def _strip(cls, v: str) -> str:
        return v.strip()

    @field_validator("supabase_url")
    @classmethod
    def _no_trailing_slash(cls, v: str) -> str:
        return v.rstrip("/")

    @model_validator(mode="after")
    def _newer_key_names(self):
        self.supabase_anon_key = self.supabase_anon_key or self.supabase_publishable_key
        self.supabase_service_key = self.supabase_service_key or self.supabase_secret_key
        return self

    @property
    def supabase_mode(self) -> bool:
        return bool(self.supabase_url and self.supabase_service_key)


@lru_cache
def get_settings() -> Settings:
    return Settings()
