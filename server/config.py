"""
Settings, read from .env.

pydantic-settings validates values at startup instead of on first use, and
lru_cache parses them once.

The thin demo needs only the try-on provider settings. The Supabase ones
(DATABASE_URL, SUPABASE_URL, SUPABASE_SERVICE_KEY, SUPABASE_JWT_SECRET,
STORAGE_BUCKET, SIGNED_URL_TTL, MODAL_CALLBACK_SECRET, DEV_AUTH_BYPASS) come
back when storage, auth and the jobs table are built.
"""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    vton_provider: Literal["mock", "modal_leffa"] = "mock"
    # e.g. https://<workspace>--wardrobe-leffa-leffa-tryon.modal.run
    modal_endpoint_url: str = ""
    # Same value as TRYON_TOKEN in the Modal secret "wardrobe-endpoint".
    modal_token: str = ""
    modal_timeout_s: float = 300.0
    # Cap on jobs running at once; the GPU runs one try-on at a time anyway.
    max_running: int = 4


@lru_cache
def get_settings() -> Settings:
    return Settings()
