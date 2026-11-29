"""
Pydantic request and response bodies: the objects in docs/api-contract.md.

Kept separate from the stored rows (db.py): rows hold storage paths, responses
hold URLs the browser can load, made fresh for each response.
"""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, StringConstraints

from server.vton.base import Category

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]


class ModelOption(BaseModel):
    id: str  # "leffa" | "fashn": the value POST /api/tryons takes as `model`
    label: str


class Config(BaseModel):
    auth: str  # "supabase" | "dev"
    supabase_url: str | None = None
    supabase_anon_key: str | None = None
    # Try-on models this server can run, the default first.
    models: list[ModelOption] = []
    default_model: str = "leffa"


class SessionIn(BaseModel):
    access_token: str
    refresh_token: str | None = None  # stays in the browser; supabase-js does the refreshing


class User(BaseModel):
    id: str
    email: str


class Avatar(BaseModel):
    id: str
    image_url: str | None
    is_current: bool
    created_at: str


class Garment(BaseModel):
    id: str
    name: str
    category: Category
    image_url: str | None
    created_at: str
    tryon_count: int = 0  # COMPLETED try-ons of this garment
    latest_result_url: str | None = None  # newest COMPLETED result


class GarmentPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Name | None = None
    category: Category | None = None


class TryonAccepted(BaseModel):
    id: str
    status: str


class Tryon(BaseModel):
    id: str
    status: str  # QUEUED | RUNNING | COMPLETED | FAILED
    garment_id: str
    avatar_id: str
    category: Category
    garment_image_url: str | None
    # None if the photo this try-on used has since been deleted.
    person_image_url: str | None
    result_url: str | None = None  # set once COMPLETED
    mask_url: str | None = None  # the repainted area, white
    fit: dict
    applied: dict | None = None  # the mask changes the GPU reports
    seed: int
    model_version: str | None = None
    # Which model made it ("leffa" | "fashn"), once finished; None before.
    model: str | None = None
    duration_ms: int | None = None
    error_code: str | None = None  # set once FAILED
    error_detail: str | None = None
    created_at: str
    completed_at: str | None = None
    elapsed_s: float  # completed_at (or now) - created_at
