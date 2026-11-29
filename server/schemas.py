"""
Pydantic response bodies.

Kept separate from the job record (services/tryons.py now, models.py later):
the stored shape and the API shape drift apart.
"""

from pydantic import BaseModel


class TryonAccepted(BaseModel):
    id: str
    status: str


class TryonStatus(BaseModel):
    id: str
    status: str
    elapsed_s: float
    # Set once COMPLETED. Data URLs in the demo; signed storage URLs later.
    image: str | None = None
    mask: str | None = None
    model_version: str | None = None
    seed: int | None = None
    applied: dict | None = None
    duration_ms: int | None = None
    # Set once FAILED.
    error_code: str | None = None
    error_detail: str | None = None

