"""
The provider abstraction - the most important interface in the project.

Every provider satisfies VtonProvider, so swapping one is a config change.

Fit is how the person wants the garment to sit. Leffa has no text input, so
the GPU side turns each option into a change to the mask it paints into
(modal_app/masks.py apply_fit). The values here must match FIT_OPTIONS there.

Thin-demo note: VtonRequest carries image bytes. Once Supabase Storage is in,
it carries signed URLs instead and the provider fetches its own inputs, so
megabytes stop moving through this process.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel

Category = Literal["upper_body", "lower_body", "dresses"]


class Fit(BaseModel):
    length: Literal["as_worn", "longer", "long"] = "as_worn"
    width: Literal["regular", "fitted", "loose"] = "regular"
    tuck: Literal["off", "on"] = "off"  # experimental
    crop: Literal["off", "on"] = "off"  # experimental


@dataclass
class VtonRequest:
    person: bytes
    garment: bytes
    category: Category = "upper_body"
    fit: Fit = field(default_factory=Fit)
    seed: int = 1
    steps: int = 30
    # PNG the size of the (upright) person photo, white = leave untouched.
    keep: bytes | None = None
    protect_hands: bool = True


@dataclass
class VtonResult:
    image: bytes  # PNG
    mask: bytes  # PNG of the region that was repainted
    model_version: str
    seed: int
    applied: dict  # the fit options that actually changed the mask
    duration_ms: int


class VtonError(Exception):
    def __init__(self, code: str, detail: str = "", retryable: bool = False):
        super().__init__(f"{code}: {detail}")
        self.code, self.detail, self.retryable = code, detail, retryable


class VtonProvider(ABC):
    provider_id: str
    model_version: str

    @abstractmethod
    async def try_on(self, request: VtonRequest) -> VtonResult: ...
