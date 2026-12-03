"""
The try-on model the site runs, and its provider.

    leffa  Leffa on Modal (modal_app/leffa_app.py), MODAL_ENDPOINT_URL

The site offers Leffa only. FASHN VTON v1.5 (modal_app/fashn_app.py) was
compared with it in a blind A/B (Leffa 51, FASHN 33, same 16) and stays a
research model: it is not offered on the website.

With VTON_PROVIDER=mock the provider is a fake, so the whole site works with
no GPU. The heavy provider is imported lazily.
"""

from functools import lru_cache

from server.config import get_settings
from server.vton.base import VtonProvider

DEFAULT = "leffa"
LABELS = {"leffa": "Leffa"}


def available_models() -> list[str]:
    """Models the website offers, the default first."""
    return [DEFAULT]


def model_of(model_version: str | None) -> str | None:
    """Which model made a finished try-on, from its stored model_version.
    Try-ons made while FASHN was offered still say "fashn"."""
    if not model_version:
        return None
    return "fashn" if "fashn" in model_version else "leffa"


@lru_cache
def get_provider(model: str = "leffa") -> VtonProvider:
    s = get_settings()
    if s.vton_provider == "mock":
        from server.vton.mock import MockProvider

        provider = MockProvider()
        provider.model_version = f"mock-{model}"
        return provider
    from server.vton.modal_leffa import ModalLeffaProvider

    if model != DEFAULT:
        raise ValueError(f"model {model!r} isn't offered")
    return ModalLeffaProvider()
