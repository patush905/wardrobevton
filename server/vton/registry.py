"""
The try-on models users can pick, and one provider instance per model.

    leffa  Leffa on Modal (modal_app/leffa_app.py), MODAL_ENDPOINT_URL
    fashn  FASHN VTON v1.5 on Modal (modal_app/fashn_app.py), MODAL_FASHN_URL

With VTON_PROVIDER=mock every model is the mock provider, so the whole site
works with no GPU. The heavy providers are imported lazily.
"""

from functools import lru_cache

from server.config import get_settings
from server.vton.base import VtonProvider

LABELS = {"leffa": "Leffa", "fashn": "FASHN v1.5"}


def available_models() -> list[str]:
    """Models this server can run right now, the default first."""
    s = get_settings()
    models = ["leffa"]
    if s.vton_provider == "mock" or s.modal_fashn_url:
        models.append("fashn")
    return sorted(models, key=lambda m: m != s.default_model)


def model_of(model_version: str | None) -> str | None:
    """Which model made a finished try-on, from its stored model_version."""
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

    if model == "fashn":
        if not s.modal_fashn_url:
            raise RuntimeError("set MODAL_FASHN_URL in .env to offer FASHN")
        return ModalLeffaProvider(url=s.modal_fashn_url, provider_id="modal_fashn", model_version="fashn")
    return ModalLeffaProvider()
