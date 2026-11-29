"""
Reads VTON_PROVIDER and returns one provider instance.

The heavy ones are imported lazily so the mock path never needs their
dependencies.
"""

from functools import lru_cache

from server.config import get_settings
from server.vton.base import VtonProvider


@lru_cache
def get_provider() -> VtonProvider:
    name = get_settings().vton_provider
    if name == "modal_leffa":
        from server.vton.modal_leffa import ModalLeffaProvider

        return ModalLeffaProvider()
    from server.vton.mock import MockProvider

    return MockProvider()
