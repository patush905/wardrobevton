"""
Process-wide singletons, each built once (lru_cache): the Supabase client, the
repository and the storage.

get_repo() and get_storage() are the only places that look at which mode is
active; everything else just calls the interface they return.
"""

import logging
from functools import lru_cache

from server.config import get_settings
from server.db import MemoryRepo, Repo, SupabaseRepo
from server.storage import MemoryStorage, Storage, SupabaseStorage

log = logging.getLogger("deps")


@lru_cache
def get_supabase():
    """The supabase-py client, with the service key. Supabase mode only."""
    from supabase import create_client
    from supabase.lib.client_options import SyncClientOptions

    s = get_settings()
    if s.supabase_service_key.startswith("sb_publishable_"):
        log.error("SUPABASE_SERVICE_KEY holds a publishable key; it needs the secret "
                  "(sb_secret_...) or service_role key. Every query will be refused.")
    # No user ever signs in through this client: it only carries the service key.
    return create_client(s.supabase_url, s.supabase_service_key, SyncClientOptions(
        auto_refresh_token=False, persist_session=False, storage_client_timeout=60))


@lru_cache
def get_repo() -> Repo:
    if get_settings().supabase_mode:
        return SupabaseRepo(get_supabase())
    return MemoryRepo()


@lru_cache
def get_storage() -> Storage:
    s = get_settings()
    if s.supabase_mode:
        return SupabaseStorage(get_supabase(), s.storage_bucket, s.signed_url_ttl)
    return MemoryStorage()
