"""
Image storage, behind one interface with two implementations.

    Storage           what the rest of the server calls (all async)
    MemoryStorage     a dict of bytes, served at /dev-storage/{path}
    SupabaseStorage   a private Supabase Storage bucket; the browser gets
                      signed URLs that expire

Paths come from keys.py. Rows store the path, never a URL: URLs are made per
response (`urls`), in one batch per request.

supabase-py is synchronous; every call goes through asyncio.to_thread.

Supabase calls are retried when the connection drops ("Server disconnected"):
supabase-py keeps one pooled HTTP/2 connection, and when Supabase closes it,
every request in flight on it fails at once. Found on a real try-on: the GPU
finished, then saving its result failed and the image was lost. Every call
here is safe to repeat: uploads upsert, the rest only read or delete.
"""

import asyncio
import logging
from abc import ABC, abstractmethod

from fastapi import APIRouter, HTTPException, Response

log = logging.getLogger("storage")

RETRY_DELAYS = (0.3, 1.0)  # seconds before the 2nd and 3rd try of a dropped call

TYPES = {"jpg": "image/jpeg", "png": "image/png"}


def content_type(path: str) -> str:
    return TYPES.get(path.rsplit(".", 1)[-1], "application/octet-stream")


class Storage(ABC):
    @abstractmethod
    async def upload(self, path: str, data: bytes) -> None:
        """Store (or replace) one file. The content type follows the extension."""

    @abstractmethod
    async def download(self, path: str) -> bytes:
        """The file's bytes. Raises FileNotFoundError if it isn't there."""

    @abstractmethod
    async def remove(self, paths: list[str]) -> None:
        """Delete files. Paths that don't exist are ignored."""

    @abstractmethod
    async def urls(self, paths: list[str]) -> dict[str, str | None]:
        """A browser-loadable URL for each path (None if one can't be made)."""


class MemoryStorage(Storage):
    URL_PREFIX = "/dev-storage/"

    def __init__(self):
        self.files: dict[str, bytes] = {}

    async def upload(self, path, data):
        self.files[path] = data

    async def download(self, path):
        try:
            return self.files[path]
        except KeyError:
            raise FileNotFoundError(path) from None

    async def remove(self, paths):
        for p in paths:
            self.files.pop(p, None)

    async def urls(self, paths):
        return {p: self.URL_PREFIX + p for p in paths}


def _chunks(items: list, size: int = 500):
    """Storage's batch calls take a bounded number of paths each."""
    return (items[i:i + size] for i in range(0, len(items), size))


class SupabaseStorage(Storage):
    """`client` is a supabase-py Client made with the service (secret) key."""

    def __init__(self, client, bucket: str, ttl: int):
        self._bucket = client.storage.from_(bucket)
        self._ttl = ttl

    async def _call(self, fn, *args):
        """fn(*args) in a thread, tried again when the connection fails."""
        import httpx

        for delay in (*RETRY_DELAYS, None):
            try:
                return await asyncio.to_thread(fn, *args)
            except httpx.TransportError as e:
                if delay is None:
                    raise
                log.warning("storage %s failed (%r), retrying in %.1f s", fn.__name__, e, delay)
                await asyncio.sleep(delay)

    async def upload(self, path, data):
        await self._call(
            self._bucket.upload, path, data,
            {"content-type": content_type(path), "upsert": "true"})

    async def download(self, path):
        from storage3.exceptions import StorageApiError

        try:
            return await self._call(self._bucket.download, path)
        except StorageApiError as e:
            if str(e.status) in ("400", "404"):  # storage answers 400 for a missing object
                raise FileNotFoundError(path) from e
            raise

    async def remove(self, paths):
        for chunk in _chunks(list(paths)):
            await self._call(self._bucket.remove, chunk)

    async def urls(self, paths):
        paths = list(dict.fromkeys(paths))
        out: dict[str, str | None] = dict.fromkeys(paths)
        signed = []
        for chunk in _chunks(paths):
            signed += await self._call(self._bucket.create_signed_urls, chunk, self._ttl)
        # One entry per path, in the order asked; trust the entry's own path when it has one.
        for asked, item in zip(paths, signed):
            if item.get("error"):
                log.warning("no signed URL for %s: %s", asked, item["error"])
            path = item.get("path") or asked
            if path in out:
                out[path] = item.get("signedURL")
        return out


# Mounted by main.py in memory mode only.
dev_router = APIRouter(include_in_schema=False)


@dev_router.get(MemoryStorage.URL_PREFIX + "{path:path}")
async def dev_file(path: str):
    from server.deps import get_storage

    try:
        data = await get_storage().download(path)
    except FileNotFoundError:
        raise HTTPException(404, "No such file.") from None
    return Response(data, media_type=content_type(path), headers={"Cache-Control": "no-cache"})
