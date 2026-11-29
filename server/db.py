"""
The database, behind one interface with two implementations.

    Repo           what the rest of the server calls (all async)
    MemoryRepo     dicts; local dev and tests; lost on restart
    SupabaseRepo   Postgres through supabase-py (PostgREST) and the service key

Rows are plain dicts shaped like the tables in schema.sql, with ISO-8601
strings for timestamps - which is what PostgREST returns, so both
implementations hand back the same thing. Callers make the ids and timestamps
(new_id / now), so the two never disagree about those either.

Ownership: every method that reads or changes a user's row takes user_id and
filters on it. A row that exists but belongs to someone else looks exactly
like a row that doesn't exist (None / empty list). The service key bypasses
row level security, so these filters ARE the access control.

supabase-py is synchronous; every call goes through asyncio.to_thread so one
slow query doesn't stall every other request.
"""

import asyncio
import uuid
from abc import ABC, abstractmethod
from datetime import datetime, timezone

ACTIVE = ("QUEUED", "RUNNING")
INTERRUPTED = {
    "status": "FAILED",
    "error_code": "interrupted",
    "error_detail": "The server restarted while this try-on was running. Please try again.",
}


def new_id() -> str:
    return str(uuid.uuid4())


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def is_uuid(value: object) -> bool:
    try:
        uuid.UUID(str(value))
        return True
    except ValueError:
        return False


class Repo(ABC):
    # ── avatars ─────────────────────────────────────────────────────────────
    @abstractmethod
    async def avatars(self, user_id: str) -> list[dict]:
        """Newest first."""

    @abstractmethod
    async def avatar(self, user_id: str, avatar_id: str) -> dict | None: ...

    @abstractmethod
    async def add_avatar(self, row: dict) -> dict: ...

    @abstractmethod
    async def set_current_avatar(self, user_id: str, avatar_id: str) -> dict | None:
        """Make this the user's one current avatar. None if it isn't theirs."""

    @abstractmethod
    async def delete_avatar(self, user_id: str, avatar_id: str) -> dict | None:
        """The deleted row, or None if there was nothing of theirs to delete."""

    # ── garments ────────────────────────────────────────────────────────────
    @abstractmethod
    async def garments(self, user_id: str, category: str | None = None) -> list[dict]:
        """Newest first."""

    @abstractmethod
    async def garment(self, user_id: str, garment_id: str) -> dict | None: ...

    @abstractmethod
    async def add_garment(self, row: dict) -> dict: ...

    @abstractmethod
    async def update_garment(self, user_id: str, garment_id: str, fields: dict) -> dict | None: ...

    @abstractmethod
    async def delete_garment(self, user_id: str, garment_id: str) -> dict | None:
        """Also deletes the garment's try-on rows."""

    # ── try-ons ─────────────────────────────────────────────────────────────
    @abstractmethod
    async def tryons(self, user_id: str, garment_id: str | None = None,
                     limit: int = 100) -> list[dict]:
        """Newest first."""

    @abstractmethod
    async def tryon(self, user_id: str, tryon_id: str) -> dict | None: ...

    @abstractmethod
    async def add_tryon(self, row: dict) -> dict: ...

    @abstractmethod
    async def update_tryon(self, tryon_id: str, fields: dict) -> dict | None:
        """For the job runner (no user filter). None if the row has been deleted."""

    @abstractmethod
    async def delete_tryon(self, user_id: str, tryon_id: str) -> dict | None: ...

    @abstractmethod
    async def active_tryon_count(self, user_id: str) -> int:
        """How many of the user's try-ons are QUEUED or RUNNING."""

    @abstractmethod
    async def completed_tryons(self, user_id: str) -> list[dict]:
        """garment_id, result_path and created_at of every COMPLETED try-on, newest first."""

    @abstractmethod
    async def fail_stale_tryons(self) -> int:
        """Mark every QUEUED/RUNNING try-on FAILED/interrupted. Returns how many."""


# ── in memory ───────────────────────────────────────────────────────────────


class MemoryRepo(Repo):
    def __init__(self):
        self._avatars: dict[str, dict] = {}
        self._garments: dict[str, dict] = {}
        self._tryons: dict[str, dict] = {}

    @staticmethod
    def _newest(rows) -> list[dict]:
        # Dicts keep insertion order; walking them backwards before a stable
        # sort puts the later insert first when two timestamps are equal.
        rows = sorted(reversed(list(rows)), key=lambda r: r["created_at"], reverse=True)
        return [dict(r) for r in rows]

    @staticmethod
    def _own(table: dict, user_id: str, row_id: str) -> dict | None:
        row = table.get(row_id)
        return row if row is not None and row["user_id"] == user_id else None

    @classmethod
    def _copy(cls, table: dict, user_id: str, row_id: str) -> dict | None:
        row = cls._own(table, user_id, row_id)
        return dict(row) if row is not None else None

    @classmethod
    def _pop(cls, table: dict, user_id: str, row_id: str) -> dict | None:
        return table.pop(row_id) if cls._own(table, user_id, row_id) is not None else None

    async def avatars(self, user_id):
        return self._newest(r for r in self._avatars.values() if r["user_id"] == user_id)

    async def avatar(self, user_id, avatar_id):
        return self._copy(self._avatars, user_id, avatar_id)

    async def add_avatar(self, row):
        self._avatars[row["id"]] = dict(row)
        return dict(row)

    async def set_current_avatar(self, user_id, avatar_id):
        if self._own(self._avatars, user_id, avatar_id) is None:
            return None
        for r in self._avatars.values():
            if r["user_id"] == user_id:
                r["is_current"] = r["id"] == avatar_id
        return dict(self._avatars[avatar_id])

    async def delete_avatar(self, user_id, avatar_id):
        return self._pop(self._avatars, user_id, avatar_id)

    async def garments(self, user_id, category=None):
        return self._newest(
            r for r in self._garments.values()
            if r["user_id"] == user_id and category in (None, r["category"]))

    async def garment(self, user_id, garment_id):
        return self._copy(self._garments, user_id, garment_id)

    async def add_garment(self, row):
        self._garments[row["id"]] = dict(row)
        return dict(row)

    async def update_garment(self, user_id, garment_id, fields):
        row = self._own(self._garments, user_id, garment_id)
        if row is None:
            return None
        row.update(fields)
        return dict(row)

    async def delete_garment(self, user_id, garment_id):
        row = self._pop(self._garments, user_id, garment_id)
        if row is not None:  # what "on delete cascade" does in Postgres
            for k in [k for k, t in self._tryons.items() if t["garment_id"] == garment_id]:
                del self._tryons[k]
        return row

    async def tryons(self, user_id, garment_id=None, limit=100):
        return self._newest(
            r for r in self._tryons.values()
            if r["user_id"] == user_id and garment_id in (None, r["garment_id"]))[:limit]

    async def tryon(self, user_id, tryon_id):
        return self._copy(self._tryons, user_id, tryon_id)

    async def add_tryon(self, row):
        self._tryons[row["id"]] = dict(row)
        return dict(row)

    async def update_tryon(self, tryon_id, fields):
        row = self._tryons.get(tryon_id)
        if row is None:
            return None
        row.update(fields)
        return dict(row)

    async def delete_tryon(self, user_id, tryon_id):
        return self._pop(self._tryons, user_id, tryon_id)

    async def active_tryon_count(self, user_id):
        return sum(r["user_id"] == user_id and r["status"] in ACTIVE
                   for r in self._tryons.values())

    async def completed_tryons(self, user_id):
        return self._newest(r for r in self._tryons.values()
                            if r["user_id"] == user_id and r["status"] == "COMPLETED")

    async def fail_stale_tryons(self):
        stale = [r for r in self._tryons.values() if r["status"] in ACTIVE]
        for r in stale:
            r.update(INTERRUPTED, completed_at=now())
        return len(stale)


# ── Supabase ────────────────────────────────────────────────────────────────


class SupabaseRepo(Repo):
    """`client` is a supabase-py Client made with the service (secret) key.

    The id columns are uuid, and comparing one with any other text is a
    Postgres error (it would surface as a 500), so an id that can't be a uuid
    is answered here as "not found" without asking the database.
    """

    def __init__(self, client):
        self._db = client.postgrest  # built once here, not lazily in a worker thread

    @staticmethod
    async def _run(build) -> list[dict]:
        """Build and send one query in a worker thread; return its rows."""
        return (await asyncio.to_thread(lambda: build().execute())).data or []

    @classmethod
    async def _one(cls, build) -> dict | None:
        rows = await cls._run(build)
        return rows[0] if rows else None

    @staticmethod
    def _own(query, user_id: str, row_id: str):
        """`query` narrowed to one row, and only if it is this user's."""
        return query.eq("user_id", user_id).eq("id", row_id)

    async def avatars(self, user_id):
        return await self._run(lambda: self._db.table("avatars").select("*")
                               .eq("user_id", user_id).order("created_at", desc=True))

    async def avatar(self, user_id, avatar_id):
        if not is_uuid(avatar_id):
            return None
        return await self._one(lambda: self._own(
            self._db.table("avatars").select("*"), user_id, avatar_id).limit(1))

    async def add_avatar(self, row):
        return await self._one(lambda: self._db.table("avatars").insert(row))

    async def set_current_avatar(self, user_id, avatar_id):
        if not is_uuid(avatar_id):
            return None
        # Set first, clear the others second: if the second call fails there
        # are briefly two current avatars rather than none.
        row = await self._one(lambda: self._own(
            self._db.table("avatars").update({"is_current": True}), user_id, avatar_id))
        if row is not None:
            await self._run(lambda: self._db.table("avatars").update({"is_current": False})
                            .eq("user_id", user_id).eq("is_current", True).neq("id", avatar_id))
        return row

    async def delete_avatar(self, user_id, avatar_id):
        if not is_uuid(avatar_id):
            return None
        return await self._one(lambda: self._own(
            self._db.table("avatars").delete(), user_id, avatar_id))

    async def garments(self, user_id, category=None):
        def build():
            q = self._db.table("garments").select("*").eq("user_id", user_id)
            if category is not None:
                q = q.eq("category", category)
            return q.order("created_at", desc=True)

        return await self._run(build)

    async def garment(self, user_id, garment_id):
        if not is_uuid(garment_id):
            return None
        return await self._one(lambda: self._own(
            self._db.table("garments").select("*"), user_id, garment_id).limit(1))

    async def add_garment(self, row):
        return await self._one(lambda: self._db.table("garments").insert(row))

    async def update_garment(self, user_id, garment_id, fields):
        if not is_uuid(garment_id):
            return None
        return await self._one(lambda: self._own(
            self._db.table("garments").update(fields), user_id, garment_id))

    async def delete_garment(self, user_id, garment_id):
        if not is_uuid(garment_id):
            return None
        # tryon_jobs.garment_id is "on delete cascade": its try-ons go with it.
        return await self._one(lambda: self._own(
            self._db.table("garments").delete(), user_id, garment_id))

    async def tryons(self, user_id, garment_id=None, limit=100):
        if garment_id is not None and not is_uuid(garment_id):
            return []

        def build():
            q = self._db.table("tryon_jobs").select("*").eq("user_id", user_id)
            if garment_id is not None:
                q = q.eq("garment_id", garment_id)
            return q.order("created_at", desc=True).limit(limit)

        return await self._run(build)

    async def tryon(self, user_id, tryon_id):
        if not is_uuid(tryon_id):
            return None
        return await self._one(lambda: self._own(
            self._db.table("tryon_jobs").select("*"), user_id, tryon_id).limit(1))

    async def add_tryon(self, row):
        return await self._one(lambda: self._db.table("tryon_jobs").insert(row))

    async def update_tryon(self, tryon_id, fields):
        return await self._one(
            lambda: self._db.table("tryon_jobs").update(fields).eq("id", tryon_id))

    async def delete_tryon(self, user_id, tryon_id):
        if not is_uuid(tryon_id):
            return None
        return await self._one(lambda: self._own(
            self._db.table("tryon_jobs").delete(), user_id, tryon_id))

    async def active_tryon_count(self, user_id):
        r = await asyncio.to_thread(
            lambda: self._db.table("tryon_jobs").select("id", count="exact")
            .eq("user_id", user_id).in_("status", list(ACTIVE)).execute())
        return r.count if r.count is not None else len(r.data or [])

    async def completed_tryons(self, user_id):
        return await self._run(
            lambda: self._db.table("tryon_jobs").select("garment_id,result_path,created_at")
            .eq("user_id", user_id).eq("status", "COMPLETED").order("created_at", desc=True))

    async def fail_stale_tryons(self):
        return len(await self._run(
            lambda: self._db.table("tryon_jobs").update({**INTERRUPTED, "completed_at": now()})
            .in_("status", list(ACTIVE))))
