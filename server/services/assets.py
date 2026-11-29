"""
Turning stored rows into the API's objects.

Rows hold storage paths; responses hold URLs. Each function here gathers every
path its response needs and asks storage for the URLs once, so a list costs
one signing call however long it is, and a fixed number of queries.
"""

import asyncio
from datetime import datetime, timezone

from server.deps import get_repo, get_storage
from server.schemas import Avatar, Garment, Tryon
from server.vton import registry


async def avatars_out(rows: list[dict]) -> list[Avatar]:
    urls = await get_storage().urls([r["storage_path"] for r in rows])
    return [Avatar(id=r["id"], image_url=urls.get(r["storage_path"]),
                   is_current=r["is_current"], created_at=r["created_at"]) for r in rows]


async def garments_out(user_id: str, rows: list[dict]) -> list[Garment]:
    """Garments with tryon_count and latest_result_url: one extra query for all of them."""
    count: dict[str, int] = {}
    latest: dict[str, str] = {}
    if rows:
        for t in await get_repo().completed_tryons(user_id):  # newest first
            count[t["garment_id"]] = count.get(t["garment_id"], 0) + 1
            if t.get("result_path"):
                latest.setdefault(t["garment_id"], t["result_path"])
    urls = await get_storage().urls(
        [r["storage_path"] for r in rows] + [latest[r["id"]] for r in rows if r["id"] in latest])
    return [Garment(
        id=r["id"], name=r["name"], category=r["category"],
        image_url=urls.get(r["storage_path"]), created_at=r["created_at"],
        tryon_count=count.get(r["id"], 0), latest_result_url=urls.get(latest.get(r["id"])),
    ) for r in rows]


def _elapsed(row: dict) -> float:
    end = (datetime.fromisoformat(row["completed_at"]) if row.get("completed_at")
           else datetime.now(timezone.utc))
    return max(0.0, round((end - datetime.fromisoformat(row["created_at"])).total_seconds(), 1))


async def tryons_out(user_id: str, rows: list[dict]) -> list[Tryon]:
    """Try-ons with their garment, person, result and mask URLs."""
    if not rows:
        return []
    repo = get_repo()
    if len(rows) == 1:  # the poll: fetch just the two rows it points at
        one = await asyncio.gather(repo.garment(user_id, rows[0]["garment_id"]),
                                   repo.avatar(user_id, rows[0]["avatar_id"]))
        garments, avatars = ([r] if r else [] for r in one)
    else:
        garments, avatars = await asyncio.gather(repo.garments(user_id), repo.avatars(user_id))
    garment_path = {g["id"]: g["storage_path"] for g in garments}
    avatar_path = {a["id"]: a["storage_path"] for a in avatars}

    paths = []
    for r in rows:
        paths += [garment_path.get(r["garment_id"]), avatar_path.get(r["avatar_id"]),
                  r.get("result_path"), r.get("mask_path")]
    urls = await get_storage().urls([p for p in paths if p])
    return [Tryon(
        id=r["id"], status=r["status"], garment_id=r["garment_id"], avatar_id=r["avatar_id"],
        category=r["category"],
        garment_image_url=urls.get(garment_path.get(r["garment_id"])),
        person_image_url=urls.get(avatar_path.get(r["avatar_id"])),
        result_url=urls.get(r.get("result_path")), mask_url=urls.get(r.get("mask_path")),
        fit=r["fit"], applied=r.get("applied"), seed=r["seed"],
        model_version=r.get("model_version"), model=registry.model_of(r.get("model_version")),
        duration_ms=r.get("duration_ms"),
        error_code=r.get("error_code"), error_detail=r.get("error_detail"),
        created_at=r["created_at"], completed_at=r.get("completed_at"), elapsed_s=_elapsed(r),
    ) for r in rows]
