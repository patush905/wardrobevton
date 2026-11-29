"""
GET    /api/avatars                the user's photos, newest first
POST   /api/avatars                upload a photo; it becomes the current one
POST   /api/avatars/{id}/current   make this one current
DELETE /api/avatars/{id}           delete it; the newest remaining becomes current

Exactly one avatar is "current": try-ons use it unless told otherwise.
"""

from typing import Annotated

from fastapi import APIRouter, Depends, File, UploadFile

from server import keys
from server.auth import User, current_user
from server.db import new_id, now
from server.deps import get_repo, get_storage
from server.errors import not_found
from server.routers.tryons import image_jpeg
from server.schemas import Avatar
from server.services.assets import avatars_out

router = APIRouter(prefix="/api/avatars", tags=["avatars"])


@router.get("", response_model=list[Avatar])
async def list_avatars(user: User = Depends(current_user)):
    return await avatars_out(await get_repo().avatars(user.id))


@router.post("", status_code=201, response_model=Avatar)
async def upload(photo: Annotated[UploadFile, File()], user: User = Depends(current_user)):
    data = await image_jpeg(photo, "photo")
    repo, storage = get_repo(), get_storage()
    avatar_id = new_id()
    path = keys.avatar(user.id, avatar_id)
    await storage.upload(path, data)
    try:
        await repo.add_avatar({"id": avatar_id, "user_id": user.id, "storage_path": path,
                               "is_current": False, "created_at": now()})
        row = await repo.set_current_avatar(user.id, avatar_id)
    except Exception:
        await storage.remove([path])
        await repo.delete_avatar(user.id, avatar_id)
        raise
    return (await avatars_out([row]))[0]


@router.post("/{avatar_id}/current", response_model=Avatar)
async def make_current(avatar_id: str, user: User = Depends(current_user)):
    row = await get_repo().set_current_avatar(user.id, avatar_id)
    if row is None:
        raise not_found("Photo")
    return (await avatars_out([row]))[0]


@router.delete("/{avatar_id}", status_code=204)
async def delete(avatar_id: str, user: User = Depends(current_user)):
    repo = get_repo()
    row = await repo.delete_avatar(user.id, avatar_id)
    if row is None:
        raise not_found("Photo")
    await get_storage().remove([row["storage_path"]])
    if row["is_current"]:
        rest = await repo.avatars(user.id)
        if rest:
            await repo.set_current_avatar(user.id, rest[0]["id"])
