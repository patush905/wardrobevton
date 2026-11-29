"""
GET    /api/garments?category=   the catalog, newest first
POST   /api/garments             add a garment (its photo, category, name)
PATCH  /api/garments/{id}        rename / recategorise
DELETE /api/garments/{id}        delete it, its try-ons and all their images

Every query filters by the signed-in user's id; another user's garment id is
a 404, the same as one that doesn't exist.
"""

import asyncio
import json
import logging
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile

from server import cutout, keys
from server.auth import User, current_user
from server.db import new_id, now
from server.deps import get_repo, get_storage
from server.errors import not_found
from server.routers.tryons import image_jpeg
from server.schemas import Garment, GarmentPatch
from server.services.assets import garments_out
from server.vton.base import Category

router = APIRouter(prefix="/api/garments", tags=["garments"])
log = logging.getLogger("garments")

DEFAULT_NAME = {"upper_body": "Top", "lower_body": "Bottoms", "dresses": "Dress"}
NAME_MAX = 80


@router.post("/cutout")
async def cutout_preview(image: Annotated[UploadFile, File()], user: User = Depends(current_user)):
    """The photo with its background removed (garment on white), as a JPEG,
    with shadows across the garment evened out when there are any.

    Nothing is stored: the page shows this next to the original and uploads
    whichever one the user picks to POST /api/garments. 422 when the cut-out
    looks wrong, so only the original is offered.
    """
    data = await image_jpeg(image, "garment photo")
    try:
        out, why, evened, checks = await asyncio.to_thread(cutout.cutout, data)
    except Exception:
        log.exception("background removal crashed")
        raise HTTPException(422, "Background removal isn't available right now. Your original photo will be used.")
    if out is None:
        raise HTTPException(422, f"Background removal {why}. Your original photo will be used.")
    # X-Shadows-Evened: 1 when even_light brightened a shadow, so the page can say so.
    # X-Photo-Checks: JSON list of {code, message}, advice about the photo itself.
    return Response(out, media_type="image/jpeg", headers={
        "X-Shadows-Evened": "1" if evened else "0",
        "X-Photo-Checks": json.dumps(checks, ensure_ascii=True)})


@router.get("", response_model=list[Garment])
async def list_garments(category: Category | None = None, user: User = Depends(current_user)):
    return await garments_out(user.id, await get_repo().garments(user.id, category))


@router.post("", status_code=201, response_model=Garment)
async def add(
    image: Annotated[UploadFile, File()],
    category: Annotated[Category, Form()],
    name: Annotated[str | None, Form()] = None,
    user: User = Depends(current_user),
):
    name = (name or "").strip() or DEFAULT_NAME[category]
    if len(name) > NAME_MAX:
        raise HTTPException(422, f"The name can be at most {NAME_MAX} characters.")
    data = await image_jpeg(image, "garment photo")
    storage = get_storage()
    garment_id = new_id()
    path = keys.garment(user.id, garment_id)
    await storage.upload(path, data)
    try:
        row = await get_repo().add_garment({
            "id": garment_id, "user_id": user.id, "name": name, "category": category,
            "storage_path": path, "created_at": now()})
    except Exception:
        await storage.remove([path])
        raise
    return (await garments_out(user.id, [row]))[0]


@router.patch("/{garment_id}", response_model=Garment)
async def edit(garment_id: str, patch: GarmentPatch, user: User = Depends(current_user)):
    repo = get_repo()
    fields = patch.model_dump(exclude_none=True)
    row = (await repo.update_garment(user.id, garment_id, fields) if fields
           else await repo.garment(user.id, garment_id))
    if row is None:
        raise not_found("Garment")
    return (await garments_out(user.id, [row]))[0]


@router.delete("/{garment_id}", status_code=204)
async def delete(garment_id: str, user: User = Depends(current_user)):
    repo = get_repo()
    # Their rows go with the garment (cascade); their files are ours to remove.
    tryons = await repo.tryons(user.id, garment_id, limit=1000)
    row = await repo.delete_garment(user.id, garment_id)
    if row is None:
        raise not_found("Garment")
    paths = [row["storage_path"]]
    for t in tryons:
        paths += keys.tryon_files(user.id, t["id"])
    await get_storage().remove(paths)
