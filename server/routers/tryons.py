"""
POST /api/tryons        submit -> 202 {id, status: QUEUED}
GET  /api/tryons/{id}   status, and the result once COMPLETED

202 and not 200: generation takes seconds to a minute, so the client gets a
job id and polls.

Thin demo: the two photos come up as multipart form fields with the fit
options. Later the browser uploads straight to storage and this takes
avatar/garment ids instead, plus an Idempotency-Key header.
"""

import base64
import io
import time
from typing import Annotated, Literal

from fastapi import APIRouter, File, Form, HTTPException, Response, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError
from pillow_heif import register_heif_opener

# iPhones save photos as HEIC by default. This lets Pillow open them.
register_heif_opener()

from server.schemas import TryonAccepted, TryonStatus
from server.services import tryons
from server.vton.base import Category, Fit, VtonRequest

router = APIRouter(prefix="/api/tryons", tags=["tryons"])

MAX_BYTES = 20 * 1024 * 1024


async def _image(upload: UploadFile, name: str) -> bytes:
    data = await upload.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"{name} is larger than 20 MB")
    try:
        img = Image.open(io.BytesIO(data))
        fmt = img.format
        img.verify()
        # verify() must come straight after open, so reopen to read the rotation tag.
        rotated = Image.open(io.BytesIO(data)).getexif().get(0x0112, 1) != 1
    except (UnidentifiedImageError, OSError):
        raise HTTPException(422, f"{name} is not an image")

    # A background-removed photo is transparent around the subject, usually
    # stored as transparent *black*. The model ignores alpha, so it would see a
    # black background - unlike anything it was trained on - and paints a
    # glow into it and washes out the garment colour. Fill it with white.
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
    transparent = img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info
    if transparent:
        rgba = img.convert("RGBA")
        transparent = rgba.getchannel("A").getextrema()[0] < 255

    if fmt in ("HEIF", "HEIC", "AVIF") or rotated or transparent:
        # The GPU side only has plain Pillow and ignores EXIF rotation, so hand
        # it an upright JPEG - the way the browser showed it, which is also how
        # the keep mask was painted.
        if transparent:
            img = Image.new("RGB", rgba.size, (255, 255, 255))
            img.paste(rgba, mask=rgba.getchannel("A"))
        img = img.convert("RGB")
        out = io.BytesIO()
        img.save(out, "JPEG", quality=95)
        data = out.getvalue()
    return data


@router.post("", status_code=202, response_model=TryonAccepted)
async def submit(
    person: Annotated[UploadFile, File()],
    garment: Annotated[UploadFile, File()],
    category: Annotated[Category, Form()] = "upper_body",
    length: Annotated[Literal["as_worn", "longer", "long"], Form()] = "as_worn",
    width: Annotated[Literal["regular", "fitted", "loose"], Form()] = "regular",
    tuck: Annotated[Literal["off", "on"], Form()] = "off",
    crop: Annotated[Literal["off", "on"], Form()] = "off",
    seed: Annotated[int, Form(ge=0, le=2**31 - 1)] = 1,
    keep: Annotated[UploadFile | None, File()] = None,
    protect_hands: Annotated[bool, Form()] = True,
):
    req = VtonRequest(
        person=await _image(person, "person photo"),
        garment=await _image(garment, "garment photo"),
        category=category,
        fit=Fit(length=length, width=width, tuck=tuck, crop=crop),
        seed=seed,
        keep=await _image(keep, "keep mask") if keep is not None else None,
        protect_hands=protect_hands,
    )
    try:
        job = tryons.submit(req)
    except tryons.TooManyJobs:
        raise HTTPException(429, "too many try-ons running, wait for one to finish")
    return TryonAccepted(id=job.id, status=job.status)


PREVIEW_MAX = 1600  # px, longest side


@router.post("/preview")
async def preview(photo: Annotated[UploadFile, File()]):
    """A JPEG of a photo the browser can't show itself (HEIC/AVIF in Chrome).

    Goes through the same conversion as a real upload - upright, transparent
    background filled - so the preview is what the model will get.
    """
    img = Image.open(io.BytesIO(await _image(photo, "photo"))).convert("RGB")
    img.thumbnail((PREVIEW_MAX, PREVIEW_MAX))
    out = io.BytesIO()
    img.save(out, "JPEG", quality=85)
    return Response(out.getvalue(), media_type="image/jpeg")


@router.get("/{job_id}", response_model=TryonStatus)
async def status(job_id: str):
    job = tryons.get(job_id)
    if job is None:
        raise HTTPException(404, "no such try-on")
    out = TryonStatus(
        id=job.id,
        status=job.status,
        elapsed_s=round((job.completed_at or time.time()) - job.created_at, 1),
        error_code=job.error_code,
        error_detail=job.error_detail,
    )
    if r := job.result:
        png = lambda b: "data:image/png;base64," + base64.b64encode(b).decode()  # noqa: E731
        out.image, out.mask = png(r.image), png(r.mask)
        out.model_version, out.seed, out.applied, out.duration_ms = (
            r.model_version, r.seed, r.applied, r.duration_ms)
    return out
