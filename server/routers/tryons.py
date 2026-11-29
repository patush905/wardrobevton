"""
POST   /api/tryons            submit -> 202 {id, status: QUEUED}
GET    /api/tryons            history, newest first (optionally one garment's)
GET    /api/tryons/{id}       status, and the result URLs once COMPLETED
DELETE /api/tryons/{id}
POST   /api/tryons/preview    a JPEG of a photo the browser can't show itself

202 and not 200: generation takes seconds to a minute, so the client gets a
job id and polls.

Also home to _image(), the one place an uploaded picture is checked and
normalised; the avatar and garment routers store what it returns (image_jpeg).
"""

import io
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError
from pillow_heif import register_heif_opener

# iPhones save photos as HEIC by default. This lets Pillow open them.
register_heif_opener()

from server.auth import User, current_user  # noqa: E402
from server.config import get_settings  # noqa: E402
from server.deps import get_repo  # noqa: E402
from server.errors import not_found  # noqa: E402
from server.schemas import Tryon, TryonAccepted  # noqa: E402
from server.services import tryons  # noqa: E402
from server.services.assets import tryons_out  # noqa: E402
from server.vton import registry  # noqa: E402
from server.vton.base import Fit  # noqa: E402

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


def _encoded(data: bytes, fmt: str, **options) -> bytes:
    """`data` (already checked by _image) as `fmt`; untouched if it already is."""
    img = Image.open(io.BytesIO(data))
    if img.format == fmt or (fmt == "JPEG" and img.format == "MPO"):  # MPO: a JPEG with extras
        return data
    out = io.BytesIO()
    img.convert("RGB" if fmt == "JPEG" else "L").save(out, fmt, **options)
    return out.getvalue()


async def image_jpeg(upload: UploadFile, name: str) -> bytes:
    """An upload, through _image, as the JPEG that gets stored (paths end .jpg)."""
    return _encoded(await _image(upload, name), "JPEG", quality=95)


@router.post("", status_code=202, response_model=TryonAccepted)
async def submit(
    garment_id: Annotated[str, Form()],
    avatar_id: Annotated[str | None, Form()] = None,
    length: Annotated[Literal["as_worn", "longer", "long"], Form()] = "as_worn",
    width: Annotated[Literal["regular", "fitted", "loose"], Form()] = "regular",
    tuck: Annotated[Literal["off", "on"], Form()] = "off",
    crop: Annotated[Literal["off", "on"], Form()] = "off",
    seed: Annotated[int, Form(ge=0, le=2**31 - 1)] = 1,
    protect_hands: Annotated[bool, Form()] = True,
    keep: Annotated[UploadFile | None, File()] = None,
    model: Annotated[str | None, Form()] = None,
    user: User = Depends(current_user),
):
    model = model or get_settings().default_model
    if model not in registry.available_models():
        raise HTTPException(422, f"The {registry.LABELS.get(model, model)} model isn't available right now.")
    # A form with an untouched file input still sends the field, empty.
    keep_png = None
    if keep is not None and (keep.filename or keep.size):
        keep_png = _encoded(await _image(keep, "keep mask"), "PNG")
    job = await tryons.submit(
        user.id, garment_id, avatar_id or None,
        Fit(length=length, width=width, tuck=tuck, crop=crop), seed, protect_hands, keep_png, model)
    return TryonAccepted(id=job["id"], status=job["status"])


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


@router.get("", response_model=list[Tryon])
async def history(garment_id: str | None = None, user: User = Depends(current_user)):
    rows = await get_repo().tryons(user.id, garment_id or None, limit=100)
    return await tryons_out(user.id, rows)


@router.get("/{tryon_id}", response_model=Tryon)
async def status(tryon_id: str, user: User = Depends(current_user)):
    row = await get_repo().tryon(user.id, tryon_id)
    if row is None:
        raise not_found("Try-on")
    return (await tryons_out(user.id, [row]))[0]


@router.delete("/{tryon_id}", status_code=204)
async def delete(tryon_id: str, user: User = Depends(current_user)):
    await tryons.delete(user.id, tryon_id)
