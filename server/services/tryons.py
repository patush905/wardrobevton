"""
Validate, record and run a try-on.

submit() does these in order, and the order matters:

  1. Ownership - the garment and the avatar are the user's (else 404); no
     avatar at all is a 409
  2. Rate limit - at most MAX_USER_JOBS of the user's jobs QUEUED or RUNNING
  3. Write the tryon_jobs row (QUEUED)
  4. Start the job as an asyncio task in this process

Nothing in submit() waits for the model, which is what lets the endpoint
answer 202. The task (_run) then moves the row QUEUED -> RUNNING ->
COMPLETED | FAILED, writing every change to the table, so the browser's poll
and the history page read the same thing and both survive a restart.

A restart does kill the tasks themselves; recover() (called at startup) marks
whatever they left QUEUED/RUNNING as FAILED / "interrupted".
"""

import asyncio
import logging
from collections import defaultdict

from fastapi import HTTPException

from server import keys
from server.config import get_settings
from server.db import new_id, now
from server.deps import get_repo, get_storage
from server.errors import not_found
from server.vton.base import Fit, VtonError, VtonRequest
from server.vton.registry import get_provider

log = logging.getLogger("tryons")

_tasks: set[asyncio.Task] = set()  # keep references so tasks aren't garbage collected
# Count-then-insert must not interleave for one user, or two quick submits both pass the limit.
_submit_locks: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)

OOPS = "Something went wrong on our side. Please try again."


async def submit(user_id: str, garment_id: str, avatar_id: str | None, fit: Fit, seed: int,
                 protect_hands: bool, keep: bytes | None, model: str = "leffa") -> dict:
    """Create the job row and start it. Returns the row (status QUEUED)."""
    repo, storage = get_repo(), get_storage()

    garment = await repo.garment(user_id, garment_id)
    if garment is None:
        raise not_found("Garment")
    if avatar_id:
        avatar = await repo.avatar(user_id, avatar_id)
        if avatar is None:
            raise not_found("Photo")
    else:
        avatars = await repo.avatars(user_id)
        if not avatars:
            raise HTTPException(409, "Add a photo of yourself before trying something on.")
        avatar = next((a for a in avatars if a["is_current"]), avatars[0])

    job_id = new_id()
    keep_path = keys.tryon_keep(user_id, job_id) if keep is not None else None
    async with _submit_locks[user_id]:
        limit = get_settings().max_user_jobs
        if await repo.active_tryon_count(user_id) >= limit:
            raise HTTPException(
                429, f"You already have {limit} try-ons running. Wait for one to finish.")
        if keep_path:
            await storage.upload(keep_path, keep)
        try:
            job = await repo.add_tryon({
                "id": job_id, "user_id": user_id,
                "avatar_id": avatar["id"], "garment_id": garment["id"],
                "category": garment["category"], "fit": fit.model_dump(), "seed": seed,
                "protect_hands": protect_hands, "keep_path": keep_path,
                "status": "QUEUED", "created_at": now(),
                "result_path": None, "mask_path": None, "applied": None, "model_version": None,
                "error_code": None, "error_detail": None, "duration_ms": None,
                "started_at": None, "completed_at": None,
            })
        except Exception:
            if keep_path:
                await storage.remove([keep_path])
            raise

    # The model isn't a column: it travels with the task, and the finished row
    # records it in model_version.
    task = asyncio.create_task(_run(job, avatar["storage_path"], garment["storage_path"], model))
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)
    return job


async def _run(job: dict, avatar_path: str, garment_path: str, model: str = "leffa") -> None:
    repo, storage = get_repo(), get_storage()
    job_id, user_id = job["id"], job["user_id"]
    try:
        if await repo.update_tryon(job_id, {"status": "RUNNING", "started_at": now()}) is None:
            return  # deleted before it started
        provider = get_provider(model)
        log.info("job %s -> %s fit=%s seed=%s", job_id[:8], provider.provider_id,
                 job["fit"], job["seed"])

        async def no_file():
            return None

        person, garment, keep = await asyncio.gather(
            storage.download(avatar_path), storage.download(garment_path),
            storage.download(job["keep_path"]) if job["keep_path"] else no_file())
        result = await provider.try_on(VtonRequest(
            person=person, garment=garment, category=job["category"], fit=Fit(**job["fit"]),
            seed=job["seed"], keep=keep, protect_hands=job["protect_hands"]))

        result_path = keys.tryon_result(user_id, job_id)
        mask_path = keys.tryon_mask(user_id, job_id)
        # One after the other: the GPU's work is lost if these fail, so don't
        # pile two big uploads onto one connection at the same moment.
        await storage.upload(result_path, result.image)
        await storage.upload(mask_path, result.mask)
        fields = {"status": "COMPLETED", "result_path": result_path, "mask_path": mask_path,
                  "applied": result.applied, "model_version": result.model_version,
                  "seed": result.seed, "duration_ms": result.duration_ms}
    except VtonError as e:
        # The provider's own words (e.g. the GPU's "couldn't find a person in
        # your photo") are what the user needs to see.
        fields = {"status": "FAILED", "error_code": e.code,
                  "error_detail": e.detail or "The try-on service could not make this image."}
    except FileNotFoundError:
        fields = {"status": "FAILED", "error_code": "input_missing",
                  "error_detail": "The photo or garment for this try-on was deleted."}
    except Exception:  # a bug or an outage, not a provider failure: still end the job
        log.exception("job %s crashed", job_id)
        fields = {"status": "FAILED", "error_code": "internal", "error_detail": OOPS}

    fields["completed_at"] = now()
    saved = await _finish(job_id, fields)
    if saved is None:
        # The try-on (or its garment) was deleted while it ran: leave nothing behind.
        await storage.remove(keys.tryon_files(user_id, job_id))
    log.info("job %s %s%s", job_id[:8], fields["status"], "" if saved else " (row gone)")


async def _finish(job_id: str, fields: dict) -> dict | None:
    """Write the final state. Retried: a job stuck RUNNING would count against the user's
    limit until the next restart."""
    for attempt in range(3):
        try:
            return await get_repo().update_tryon(job_id, fields)
        except Exception:
            log.exception("job %s: could not save its final state (attempt %d)",
                          job_id[:8], attempt + 1)
            await asyncio.sleep(1 + attempt)
    return fields  # not saved, but the row is presumably still there: keep the files


async def delete(user_id: str, tryon_id: str) -> None:
    row = await get_repo().delete_tryon(user_id, tryon_id)
    if row is None:
        raise not_found("Try-on")
    await get_storage().remove(keys.tryon_files(user_id, tryon_id))


async def recover() -> int:
    """At startup: jobs a dead process left QUEUED/RUNNING become FAILED / interrupted."""
    n = await get_repo().fail_stale_tryons()
    if n:
        log.warning("marked %d interrupted try-on(s) as FAILED", n)
    return n
