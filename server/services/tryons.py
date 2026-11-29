"""
Validate and dispatch a try-on.

The full version does these in order, and the order matters:

  1. Idempotency - a retried request returns the existing job
  2. Ownership and readiness - the user owns the avatar and garment, both READY
  3. Rate limit - cap in-flight jobs per user
  4. Write the job row (QUEUED)
  5. Dispatch to the provider

The thin demo keeps jobs in memory (lost on restart) and has no users, so
only 3-5 exist here. TODO once Supabase is in: the tryon_jobs table replaces
JOBS, and 1-2 come back.

Nothing here waits for the model: submit() returns as soon as the job exists,
which is what lets the endpoint answer 202.
"""

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field

from server.config import get_settings
from server.vton.base import VtonError, VtonRequest, VtonResult
from server.vton.registry import get_provider

log = logging.getLogger("tryons")


@dataclass
class Job:
    id: str
    request: VtonRequest
    status: str = "QUEUED"  # QUEUED -> RUNNING -> COMPLETED | FAILED
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    completed_at: float | None = None
    result: VtonResult | None = None
    error_code: str | None = None
    error_detail: str | None = None


JOBS: dict[str, Job] = {}
_tasks: set[asyncio.Task] = set()  # keep references so tasks aren't garbage collected


class TooManyJobs(Exception):
    pass


def submit(request: VtonRequest) -> Job:
    running = sum(j.status in ("QUEUED", "RUNNING") for j in JOBS.values())
    if running >= get_settings().max_running:
        raise TooManyJobs
    job = Job(id=uuid.uuid4().hex, request=request)
    JOBS[job.id] = job
    task = asyncio.create_task(_run(job))
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)
    return job


def get(job_id: str) -> Job | None:
    return JOBS.get(job_id)



async def _run(job: Job) -> None:
    job.status, job.started_at = "RUNNING", time.time()
    provider = get_provider()
    log.info("job %s -> %s fit=%s seed=%s", job.id[:8], provider.provider_id,
             job.request.fit.model_dump(), job.request.seed)
    try:
        job.result = await provider.try_on(job.request)
        job.status = "COMPLETED"
    except VtonError as e:
        job.status, job.error_code, job.error_detail = "FAILED", e.code, e.detail
    except Exception as e:  # a bug, not a provider failure: still end the job
        log.exception("job %s crashed", job.id)
        job.status, job.error_code, job.error_detail = "FAILED", "internal", str(e)
    job.completed_at = time.time()
    log.info("job %s %s in %.1fs", job.id[:8], job.status, job.completed_at - job.started_at)
