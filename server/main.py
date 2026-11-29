"""
Application entry point.

    uvicorn server.main:app --reload

Which backend is behind it (Supabase, or everything in memory) is decided by
the settings; see config.py. /healthz says which one is active.
"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from server import auth, errors, storage
from server.config import get_settings
from server.routers import avatars, garments, tryons
from server.services import tryons as tryon_jobs
from server.web import routes

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
log = logging.getLogger("main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Try-ons run as tasks inside this process, so any still QUEUED/RUNNING in
    # the table when we start belonged to a process that is gone.
    try:
        await tryon_jobs.recover()
    except Exception:
        # Don't refuse to boot (the pages and /healthz still help), but say why
        # nothing will work: usually schema.sql not run yet, or a wrong key.
        log.exception("could not reach the tryon_jobs table at startup")
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title="AI Wardrobe", lifespan=lifespan)
    errors.install(app)
    app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")
    app.include_router(auth.router)
    app.include_router(avatars.router)
    app.include_router(garments.router)
    app.include_router(tryons.router)
    if not settings.supabase_mode:
        app.include_router(storage.dev_router)  # /dev-storage/...: memory mode's "signed URLs"
    app.include_router(routes.router)

    @app.middleware("http")
    async def cache_headers(request, call_next):
        """Make browsers check for a newer page, script and stylesheet on every load.

        Without a Cache-Control header browsers guess how long to reuse a file and
        keep running an old script after a deploy. no-cache still lets them reuse
        it, after a quick check (304 Not Modified) that it hasn't changed.

        API answers are per-user and carry URLs that expire: never stored.
        """
        response = await call_next(request)
        path = request.url.path
        if path.startswith(("/api/", "/auth/")):
            response.headers["Cache-Control"] = "no-store"
        elif path.startswith("/static/") or response.headers.get(
                "content-type", "").startswith("text/html"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    @app.get("/healthz")
    async def healthz():
        return {"ok": True, "provider": settings.vton_provider,
                "backend": "supabase" if settings.supabase_mode else "memory"}

    return app


app = create_app()
