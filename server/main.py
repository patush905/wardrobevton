"""
Application entry point.

    uvicorn server.main:app --reload

Still to add with the full site: the other routers (avatars, garments,
uploads, internal) and the ApiError handler from errors.py.
"""

import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from server.config import get_settings
from server.routers import tryons
from server.web import routes

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

app = FastAPI(title="AI Wardrobe")
app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")
app.include_router(tryons.router)
app.include_router(routes.router)


@app.middleware("http")
async def revalidate_static(request, call_next):
    """Make browsers check for a newer page script and stylesheet on every load.

    Without a Cache-Control header browsers guess how long to reuse a file and
    keep running an old tryon.js after a deploy. no-cache still lets them reuse
    it, after a quick check (304 Not Modified) that it hasn't changed.
    """
    response = await call_next(request)
    if request.url.path.startswith("/static/") or request.url.path == "/":
        response.headers["Cache-Control"] = "no-cache"
    return response


@app.get("/healthz")
async def healthz():
    return {"ok": True, "provider": get_settings().vton_provider}
