"""
One error shape: {"detail": "<a sentence a person can read>"}.

Routers raise fastapi.HTTPException(status, sentence) and FastAPI renders that
shape by itself; the constructors below keep the common sentences in one
place. FastAPI's own 422 for a malformed request (detail is a list) is left
alone - the contract says the frontend handles both.

The handler here covers what would otherwise leave as a bare text 500: a bug,
or Supabase being unreachable.
"""

import logging

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

log = logging.getLogger("errors")


def not_found(what: str) -> HTTPException:
    """Also what another user's id gets: 404, never 403, so ids can't be probed."""
    return HTTPException(404, f"{what} not found.")


async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
    log.error("unhandled error on %s %s", request.method, request.url.path, exc_info=exc)
    return JSONResponse({"detail": "Something went wrong on our side. Please try again."},
                        status_code=500)


def install(app: FastAPI) -> None:
    app.add_exception_handler(Exception, _unhandled)
