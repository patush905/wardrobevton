"""
The website's HTML routes (as opposed to routers/, which returns JSON).

Pages are shells: each one renders a template, and the page's script loads
its data from the JSON API (docs/api-contract.md) and sends the browser to
/login?next=... when the API answers 401. So there is no data access and no
auth check in this file.

    /          -> /catalog
    /login     sign in / create account (supabase-js), or a note in dev mode
    /catalog   the main screen: garment grid, item panel, try on
    /me        my photos
    /tryons    try-on history
"""

from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import RedirectResponse
from fastapi.templating import Jinja2Templates
from markupsafe import Markup

router = APIRouter()
templates = Jinja2Templates(directory=Path(__file__).parent.parent / "templates")

# Fit options that did not work on the eval pairs (eval/results/fit_*): width
# barely changes the result, tuck and crop leave a band of the old top.
EXPERIMENTAL = {"width", "tuck", "crop"}
templates.env.globals["experimental"] = (
    lambda option: Markup('<span class="exp">experimental</span>') if option in EXPERIMENTAL else ""
)


def _page(request: Request, template: str, active: str | None = None):
    # no-cache: the browser may reuse the page, but checks for a newer one first.
    return templates.TemplateResponse(
        request, template, {"active": active}, headers={"Cache-Control": "no-cache"}
    )


@router.get("/", include_in_schema=False)
async def home():
    return RedirectResponse("/catalog")


@router.get("/login", include_in_schema=False)
async def login_page(request: Request):
    return _page(request, "login.html")


@router.get("/catalog", include_in_schema=False)
async def catalog_page(request: Request):
    return _page(request, "catalog.html", "catalog")


@router.get("/me", include_in_schema=False)
async def me_page(request: Request):
    return _page(request, "me.html", "me")


@router.get("/tryons", include_in_schema=False)
async def tryons_page(request: Request):
    return _page(request, "tryons.html", "tryons")
