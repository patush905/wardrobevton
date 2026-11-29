"""
The website's HTML routes (as opposed to routers/, which returns JSON).

Thin demo: one page, GET /, the try-on form. It talks to the JSON API with
fetch, so every request it makes shows up in the browser's network tab.

Still to build: /avatar, /wardrobe, /tryon/{id}, /login, /logout.
"""

from pathlib import Path

from fastapi import APIRouter, Request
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


@router.get("/")
async def tryon_page(request: Request):
    return templates.TemplateResponse(request, "tryon.html")
