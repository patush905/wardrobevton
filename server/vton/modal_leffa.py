"""
Calls the deployed Modal endpoint (Leffa.tryon in modal_app/leffa_app.py).

One POST, JSON both ways:

    POST {MODAL_ENDPOINT_URL}
    Authorization: Bearer {MODAL_TOKEN}
    {"person": b64, "garment": b64, "category": "upper_body",
     "fit": {"length": "longer", "width": "regular", "tuck": "off", "crop": "off"},
     "seed": 1, "steps": 30}

    200 {"image": b64 png, "mask": b64 png, "seed": 1, "model": "viton_hd",
         "applied": {"length": "longer"}, "duration_ms": 14210}

The call is held open until the image is ready, which includes a cold start
(30-60 s) after the container has been idle. Later this becomes the
fire-and-callback flow described in routers/internal.py.

Failures map onto VtonError: timeouts and 5xx are retryable, a 4xx is a bad
request and is not.
"""

import base64

import httpx

from server.config import get_settings
from server.vton.base import VtonError, VtonProvider, VtonRequest, VtonResult


class ModalLeffaProvider(VtonProvider):
    provider_id = "modal_leffa"
    model_version = "leffa-05a2591"

    def __init__(self, url: str = "", provider_id: str = "", model_version: str = ""):
        """Defaults: the Leffa endpoint. The FASHN endpoint speaks the same
        contract, so the registry reuses this class with its URL."""
        s = get_settings()
        self.url = url or s.modal_endpoint_url
        if not self.url or not s.modal_token:
            raise RuntimeError("set MODAL_ENDPOINT_URL and MODAL_TOKEN in .env")
        self.token, self.timeout = s.modal_token, s.modal_timeout_s
        self.provider_id = provider_id or self.provider_id
        self.model_version = model_version or self.model_version

    async def try_on(self, request: VtonRequest) -> VtonResult:
        b64 = lambda b: base64.b64encode(b).decode()  # noqa: E731
        body = {
            "person": b64(request.person),
            "garment": b64(request.garment),
            "category": request.category,
            "fit": request.fit.model_dump(),
            "seed": request.seed,
            "steps": request.steps,
            "protect_hands": request.protect_hands,
        }
        if request.keep is not None:
            body["keep"] = b64(request.keep)
        try:
            async with httpx.AsyncClient(timeout=self.timeout, follow_redirects=True) as client:
                r = await client.post(self.url, json=body, headers={"Authorization": f"Bearer {self.token}"})
        except httpx.TimeoutException as e:
            raise VtonError("timeout", str(e), retryable=True) from e
        except httpx.HTTPError as e:
            raise VtonError("network", str(e), retryable=True) from e

        if r.status_code >= 500:
            raise VtonError("provider_error", r.text[:300], retryable=True)
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text)
            except ValueError:
                detail = r.text
            raise VtonError("bad_request", str(detail)[:300], retryable=False)

        out = r.json()
        return VtonResult(
            image=base64.b64decode(out["image"]),
            mask=base64.b64decode(out["mask"]),
            model_version=f"{self.model_version}/{out['model']}",
            seed=out["seed"],
            applied=out["applied"],
            duration_ms=out["duration_ms"],
        )
