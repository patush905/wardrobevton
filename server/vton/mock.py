"""
Returns the person photo as the "result" after a short sleep. No GPU, no
network, no keys.

This is load-bearing: the page, the API and the tests all run against it.
Then change VTON_PROVIDER.
"""

import asyncio
import io

from PIL import Image

from server.vton.base import Fit, VtonProvider, VtonRequest, VtonResult


class MockProvider(VtonProvider):
    provider_id = "mock"
    model_version = "mock-0.1"

    def __init__(self, delay_s: float = 2.0):
        self.delay_s = delay_s

    async def try_on(self, request: VtonRequest) -> VtonResult:
        await asyncio.sleep(self.delay_s)
        img = Image.open(io.BytesIO(request.person)).convert("RGB")
        out, mask = io.BytesIO(), io.BytesIO()
        img.save(out, "PNG")
        Image.new("L", img.size, 0).save(mask, "PNG")
        # Echo the non-default options, the way the real endpoint reports them.
        default = Fit().model_dump()
        applied = {k: v for k, v in request.fit.model_dump().items() if v != default[k]}
        return VtonResult(out.getvalue(), mask.getvalue(), self.model_version, request.seed, applied,
                          int(self.delay_s * 1000))
