from __future__ import annotations

import uuid

from app.models import HotelCandidate
from app.timezones import localize
from app.tools.base import ToolContext


class HotelTool:
    def __init__(self, ctx: ToolContext):
        self._ctx = ctx

    async def search(self, city: str) -> list[HotelCandidate]:
        await self._ctx.simulate_latency()
        rows = self._ctx.inventory.get("hotels", [])
        candidates = [HotelCandidate(**row) for row in rows if row["city"] == city]
        for c in candidates:
            c.check_in = localize(c.check_in, c.city)
            c.check_out = localize(c.check_out, c.city)
        return candidates

    async def book(self, candidate: HotelCandidate, idempotency_key: str) -> dict:
        cached = self._ctx.idempotency.get(idempotency_key)
        if cached is not None:
            return cached
        await self._ctx.simulate_latency()
        self._ctx.failures.maybe_fail("book_hotel", candidate.option_id)
        result = {
            "confirmation_id": f"CONF-{uuid.uuid4().hex[:8].upper()}",
            "option_id": candidate.option_id,
            "vendor": candidate.vendor,
        }
        self._ctx.idempotency.put(idempotency_key, result)
        return result

    async def cancel(self, confirmation_id: str) -> dict:
        await self._ctx.simulate_latency()
        return {"confirmation_id": confirmation_id, "status": "cancelled"}
