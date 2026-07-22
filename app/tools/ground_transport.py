from __future__ import annotations

import uuid

from app.models import CarCandidate
from app.timezones import localize
from app.tools.base import ToolContext


class CarTool:
    def __init__(self, ctx: ToolContext):
        self._ctx = ctx

    async def search(self, city: str) -> list[CarCandidate]:
        await self._ctx.simulate_latency()
        rows = self._ctx.inventory.get("cars", [])
        candidates = [CarCandidate(**row) for row in rows if row["city"] == city]
        for c in candidates:
            c.pickup_time = localize(c.pickup_time, c.city)
            c.dropoff_time = localize(c.dropoff_time, c.city)
        return candidates

    async def book(self, candidate: CarCandidate, idempotency_key: str) -> dict:
        cached = self._ctx.idempotency.get(idempotency_key)
        if cached is not None:
            return cached
        await self._ctx.simulate_latency()
        self._ctx.failures.maybe_fail("book_car", candidate.option_id)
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
