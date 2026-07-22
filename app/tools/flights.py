from __future__ import annotations

import uuid
from typing import Optional

from app.models import FlightCandidate
from app.timezones import localize
from app.tools.base import ToolContext


class FlightTool:
    def __init__(self, ctx: ToolContext):
        self._ctx = ctx

    async def search(self, origin: str, destination: str) -> list[FlightCandidate]:
        await self._ctx.simulate_latency()
        rows = self._ctx.inventory.get("flights", [])
        candidates = [
            FlightCandidate(**row)
            for row in rows
            if row["origin"] == origin and row["destination"] == destination
        ]
        for c in candidates:
            c.depart_time = localize(c.depart_time, c.origin)
            c.arrive_time = localize(c.arrive_time, c.destination)
        return candidates

    async def book(self, candidate: FlightCandidate, idempotency_key: str) -> dict:
        cached = self._ctx.idempotency.get(idempotency_key)
        if cached is not None:
            return cached
        await self._ctx.simulate_latency()
        self._ctx.failures.maybe_fail("book_flight", candidate.option_id)
        result = {
            "confirmation_id": f"CONF-{uuid.uuid4().hex[:8].upper()}",
            "option_id": candidate.option_id,
            "vendor": candidate.vendor,
            "flight_number": candidate.flight_number,
        }
        self._ctx.idempotency.put(idempotency_key, result)
        return result

    async def cancel(self, confirmation_id: str) -> dict:
        await self._ctx.simulate_latency()
        return {"confirmation_id": confirmation_id, "status": "cancelled"}
