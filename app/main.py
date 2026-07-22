from __future__ import annotations

import uuid
from datetime import datetime

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.models import DisruptionEvent, Itinerary
from app.orchestrator.agent import handle_disruption
from app.state_store import store

app = FastAPI(
    title="Trip-Disruption Recovery Agent",
    description="Mid-trip flight cancellation -> policy-grounded re-plan across mocked airline/hotel/car tools.",
)


class DisruptionEventIn(BaseModel):
    trip_id: str
    segment_id: str
    reason: str
    inject_failures: dict[str, str] = {}
    llm_override: str | None = None


@app.post("/events/flight-cancelled")
async def flight_cancelled(payload: DisruptionEventIn):
    itinerary = store.get_itinerary(payload.trip_id)
    if itinerary is None:
        raise HTTPException(status_code=404, detail=f"Unknown trip_id {payload.trip_id}")
    traveler = store.get_traveler(itinerary.traveler_id)
    if traveler is None:
        raise HTTPException(status_code=404, detail=f"Unknown traveler_id {itinerary.traveler_id}")

    event = DisruptionEvent(
        event_id=f"evt-{uuid.uuid4().hex[:8]}",
        trip_id=payload.trip_id,
        segment_id=payload.segment_id,
        reason=payload.reason,
        timestamp=datetime.utcnow(),
        inject_failures=payload.inject_failures,
        llm_override=payload.llm_override,
    )

    result = await handle_disruption(event, itinerary, traveler.policy_tier)
    store.save_itinerary(result.itinerary)
    store.save_audit(payload.trip_id, result.audit)
    return result


@app.get("/trips/{trip_id}", response_model=Itinerary)
async def get_trip(trip_id: str):
    itinerary = store.get_itinerary(trip_id)
    if itinerary is None:
        raise HTTPException(status_code=404, detail=f"Unknown trip_id {trip_id}")
    return itinerary


@app.get("/trips/{trip_id}/audit")
async def get_trip_audit(trip_id: str):
    if store.get_itinerary(trip_id) is None:
        raise HTTPException(status_code=404, detail=f"Unknown trip_id {trip_id}")
    return store.get_audit(trip_id)


@app.post("/admin/reset")
async def reset_state():
    """Demo/eval convenience: reloads all trip state from the seed fixtures."""
    store.reset()
    return {"status": "reset"}
