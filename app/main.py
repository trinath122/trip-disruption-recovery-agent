from __future__ import annotations

import uuid
from datetime import datetime

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel

from app.metrics import record_disruption_result, render_prometheus
from app.models import DisruptionEvent, Itinerary
from app.orchestrator.agent import handle_disruption
from app.orchestrator.approvals import SegmentNotFound, SegmentNotPendingApproval, approve_segment, reject_segment
from app.orchestrator.audit import AuditLogger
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

    result = await handle_disruption(event, itinerary, traveler)
    store.save_itinerary(result.itinerary)
    store.save_audit(payload.trip_id, result.audit)
    record_disruption_result(result)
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


class ApprovalDecisionIn(BaseModel):
    reason: str = ""


@app.get("/approvals")
async def list_pending_approvals():
    """Ops-facing view: every pending_approval segment across every trip,
    the thing a real deployment would page a human or a Slack channel
    about. No notification integration exists in this slice (needs
    credentials this environment doesn't have) -- see the 'notify' audit
    events logged alongside each escalation instead."""
    pending = []
    for trip_id in store.list_trip_ids():
        itinerary = store.get_itinerary(trip_id)
        for seg in itinerary.segments:
            if seg.status == "pending_approval":
                pending.append({"trip_id": trip_id, "segment": seg})
    return pending


@app.post("/trips/{trip_id}/segments/{segment_id}/approve")
async def approve(trip_id: str, segment_id: str):
    itinerary = store.get_itinerary(trip_id)
    if itinerary is None:
        raise HTTPException(status_code=404, detail=f"Unknown trip_id {trip_id}")

    audit = AuditLogger(trip_id, continue_from=store.get_audit(trip_id))
    try:
        segment = await approve_segment(itinerary, segment_id, audit)
    except SegmentNotFound:
        raise HTTPException(status_code=404, detail=f"Unknown segment_id {segment_id}")
    except SegmentNotPendingApproval as e:
        raise HTTPException(status_code=409, detail=str(e))

    updated_segments = [segment if s.id == segment_id else s for s in itinerary.segments]
    updated_itinerary = itinerary.model_copy(update={"segments": updated_segments})
    store.save_itinerary(updated_itinerary)
    store.save_audit(trip_id, audit.events)
    return segment


@app.post("/trips/{trip_id}/segments/{segment_id}/reject")
async def reject(trip_id: str, segment_id: str, payload: ApprovalDecisionIn = ApprovalDecisionIn()):
    itinerary = store.get_itinerary(trip_id)
    if itinerary is None:
        raise HTTPException(status_code=404, detail=f"Unknown trip_id {trip_id}")

    audit = AuditLogger(trip_id, continue_from=store.get_audit(trip_id))
    try:
        segment = reject_segment(itinerary, segment_id, audit, reason=payload.reason)
    except SegmentNotFound:
        raise HTTPException(status_code=404, detail=f"Unknown segment_id {segment_id}")
    except SegmentNotPendingApproval as e:
        raise HTTPException(status_code=409, detail=str(e))

    updated_segments = [segment if s.id == segment_id else s for s in itinerary.segments]
    updated_itinerary = itinerary.model_copy(update={"segments": updated_segments})
    store.save_itinerary(updated_itinerary)
    store.save_audit(trip_id, audit.events)
    return segment


@app.get("/metrics")
async def metrics():
    """Prometheus text-exposition format -- point a scraper at this in a
    real deployment. See app/metrics.py for what's tracked and why."""
    return Response(content=render_prometheus(), media_type="text/plain; version=0.0.4; charset=utf-8")


@app.post("/admin/reset")
async def reset_state():
    """Demo/eval convenience: reloads all trip state from the seed fixtures."""
    store.reset()
    return {"status": "reset"}
