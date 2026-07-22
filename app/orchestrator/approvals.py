"""Human approval workflow for `pending_approval` segments.

A pending_approval segment already carries everything needed to book it --
vendor, cost, times, and source_option_id -- because the deterministic
policy gate produced it from a specific, already-searched candidate (see
agent.py). Approving it does not re-run search/retrieval/the LLM step; a
human has already made the judgment call the gate deferred to them, so all
that's left is to execute the booking. Rejecting it just records the
decision -- the segment is left for a human to resolve some other way
rather than the agent silently retrying or picking something else on its
own initiative.
"""
from __future__ import annotations

import uuid

from app.models import CarCandidate, FlightCandidate, HotelCandidate, Itinerary, Segment
from app.orchestrator.audit import AuditLogger
from app.tools.base import ToolContext
from app.tools.flights import FlightTool
from app.tools.ground_transport import CarTool
from app.tools.hotels import HotelTool


class SegmentNotFound(Exception):
    pass


class SegmentNotPendingApproval(Exception):
    pass


def _segment_to_candidate(segment: Segment):
    if segment.type == "flight":
        return FlightCandidate(
            option_id=segment.source_option_id or segment.id, vendor=segment.vendor,
            fare_class=segment.fare_class or "economy", cost=segment.cost, origin=segment.origin or "",
            destination=segment.destination or "", depart_time=segment.depart_time, arrive_time=segment.arrive_time,
            flight_number=segment.flight_number or "",
        )
    if segment.type == "hotel":
        nights = 1
        if segment.check_in and segment.check_out:
            nights = max(1, (segment.check_out - segment.check_in).days)
        return HotelCandidate(
            option_id=segment.source_option_id or segment.id, vendor=segment.vendor, city=segment.city or "",
            nightly_rate=segment.nightly_rate or segment.cost, nights=nights, cost=segment.cost,
            room_type=segment.room_type or "standard", check_in=segment.check_in, check_out=segment.check_out,
        )
    return CarCandidate(
        option_id=segment.source_option_id or segment.id, vendor=segment.vendor, city=segment.city or "",
        car_class=segment.car_class or "economy", cost=segment.cost, pickup_time=segment.pickup_time,
        dropoff_time=segment.dropoff_time,
    )


def _find_segment(itinerary: Itinerary, segment_id: str) -> Segment:
    segment = next((s for s in itinerary.segments if s.id == segment_id), None)
    if segment is None:
        raise SegmentNotFound(segment_id)
    if segment.status != "pending_approval":
        raise SegmentNotPendingApproval(f"segment {segment_id} is {segment.status!r}, not pending_approval")
    return segment


async def approve_segment(itinerary: Itinerary, segment_id: str, audit: AuditLogger) -> Segment:
    segment = _find_segment(itinerary, segment_id)
    candidate = _segment_to_candidate(segment)
    ctx = ToolContext(itinerary.trip_id)
    tool = {"flight": FlightTool, "hotel": HotelTool, "car": CarTool}[segment.type](ctx)
    idempotency_key = f"{itinerary.trip_id}:{segment.type}:approval:{uuid.uuid4().hex[:8]}"

    try:
        result = await tool.book(candidate, idempotency_key)
    except Exception as e:  # noqa: BLE001 - a booking failure at approval time must surface, not crash the endpoint
        audit.log(
            "approval", "tool_call", f"Human-approved booking for {segment_id} failed: {e}",
            data={"segment_id": segment_id, "error": str(e)},
        )
        segment.status = "needs_manual_follow_up"
        segment.note = f"Approved by a human reviewer, but the booking call failed: {e}"
        return segment

    audit.log(
        "approval", "decision", f"Human-approved segment {segment_id} booked ({result['confirmation_id']}).",
        data={"segment_id": segment_id, "confirmation_id": result["confirmation_id"]},
    )
    segment.status = "confirmed"
    segment.confirmation_id = result["confirmation_id"]
    segment.note = "Approved by a human reviewer."
    return segment


def reject_segment(itinerary: Itinerary, segment_id: str, audit: AuditLogger, reason: str = "") -> Segment:
    segment = _find_segment(itinerary, segment_id)
    audit.log(
        "approval", "decision", f"Human rejected segment {segment_id}." + (f" {reason}" if reason else ""),
        data={"segment_id": segment_id, "reason": reason},
    )
    segment.status = "rejected"
    segment.note = reason or "Rejected by a human reviewer."
    return segment
