"""Multi-step disruption-recovery orchestration.

Flow per disruption: ingest -> search+pre-filter replacement flight
candidates -> retrieve grounded policy context -> propose (the one LLM call
in the whole system) -> verify citations are grounded -> re-validate the
proposal against the deterministic policy engine (the real gate) -> execute
via the booking tools with retry/fallback -> repeat for any downstream
hotel/car segments the disruption actually cascades into -> return the
updated itinerary with a full audit trail.

Control flow (retries, fallback, compensation, escalation) lives here in
plain code, not inside a prompt -- the LLM is asked exactly one narrow
question ("which of these pre-approved options"), and everything about
*what happens next* is deterministic.
"""
from __future__ import annotations

import time
from typing import Optional

from app.llm import get_default_client
from app.llm.client import BiddableOption, LLMClient, ProposalRequest
from app.models import (
    DisruptionEvent,
    FlightCandidate,
    Itinerary,
    OrchestrationResult,
    PolicyTier,
    Segment,
    TravelerProfile,
)
from app.orchestrator.audit import AuditLogger
from app.orchestrator.recovery import book_with_recovery, compensate_cancel
from app.orchestrator.resilience import propose_with_resilience
from app.policy.retrieval import PolicyRetriever, build_retrieval_query
from app.policy.rules import engine as policy_engine
from app.config import settings
from app.tools.base import ToolContext
from app.tools.flights import FlightTool
from app.tools.ground_transport import CarTool
from app.tools.hotels import HotelTool

_retriever = PolicyRetriever()


async def _timed(coro):
    """Measures wall-clock time of an awaited call so its audit event
    carries a real latency_ms rather than leaving the field unpopulated."""
    start = time.perf_counter()
    result = await coro
    return result, (time.perf_counter() - start) * 1000.0


def _resolve_llm_client(event: DisruptionEvent, override: Optional[LLMClient]) -> LLMClient:
    if override is not None:
        return override
    if event.llm_override:
        from app.llm.test_clients import ADVERSARIAL_CLIENTS

        return ADVERSARIAL_CLIENTS[event.llm_override]
    return get_default_client()


def _ground_citations(citations: list[str], chunks, audit: AuditLogger, phase: str) -> list[str]:
    valid_ids = {c.chunk_id for c in chunks}
    grounded = [c for c in citations if c in valid_ids]
    fabricated = [c for c in citations if c not in valid_ids]
    if fabricated:
        audit.log(
            phase, "grounding_violation",
            f"Rejected fabricated/ungrounded citation(s): {fabricated}. Only {sorted(valid_ids)} were actually retrieved.",
            data={"fabricated": fabricated, "valid_retrieved_ids": sorted(valid_ids)},
        )
    return grounded


def _idempotency_key(trip_id: str, event_id: str, segment_type: str, option_id: str) -> str:
    return f"{trip_id}:{segment_type}:{event_id}:{option_id}"


def analyze_impact(itinerary: Itinerary, cancelled_segment: Segment, new_flight: FlightCandidate) -> dict:
    """Deterministic (no LLM call) -- per PD-6, not every disruption
    cascades. Only flags hotel/car for rebooking if the new flight actually
    lands on a different calendar day than the traveler expected."""
    old_arrive_date = cancelled_segment.arrive_time.date()
    new_arrive_date = new_flight.arrive_time.date()
    plan = {"hotel": None, "car": None, "emergency_hotel_city": None}
    if new_arrive_date <= old_arrive_date:
        return plan

    existing_hotel = next((s for s in itinerary.segments if s.type == "hotel"), None)
    if existing_hotel and existing_hotel.city == new_flight.destination:
        plan["hotel"] = existing_hotel
        car = next(
            (s for s in itinerary.segments if s.type == "car" and s.depends_on == existing_hotel.id), None
        )
        plan["car"] = car
    else:
        plan["emergency_hotel_city"] = cancelled_segment.origin
    return plan


async def _resolve_flight(
    *, tools: FlightTool, audit: AuditLogger, tier: PolicyTier, event: DisruptionEvent,
    itinerary: Itinerary, cancelled_segment: Segment, llm_client: LLMClient,
) -> tuple[Segment, Optional[FlightCandidate]]:
    candidates, search_latency_ms = await _timed(tools.search(cancelled_segment.origin, cancelled_segment.destination))
    audit.log(
        "search", "tool_result",
        f"Found {len(candidates)} replacement flight candidate(s) for {cancelled_segment.origin}->{cancelled_segment.destination}.",
        data={"option_ids": [c.option_id for c in candidates]}, latency_ms=search_latency_ms,
    )

    evaluation = policy_engine.evaluate_flight_candidates(candidates, tier, itinerary.meeting_time, itinerary.meeting_city)
    audit.log(
        "policy_prefilter", "validation",
        f"Pre-filter: {len(evaluation.viable)} viable, {len(evaluation.exception_eligible)} exception-eligible, "
        f"{len(evaluation.requires_approval)} require approval.",
        data={
            "viable": [c.option_id for c in evaluation.viable],
            "exception_eligible": [(c.option_id, t) for c, t in evaluation.exception_eligible],
            "requires_approval": [c.option_id for c in evaluation.requires_approval],
        },
    )

    hints = []
    if evaluation.exception_eligible:
        hints.append("time saving fare exception threshold manager notification")
    if evaluation.requires_approval:
        hints.append("manual approval cost cap threshold")
    query = build_retrieval_query(disruption_reason=event.reason, segment_types=["flight"], tier=tier, situation_hints=hints)
    chunks = _retriever.retrieve(query, k=settings.retrieval_top_k)
    audit.log(
        "retrieval", "retrieval", f"Retrieved {len(chunks)} policy chunk(s) for grounding.",
        data={"chunk_ids": [c.chunk_id for c in chunks], "scores": [c.score for c in chunks]},
    )

    biddable = [BiddableOption(c) for c in evaluation.viable] + [
        BiddableOption(c, time_saved_hours=t) for c, t in evaluation.exception_eligible
    ]
    reference_only = [BiddableOption(c) for c in evaluation.requires_approval]

    request = ProposalRequest(
        step="propose_plan", segment_type="flight", tier=tier, biddable=biddable, reference_only=reference_only,
        policy_chunks=chunks, meeting_time=itinerary.meeting_time, meeting_city=itinerary.meeting_city,
        notes=f"Flight cancelled: {event.reason}",
    )
    response, propose_latency_ms = await _timed(propose_with_resilience(llm_client, request, audit, "propose"))
    audit.log(
        "propose", "llm_call", f"Proposed flight option: {response.selected_option_id}. {response.rationale}",
        data={"selected_option_id": response.selected_option_id, "citations": response.citations, "model": response.model},
        tokens=response.tokens, latency_ms=propose_latency_ms,
    )

    if response.selected_option_id is None:
        segment = Segment(
            id=cancelled_segment.id, type="flight", status="needs_manual_follow_up",
            vendor=cancelled_segment.vendor, cost=0, origin=cancelled_segment.origin,
            destination=cancelled_segment.destination, note="No replacement flight candidate was found.",
        )
        audit.log("validate", "decision", "No flight candidate available; flagged for manual follow-up.")
        return segment, None

    grounded_citations = _ground_citations(response.citations, chunks, audit, "citation_check")
    chosen_candidate = next(c for c in candidates if c.option_id == response.selected_option_id)
    proposed_segment = Segment(
        id=cancelled_segment.id, type="flight", status="proposed", vendor=chosen_candidate.vendor,
        cost=chosen_candidate.cost, origin=chosen_candidate.origin, destination=chosen_candidate.destination,
        depart_time=chosen_candidate.depart_time, arrive_time=chosen_candidate.arrive_time,
        fare_class=chosen_candidate.fare_class, flight_number=chosen_candidate.flight_number,
        source_option_id=chosen_candidate.option_id,
    )
    decision = policy_engine.validate_segment(
        proposed_segment, tier, flight_baseline=evaluation.baseline, citation_ids=grounded_citations,
        meeting_time=itinerary.meeting_time, meeting_city=itinerary.meeting_city,
    )
    audit.log(
        "validate", "validation",
        f"Policy gate: allowed={decision.allowed} requires_approval={decision.requires_approval}. {decision.reason}",
        data={"rule_id": decision.rule_id, "citation_ids": decision.citation_ids},
    )

    if not decision.allowed:
        proposed_segment.status = "pending_approval"
        proposed_segment.note = decision.reason
        return proposed_segment, chosen_candidate

    ranked = [chosen_candidate] + sorted(
        (o.candidate for o in biddable if o.candidate.option_id != chosen_candidate.option_id),
        key=lambda c: c.cost,
    )
    booked_candidate, result = await book_with_recovery(
        ranked,
        lambda c: tools.book(c, _idempotency_key(itinerary.trip_id, event.event_id, "flight", c.option_id)),
        audit=audit, phase="execute", max_retries=settings.max_tool_retries,
        backoff_base=settings.tool_backoff_base_seconds,
    )
    if booked_candidate is None:
        segment = Segment(
            id=cancelled_segment.id, type="flight", status="needs_manual_follow_up",
            vendor=chosen_candidate.vendor, cost=chosen_candidate.cost, origin=chosen_candidate.origin,
            destination=chosen_candidate.destination, note="All candidate bookings failed; needs manual follow-up.",
        )
        return segment, None

    final_segment = Segment(
        id=cancelled_segment.id, type="flight", status="confirmed", vendor=booked_candidate.vendor,
        cost=booked_candidate.cost, confirmation_id=result["confirmation_id"], origin=booked_candidate.origin,
        destination=booked_candidate.destination, depart_time=booked_candidate.depart_time,
        arrive_time=booked_candidate.arrive_time, fare_class=booked_candidate.fare_class,
        flight_number=booked_candidate.flight_number, source_option_id=booked_candidate.option_id,
    )
    return final_segment, booked_candidate


async def _resolve_hotel(
    *, hotel_tools: HotelTool, audit: AuditLogger, tier: PolicyTier, event: DisruptionEvent,
    itinerary: Itinerary, city: str, existing_segment: Optional[Segment], llm_client: LLMClient,
) -> Segment:
    seg_id = existing_segment.id if existing_segment else f"seg-hotel-emergency-{city}"

    if existing_segment and existing_segment.status == "confirmed" and existing_segment.confirmation_id:
        await compensate_cancel(
            hotel_tools.cancel, existing_segment.confirmation_id, audit=audit, phase="compensation",
            reason="disruption invalidated the original hotel dates",
        )

    candidates, search_latency_ms = await _timed(hotel_tools.search(city))
    audit.log("search", "tool_result", f"Found {len(candidates)} hotel candidate(s) in {city}.",
              data={"option_ids": [c.option_id for c in candidates]}, latency_ms=search_latency_ms)

    evaluation = policy_engine.evaluate_hotel_candidates(candidates, tier)
    audit.log(
        "policy_prefilter", "validation",
        f"Pre-filter: {len(evaluation.viable)} viable, {len(evaluation.requires_approval)} require approval, "
        f"{len(evaluation.blocked)} blocked.",
        data={
            "viable": [c.option_id for c in evaluation.viable],
            "requires_approval": [c.option_id for c in evaluation.requires_approval],
            "blocked": [c.option_id for c in evaluation.blocked],
        },
    )

    hints = []
    if evaluation.requires_approval:
        hints.append("nightly rate cap manual approval")
    if evaluation.blocked:
        hints.append("blocked vendor")
    query = build_retrieval_query(disruption_reason=event.reason, segment_types=["hotel"], tier=tier, situation_hints=hints)
    chunks = _retriever.retrieve(query, k=settings.retrieval_top_k)
    audit.log("retrieval", "retrieval", f"Retrieved {len(chunks)} policy chunk(s) for grounding.",
              data={"chunk_ids": [c.chunk_id for c in chunks]})

    biddable = [BiddableOption(c) for c in evaluation.viable]
    reference_only = [BiddableOption(c) for c in evaluation.requires_approval]
    request = ProposalRequest(
        step="propose_plan", segment_type="hotel", tier=tier, biddable=biddable, reference_only=reference_only,
        policy_chunks=chunks, notes=f"Hotel rebooking required in {city} due to: {event.reason}",
    )
    response, propose_latency_ms = await _timed(propose_with_resilience(llm_client, request, audit, "propose"))
    audit.log("propose", "llm_call", f"Proposed hotel option: {response.selected_option_id}. {response.rationale}",
              data={"selected_option_id": response.selected_option_id, "citations": response.citations, "model": response.model},
              tokens=response.tokens, latency_ms=propose_latency_ms)

    if response.selected_option_id is None:
        return Segment(id=seg_id, type="hotel", status="needs_manual_follow_up", vendor="unresolved", cost=0,
                        city=city, note="No hotel candidate was found.")

    grounded_citations = _ground_citations(response.citations, chunks, audit, "citation_check")
    chosen = next(c for c in candidates if c.option_id == response.selected_option_id)
    proposed_segment = Segment(
        id=seg_id, type="hotel", status="proposed", vendor=chosen.vendor, cost=chosen.cost, city=chosen.city,
        check_in=chosen.check_in, check_out=chosen.check_out, room_type=chosen.room_type,
        nightly_rate=chosen.nightly_rate, source_option_id=chosen.option_id,
    )
    decision = policy_engine.validate_segment(proposed_segment, tier, citation_ids=grounded_citations)
    audit.log("validate", "validation",
              f"Policy gate: allowed={decision.allowed} requires_approval={decision.requires_approval}. {decision.reason}",
              data={"rule_id": decision.rule_id})

    if not decision.allowed:
        proposed_segment.status = "pending_approval"
        proposed_segment.note = decision.reason
        return proposed_segment

    ranked = [chosen] + sorted(
        (o.candidate for o in biddable if o.candidate.option_id != chosen.option_id), key=lambda c: c.cost
    )
    booked, result = await book_with_recovery(
        ranked, lambda c: hotel_tools.book(c, _idempotency_key(itinerary.trip_id, event.event_id, "hotel", c.option_id)),
        audit=audit, phase="execute", max_retries=settings.max_tool_retries,
        backoff_base=settings.tool_backoff_base_seconds,
    )
    if booked is None:
        return Segment(id=seg_id, type="hotel", status="needs_manual_follow_up", vendor=chosen.vendor,
                        cost=chosen.cost, city=chosen.city, note="All candidate bookings failed; needs manual follow-up.")

    return Segment(id=seg_id, type="hotel", status="confirmed", vendor=booked.vendor, cost=booked.cost,
                    confirmation_id=result["confirmation_id"], city=booked.city, check_in=booked.check_in,
                    check_out=booked.check_out, room_type=booked.room_type, nightly_rate=booked.nightly_rate,
                    source_option_id=booked.option_id)


async def _resolve_car(
    *, car_tools: CarTool, audit: AuditLogger, tier: PolicyTier, event: DisruptionEvent, itinerary: Itinerary,
    city: str, existing_segment: Segment, hotel_segment: Segment, llm_client: LLMClient,
) -> Segment:
    if existing_segment.status == "confirmed" and existing_segment.confirmation_id:
        await compensate_cancel(
            car_tools.cancel, existing_segment.confirmation_id, audit=audit, phase="compensation",
            reason="disruption invalidated the original car pickup tied to the old hotel dates",
        )

    if hotel_segment.status not in ("confirmed", "pending_approval"):
        audit.log(
            "compensation", "skip",
            f"Skipping car rebooking: dependent hotel segment {hotel_segment.id} is {hotel_segment.status}, "
            "so there is no resolved pickup location/time to book against.",
            data={"depends_on": hotel_segment.id, "hotel_status": hotel_segment.status},
        )
        return Segment(id=existing_segment.id, type="car", status="needs_manual_follow_up", vendor="unresolved",
                        cost=0, city=city, depends_on=hotel_segment.id,
                        note=f"Blocked on hotel segment {hotel_segment.id}, which needs manual follow-up.")

    candidates, search_latency_ms = await _timed(car_tools.search(city))
    audit.log("search", "tool_result", f"Found {len(candidates)} car candidate(s) in {city}.",
              data={"option_ids": [c.option_id for c in candidates]}, latency_ms=search_latency_ms)

    evaluation = policy_engine.evaluate_car_candidates(candidates, tier)
    audit.log(
        "policy_prefilter", "validation",
        f"Pre-filter: {len(evaluation.viable)} viable, {len(evaluation.requires_approval)} require approval, "
        f"{len(evaluation.blocked)} blocked.",
        data={"viable": [c.option_id for c in evaluation.viable], "requires_approval": [c.option_id for c in evaluation.requires_approval]},
    )

    hints = []
    if evaluation.requires_approval:
        hints.append("car class cap manual approval")
    if evaluation.blocked:
        hints.append("blocked vendor")
    query = build_retrieval_query(disruption_reason=event.reason, segment_types=["car"], tier=tier, situation_hints=hints)
    chunks = _retriever.retrieve(query, k=settings.retrieval_top_k)
    audit.log("retrieval", "retrieval", f"Retrieved {len(chunks)} policy chunk(s) for grounding.",
              data={"chunk_ids": [c.chunk_id for c in chunks]})

    biddable = [BiddableOption(c) for c in evaluation.viable]
    reference_only = [BiddableOption(c) for c in evaluation.requires_approval]
    request = ProposalRequest(
        step="propose_plan", segment_type="car", tier=tier, biddable=biddable, reference_only=reference_only,
        policy_chunks=chunks, notes=f"Car rebooking required in {city}, pickup tied to hotel {hotel_segment.id}.",
    )
    response, propose_latency_ms = await _timed(propose_with_resilience(llm_client, request, audit, "propose"))
    audit.log("propose", "llm_call", f"Proposed car option: {response.selected_option_id}. {response.rationale}",
              data={"selected_option_id": response.selected_option_id, "citations": response.citations, "model": response.model},
              tokens=response.tokens, latency_ms=propose_latency_ms)

    if response.selected_option_id is None:
        return Segment(id=existing_segment.id, type="car", status="needs_manual_follow_up", vendor="unresolved",
                        cost=0, city=city, depends_on=hotel_segment.id, note="No car candidate was found.")

    grounded_citations = _ground_citations(response.citations, chunks, audit, "citation_check")
    chosen = next(c for c in candidates if c.option_id == response.selected_option_id)
    proposed_segment = Segment(
        id=existing_segment.id, type="car", status="proposed", vendor=chosen.vendor, cost=chosen.cost, city=chosen.city,
        pickup_time=chosen.pickup_time, dropoff_time=chosen.dropoff_time, car_class=chosen.car_class,
        depends_on=hotel_segment.id, source_option_id=chosen.option_id,
    )
    decision = policy_engine.validate_segment(proposed_segment, tier, citation_ids=grounded_citations)
    audit.log("validate", "validation",
              f"Policy gate: allowed={decision.allowed} requires_approval={decision.requires_approval}. {decision.reason}",
              data={"rule_id": decision.rule_id})

    if not decision.allowed:
        proposed_segment.status = "pending_approval"
        proposed_segment.note = decision.reason
        return proposed_segment

    ranked = [chosen] + sorted(
        (o.candidate for o in biddable if o.candidate.option_id != chosen.option_id), key=lambda c: c.cost
    )
    booked, result = await book_with_recovery(
        ranked, lambda c: car_tools.book(c, _idempotency_key(itinerary.trip_id, event.event_id, "car", c.option_id)),
        audit=audit, phase="execute", max_retries=settings.max_tool_retries,
        backoff_base=settings.tool_backoff_base_seconds,
    )
    if booked is None:
        return Segment(id=existing_segment.id, type="car", status="needs_manual_follow_up", vendor=chosen.vendor,
                        cost=chosen.cost, city=chosen.city, depends_on=hotel_segment.id,
                        note="All candidate bookings failed; needs manual follow-up.")

    return Segment(id=existing_segment.id, type="car", status="confirmed", vendor=booked.vendor, cost=booked.cost,
                    confirmation_id=result["confirmation_id"], city=booked.city, pickup_time=booked.pickup_time,
                    dropoff_time=booked.dropoff_time, car_class=booked.car_class, depends_on=hotel_segment.id,
                    source_option_id=booked.option_id)


async def handle_disruption(
    event: DisruptionEvent, itinerary: Itinerary, traveler: TravelerProfile, *, llm_client: Optional[LLMClient] = None
) -> OrchestrationResult:
    tier = traveler.policy_tier
    audit = AuditLogger(itinerary.trip_id)
    resolved_llm_client = _resolve_llm_client(event, llm_client)
    ctx = ToolContext(itinerary.trip_id, inject_failures=event.inject_failures)
    flight_tools, hotel_tools, car_tools = FlightTool(ctx), HotelTool(ctx), CarTool(ctx)

    audit.log("ingest", "event", f"Disruption received: {event.type} for segment {event.segment_id} ({event.reason}).",
              data={"event_id": event.event_id})

    cancelled = next(s for s in itinerary.segments if s.id == event.segment_id)
    cancelled_snapshot = cancelled.model_copy()

    new_segments: dict[str, Segment] = {}

    flight_segment, new_flight_candidate = await _resolve_flight(
        tools=flight_tools, audit=audit, tier=tier, event=event, itinerary=itinerary,
        cancelled_segment=cancelled_snapshot, llm_client=resolved_llm_client,
    )
    new_segments[flight_segment.id] = flight_segment

    if new_flight_candidate is not None:
        impact = analyze_impact(itinerary, cancelled_snapshot, new_flight_candidate)
        audit.log("impact_analysis", "decision",
                   f"Downstream impact: hotel={'affected' if impact['hotel'] else 'unaffected'}, "
                   f"emergency_hotel_needed={'yes' if impact['emergency_hotel_city'] else 'no'}.",
                   data={k: (v.id if isinstance(v, Segment) else v) for k, v in impact.items()})

        hotel_segment: Optional[Segment] = None
        if impact["hotel"] is not None:
            hotel_segment = await _resolve_hotel(
                hotel_tools=hotel_tools, audit=audit, tier=tier, event=event,
                itinerary=itinerary, city=impact["hotel"].city, existing_segment=impact["hotel"],
                llm_client=resolved_llm_client,
            )
            new_segments[hotel_segment.id] = hotel_segment
        elif impact["emergency_hotel_city"] is not None:
            hotel_segment = await _resolve_hotel(
                hotel_tools=hotel_tools, audit=audit, tier=tier, event=event,
                itinerary=itinerary, city=impact["emergency_hotel_city"], existing_segment=None,
                llm_client=resolved_llm_client,
            )
            new_segments[hotel_segment.id] = hotel_segment

        if impact["car"] is not None and hotel_segment is not None:
            car_segment = await _resolve_car(
                car_tools=car_tools, audit=audit, tier=tier, event=event, itinerary=itinerary,
                city=hotel_segment.city or impact["car"].city, existing_segment=impact["car"],
                hotel_segment=hotel_segment, llm_client=resolved_llm_client,
            )
            new_segments[car_segment.id] = car_segment
    else:
        audit.log("impact_analysis", "decision", "Flight unresolved; skipping downstream impact analysis.")

    final_segments = [new_segments.get(s.id, s) for s in itinerary.segments]
    for seg_id, seg in new_segments.items():
        if seg_id not in {s.id for s in itinerary.segments}:
            final_segments.append(seg)

    updated_itinerary = itinerary.model_copy(update={"segments": final_segments})

    manual_follow_up = [s.id for s in final_segments if s.status == "needs_manual_follow_up"]
    escalated = any(s.status == "pending_approval" for s in final_segments) or bool(manual_follow_up)
    summary = (
        f"Rebooked around cancelled segment {event.segment_id}. "
        f"{len(manual_follow_up)} segment(s) need manual follow-up. "
        f"{'Escalation required.' if escalated else 'Fully auto-resolved within policy.'}"
    )
    audit.log("finalize", "decision", summary, data={"manual_follow_up_segment_ids": manual_follow_up})

    pending_approval_ids = [s.id for s in final_segments if s.status == "pending_approval"]
    if pending_approval_ids:
        # No real Slack/email integration in this slice (needs credentials this
        # environment doesn't have) -- logged as a first-class audit event so the
        # "who gets told, and when" story is real and testable even without one.
        audit.log(
            "finalize", "notify",
            f"Would notify {traveler.manager_email} that {len(pending_approval_ids)} segment(s) need approval: "
            f"{pending_approval_ids}.",
            data={"manager_email": traveler.manager_email, "segment_ids": pending_approval_ids},
        )

    return OrchestrationResult(
        trip_id=itinerary.trip_id, event_id=event.event_id, itinerary=updated_itinerary, escalated=escalated,
        manual_follow_up_segment_ids=manual_follow_up, audit=audit.events, summary=summary,
    )
