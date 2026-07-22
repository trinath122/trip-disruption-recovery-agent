"""Core data models shared across the orchestrator, policy engine, tools and API layer."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

PolicyTier = Literal["standard", "senior", "executive"]
SegmentType = Literal["flight", "hotel", "car"]
SegmentStatus = Literal[
    "confirmed",
    "cancelled",
    "proposed",
    "pending_approval",
    "needs_manual_follow_up",
    "rejected",
]


class TravelerProfile(BaseModel):
    id: str
    name: str
    policy_tier: PolicyTier
    home_airport: str
    manager_email: str


class Segment(BaseModel):
    """A single leg of an itinerary: one flight, one hotel stay, or one car rental."""

    id: str
    type: SegmentType
    status: SegmentStatus
    vendor: str
    cost: float
    currency: str = "USD"
    confirmation_id: Optional[str] = None
    source_option_id: Optional[str] = Field(
        default=None, description="option_id of the market candidate this segment was booked/proposed from, for traceability."
    )
    depends_on: Optional[str] = Field(
        default=None,
        description="id of another segment this one only makes sense in the context of "
        "(e.g. a car rental tied to a specific hotel drop-off).",
    )

    # Flight fields
    origin: Optional[str] = None
    destination: Optional[str] = None
    depart_time: Optional[datetime] = None
    arrive_time: Optional[datetime] = None
    fare_class: Optional[str] = None
    flight_number: Optional[str] = None

    # Hotel fields
    city: Optional[str] = None
    check_in: Optional[datetime] = None
    check_out: Optional[datetime] = None
    room_type: Optional[str] = None
    nightly_rate: Optional[float] = None

    # Car fields
    pickup_time: Optional[datetime] = None
    dropoff_time: Optional[datetime] = None
    car_class: Optional[str] = None

    note: Optional[str] = None


class Itinerary(BaseModel):
    trip_id: str
    traveler_id: str
    purpose: str
    meeting_time: Optional[datetime] = None
    meeting_city: Optional[str] = None
    segments: list[Segment]


class DisruptionEvent(BaseModel):
    event_id: str
    trip_id: str
    type: Literal["flight_cancelled"] = "flight_cancelled"
    segment_id: str
    reason: str
    timestamp: datetime
    inject_failures: dict[str, str] = Field(
        default_factory=dict,
        description="Optional demo/eval hook to script mocked tool failures. Keys are "
        "'op_name' (applies to every candidate) or 'op_name:option_id' (scoped to one "
        "candidate, e.g. so a fallback candidate can still succeed). Values are "
        "'transient:N' or 'permanent'.",
    )
    llm_override: Optional[str] = Field(
        default=None,
        description="Optional eval hook to swap in a test-only LLM client "
        "(e.g. 'adversarial_out_of_policy') to prove the policy gate catches bad proposals.",
    )


class FlightCandidate(BaseModel):
    option_id: str
    vendor: str
    fare_class: str
    cost: float
    origin: str
    destination: str
    depart_time: datetime
    arrive_time: datetime
    flight_number: str


class HotelCandidate(BaseModel):
    option_id: str
    vendor: str
    city: str
    nightly_rate: float
    nights: int
    cost: float
    room_type: str
    check_in: datetime
    check_out: datetime


class CarCandidate(BaseModel):
    option_id: str
    vendor: str
    city: str
    car_class: str
    cost: float
    pickup_time: datetime
    dropoff_time: datetime


class PolicyDecision(BaseModel):
    allowed: bool
    requires_approval: bool = False
    rule_id: Optional[str] = None
    citation_ids: list[str] = Field(default_factory=list)
    reason: str


class RetrievedChunk(BaseModel):
    chunk_id: str
    title: str
    text: str
    score: float


class TokenEstimate(BaseModel):
    input_tokens: int
    output_tokens: int
    estimated: bool = True
    cached_input_tokens: int = 0


class AuditEvent(BaseModel):
    seq: int
    trip_id: str
    phase: str
    type: str
    summary: str
    data: dict[str, Any] = Field(default_factory=dict)
    latency_ms: Optional[float] = None
    tokens: Optional[TokenEstimate] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class OrchestrationResult(BaseModel):
    trip_id: str
    event_id: str
    itinerary: Itinerary
    escalated: bool
    manual_follow_up_segment_ids: list[str] = Field(default_factory=list)
    audit: list[AuditEvent]
    summary: str
