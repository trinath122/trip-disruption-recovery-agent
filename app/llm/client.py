"""The one interface every LLM-invoking step in the orchestrator talks to.

Deliberately narrow and structured (not a generic chat-completion wrapper):
the orchestrator asks for a single decision -- "given these pre-filtered,
policy-screened candidates and this retrieved policy context, which one (if
any) should we book" -- and gets back a structured selection, never free
text to parse. That's a cost/reliability choice as much as an architectural
one: structured output means no brittle parsing, fewer retry-on-malformed-
output round trips, and a response shape small enough to bound tokens.

`MockLLMClient` (zero-cost, deterministic) and `AnthropicLLMClient` (real
Claude tool use + prompt caching) both implement this, so the orchestrator
code is identical either way.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional

from app.models import PolicyTier, RetrievedChunk, SegmentType, TokenEstimate


@dataclass
class BiddableOption:
    """A single candidate the proposing step may consider, already screened
    by the deterministic policy engine before it ever reaches this layer."""

    candidate: Any  # FlightCandidate | HotelCandidate | CarCandidate
    time_saved_hours: Optional[float] = None  # set only for flight time-saving-exception options


@dataclass
class ProposalRequest:
    step: str
    segment_type: SegmentType
    tier: PolicyTier
    biddable: list[BiddableOption]
    reference_only: list[BiddableOption]
    policy_chunks: list[RetrievedChunk]
    meeting_time: Optional[datetime] = None
    meeting_city: Optional[str] = None
    notes: str = ""


@dataclass
class ProposalResponse:
    segment_type: SegmentType
    selected_option_id: Optional[str]
    requires_approval: bool
    citations: list[str]
    rationale: str
    tokens: TokenEstimate
    model: str


class LLMClient(ABC):
    @abstractmethod
    async def propose(self, request: ProposalRequest) -> ProposalResponse: ...
