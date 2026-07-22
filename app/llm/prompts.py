"""Prompt rendering for the propose_plan step. Split into a static part
(system instructions + tool schema, safe to cache_control) and a dynamic
part (this specific disruption's candidates + retrieved policy chunks), so
AnthropicLLMClient can mark the static portion as cacheable -- see
anthropic_client.py.
"""
from __future__ import annotations

from app.llm.client import ProposalRequest
from app.tools.registry import TOOL_SCHEMA

SYSTEM_PROMPT = """You are the rebooking-decision component of a trip-disruption recovery agent.

You will be given a list of PRE-SCREENED candidate options for one itinerary
segment. Every option in "biddable" has already passed policy compliance --
you may select any of them freely. Options in "reference_only" have NOT
passed policy compliance (over a cost/fare/nightly cap) and exist only so
you can propose the best available fallback for human approval; you must
never mark a reference_only selection as auto-approved.

You will also be given retrieved policy document excerpts, each with a
citation id like PD-3. If your rationale relies on a specific policy
provision (e.g. the time-saving fare exception), you must cite its id
verbatim. Do not invent citation ids -- only cite ids that were actually
provided to you.

Respond only by calling the propose_itinerary_change tool.
"""


def render_static_context() -> str:
    """The cacheable portion: system instructions + tool schema. Identical
    across every propose_plan call regardless of which trip or disruption
    triggered it, so it's the right thing to mark with cache_control."""
    return SYSTEM_PROMPT + "\n\nAvailable tools:\n" + str(TOOL_SCHEMA)


def render_dynamic_context(request: ProposalRequest) -> str:
    """The per-call portion: this segment's specific candidates and
    retrieved policy chunks. Never cached, since it's different every time."""
    lines = [
        f"Segment type: {request.segment_type}",
        f"Traveler tier: {request.tier}",
    ]
    if request.meeting_time:
        lines.append(f"Meeting time: {request.meeting_time.isoformat()} in {request.meeting_city}")
    if request.notes:
        lines.append(f"Notes: {request.notes}")

    lines.append("\nBiddable (policy-compliant) candidates:")
    for opt in request.biddable:
        extra = f" (saves {opt.time_saved_hours:.1f}h vs best compliant option)" if opt.time_saved_hours else ""
        lines.append(f"  - {opt.candidate.option_id}: {opt.candidate!r}{extra}")

    lines.append("\nReference-only (non-compliant, human-approval-required) candidates:")
    for opt in request.reference_only:
        lines.append(f"  - {opt.candidate.option_id}: {opt.candidate!r}")

    lines.append("\nRetrieved policy context:")
    for chunk in request.policy_chunks:
        lines.append(f"  [{chunk.chunk_id}] {chunk.title}: {chunk.text}")

    return "\n".join(lines)
