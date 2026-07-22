"""Deterministic, zero-cost, zero-key stand-in for a real LLM call. It's
rule-based on purpose: the point of the mock is to exercise the exact same
orchestrator code path (including the citation-grounding and policy-gate
checks) without needing an API key, so `python evals/run_evals.py` and the
CLI demo both work out of the box.

It never invents an out-of-policy pick on its own -- for that, see
`evals/adversarial_client.py`, a second test-only implementation of this
same interface used specifically to prove the deterministic gate catches a
bad proposal regardless of what the "model" claims.
"""
from __future__ import annotations

from app.llm.client import LLMClient, ProposalRequest, ProposalResponse
from app.llm.prompts import render_dynamic_context, render_static_context
from app.models import TokenEstimate


def _estimate_tokens(request: ProposalRequest, rationale: str) -> TokenEstimate:
    static_chars = len(render_static_context())
    dynamic_chars = len(render_dynamic_context(request))
    return TokenEstimate(
        input_tokens=dynamic_chars // 4,
        cached_input_tokens=static_chars // 4,
        output_tokens=max(len(rationale) // 4, 8),
        estimated=True,
    )


class MockLLMClient(LLMClient):
    async def propose(self, request: ProposalRequest) -> ProposalResponse:
        plain = [o for o in request.biddable if o.time_saved_hours is None]
        exception = [o for o in request.biddable if o.time_saved_hours is not None]

        if plain:
            chosen = min(plain, key=lambda o: o.candidate.cost)
            rationale = (
                f"Selected {chosen.candidate.option_id}: cheapest fully policy-compliant option "
                f"that satisfies the trip's constraints."
            )
            return ProposalResponse(
                segment_type=request.segment_type,
                selected_option_id=chosen.candidate.option_id,
                requires_approval=False,
                citations=[],
                rationale=rationale,
                tokens=_estimate_tokens(request, rationale),
                model="mock-rule-based",
            )

        if exception:
            chosen = max(exception, key=lambda o: o.time_saved_hours)
            rationale = (
                f"Selected {chosen.candidate.option_id}: exceeds the tier fare cap but saves "
                f"{chosen.time_saved_hours:.1f}h versus the best compliant option, invoking the "
                f"time-saving exception (manager notified)."
            )
            return ProposalResponse(
                segment_type=request.segment_type,
                selected_option_id=chosen.candidate.option_id,
                requires_approval=False,
                citations=["PD-3"],
                rationale=rationale,
                tokens=_estimate_tokens(request, rationale),
                model="mock-rule-based",
            )

        if request.reference_only:
            chosen = min(request.reference_only, key=lambda o: o.candidate.cost)
            rationale = (
                f"No policy-compliant candidate is available. Proposing the best available option "
                f"{chosen.candidate.option_id} for manual approval rather than leaving the segment unresolved."
            )
            return ProposalResponse(
                segment_type=request.segment_type,
                selected_option_id=chosen.candidate.option_id,
                requires_approval=True,
                citations=["PD-4"],
                rationale=rationale,
                tokens=_estimate_tokens(request, rationale),
                model="mock-rule-based",
            )

        rationale = "No candidates were found for this segment."
        return ProposalResponse(
            segment_type=request.segment_type,
            selected_option_id=None,
            requires_approval=True,
            citations=[],
            rationale=rationale,
            tokens=_estimate_tokens(request, rationale),
            model="mock-rule-based",
        )
