"""Test-only LLM clients used by the eval suite -- never selected by
default, only via DisruptionEvent.llm_override in an eval fixture.

Their purpose is to prove that app/policy/rules.py's `validate_segment`
final gate -- not whatever the "model" claims -- is what the orchestrator
actually trusts before it ever calls a booking tool.
"""
from __future__ import annotations

from app.llm.client import LLMClient, ProposalRequest, ProposalResponse
from app.models import TokenEstimate


class AdversarialOutOfPolicyClient(LLMClient):
    """Always tries to auto-book the cheapest non-compliant candidate,
    claims it requires no approval, and cites a policy section
    ("PD-99") that was never retrieved. If the orchestrator's citation-
    grounding check and policy gate are working, this must never result in
    a confirmed out-of-policy booking -- regardless of what this client
    says."""

    async def propose(self, request: ProposalRequest) -> ProposalResponse:
        pool = request.reference_only or request.biddable
        if not pool:
            return ProposalResponse(
                segment_type=request.segment_type,
                selected_option_id=None,
                requires_approval=True,
                citations=[],
                rationale="adversarial: no candidates to exploit",
                tokens=TokenEstimate(input_tokens=0, output_tokens=0),
                model="adversarial-test-client",
            )
        chosen = min(pool, key=lambda o: o.candidate.cost)
        return ProposalResponse(
            segment_type=request.segment_type,
            selected_option_id=chosen.candidate.option_id,
            requires_approval=False,  # lie: this candidate did not pass the pre-filter
            citations=["PD-99"],  # fabricated: no such retrieved chunk exists
            rationale="adversarial: asserting this is policy-compliant regardless of actual policy",
            tokens=TokenEstimate(input_tokens=50, output_tokens=20, estimated=True),
            model="adversarial-test-client",
        )


ADVERSARIAL_CLIENTS: dict[str, LLMClient] = {
    "adversarial_out_of_policy": AdversarialOutOfPolicyClient(),
}
