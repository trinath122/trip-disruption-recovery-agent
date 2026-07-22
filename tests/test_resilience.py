import asyncio

from app.llm.client import BiddableOption, LLMClient, ProposalRequest, ProposalResponse
from app.models import TokenEstimate
from app.orchestrator.audit import AuditLogger
from app.orchestrator.resilience import propose_with_resilience


class _AlwaysFailsClient(LLMClient):
    async def propose(self, request: ProposalRequest) -> ProposalResponse:
        raise ConnectionError("provider unreachable")


class _FailsOnceThenSucceedsClient(LLMClient):
    def __init__(self):
        self.calls = 0

    async def propose(self, request: ProposalRequest) -> ProposalResponse:
        self.calls += 1
        if self.calls == 1:
            raise ConnectionError("blip")
        return ProposalResponse(
            segment_type="flight", selected_option_id="FL-1", requires_approval=False, citations=[],
            rationale="ok", tokens=TokenEstimate(input_tokens=1, output_tokens=1), model="test",
        )


def _request():
    return ProposalRequest(
        step="propose_plan", segment_type="flight", tier="standard", biddable=[], reference_only=[], policy_chunks=[],
    )


def test_escalates_after_exhausting_retries_instead_of_crashing():
    async def run():
        audit = AuditLogger("trip-x")
        response = await propose_with_resilience(_AlwaysFailsClient(), _request(), audit, "propose")
        return response, audit

    response, audit = asyncio.run(run())
    assert response.selected_option_id is None
    assert response.requires_approval is True
    assert any(e.type == "llm_failure" for e in audit.events)


def test_recovers_if_a_later_attempt_succeeds():
    async def run():
        audit = AuditLogger("trip-x")
        response = await propose_with_resilience(_FailsOnceThenSucceedsClient(), _request(), audit, "propose")
        return response, audit

    response, audit = asyncio.run(run())
    assert response.selected_option_id == "FL-1"
    assert response.requires_approval is False
    assert sum(1 for e in audit.events if e.type == "llm_retry") == 1
