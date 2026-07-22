"""Resilience around the LLM call itself.

This is a different failure mode from the mocked tool failures in
recovery.py: those simulate a flaky *booking* provider, and the mitigation
is retry/fallback to another candidate. An LLM call failing (network error,
timeout, rate limit, malformed response) has no other candidate to fall
back to -- it's the one call in the whole system with no policy-approved
substitute. The only safe response is "stop guessing, escalate to a human"
-- exactly the same `requires_approval=True` path used when no compliant
candidate exists, so the rest of the orchestrator doesn't need a separate
code path for it.
"""
from __future__ import annotations

import asyncio

from app.config import settings
from app.llm.client import LLMClient, ProposalRequest, ProposalResponse
from app.models import TokenEstimate
from app.orchestrator.audit import AuditLogger


async def propose_with_resilience(
    llm_client: LLMClient, request: ProposalRequest, audit: AuditLogger, phase: str
) -> ProposalResponse:
    last_error: Exception | None = None
    for attempt in range(1, settings.llm_max_retries + 2):  # +1 initial attempt, +1 for range inclusivity
        try:
            return await asyncio.wait_for(llm_client.propose(request), timeout=settings.llm_timeout_seconds)
        except asyncio.TimeoutError as e:
            last_error = e
            audit.log(
                phase, "llm_retry",
                f"LLM call timed out after {settings.llm_timeout_seconds}s (attempt {attempt}).",
                data={"attempt": attempt},
            )
        except Exception as e:  # noqa: BLE001 - the LLM provider is an external boundary; any failure must degrade safely
            last_error = e
            audit.log(
                phase, "llm_retry",
                f"LLM call failed (attempt {attempt}): {type(e).__name__}: {e}",
                data={"attempt": attempt, "error_type": type(e).__name__},
            )

    audit.log(
        phase, "llm_failure",
        f"LLM call failed after {settings.llm_max_retries + 1} attempt(s); escalating rather than guessing. "
        f"Last error: {last_error}",
        data={"error_type": type(last_error).__name__ if last_error else None},
    )
    return ProposalResponse(
        segment_type=request.segment_type,
        selected_option_id=None,
        requires_approval=True,
        citations=[],
        rationale=f"LLM call failed after {settings.llm_max_retries + 1} attempt(s); escalated for manual review.",
        tokens=TokenEstimate(input_tokens=0, output_tokens=0, estimated=True),
        model="unavailable",
    )
