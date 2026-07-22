"""Real Claude backend. Not exercised by the evals or CLI demo by default
(no API key in this environment) but implements the exact same
`LLMClient.propose` interface as `MockLLMClient`, so flipping
`LLM_BACKEND=anthropic` in `.env` is the only change needed anywhere.

Two production cost/latency controls live here specifically:

- Prompt caching: the system prompt + tool schema (`render_static_context`)
  never changes between calls, so it's sent with `cache_control` set,
  letting Claude skip re-processing it on every one of the many propose_plan
  calls a fleet of concurrent disruptions would generate.
- Structured output via forced tool use: the model can only respond by
  calling `propose_itinerary_change`, so there's no free-text parsing and no
  retry-on-malformed-JSON loop.
"""
from __future__ import annotations

from app.config import settings
from app.llm.client import LLMClient, ProposalRequest, ProposalResponse
from app.llm.prompts import render_dynamic_context, render_static_context
from app.models import TokenEstimate
from app.tools.registry import TOOL_SCHEMA


class AnthropicLLMClient(LLMClient):
    def __init__(self, api_key: str | None = None, model: str | None = None):
        import anthropic  # imported lazily so the package is only required when this backend is used

        self._client = anthropic.AsyncAnthropic(api_key=api_key or settings.anthropic_api_key)
        self._model = model or settings.anthropic_model

    async def propose(self, request: ProposalRequest) -> ProposalResponse:
        static_context = render_static_context()
        dynamic_context = render_dynamic_context(request)

        response = await self._client.messages.create(
            model=self._model,
            max_tokens=1024,
            system=[
                {
                    "type": "text",
                    "text": static_context,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            tools=TOOL_SCHEMA,
            tool_choice={"type": "tool", "name": "propose_itinerary_change"},
            messages=[{"role": "user", "content": dynamic_context}],
        )

        tool_call = next(b for b in response.content if b.type == "tool_use")
        selections = tool_call.input.get("selections", {})
        selected_option_id = selections.get(request.segment_type) if selections else None

        usage = response.usage
        tokens = TokenEstimate(
            input_tokens=getattr(usage, "input_tokens", 0),
            output_tokens=getattr(usage, "output_tokens", 0),
            cached_input_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
            estimated=False,
        )

        return ProposalResponse(
            segment_type=request.segment_type,
            selected_option_id=selected_option_id,
            requires_approval=False,  # the deterministic policy gate re-derives this; never trust the model's claim
            citations=tool_call.input.get("citations", []),
            rationale=tool_call.input.get("rationale", ""),
            tokens=tokens,
            model=self._model,
        )
