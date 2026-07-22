"""Groq backend: a second real LLM client, alongside AnthropicLLMClient,
implementing the exact same `LLMClient.propose` interface. Free tier,
OpenAI-compatible tool-calling API, and fast inference -- a good fit for
this system's one latency-sensitive LLM call.

Groq doesn't offer Anthropic-style prompt caching, so the cost/latency
story here is "free tier + low per-call latency" rather than caching --
noted in the README rather than silently pretended away.
"""
from __future__ import annotations

import json

from app.config import settings
from app.llm.client import LLMClient, ProposalRequest, ProposalResponse
from app.llm.prompts import render_dynamic_context, render_static_context
from app.models import TokenEstimate
from app.tools.registry import TOOL_SCHEMA, to_openai_tool_schema


class GroqLLMClient(LLMClient):
    def __init__(self, api_key: str | None = None, model: str | None = None):
        import groq  # imported lazily so the package is only required when this backend is used

        self._client = groq.AsyncGroq(api_key=api_key or settings.groq_api_key)
        self._model = model or settings.groq_model
        self._tools = to_openai_tool_schema(TOOL_SCHEMA)

    async def propose(self, request: ProposalRequest) -> ProposalResponse:
        static_context = render_static_context()
        dynamic_context = render_dynamic_context(request)

        response = await self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": static_context},
                {"role": "user", "content": dynamic_context},
            ],
            tools=self._tools,
            tool_choice={"type": "function", "function": {"name": "propose_itinerary_change"}},
        )

        message = response.choices[0].message
        if not message.tool_calls:
            # The model ignored the forced tool choice -- treat as "nothing usable came back"
            # rather than guessing at free text; the resilience wrapper's caller-side retry
            # doesn't cover this case since it's a successful call with an unusable shape.
            return ProposalResponse(
                segment_type=request.segment_type, selected_option_id=None, requires_approval=True,
                citations=[], rationale="Model did not return a tool call.",
                tokens=TokenEstimate(input_tokens=0, output_tokens=0, estimated=True), model=self._model,
            )

        args = json.loads(message.tool_calls[0].function.arguments)
        selections = args.get("selections", {}) or {}
        selected_option_id = selections.get(request.segment_type)

        usage = response.usage
        tokens = TokenEstimate(
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            cached_input_tokens=0,  # Groq has no prompt-caching equivalent to report here
            estimated=False,
        )

        return ProposalResponse(
            segment_type=request.segment_type,
            selected_option_id=selected_option_id,
            requires_approval=False,  # the deterministic policy gate re-derives this; never trust the model's claim
            citations=args.get("citations", []),
            rationale=args.get("rationale", ""),
            tokens=tokens,
            model=self._model,
        )
