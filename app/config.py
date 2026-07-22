"""Runtime settings and the model-routing map that drives cost control.

Only one orchestration step ("propose_plan") ever calls an LLM at all -- impact
analysis, candidate filtering, citation-grounding checks and the final policy
gate are all deterministic code. That's a cost decision as much as a
correctness one: every step that *can* be made reliable without a model call
is, so LLM spend is reserved for the one step that genuinely requires
judgment (choosing among compliant options under a real-world constraint like
a meeting time).
"""
from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_backend: str = "mock"  # "mock" | "anthropic"
    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-sonnet-5"

    retrieval_top_k: int = 3
    max_tool_retries: int = 3
    tool_backoff_base_seconds: float = 0.05

    # step -> model tier. Only "propose_plan" is actually invoked today; the
    # map is kept extensible so a future step (e.g. a free-text traveler
    # request parser) can be routed to a cheap/fast model without touching
    # orchestrator code.
    model_routing: dict[str, str] = {
        "propose_plan": "reasoning",
    }


settings = Settings()
