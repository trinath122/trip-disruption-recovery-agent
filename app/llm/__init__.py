from app.config import settings
from app.llm.client import LLMClient
from app.llm.mock_client import MockLLMClient

_default_client: LLMClient | None = None


def get_default_client() -> LLMClient:
    global _default_client
    if _default_client is not None:
        return _default_client
    if settings.llm_backend == "anthropic":
        from app.llm.anthropic_client import AnthropicLLMClient

        _default_client = AnthropicLLMClient()
    else:
        _default_client = MockLLMClient()
    return _default_client
