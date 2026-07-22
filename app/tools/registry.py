"""Tool schema shared between the real Claude tool-use client and the mock
client's synthetic token-cost estimate, so both are reasoning about the same
"prompt shape" even though the mock never actually sends it anywhere."""

TOOL_SCHEMA = [
    {
        "name": "search_flights",
        "description": "Search replacement flights for a cancelled segment.",
        "input_schema": {
            "type": "object",
            "properties": {
                "origin": {"type": "string"},
                "destination": {"type": "string"},
            },
            "required": ["origin", "destination"],
        },
    },
    {
        "name": "search_hotels",
        "description": "Search hotel availability in a city.",
        "input_schema": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
    {
        "name": "search_ground_transport",
        "description": "Search ground transport availability in a city.",
        "input_schema": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
    {
        "name": "propose_itinerary_change",
        "description": "Propose which pre-filtered candidate(s) to book, with a rationale and any "
        "policy citations used to justify an exception.",
        "input_schema": {
            "type": "object",
            "properties": {
                "selections": {
                    "type": "object",
                    "description": "segment_type -> option_id of the chosen candidate",
                },
                "citations": {"type": "array", "items": {"type": "string"}},
                "rationale": {"type": "string"},
            },
            "required": ["selections", "rationale"],
        },
    },
]


def to_openai_tool_schema(tool_schema: list[dict] = TOOL_SCHEMA) -> list[dict]:
    """Converts the Anthropic-shaped tool schema above into OpenAI-style
    function-calling format ({"type": "function", "function": {...}}), used
    by any client speaking the OpenAI-compatible tool-calling convention
    (Groq, OpenRouter, etc.). Keeps one schema as the source of truth
    instead of hand-duplicating it per provider."""
    return [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["input_schema"],
            },
        }
        for tool in tool_schema
    ]
