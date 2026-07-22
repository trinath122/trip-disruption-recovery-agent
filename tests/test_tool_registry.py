from app.tools.registry import TOOL_SCHEMA, to_openai_tool_schema


def test_openai_conversion_preserves_every_tool_name_and_schema():
    converted = to_openai_tool_schema()
    assert len(converted) == len(TOOL_SCHEMA)
    for original, openai_shaped in zip(TOOL_SCHEMA, converted):
        assert openai_shaped["type"] == "function"
        assert openai_shaped["function"]["name"] == original["name"]
        assert openai_shaped["function"]["description"] == original["description"]
        assert openai_shaped["function"]["parameters"] == original["input_schema"]
