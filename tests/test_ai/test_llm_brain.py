"""Tests for llm_brain module."""

from unittest.mock import MagicMock, patch

import pytest

from reachy_mini_ai.llm_brain import LLMBrain


@pytest.fixture
def brain(config):
    return LLMBrain(config)


def test_register_tool(brain):
    handler = MagicMock(return_value="result")
    brain.register_tool(
        name="test_tool",
        description="A test tool",
        parameters={"type": "object", "properties": {}},
        handler=handler,
    )
    assert "test_tool" in brain._tools
    assert brain._tools["test_tool"] is handler
    assert len(brain._tool_schemas) == 1
    assert brain._tool_schemas[0]["function"]["name"] == "test_tool"


def test_clear_history(brain):
    brain._conversation_history = [1, 2, 3]
    brain.clear_history()
    assert len(brain._conversation_history) == 0


def test_trim_history(brain):
    brain._conversation_history = list(range(30))
    brain.trim_history(max_turns=10)
    assert len(brain._conversation_history) == 10
    assert brain._conversation_history[0] == 20  # Last 10 elements


def test_tool_lookup(brain):
    handler1 = lambda: "r1"
    handler2 = lambda: "r2"
    brain._tools["tool_a"] = handler1
    brain._tools["tool_b"] = handler2
    assert brain._tools.get("tool_a") is handler1
    assert brain._tools.get("tool_b") is handler2
    assert brain._tools.get("nonexistent") is None


def test_tool_schema_format(brain):
    brain.register_tool(
        name="my_func",
        description="Does something",
        parameters={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
        handler=lambda query: query,
    )
    schema = brain._tool_schemas[0]
    assert schema["type"] == "function"
    assert schema["function"]["name"] == "my_func"
    assert schema["function"]["description"] == "Does something"
    assert "query" in schema["function"]["parameters"]["properties"]
