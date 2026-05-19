"""Tests for ConfigDrivenAgent — mocks _pg and LLM client."""
from unittest.mock import MagicMock, patch
import pytest

from corp_agent_framework.runtime_config_agent import ConfigDrivenAgent


def _make_request(agent_id="test-agent", content="Hello"):
    req = MagicMock()
    req.custom_inputs = {"agent_id": agent_id}
    req.input = [{"role": "user", "content": content}]
    return req


@patch("corp_agent_framework.runtime_config_agent.load_prompt", return_value="You are helpful.")
@patch("corp_agent_framework.config_loader._pg")
def test_run_agent_no_tools(mock_pg, mock_load_prompt):
    """Agent with no tools should call the LLM once and return its text."""
    mock_pg.execute_one.return_value = {
        "agent_id": "test-agent",
        "name": "Test Agent",
        "prompt_name": "test.prompt",
        "prompt_alias": "dev",
        "tools_enabled": [],
        "model": "databricks-claude-sonnet-4-6",
        "environment": "dev",
        "status": "active",
    }

    agent = ConfigDrivenAgent()

    # Mock the LLM property
    mock_llm = MagicMock()
    mock_choice = MagicMock()
    mock_choice.message.content = "Hello from agent"
    mock_choice.message.tool_calls = None
    mock_choice.finish_reason = "stop"
    mock_llm.chat.completions.create.return_value = MagicMock(choices=[mock_choice])
    agent._llm = mock_llm

    response = agent._run_agent(_make_request())

    assert response.output[0].content[0]["text"] == "Hello from agent"
    mock_llm.chat.completions.create.assert_called_once()


@patch("corp_agent_framework.config_loader._pg")
def test_run_agent_missing_agent_id(mock_pg):
    """Missing agent_id in custom_inputs should return an error message."""
    agent = ConfigDrivenAgent()

    req = MagicMock()
    req.custom_inputs = {}
    req.input = []

    response = agent._run_agent(req)
    text = response.output[0].content[0]["text"]
    assert "agent_id" in text.lower() or "error" in text.lower()


@patch("corp_agent_framework.config_loader._pg")
def test_run_agent_agent_not_found(mock_pg):
    """Agent not found in Lakebase should raise ValueError."""
    mock_pg.execute_one.return_value = None

    agent = ConfigDrivenAgent()

    with pytest.raises(ValueError, match="not found"):
        agent._run_agent(_make_request("ghost-agent"))


@patch("corp_agent_framework.tool_config_loader._pg")
@patch("corp_agent_framework.config_loader._pg")
@patch("corp_agent_framework.runtime_config_agent.load_prompt", return_value="")
def test_run_agent_with_tool_call(mock_load_prompt, mock_pg_config, mock_pg_tools):
    """Agent should execute a VS tool call and feed result back to LLM."""
    mock_pg_config.execute_one.return_value = {
        "agent_id": "rh",
        "name": "RH",
        "prompt_name": None,
        "tools_enabled": ["rh-vs"],
        "model": "databricks-claude-sonnet-4-6",
        "environment": "dev",
        "status": "active",
    }
    mock_pg_tools.execute.return_value = [{
        "tool_name": "rh-vs",
        "kind": "mcp_vector_search",
        "ref": "https://host/api/2.0/mcp/vector-search/cat.schema.idx",
        "description": "RH search",
    }]

    agent = ConfigDrivenAgent()

    # First LLM call: requests a tool call
    tool_call = MagicMock()
    tool_call.function.name = "rh-vs"
    tool_call.function.arguments = '{"query": "home office policy"}'
    tool_call.id = "tc-1"

    first_choice = MagicMock()
    first_choice.message.tool_calls = [tool_call]
    first_choice.message.content = None
    first_choice.finish_reason = "tool_calls"

    # Second LLM call: final answer
    second_choice = MagicMock()
    second_choice.message.tool_calls = None
    second_choice.message.content = "Policy found."
    second_choice.finish_reason = "stop"

    mock_llm = MagicMock()
    mock_llm.chat.completions.create.side_effect = [
        MagicMock(choices=[first_choice]),
        MagicMock(choices=[second_choice]),
    ]
    agent._llm = mock_llm

    # Mock VS execution
    with patch.object(agent, "_exec_vector_search", return_value="Home office: 2 days/week") as mock_vs:
        response = agent._run_agent(_make_request("rh", "What is the home office policy?"))

    assert response.output[0].content[0]["text"] == "Policy found."
    mock_vs.assert_called_once_with("cat.schema.idx", "home office policy")
    assert mock_llm.chat.completions.create.call_count == 2
