from unittest.mock import MagicMock, patch
import pytest

from corp_agent_framework.runtime_config_agent import ConfigDrivenAgent


@patch("corp_agent_framework.runtime_config_agent.DatabricksOpenAI")
@patch("corp_agent_framework.runtime_config_agent.AgentConfigLoader")
@patch("corp_agent_framework.runtime_config_agent.load_prompt")
def test_run_agent_basic(mock_load_prompt, mock_loader_class, mock_llm_class):
    mock_load_prompt.return_value = "You are a helpful assistant."

    mock_loader = MagicMock()
    mock_loader.load.return_value = {
        "prompt_name": "main.agents.test",
        "prompt_alias": "dev",
        "tools_enabled": [],
    }
    mock_loader_class.return_value = mock_loader

    mock_output = MagicMock()
    mock_output.content = [MagicMock(text="Hello from agent")]
    mock_llm_response = MagicMock()
    mock_llm_response.output = [mock_output]

    mock_llm = MagicMock()
    mock_llm.responses.create.return_value = mock_llm_response
    mock_llm_class.return_value = mock_llm

    agent = ConfigDrivenAgent()

    mock_request = MagicMock()
    mock_request.custom_inputs = {"agent_id": "test-agent"}
    mock_request.input = [{"role": "user", "content": "Hello"}]

    response = agent._run_agent(mock_request)

    assert response.output[0]["content"][0]["text"] == "Hello from agent"


@patch("corp_agent_framework.runtime_config_agent.DatabricksOpenAI")
@patch("corp_agent_framework.runtime_config_agent.AgentConfigLoader")
def test_run_agent_missing_agent_id(mock_loader_class, mock_llm_class):
    agent = ConfigDrivenAgent()

    mock_request = MagicMock()
    mock_request.custom_inputs = {}

    with pytest.raises(ValueError, match="Missing custom_input"):
        agent._run_agent(mock_request)
