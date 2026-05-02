from unittest.mock import MagicMock, patch
import pytest

from corp_agent_framework.config_loader import AgentConfigLoader


@patch("corp_agent_framework.config_loader.WorkspaceClient")
def test_load_returns_dict(mock_ws_class):
    mock_row = MagicMock()
    mock_row.as_dict.return_value = {
        "agent_id": "test-agent",
        "agent_name": "Test Agent",
        "agent_type": "qa_docs",
        "owner_principal": "test@example.com",
    }

    mock_result = MagicMock()
    mock_result.fetch_all.return_value = [mock_row]

    mock_ws = MagicMock()
    mock_ws.statement_execution.execute_statement.return_value = mock_result
    mock_ws_class.return_value = mock_ws

    loader = AgentConfigLoader(warehouse_id="test-warehouse")
    config = loader.load("test-agent")

    assert config["agent_id"] == "test-agent"
    assert config["agent_name"] == "Test Agent"


@patch("corp_agent_framework.config_loader.WorkspaceClient")
def test_load_raises_if_not_found(mock_ws_class):
    mock_result = MagicMock()
    mock_result.fetch_all.return_value = []

    mock_ws = MagicMock()
    mock_ws.statement_execution.execute_statement.return_value = mock_result
    mock_ws_class.return_value = mock_ws

    loader = AgentConfigLoader(warehouse_id="test-warehouse")

    with pytest.raises(ValueError, match="not found"):
        loader.load("nonexistent-agent")
