"""Tests for AgentConfigLoader — mocks _pg so no Lakebase connection is needed."""
from unittest.mock import patch
import pytest

from corp_agent_framework.config_loader import AgentConfigLoader


@patch("corp_agent_framework.config_loader._pg")
def test_load_returns_dict(mock_pg):
    mock_pg.execute_one.return_value = {
        "agent_id": "test-agent",
        "name": "Test Agent",
        "agent_type": "qa_docs",
        "owner_principal": "test@example.com",
        "tools_enabled": ["tool-a"],
        "model": "databricks-claude-sonnet-4-6",
        "environment": "dev",
        "status": "active",
    }

    loader = AgentConfigLoader()
    config = loader.load("test-agent")

    assert config["agent_id"] == "test-agent"
    assert config["name"] == "Test Agent"
    mock_pg.execute_one.assert_called_once()


@patch("corp_agent_framework.config_loader._pg")
def test_load_raises_if_not_found(mock_pg):
    mock_pg.execute_one.return_value = None

    loader = AgentConfigLoader()
    with pytest.raises(ValueError, match="not found"):
        loader.load("nonexistent-agent")


@patch("corp_agent_framework.config_loader._pg")
def test_load_defaults_tools_enabled_to_empty_list(mock_pg):
    mock_pg.execute_one.return_value = {
        "agent_id": "no-tools",
        "name": "No Tools Agent",
        "tools_enabled": None,
        "status": "active",
    }

    loader = AgentConfigLoader()
    config = loader.load("no-tools")
    assert config["tools_enabled"] == []


@patch("corp_agent_framework.config_loader._pg")
def test_load_filters_by_environment_and_domain(mock_pg):
    mock_pg.execute_one.return_value = {
        "agent_id": "rh",
        "name": "RH Agent",
        "tools_enabled": [],
        "environment": "dev",
    }

    loader = AgentConfigLoader(environment="dev", domain="rh")
    loader.load("rh")

    call_args = mock_pg.execute_one.call_args
    sql, params = call_args[0]
    assert "environment = %s" in sql
    assert "domain = %s" in sql
    assert "dev" in params
    assert "rh" in params
