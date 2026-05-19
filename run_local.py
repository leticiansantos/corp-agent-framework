#!/usr/bin/env python3
"""
Local runner for ConfigDrivenAgent.

Usage:
  python run_local.py --agent rh --message "Qual é a política de home office?"

Prerequisites (env vars):
  # Lakebase (stable workspace — where Lakebase lives)
  export LAKEBASE_HOST=ep-xxx.database.eastus.azuredatabricks.net
  export LAKEBASE_DATABASE=corp_agent_framework
  export LAKEBASE_DATABRICKS_HOST=https://<stable-workspace>.azuredatabricks.net/

  # Stable workspace service principal (used for Lakebase OAuth + PostgreSQL role name)
  export DATABRICKS_CLIENT_ID=<sp-client-id>
  export DATABRICKS_CLIENT_SECRET=<sp-client-secret>

  # Domain workspace credentials (Genie, VS, UC) come from Lakebase automatically.
  # DO NOT export DATABRICKS_HOST or DATABRICKS_TOKEN — both are fetched from
  # app.domain_envs using the agent's domain + environment (--domain / --env args).

  # MLflow (optional — disables tracing if not set)
  export MLFLOW_TRACKING_URI=databricks
  export MLFLOW_EXPERIMENT_NAME=/corp-agent-local-test

Quick local test (mocked Lakebase, real LLM):
  python run_local.py --agent rh --message "Hello" --mock-pg
"""
import argparse
import os
import sys

# Add source to path so the installed package isn't required
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))


def _mock_pg(agent_id: str):
    """Patch _pg with a fake agent row so Lakebase isn't needed."""
    from unittest.mock import patch, MagicMock

    fake_row = {
        "agent_id": agent_id,
        "name": f"{agent_id} (local mock)",
        "description": "Local test agent",
        "instructions": None,
        "prompt_name": None,
        "prompt_alias": "dev",
        "tools_enabled": [],
        "model": os.environ.get("AGENT_MODEL", "databricks-claude-sonnet-4-6"),
        "environment": "dev",
        "domain": "rh",
        "status": "active",
        "runtime_mode": None,
        "eval_profile": None,
        "min_safety_score": None,
        "min_correctness_score": None,
    }

    mock_pg = MagicMock()
    mock_pg.execute_one.return_value = fake_row
    mock_pg.execute.return_value = []

    patcher_config = patch("corp_agent_framework.config_loader._pg", mock_pg)
    patcher_tools  = patch("corp_agent_framework.tool_config_loader._pg", mock_pg)
    patcher_config.start()
    patcher_tools.start()
    print(f"[mock-pg] Using fake agent row for '{agent_id}' (no Lakebase connection)")
    return fake_row


def main():
    parser = argparse.ArgumentParser(description="Run ConfigDrivenAgent locally")
    parser.add_argument("--agent",   required=True,  help="agent_id to invoke")
    parser.add_argument("--message", required=True,  help="User message")
    parser.add_argument("--domain",  default=None,   help="Domain filter (optional)")
    parser.add_argument("--env",     default="dev",  help="Environment filter (default: dev)")
    parser.add_argument("--mock-pg", action="store_true",
                        help="Use a fake Lakebase row instead of connecting to the real DB")
    args = parser.parse_args()

    if args.mock_pg:
        _mock_pg(args.agent)

    import json
    from corp_agent_framework.runtime_config_agent import ConfigDrivenAgent
    from corp_agent_framework.config_loader import AgentConfigLoader
    from mlflow.types.responses import ResponsesAgentRequest

    if not args.mock_pg:
        loader = AgentConfigLoader(environment=args.env, domain=args.domain)
        cfg = loader.load(args.agent)
        print("\n[lakebase] agent row:")
        print(json.dumps(cfg, indent=2, default=str))

    agent = ConfigDrivenAgent(environment=args.env, domain=args.domain)

    request = ResponsesAgentRequest(
        input=[{"role": "user", "content": args.message}],
        custom_inputs={"agent_id": args.agent},
    )

    print(f"\n→ Invoking agent '{args.agent}' with: {args.message!r}\n")
    response = agent.predict(request)

    print(f"[debug] response.output = {response.output!r}\n")

    for item in response.output:
        if isinstance(item, dict):
            if item.get("type") == "message":
                for c in item.get("content", []):
                    text = c.get("text", "") if isinstance(c, dict) else getattr(c, "text", "")
                    print("Agent:", text)
        else:
            item_type = getattr(item, "type", "")
            if item_type == "message":
                for c in getattr(item, "content", []):
                    text = c.get("text", "") if isinstance(c, dict) else getattr(c, "text", "")
                    print("Agent:", text)


if __name__ == "__main__":
    main()
