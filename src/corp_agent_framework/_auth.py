"""
Shared authentication helper for the corp-agent-framework.

Supports two credential modes (checked in order):
  1. OAuth M2M (Service Principal) — DATABRICKS_HOST + DATABRICKS_CLIENT_ID + DATABRICKS_CLIENT_SECRET
  2. PAT — DATABRICKS_HOST + DATABRICKS_TOKEN

If none are set, falls back to the default SDK auth chain (notebook context, Azure MSI, etc.).
"""

import os

from databricks.sdk import WorkspaceClient


def _build_workspace_client() -> WorkspaceClient:
    host = os.environ.get("DATABRICKS_HOST")
    client_id = os.environ.get("DATABRICKS_CLIENT_ID")
    client_secret = os.environ.get("DATABRICKS_CLIENT_SECRET")
    token = os.environ.get("DATABRICKS_TOKEN")

    if host and client_id and client_secret:
        from databricks.sdk.core import Config
        return WorkspaceClient(config=Config(
            host=host,
            client_id=client_id,
            client_secret=client_secret,
        ))

    if host and token:
        from databricks.sdk.core import Config
        return WorkspaceClient(config=Config(
            host=host,
            token=token,
            auth_type="pat",
        ))

    return WorkspaceClient()
