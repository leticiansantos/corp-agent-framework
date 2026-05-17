"""
Lakebase (PostgreSQL) connection for corp-agent-framework serving endpoints.

Reads config from environment variables:
  LAKEBASE_HOST       — PostgreSQL endpoint DNS
  LAKEBASE_DATABASE   — database name (default: databricks_postgres)
  LAKEBASE_USERNAME   — PostgreSQL username (user email or SP display name)
  DATABRICKS_HOST + DATABRICKS_CLIENT_ID + DATABRICKS_CLIENT_SECRET — M2M OAuth token
  DATABRICKS_HOST + DATABRICKS_TOKEN — PAT fallback
"""
import os
import time

_token: str = ""
_token_expiry: float = 0.0


def _refresh_token() -> None:
    global _token, _token_expiry
    host          = (os.environ.get("DATABRICKS_HOST") or "").rstrip("/")
    client_id     = os.environ.get("DATABRICKS_CLIENT_ID") or ""
    client_secret = os.environ.get("DATABRICKS_CLIENT_SECRET") or ""
    pat           = os.environ.get("DATABRICKS_TOKEN") or ""

    if client_id and client_secret and host:
        import requests
        resp = requests.post(
            f"{host}/oidc/v1/token",
            data={
                "grant_type":    "client_credentials",
                "scope":         "all-apis",
                "client_id":     client_id,
                "client_secret": client_secret,
            },
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        _token = data["access_token"]
        _token_expiry = time.time() + data.get("expires_in", 3600) - 300
        return

    if pat:
        _token = pat
        _token_expiry = time.time() + 86400
        return

    raise RuntimeError(
        "No Databricks credentials configured for Lakebase. "
        "Set DATABRICKS_CLIENT_ID + DATABRICKS_CLIENT_SECRET or DATABRICKS_TOKEN."
    )


def _ensure_token() -> str:
    if not _token or time.time() >= _token_expiry:
        _refresh_token()
    return _token


def get_connection():
    import psycopg
    from psycopg.rows import dict_row

    host     = os.environ.get("LAKEBASE_HOST") or ""
    dbname   = os.environ.get("LAKEBASE_DATABASE") or "databricks_postgres"
    username = os.environ.get("LAKEBASE_USERNAME") or ""

    if not host:
        raise RuntimeError("LAKEBASE_HOST environment variable not set.")
    if not username:
        raise RuntimeError("LAKEBASE_USERNAME environment variable not set.")

    return psycopg.connect(
        host=host,
        dbname=dbname,
        user=username,
        password=_ensure_token(),
        sslmode="require",
        row_factory=dict_row,
    )


def execute(sql: str, params: tuple = ()) -> list[dict]:
    """Execute a SQL query and return a list of row dicts."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            return cur.fetchall() if cur.description else []


def execute_one(sql: str, params: tuple = ()) -> dict | None:
    rows = execute(sql, params)
    return rows[0] if rows else None
