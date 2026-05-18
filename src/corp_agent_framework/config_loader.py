from ._auth import _build_workspace_client
from . import _pg


class AgentConfigLoader:
    """
    Loads agent configuration from Lakebase (PostgreSQL) agents_config table.
    The table_name and warehouse_id parameters are kept for backward compatibility
    but are no longer used — data is read from Lakebase via LAKEBASE_* env vars.
    """

    def __init__(
        self,
        table_name: str = "agents_config",
        warehouse_id: str | None = None,
        environment: str | None = None,
        domain: str | None = None,
    ):
        self.table_name = table_name      # unused, kept for compat
        self.warehouse_id = warehouse_id  # unused, kept for compat
        self.environment = environment    # when set, only agents with this environment are served
        self.domain = domain              # when set, only agents belonging to this domain are served
        self._w = None  # lazy: WorkspaceClient holds runtime objects that break cloudpickle

    @property
    def w(self):
        """WorkspaceClient — still used for Vector Search and Genie calls."""
        if self._w is None:
            self._w = _build_workspace_client()
        return self._w

    def load(self, agent_id: str) -> dict:
        sql = "SELECT * FROM agents_config WHERE agent_id = %s AND status IN ('active', 'certified')"
        params: list = [agent_id]
        if self.environment:
            sql += " AND environment = %s"
            params.append(self.environment)
        if self.domain:
            sql += " AND domain = %s"
            params.append(self.domain)
        row = _pg.execute_one(sql, tuple(params))
        if row is None:
            raise ValueError(f"Agent '{agent_id}' not found in agents_config")
        # tools_enabled is TEXT[] in PostgreSQL — psycopg3 returns it as a Python list already
        if row.get("tools_enabled") is None:
            row["tools_enabled"] = []
        return row
