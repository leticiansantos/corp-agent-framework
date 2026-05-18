from .tools import ToolSpec
from . import _pg


class ToolConfigLoader:
    """
    Loads tool specifications from Lakebase (PostgreSQL) tools_config table.
    Only loads tools with status = 'active' and matching environment.

    The table_name and warehouse_id parameters are kept for backward compatibility
    but are no longer used — data is read from Lakebase via LAKEBASE_* env vars.
    warehouse_id is still referenced by ConfigDrivenAgent for Genie SQL execution.
    """

    def __init__(self, table_name: str = "tools_config", warehouse_id: str | None = None):
        self.table_name = table_name      # unused, kept for compat
        self.warehouse_id = warehouse_id  # still used by Genie executor for SQL

    def load_many(self, tool_names: list[str], environment: str | None = None, domain: str | None = None) -> list[ToolSpec]:
        """Load active ToolSpecs for the given tool names, filtered by environment and domain."""
        if not tool_names:
            return []
        placeholders = ", ".join(["%s"] * len(tool_names))
        sql = (
            f"SELECT tool_name, kind, ref, description FROM tools_config"
            f" WHERE tool_name IN ({placeholders}) AND status = 'active'"
        )
        params: list = list(tool_names)
        if environment:
            sql += " AND environment = %s"
            params.append(environment)
        if domain:
            sql += " AND domain = %s"
            params.append(domain)

        rows = _pg.execute(sql, tuple(params))
        if not rows:
            raise ValueError(
                f"No active tools found for: {set(tool_names)}. "
                f"Check that tools exist in tools_config with status='active'."
            )
        loaded = {r["tool_name"] for r in rows}
        missing = set(tool_names) - loaded
        if missing:
            raise ValueError(f"Tools not found or not active: {missing}.")
        return [
            ToolSpec(
                name=r["tool_name"],
                kind=r["kind"],
                ref=r["ref"],
                description=r.get("description"),
            )
            for r in rows
        ]
