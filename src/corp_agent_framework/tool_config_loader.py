
from ._auth import _build_workspace_client
from .tools import ToolSpec


class ToolConfigLoader:
    """
    Loads tool specifications from a Unity Catalog table (tools_config).
    Only loads tools with status = 'active'.

    This replaces the in-memory ToolRegistry for the production serving path.
    Domain teams register tools by inserting rows into the table;
    the platform team approves them by setting status = 'active'.
    """

    def __init__(self, table_name: str = "main.agents.tools_config", warehouse_id: str | None = None):
        self.table_name = table_name
        self.warehouse_id = warehouse_id
        self._w = None  # lazy

    @property
    def w(self):
        if self._w is None:
            self._w = _build_workspace_client()
        return self._w

    def load_many(self, tool_names: list[str]) -> list[ToolSpec]:
        """Load active ToolSpecs for the given tool names."""
        if not tool_names:
            return []
        names_str = ", ".join(f"'{n}'" for n in tool_names)
        query = f"""
            SELECT tool_name, kind, ref, description
            FROM {self.table_name}
            WHERE tool_name IN ({names_str}) AND status = 'active'
        """
        response = self.w.statement_execution.execute_statement(
            warehouse_id=self.warehouse_id,
            statement=query,
            wait_timeout="30s",
        )
        data_array = (response.result and response.result.data_array) or []
        if not data_array:
            missing = set(tool_names)
            raise ValueError(
                f"No active tools found for: {missing}. "
                f"Check that tools exist in {self.table_name} with status='active'."
            )
        columns = [col.name for col in response.manifest.schema.columns]
        loaded = {row[0] for row in data_array}
        missing = set(tool_names) - loaded
        if missing:
            raise ValueError(
                f"Tools not found or not active: {missing}. "
                f"Check {self.table_name}."
            )
        return [
            ToolSpec(
                name=row_dict["tool_name"],
                kind=row_dict["kind"],
                ref=row_dict["ref"],
                description=row_dict.get("description"),
            )
            for row in data_array
            for row_dict in [dict(zip(columns, row))]
        ]
