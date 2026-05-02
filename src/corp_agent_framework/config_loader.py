from ._auth import _build_workspace_client


class AgentConfigLoader:
    """
    Loads agent configuration from a Unity Catalog table (e.g., main.agents_config).
    """

    def __init__(
        self,
        table_name: str = "main.agents_config",
        warehouse_id: str | None = None,
        environment: str | None = None,
    ):
        self.table_name = table_name
        self.warehouse_id = warehouse_id
        self.environment = environment  # when set, only agents with this environment are served
        self._w = None  # lazy: WorkspaceClient holds runtime objects that break cloudpickle

    @property
    def w(self):
        if self._w is None:
            self._w = _build_workspace_client()
        return self._w

    def load(self, agent_id: str) -> dict:
        env_clause = f" AND environment = '{self.environment}'" if self.environment else ""
        query = f"SELECT * FROM {self.table_name} WHERE agent_id = '{agent_id}' AND status IN ('active', 'certified'){env_clause}"
        response = self.w.statement_execution.execute_statement(
            warehouse_id=self.warehouse_id,
            statement=query,
            wait_timeout="30s",
        )
        state = response.status and response.status.state
        if state is not None and str(state).upper() not in ("SUCCEEDED", "STATEMENTSTATE.SUCCEEDED"):
            error_msg = (
                response.status.error.message
                if response.status.error
                else str(state)
            )
            raise RuntimeError(
                f"SQL execution failed (state={state}) for agent_id='{agent_id}': {error_msg}"
            )
        data_array = (response.result and response.result.data_array) or []
        if not data_array:
            raise ValueError(f"Agent id {agent_id} not found in {self.table_name}")
        columns = [col.name for col in response.manifest.schema.columns]
        col_types = {col.name: (col.type_text or "").lower() for col in response.manifest.schema.columns}
        row = dict(zip(columns, data_array[0]))
        # SQL Warehouse returns ARRAY columns as JSON strings — parse them back to lists.
        import json
        for col, type_text in col_types.items():
            if "array" in type_text and isinstance(row.get(col), str):
                try:
                    row[col] = json.loads(row[col])
                except (json.JSONDecodeError, ValueError):
                    row[col] = []
        return row
