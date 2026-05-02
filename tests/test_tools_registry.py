import pytest
from corp_agent_framework.tools import ToolRegistry, ToolSpec


def test_get_nonexistent_tool():
    with pytest.raises(KeyError, match="not found in registry"):
        ToolRegistry.get("nonexistent_tool")


def test_register_new_tool():
    new_tool = ToolSpec(name="my_new_tool", kind="uc_function", ref="main.tools.my_fn")
    ToolRegistry.register(new_tool)
    retrieved = ToolRegistry.get("my_new_tool")
    assert retrieved.ref == "main.tools.my_fn"


def test_list_tools_after_register():
    tool = ToolSpec(name="listed_tool", kind="mcp_vector_search", ref="https://host/api/2.0/mcp/vector-search/cat.schema.idx")
    ToolRegistry.register(tool)
    assert "listed_tool" in ToolRegistry.list_tools()
