-- tools_config: registry of approved tools for the ConfigDrivenAgent
--
-- Domain teams INSERT their tools with status = 'pending_review'.
-- Platform team APPROVEs by setting status = 'active'.
-- The endpoint only loads tools with status = 'active'.
--
-- status flow: pending_review → active | rejected | deprecated

CREATE TABLE IF NOT EXISTS rodrigo_catalog_dev.agents.tools_config (
    tool_name   STRING NOT NULL,
    kind        STRING NOT NULL  COMMENT 'mcp_vector_search | mcp_genie | uc_function | agent_call | external_mcp | skill',
    ref         STRING NOT NULL  COMMENT 'MCP URL, UC function name, or agent_id for agent_call',
    description STRING           COMMENT 'Shown to the LLM as the tool description',
    owner       STRING           COMMENT 'Domain team or email responsible for this tool',
    status      STRING NOT NULL DEFAULT 'pending_review' COMMENT 'pending_review | active | rejected | deprecated',
    created_at  TIMESTAMP DEFAULT current_timestamp(),
    created_by  STRING,
    approved_by STRING,
    approved_at TIMESTAMP,
    CONSTRAINT pk_tools_config PRIMARY KEY (tool_name)
)
USING DELTA
COMMENT 'Corporate tool registry. Platform team approves tools before they are served.';
