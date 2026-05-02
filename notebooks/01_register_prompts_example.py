# Databricks notebook source
# MAGIC %md
# MAGIC # 01   Register Prompts Example
# MAGIC
# MAGIC This notebook demonstrates how to register a prompt in the MLflow Prompt Registry
# MAGIC using `corp_agent_framework.prompts`.

# COMMAND ----------

# MAGIC %pip install -q --no-deps /Volumes/rodrigo_catalog_dev/agents/libs/corp_agent_framework-0.3.13-py3-none-any.whl
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

from corp_agent_framework.prompts import register_prompt

AGENT_ID = "example-support-agent"
PROMPT_NAME = f"rodrigo_catalog_dev.agents.{AGENT_ID}"

PROMPT_TEMPLATE = """You are a helpful support assistant for Acme Corp.
Always be polite, concise, and reference ticket IDs when applicable.
If you cannot answer a question, escalate it to a human agent.

Instructions from agent owner:
{instructions}
"""

prompt = register_prompt(
    name=PROMPT_NAME,
    template=PROMPT_TEMPLATE,
    alias="dev",
    tags={"agent_id": AGENT_ID, "env": "dev"},
)

print(f"Registered prompt version {prompt.version} for {PROMPT_NAME}@dev")
