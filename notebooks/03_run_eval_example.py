# Databricks notebook source
# MAGIC %md
# MAGIC # 03   Run Eval Example
# MAGIC
# MAGIC Demonstrates how to run MLflow GenAI evaluation using `corp_agent_framework.eval_profiles`.

# COMMAND ----------

# MAGIC %pip install -q --no-deps /Volumes/rodrigo_catalog_dev/agents/libs/corp_agent_framework-0.3.13-py3-none-any.whl
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

from corp_agent_framework.eval_profiles import run_eval

AGENT_URI = "models:/rodrigo_catalog_dev.agents.example-support-agent/1"  # adjust to actual UC model URI
EVAL_DATASET_TABLE = "rodrigo_catalog_dev.agents.support_faq_v1_eval"
EVAL_PROFILE = "support_external"

results = run_eval(
    agent_uri=AGENT_URI,
    eval_dataset_table=EVAL_DATASET_TABLE,
    profile=EVAL_PROFILE,
)

print("Eval results:")
print(results)
