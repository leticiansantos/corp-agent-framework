# Databricks notebook source
# MAGIC %md
# MAGIC # 04   Deploy ConfigDrivenAgent (Time de Plataforma)
# MAGIC
# MAGIC Deploy do `ConfigDrivenAgent` como endpoint corporativo de Model Serving.
# MAGIC
# MAGIC **Este notebook é de responsabilidade do time de Plataforma.**
# MAGIC Times de domínio (RH, Manutenção, etc.) não precisam rodar este notebook —
# MAGIC eles apenas registram prompts e inserem rows nas tabelas `agents_config` e `tools_config`.
# MAGIC
# MAGIC ## Pré-requisitos
# MAGIC 1. Tabelas `agents_config` e `tools_config` criadas (`sql/corp_agent_tables.sql`)
# MAGIC 2. Pelo menos um agente com `status='active'` em `agents_config`
# MAGIC 3. Tools correspondentes com `status='active'` em `tools_config`
# MAGIC 4. Secrets configurados no scope `corp-agent-framework`:
# MAGIC    - `workspace-host`     — URL do workspace Databricks
# MAGIC    - `sp-token`           — PAT do service principal (deve ter acesso ao Lakebase)
# MAGIC    - `lakebase-host`      — `read_write_dns` da instância Lakebase (ex: `ep-xxx.database.us-east-1.cloud.databricks.com`)
# MAGIC    - `lakebase-database`  — nome do banco (ex: `databricks_postgres`)
# MAGIC    - `lakebase-username`  — email/display-name do SP que tem acesso ao Lakebase

# COMMAND ----------

# MAGIC %pip install -q --no-deps /Volumes/rodrigo_catalog_dev/agents/libs/corp_agent_framework-0.3.13-py3-none-any.whl
# MAGIC %pip install -q mlflow "databricks-sdk>=0.51.0" databricks-openai

# COMMAND ----------

# Override system typing_extensions (4.4.0) cached at Databricks startup.
# pydantic-core (installed with mlflow) needs Sentinel which requires >= 4.6.0.
import os, sys, importlib.util
_SYSTEM_TE = "/databricks/python"
for _p in sys.path:
    _te = os.path.join(_p, "typing_extensions.py")
    if os.path.exists(_te) and _SYSTEM_TE not in _te:
        _spec = importlib.util.spec_from_file_location("typing_extensions", _te)
        _mod = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        if hasattr(_mod, "Sentinel"):
            sys.modules["typing_extensions"] = _mod
            print(f"typing_extensions {getattr(_mod, '__version__', 'unknown')} from {_te}")
            break

# COMMAND ----------

import mlflow
from mlflow.models.resources import DatabricksServingEndpoint
from corp_agent_framework.runtime_config_agent import ConfigDrivenAgent

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Parâmetros

# COMMAND ----------

CATALOG         = "rodrigo_catalog_dev"
SCHEMA          = "agents"
MODEL_NAME      = f"{CATALOG}.{SCHEMA}.corp_config_driven_agent"
ENDPOINT_NAME   = "corp-config-driven-agent"
WAREHOUSE_ID    = "67e2e2fcf07b0d9a"
LLM_ENDPOINT    = "databricks-claude-sonnet-4-6"
EXPERIMENT_NAME = "/Users/rodrigo.oliveira@databricks.com/corp-agent-deploy"
EXPERIMENT_ID   = "2021484565309877"   # ID numérico do experimento corp-agent-deploy

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Instanciar o agente

# COMMAND ----------

agent = ConfigDrivenAgent(
    config_table=f"{CATALOG}.{SCHEMA}.agents_config",
    tools_table=f"{CATALOG}.{SCHEMA}.tools_config",
    warehouse_id=WAREHOUSE_ID,
)

print(f"Agent: {agent.name}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Log no MLflow + registro no Unity Catalog

# COMMAND ----------

mlflow.set_registry_uri("databricks-uc")
mlflow.set_experiment(EXPERIMENT_NAME)

# Extract the corp_agent_framework whl into a temp dir so MLflow can bundle
# the source into the model artifact via code_paths.
# Note: the /Volumes/ path is NOT mounted in the model serving build container,
# so pip_requirements with Volume paths fails. Bundling via code_paths avoids
# any Volume access during container build.
import zipfile, shutil, os

_whl = f"/Volumes/{CATALOG}/{SCHEMA}/libs/corp_agent_framework-0.3.13-py3-none-any.whl"
_extract_dir = "/tmp/corp_agent_framework_src"
if os.path.exists(_extract_dir):
    shutil.rmtree(_extract_dir)
os.makedirs(_extract_dir)
with zipfile.ZipFile(_whl) as _zf:
    _zf.extractall(_extract_dir)

# Pass the package directory itself (not the parent).
# MLflow copies code_paths entries as `code/<basename>/`, and adds `code/` to
# sys.path at load time. So passing the corp_agent_framework/ directory directly
# produces `code/corp_agent_framework/` → `import corp_agent_framework` works.
_pkg_dir = os.path.join(_extract_dir, "corp_agent_framework")
print(f"Bundling package: {_pkg_dir}")

with mlflow.start_run(run_name="corp-config-driven-agent-deploy") as run:
    logged = mlflow.pyfunc.log_model(
        artifact_path="agent",
        python_model=agent,
        code_paths=[_pkg_dir],              # bundles corp_agent_framework source
        pip_requirements=[                   # only PyPI packages — no Volume paths
            "databricks-sdk>=0.51.0",
            "databricks-openai>=0.5.0",
            "mlflow>=2.15.0",
            "pydantic>=2.5.0",
            "psycopg[binary]>=3.0",          # required by _pg.py for Lakebase connections
            "requests>=2.31.0",
        ],
        registered_model_name=MODEL_NAME,
        resources=[
            DatabricksServingEndpoint(endpoint_name=LLM_ENDPOINT),
        ],
    )
    print(f"Model URI : {logged.model_uri}")
    print(f"Run ID    : {run.info.run_id}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Deploy no Model Serving

# COMMAND ----------

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import EndpointCoreConfigInput, ServedEntityInput

w = WorkspaceClient()

latest_version = max(
    int(v.version)
    for v in w.model_versions.list(full_name=MODEL_NAME)
)
print(f"Versão do modelo: {latest_version}")

endpoint_config = EndpointCoreConfigInput(
    served_entities=[
        ServedEntityInput(
            name="corp-config-driven-agent",
            entity_name=MODEL_NAME,
            entity_version=str(latest_version),
            workload_size="Small",
            scale_to_zero_enabled=True,
            environment_vars={
                # PAT token for the Service Principal created by
                # setup_corp_agent_framework.sh. Allows the serving container
                # to call the SQL warehouse, Prompt Registry, and Vector Search.
                "DATABRICKS_HOST":  "{{secrets/corp-agent-framework/workspace-host}}",
                "DATABRICKS_TOKEN": "{{secrets/corp-agent-framework/sp-token}}",
                # Enables MLflow Tracing for pyfunc models in Model Serving.
                # ENABLE_MLFLOW_TRACING=true is required — without it, no traces
                # are generated regardless of @mlflow.trace decorators.
                # MLFLOW_EXPERIMENT_ID (numeric) is more reliable than NAME.
                "ENABLE_MLFLOW_TRACING": "true",
                "MLFLOW_EXPERIMENT_ID": EXPERIMENT_ID,
                # Lakebase (PostgreSQL) connection — used by _pg.py to load
                # agents_config and tools_config at inference time.
                # LAKEBASE_HOST   : read_write_dns of the Lakebase Autoscale instance
                # LAKEBASE_USERNAME: email/display-name of the SP (must have access to the instance)
                # The password is obtained automatically from DATABRICKS_TOKEN above.
                "LAKEBASE_HOST":     "{{secrets/corp-agent-framework/lakebase-host}}",
                "LAKEBASE_DATABASE": "{{secrets/corp-agent-framework/lakebase-database}}",
                "LAKEBASE_USERNAME": "{{secrets/corp-agent-framework/lakebase-username}}",
            },
        )
    ],
)

try:
    endpoint = w.serving_endpoints.create_and_wait(
        name=ENDPOINT_NAME,
        config=endpoint_config,
    )
    print(f"Endpoint criado: {endpoint.name}")
except Exception as e:
    err = str(e).lower()
    if "already exists" in err:
        # Check if another update is in progress — if so, wait before updating.
        current = w.serving_endpoints.get(name=ENDPOINT_NAME)
        if hasattr(current, "state") and current.state and \
                str(getattr(current.state, "config_update", "")).upper() == "IN_PROGRESS":
            print("Aguardando update em progresso terminar...")
            w.serving_endpoints.wait_get_serving_endpoint_not_updating(name=ENDPOINT_NAME)
        w.serving_endpoints.update_config_and_wait(
            name=ENDPOINT_NAME,
            served_entities=endpoint_config.served_entities,
        )
        print(f"Endpoint atualizado: {ENDPOINT_NAME}")
    elif "currently being updated" in err:
        print("Endpoint em update — aguardando e tentando novamente...")
        w.serving_endpoints.wait_get_serving_endpoint_not_updating(name=ENDPOINT_NAME)
        w.serving_endpoints.update_config_and_wait(
            name=ENDPOINT_NAME,
            served_entities=endpoint_config.served_entities,
        )
        print(f"Endpoint atualizado: {ENDPOINT_NAME}")
    else:
        raise

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Smoke test

# COMMAND ----------

import json, requests

TOKEN = dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiToken().get()
HOST  = spark.conf.get("spark.databricks.workspaceUrl")
URL   = f"https://{HOST}/serving-endpoints/{ENDPOINT_NAME}/invocations"

def call_agent(agent_id: str, message: str) -> dict:
    payload = {
        "input": [{"role": "user", "content": message}],
        "custom_inputs": {"agent_id": agent_id},
    }
    resp = requests.post(
        URL,
        headers={"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"},
        data=json.dumps(payload),
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()

# Listar agentes ativos
active_agents = spark.sql(
    f"SELECT agent_id, agent_name, status FROM {CATALOG}.{SCHEMA}.agents_config WHERE status IN ('active', 'certified')"
).collect()

print(f"Agentes ativos no endpoint ({len(active_agents)}):")
for row in active_agents:
    print(f"  {row.agent_id}: {row.agent_name} [{row.status}]")

# Smoke test: chamar cada agente com uma pergunta simples
SMOKE_QUESTIONS = {
    "hr-policy":     "Qual é a política de home office?",
    "hr-analytics":  "Qual é a taxa de turnover atual?",
    "hr-supervisor": "Resumo rápido do status de RH.",
}

print("\n--- Smoke Tests ---")
for row in active_agents:
    aid = row.agent_id
    question = SMOKE_QUESTIONS.get(aid, "Olá, o que você pode fazer?")
    try:
        result = call_agent(aid, question)
        # Extract text from ResponsesAgent output format
        output = result.get("output", [])
        text = next(
            (
                c.get("text", "")
                for item in output
                if item.get("type") == "message"
                for c in item.get("content", [])
                if c.get("type") == "output_text"
            ),
            str(result)[:200],
        )
        print(f"\n[{aid}] ✓\n  Q: {question}\n  A: {text[:300]}")
    except Exception as e:
        print(f"\n[{aid}] ✗ {e}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Resumo
# MAGIC
# MAGIC | Item | Valor |
# MAGIC |------|-------|
# MAGIC | Endpoint | `corp-config-driven-agent` |
# MAGIC | Modelo UC | `rodrigo_catalog_dev.agents.corp_config_driven_agent` |
# MAGIC | Config | `rodrigo_catalog_dev.agents.agents_config` |
# MAGIC | Tools | `rodrigo_catalog_dev.agents.tools_config` |
# MAGIC
# MAGIC **Adicionar um novo agente (sem redeploy):**
# MAGIC 1. Time de domínio insere tools em `tools_config` (status=`pending_review`)
# MAGIC 2. Time de domínio insere agente em `agents_config` (status=`draft`)
# MAGIC 3. Time de domínio roda avaliação → status=`eval_passed`
# MAGIC 4. Time de Plataforma revisa e aprova → status=`active`
# MAGIC 5. Endpoint já serve o novo `agent_id` automaticamente
