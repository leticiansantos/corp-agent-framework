# corp-agent-framework

Framework corporativo para construção, avaliação e deploy de agentes de IA no Databricks.

Mantido pela **Engenharia de Plataforma**. Consumido por times de domínio (RH, Financeiro, Jurídico, etc.) para criar agentes governados sem precisar entender os detalhes de infraestrutura.

---

## Stack

| Camada | Tecnologia |
|--------|-----------|
| Runtime do agente | MLflow 3 `ResponsesAgent` |
| Modelo / LLM | Databricks AI Gateway (`DatabricksOpenAI`) |
| Configuração de agentes | Unity Catalog — tabela `agents_config` |
| Prompts | MLflow Prompt Registry |
| Ferramentas | MCP (Vector Search, Genie, externos) + UC Functions |
| Avaliação | MLflow GenAI Evaluate (`mlflow.genai.evaluate`) |
| Observabilidade | MLflow Tracing (spans automáticos por chamada) |
| Certificação | Fluxo interno: `SANDBOX → UNDER_REVIEW → CORPORATE` |

---

## Arquitetura

```
Time de Domínio (ex: RH)
        │
        │  define regras (Semantic Operators)
        │  registra prompt + tools
        │  insere linha em agents_config
        ▼
┌──────────────────────────────────────────────────────┐
│                  corp-agent-framework                │
│                                                      │
│  ┌────────────────────────────────────────────────┐  │
│  │              ConfigDrivenAgent                 │  │
│  │                                                │  │
│  │  request chegou com custom_inputs.agent_id     │  │
│  │          │                                     │  │
│  │          ▼                                     │  │
│  │  AgentConfigLoader.load(agent_id)              │  │
│  │  → lê agents_config via SQL Warehouse          │  │
│  │          │                                     │  │
│  │          ▼                                     │  │
│  │  load_prompt(prompt_name, alias)               │  │
│  │  → busca system prompt no Prompt Registry      │  │
│  │          │                                     │  │
│  │          ▼                                     │  │
│  │  _build_tools(tools_enabled)                   │  │
│  │  → resolve tools do ToolRegistry               │  │
│  │  → MCP tools: server-side (Vector Search,      │  │
│  │               Genie, externos)                 │  │
│  │  → UC functions: UCFunctionToolkit             │  │
│  │          │                                     │  │
│  │          ▼                                     │  │
│  │  _agentic_loop(messages, tools, model)         │  │
│  │  → LLM call → tool execution → LLM call ...   │  │
│  │  → máximo 5 iterações                          │  │
│  │          │                                     │  │
│  │          ▼                                     │  │
│  │  ResponsesAgentResponse                        │  │
│  └────────────────────────────────────────────────┘  │
│                                                      │
│  Cada chamada: 1 span AGENT + spans LLM + spans TOOL │
└──────────────────────────────────────────────────────┘
        │
        ▼
  Model Serving Endpoint
  (único endpoint serve N agentes via agent_id)
```

---

## Módulos

### `base_agent.py` — `CorpAgent`

Classe base para todos os agentes corporativos. Estende `mlflow.pyfunc.ResponsesAgent` e adiciona MLflow Tracing automático em toda chamada.

```python
class CorpAgent(ResponsesAgent):
    def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
        with mlflow.start_span(name=self.name, span_type="AGENT") as span:
            span.set_inputs({...})
            result = self._run_agent(request)   # implementado pela subclasse
            span.set_outputs({...})
            return result
```

**Quando usar:** subclasse apenas se precisar de comportamento completamente customizado. Para casos padrão, use `ConfigDrivenAgent` diretamente.

---

### `runtime_config_agent.py` — `ConfigDrivenAgent`

O runtime principal do framework. Lê tudo de `agents_config` em tempo de execução — nenhum código por agente.

```python
agent = ConfigDrivenAgent(
    config_table="rodrigo_catalog_dev.agents.agents_config",
    warehouse_id="<warehouse_id>",
)

# Ao chamar o agente, o agent_id determina qual config carregar:
response = agent.predict(ResponsesAgentRequest(
    input=[{"role": "user", "content": "Qual é a política de home office?"}],
    custom_inputs={"agent_id": "hr-policy-v1"},
))
```

**O loop interno:**
1. Lê config de `agents_config` (prompt, tools, model)
2. Carrega system prompt do Prompt Registry
3. Resolve tools do `ToolRegistry`
4. Executa loop: LLM → tools → LLM (máx. 5 iterações)
5. Retorna resposta final

---

### `config_loader.py` — `AgentConfigLoader`

Abstrai a leitura da tabela `agents_config` via Databricks SQL Warehouse.

```python
loader = AgentConfigLoader(
    table_name="rodrigo_catalog_dev.agents.agents_config",
    warehouse_id="<warehouse_id>",
)
cfg = loader.load("hr-policy-v1")
# → dict com todos os campos da tabela para aquele agent_id
```

---

### `tools.py` — `ToolRegistry` e `ToolSpec`

Registro central de ferramentas aprovadas. O `ConfigDrivenAgent` resolve tools pelo nome em runtime.

```python
from corp_agent_framework.tools import ToolRegistry, ToolSpec

# Registrar uma tool (feito pelo time de domínio no módulo do agente)
ToolRegistry.register(ToolSpec(
    name="hr_policies_search",
    kind="mcp_vector_search",
    ref="https://<workspace>/api/2.0/mcp/vector-search/main.hr.policies_index",
))

# Listar tools registradas
for nome in ToolRegistry.list_tools():
    spec = ToolRegistry.get(nome)
    print(f"[{spec.kind}] {spec.name}")
```

**Tipos de tool suportados (`kind`):**

| Kind | Execução | Quando usar |
|------|----------|-------------|
| `mcp_vector_search` | Server-side (MCP) | Busca semântica em índice de Vector Search |
| `mcp_genie` | Server-side (MCP) | Consultas em linguagem natural via Genie Space |
| `external_mcp` | Server-side (MCP) | Qualquer servidor MCP externo |
| `uc_function` | Client-side (`UCFunctionToolkit`) | Funções Python registradas no Unity Catalog |
| `skill` | Client-side (Python puro) | Skills modulares — executadas fora do loop LLM |

---

### `prompts.py` — Prompt Registry

Helpers para registrar e carregar prompts no MLflow Prompt Registry (Unity Catalog).

```python
from corp_agent_framework.prompts import register_prompt, load_prompt

# Registrar (feito antes do deploy, via notebook 01)
# Requer experiment ativo com tag mlflow.promptRegistryLocation = "catalog.schema"
register_prompt(
    name="rodrigo_catalog_dev.agents.hr-policy",
    template="Você é um assistente de RH...",
    alias="dev",
    tags={"domain": "hr", "agent_id": "hr-policy"},
)

# Carregar em runtime (feito automaticamente pelo ConfigDrivenAgent)
# Usa MlflowClient.get_prompt_version_by_alias com tracking_uri="databricks"
# para resolver o alias sem depender de contexto de experimento ativo
template = load_prompt("rodrigo_catalog_dev.agents.hr-policy", alias="dev")
```

**Aliases por ambiente:**

| Alias | Ambiente |
|-------|----------|
| `dev` | Desenvolvimento local e testes |
| `staging` | Validação pré-produção |
| `prod` | Produção |

---

### `eval_profiles.py` — Perfis de Avaliação

Define conjuntos de scorers MLflow para diferentes tipos de agente.

```python
from corp_agent_framework.eval_profiles import run_eval

results = run_eval(
    agent_uri="models:/rodrigo_catalog_dev.agents.hr_policy_agent/1",
    eval_dataset_table="rodrigo_catalog_dev.agents.hr_policy_v1_eval",
    profile="default_internal",
)
display(results.tables["eval_results"])
```

**Perfis disponíveis:**

| Perfil | Scorers | Uso recomendado |
|--------|---------|-----------------|
| `default_internal` | Safety, Correctness, RelevanceToQuery | Agentes internos (RH, Financeiro, etc.) |
| `support_external` | Safety, Correctness, RelevanceToQuery + Guidelines de negócio | Agentes com contato externo (suporte ao cliente) |

**Adicionando um perfil customizado** (feito pela Eng. de Plataforma em `eval_profiles.py`):

```python
PROFILES["hr_analytics"] = [
    Safety(),
    RelevanceToQuery(),
    Guidelines(name="turnover_rules", guidelines=["Sempre apresente intervalo de confiança.", ...]),
]
```

---

### `certification.py` — Fluxo de Certificação

Controla o ciclo de vida dos agentes: do desenvolvimento à produção.

```
SANDBOX  ──────────────►  UNDER_REVIEW  ──────────────►  CORPORATE
  │         EVAL ok            │         Aprovação Eng.       │
  │         + PR               │         Plataforma           │
  │                            │                              │
dev only                dev + staging               dev + staging + prod
50 req/dia              100 req/dia                 sem limite
audit 100%              audit 100%                  audit 10%
```

```python
from corp_agent_framework.certification import (
    AgentTier, CertificationRecord, TIER_POLICIES,
    check_access, promote, deprecate,
)

# Criar registro
cert = CertificationRecord(
    agent_id="hr-policy-v1",
    current_tier=AgentTier.SANDBOX,
    submitted_by="dev@empresa.com",
    eval_run_id="<mlflow-run-id>",
    eval_passed=True,
)

# Promover (apenas Eng. de Plataforma)
cert = promote(cert, reviewed_by="platform-eng@empresa.com", notes="EVAL passou.")

# Verificar acesso antes de servir
allowed, reason = check_access(AgentTier.CORPORATE, environment="prod", requests_today=150)
# → (True, "Access granted.")

# Deprecar
cert = deprecate(cert, reviewed_by="platform-eng@empresa.com", notes="Substituído por v2.")
```

**Políticas por tier:**

| Tier | Ambientes | Limite/dia | Auditoria |
|------|-----------|-----------|-----------|
| `SANDBOX` | dev | 50 req | 100% das chamadas |
| `UNDER_REVIEW` | dev, staging | 100 req | 100% das chamadas |
| `CORPORATE` | dev, staging, prod | sem limite | sampling 10% |
| `DEPRECATED` | nenhum | 0 | — |

---

## Tabela `agents_config`

A tabela central que configura todos os agentes. Um único endpoint serve N agentes — cada chamada passa o `agent_id` e o runtime carrega a config correspondente.

**Criar a tabela** (executar uma vez no workspace):

```sql
-- sql/agents_config.sql
CREATE TABLE IF NOT EXISTS rodrigo_catalog_dev.agents.agents_config (
  agent_id               STRING NOT NULL,
  agent_name             STRING NOT NULL,
  agent_type             STRING NOT NULL,   -- 'qa_docs' | 'data_assistant' | 'conversational'
  owner_principal        STRING NOT NULL,
  description            STRING,
  sources_volumes        ARRAY<STRING>,
  sources_vector_indexes ARRAY<STRING>,
  sources_genie_spaces   ARRAY<STRING>,
  tools_enabled          ARRAY<STRING>,     -- nomes no ToolRegistry
  prompt_name            STRING,            -- UC path: catalog.schema.agent_id
  prompt_alias           STRING,            -- 'dev' | 'staging' | 'prod'
  instructions           STRING,
  eval_profile           STRING,
  eval_dataset_table     STRING,
  min_safety_score       DOUBLE,
  min_correctness_score  DOUBLE,
  model                  STRING,            -- endpoint LLM (ex: 'databricks-claude-sonnet-4-6')
  runtime_mode           STRING,
  environment            STRING,
  status                 STRING,            -- 'draft' | 'evaluating' | 'approved' | 'deployed'
  created_at             TIMESTAMP,
  created_by             STRING,
  updated_at             TIMESTAMP,
  updated_by             STRING
);
```

**Inserir um agente:**

```sql
INSERT INTO rodrigo_catalog_dev.agents.agents_config (
  agent_id, agent_name, agent_type, owner_principal,
  tools_enabled, prompt_name, prompt_alias,
  eval_profile, min_safety_score, model, runtime_mode, environment, status,
  created_at, created_by, updated_at, updated_by
) VALUES (
  'meu-agente-v1', 'Meu Agente', 'qa_docs', 'meu-time@empresa.com',
  ARRAY['minha_tool'], 'rodrigo_catalog_dev.agents.meu-agente-v1', 'dev',
  'default_internal', 0.8, 'databricks-claude-sonnet-4-6',
  'config-driven-single-endpoint', 'dev', 'draft',
  current_timestamp(), 'dev@empresa.com', current_timestamp(), 'dev@empresa.com'
);
```

---

## Instalação

### Em notebooks Databricks (consumers)

O wheel é publicado pela Eng. de Plataforma no Volume `rodrigo_catalog_dev.agents.libs`:

```python
%pip install -q --no-deps /Volumes/rodrigo_catalog_dev/agents/libs/corp_agent_framework-0.3.12-py3-none-any.whl
dbutils.library.restartPython()
```

### Desenvolvimento local (Eng. de Plataforma)

```bash
git clone <repo>
cd corp-agent-framework
pip install -e ".[dev]"
```

---

## Publicar nova versão (Eng. de Plataforma)

```bash
# 1. Bump de versão em pyproject.toml: version = "0.X.Y"

# 2. Build do wheel
python -m build --wheel --outdir dist/

# 3. Upload para o Volume via Databricks CLI
databricks fs cp dist/corp_agent_framework-0.X.Y-py3-none-any.whl \
  dbfs:/Volumes/rodrigo_catalog_dev/agents/libs/corp_agent_framework-0.X.Y-py3-none-any.whl \
  -p <profile> --overwrite

# 4. Comunicar aos times de domínio para atualizar o pip install nos notebooks
```

---

## Estrutura do projeto

```
corp-agent-framework/
│
├── src/corp_agent_framework/
│   ├── base_agent.py          # CorpAgent — base class com MLflow Tracing
│   ├── runtime_config_agent.py# ConfigDrivenAgent — runtime principal
│   ├── config_loader.py       # AgentConfigLoader — lê agents_config via SQL
│   ├── tools.py               # ToolRegistry + ToolSpec
│   ├── prompts.py             # register_prompt / load_prompt
│   ├── eval_profiles.py       # Perfis de EVAL + run_eval()
│   └── certification.py       # AgentTier, CertificationRecord, promote(), check_access()
│
├── sql/
│   └── agents_config.sql      # DDL da tabela central de configuração
│
├── notebooks/                 # Exemplos de uso (referência para times de domínio)
│   ├── 01_register_prompts_example.py
│   ├── 02_build_eval_dataset_example.py
│   ├── 03_run_eval_example.py
│   └── 04_deploy_config_driven_agent.py
│
└── pyproject.toml
```

---

## Exemplo de uso completo (time de domínio)

Um time de domínio cria um agente em **3 arquivos**:

**1. Operadores Semânticos** — regras de negócio:
```python
# meu_dominio/semantic_operators/regras.py
REGRAS_CONFIDENCIALIDADE = SemanticOperator(
    name="confidencialidade",
    severity="blocking",
    owner="meu-time",
    rules=["Nunca divulgue dados pessoais.", "..."],
)
```

**2. Agente factory** — registra e retorna `ConfigDrivenAgent`:
```python
# meu_dominio/agents/meu_agente.py
from corp_agent_framework.prompts import register_prompt
from corp_agent_framework.runtime_config_agent import ConfigDrivenAgent
from corp_agent_framework.tools import ToolRegistry, ToolSpec

AGENT_ID   = "meu-agente-v1"
PROMPT_NAME = f"rodrigo_catalog_dev.agents.{AGENT_ID}"

def register_tools():
    ToolRegistry.register(ToolSpec(name="minha_tool", kind="mcp_vector_search", ref="https://..."))

def register_prompt_meu_agente(environment="dev"):
    register_prompt(name=PROMPT_NAME, template="Você é...", alias=environment)
    return PROMPT_NAME

def setup_meu_agente(config_table="rodrigo_catalog_dev.agents.agents_config", warehouse_id=None):
    register_tools()
    return ConfigDrivenAgent(config_table=config_table, warehouse_id=warehouse_id)
```

**3. SQL seed** — linha em `agents_config`:
```sql
INSERT INTO rodrigo_catalog_dev.agents.agents_config (...) VALUES ('meu-agente-v1', ...);
```

Depois: executar notebooks `01 → SQL seed → 02 → 03 → 04`. O agente é servido automaticamente pelo endpoint existente, sem novo deploy.

---

## Autenticação no Model Serving

O `ConfigDrivenAgent` usa `WorkspaceClient` para chamar o SQL Warehouse (ler `agents_config` e `tools_config`) e `MlflowClient` para carregar prompts do Prompt Registry. No container de serving, as credenciais devem ser injetadas explicitamente — o SDK não usa Azure MSI por padrão.

**Configuração obrigatória no endpoint** (via `environment_vars` em `ServedEntityInput`):

```python
environment_vars={
    "DATABRICKS_HOST":  "{{secrets/corp-agent-framework/workspace-host}}",
    "DATABRICKS_TOKEN": "{{secrets/corp-agent-framework/serving-pat}}",
}
```

**Criar os secrets** (uma vez, via Databricks CLI):

```bash
# Criar o secret scope (se ainda não existir)
databricks secrets create-scope corp-agent-framework

# Conceder leitura a todos os usuários do workspace
databricks secrets put-acl corp-agent-framework users READ

# Armazenar os valores
databricks secrets put-secret corp-agent-framework workspace-host \
  --string-value "https://<workspace>.azuredatabricks.net"
databricks secrets put-secret corp-agent-framework serving-pat
# (digitar o PAT quando solicitado)
```

O `WorkspaceClient` é construído com `auth_type="pat"` quando ambas as variáveis estão presentes, evitando fallback para Azure MSI (que não tem permissões UC).

---

## Referências

- [MLflow ResponsesAgent](https://mlflow.org/docs/latest/llms/responses-agent/index.html)
- [MLflow Prompt Registry](https://mlflow.org/docs/latest/llms/prompt-registry/index.html)
- [MLflow GenAI Evaluate](https://mlflow.org/docs/latest/llms/llm-evaluate/index.html)
- [Databricks Model Serving](https://docs.databricks.com/machine-learning/model-serving/index.html)
- [Databricks AI Gateway](https://docs.databricks.com/en/ai-gateway/index.html)
- [MCP no Databricks](https://docs.databricks.com/en/generative-ai/agent-framework/mcp.html)
