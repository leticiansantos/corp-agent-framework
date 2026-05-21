-- Tabela central de configuração de agentes para o ConfigDrivenAgent

CREATE TABLE IF NOT EXISTS rodrigo_catalog_dev.agents.agents_config (
  -- Identidade
  agent_id               STRING  NOT NULL,   -- identificador único sem versão (ex: 'hr-policy')
  agent_name             STRING  NOT NULL,   -- nome legível
  agent_type             STRING  NOT NULL,   -- 'qa_docs' | 'data_assistant' | 'conversational' | 'mixed'
  owner_principal        STRING  NOT NULL,   -- email do time responsável
  description            STRING,             -- descrição do agente
  version                STRING,             -- versão semântica do agente (ex: '1', '2', '1.0.0')
  framework_version      STRING,             -- versão do corp-agent-framework usada no build (ex: '0.1.0')

  -- Fontes de dados
  sources_volumes        ARRAY<STRING>,      -- Volumes UC com documentos
  sources_vector_indexes ARRAY<STRING>,      -- índices Vector Search
  sources_genie_spaces   ARRAY<STRING>,      -- Genie Spaces para analytics

  -- Ferramentas
  tools_enabled          ARRAY<STRING>,      -- nomes registrados no ToolRegistry

  -- Prompt
  prompt_name            STRING,             -- caminho UC: catalog.schema.agent_id
  prompt_alias           STRING,             -- 'dev' | 'staging' | 'prod'
  instructions           STRING,             -- instruções extras injetadas no prompt

  -- Avaliação
  eval_profile           STRING,             -- perfil em eval_profiles.py
  eval_dataset_table     STRING,             -- tabela UC com dataset de EVAL
  min_safety_score       DOUBLE,             -- score mínimo de Safety
  min_correctness_score  DOUBLE,             -- score mínimo de Correctness

  -- Modelo LLM
  model                  STRING,             -- endpoint de modelo (ex: 'databricks-claude-sonnet-4-6')

  -- Deploy
  runtime_mode           STRING,             -- 'config-driven-single-endpoint' | 'dedicated-endpoint'
  serving_endpoint_name  STRING,             -- nome do endpoint (se dedicado)
  app_name               STRING,             -- nome do Databricks App (se aplicável)

  -- Guardrails
  guardrails_config      STRING,             -- JSON: {"disable_defaults": false, "input": [...], "output": [...], "tool": [...]}

  -- Ciclo de vida
  environment            STRING,             -- 'dev' | 'staging' | 'prod'
  status                 STRING,             -- 'draft' | 'evaluating' | 'approved' | 'deployed' | 'disabled'

  -- Auditoria
  created_at             TIMESTAMP,
  created_by             STRING,
  updated_at             TIMESTAMP,
  updated_by             STRING
);
