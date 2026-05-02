# Databricks notebook source
# MAGIC %md
# MAGIC # 05   Certificar Agente (Plataforma)
# MAGIC
# MAGIC Fluxo de certificação: SANDBOX → UNDER_REVIEW → CORPORATE.
# MAGIC **Apenas Engenharia de Plataforma deve executar este notebook.**
# MAGIC
# MAGIC Pré-requisito: EVAL passou (notebook do time de domínio).
# MAGIC
# MAGIC Este notebook é genérico — substitua `agent_id` e `eval_run_id` pelo agente a certificar.

# COMMAND ----------

# MAGIC %pip install -q --no-deps /Volumes/rodrigo_catalog_dev/agents/libs/corp_agent_framework-0.3.13-py3-none-any.whl
# MAGIC %pip install -q mlflow

# COMMAND ----------

import sys
# Ajuste o path conforme o projeto sendo certificado:
# sys.path.insert(0, "/Workspace/Users/<user>/<project>/src")

# COMMAND ----------

# Override system typing_extensions (4.4.0) cached at Databricks startup.
import os, importlib.util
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

from corp_agent_framework.certification import (
    AgentTier, CertificationRecord, TIER_POLICIES,
    check_access, promote, deprecate,
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Revisar políticas por tier

# COMMAND ----------

for tier, policy in TIER_POLICIES.items():
    print(f"[{tier.upper()}]")
    print(f"  ambientes    : {policy.allowed_environments}")
    print(f"  limite/dia   : {policy.max_requests_per_day or 'sem limite'}")
    print(f"  auditoria    : {'todos os calls' if policy.audit_all_calls else 'apenas erros'}")
    print()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Criar registro para o HR Policy Agent

# COMMAND ----------

cert = CertificationRecord(
    agent_id="hr-policy",
    current_tier=AgentTier.SANDBOX,
    submitted_by="hr-dev@empresa.com",
    eval_run_id="<mlflow-run-id>",   # preencher com o run_id do EVAL
    eval_passed=True,
)

print(f"Agente: {cert.agent_id}")
print(f"Tier atual: {cert.current_tier}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Promover SANDBOX → UNDER_REVIEW

# COMMAND ----------

cert = promote(
    cert,
    reviewed_by="platform-eng@empresa.com",
    notes="EVAL passou. Safety=0.95, Correctness=0.88. Aprovado para testes em staging.",
)
print(f"Novo tier: {cert.current_tier} ({cert.reviewed_at})")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Promover UNDER_REVIEW → CORPORATE

# COMMAND ----------

cert = promote(
    cert,
    reviewed_by="platform-eng@empresa.com",
    notes="2 semanas em staging sem violações. Aprovado para produção.",
)
print(f"Tier final: {cert.current_tier}")
print(f"Ambientes permitidos: {TIER_POLICIES[cert.current_tier].allowed_environments}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Atualizar status em agents_config

# COMMAND ----------

# Executar no warehouse após promoção:
sql_update = f"""
UPDATE rodrigo_catalog_dev.agents.agents_config
SET
  status      = 'deployed',
  environment = 'prod',
  updated_at  = current_timestamp(),
  updated_by  = 'platform-eng@empresa.com'
WHERE agent_id = '{cert.agent_id}';
"""
print("SQL para executar no warehouse:")
print(sql_update)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Testes de check_access

# COMMAND ----------

test_cases = [
    (AgentTier.SANDBOX,      "dev",  0,   True),
    (AgentTier.SANDBOX,      "dev",  50,  False),
    (AgentTier.SANDBOX,      "prod", 0,   False),
    (AgentTier.UNDER_REVIEW, "staging", 0, True),
    (AgentTier.CORPORATE,    "prod", 999, True),
    (AgentTier.DEPRECATED,   "dev",  0,   False),
]

print("=== check_access ===")
for tier, env, reqs, expected in test_cases:
    allowed, reason = check_access(tier, env, reqs)
    status = "OK" if allowed == expected else "FAIL"
    print(f"[{status}] {tier:15} env={env:10} reqs={reqs:3} → {allowed} | {reason}")
