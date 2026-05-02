# Por que usar o corp-agent-framework?

> Por que o desenvolvedor usaria o framework ao invés de construir o próprio agente? O que a empresa ganha com isso?

Os ganhos estão em três camadas:

---

## 1. Governança sem atrito

Sem o framework, cada time implementa regras de confidencialidade, LGPD e uso responsável de dados do jeito que quiser — ou esquece. Com o framework, as regras (`CONFIDENTIALITY_RULES`, `TURNOVER_ANALYSIS_RULES`) são definidas uma vez pelo time de compliance e injetadas automaticamente em todos os agentes que as declaram. Mudar a regra uma vez atualiza todos os agentes.

## 2. O time de domínio não precisa saber de infra

O time de RH não sabe (nem precisa saber) como funciona Model Serving, MLflow, UC, Docker, scaling. Eles só:

1. Escrevem um prompt
2. Inserem uma linha em `agents_config`
3. Aguardam aprovação da Plataforma

O agente entra em produção sem nenhum código novo de deploy. Sem o framework, cada time precisaria de um engenheiro de ML para subir o próprio endpoint.

## 3. Um endpoint, N agentes — com ciclo de vida controlado

Sem o framework, 10 times de domínio = 10 endpoints = 10 modelos registrados = 10 configurações de secrets = 10 pipelines de deploy. Com o framework, são apenas linhas em uma tabela. O ciclo de vida (`draft → eval_passed → active → deprecated`) garante que nenhum agente vai a produção sem ter passado por avaliação.

---

## O que a empresa ganha objetivamente

| Sem framework | Com framework |
|---|---|
| Cada time sobe seu endpoint | Plataforma gerencia 1 endpoint |
| Regras de compliance ad-hoc | Semantic operators versionados e testados |
| Tracing e observabilidade opcionais | Tracing automático em todo agente |
| Aprovação manual informal | Fluxo de certificação auditável |
| Custo N × endpoint | Custo de 1 endpoint com scale-to-zero |

O framework transforma "cada time faz do seu jeito" em uma plataforma de agentes corporativa — onde a Plataforma controla o que entra em produção e os times de domínio controlam o comportamento.
