-- Global guardrail defaults for all agents in a domain.
-- Each domain has its own guardrails_defaults table in its Lakebase schema.
-- Agents can override or disable these via agents_config.guardrails_config.

CREATE TABLE IF NOT EXISTS guardrails_defaults (
    stage       TEXT NOT NULL,                      -- input | output | tool
    name        TEXT NOT NULL,                      -- guardrail identifier (e.g. 'pii_detector')
    action      TEXT NOT NULL DEFAULT 'block',      -- block | sanitize | warn | log
    params      JSONB DEFAULT '{}',                 -- guardrail-specific parameters
    enabled     BOOLEAN NOT NULL DEFAULT true,
    priority    INT NOT NULL DEFAULT 0,             -- execution order (lower = first)
    description TEXT,                               -- human-readable description
    created_at  TIMESTAMPTZ DEFAULT now(),
    updated_at  TIMESTAMPTZ DEFAULT now(),
    CONSTRAINT pk_guardrails_defaults PRIMARY KEY (stage, name)
);

-- Default guardrails
INSERT INTO guardrails_defaults (stage, name, action, params, priority, description) VALUES
    ('input',  'pii_detector',      'block',    '{}', 0, 'Blocks messages containing PII (CPF, email, phone, credit card)'),
    ('input',  'prompt_injection',   'block',    '{}', 1, 'Blocks common prompt injection attempts'),
    ('output', 'pii_scrubber',       'sanitize', '{}', 0, 'Redacts PII from agent responses')
ON CONFLICT (stage, name) DO NOTHING;
