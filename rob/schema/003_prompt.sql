-- Prompt runs pin the actual Markdown separately from the legacy consolidated text.
CREATE TABLE prompt_job (
    task_id INTEGER PRIMARY KEY REFERENCES task(id),
    document_id INTEGER NOT NULL REFERENCES document(id),
    variant TEXT NOT NULL,
    scope TEXT NOT NULL,
    repetition INTEGER NOT NULL CHECK (repetition BETWEEN 0 AND 2),
    input_json TEXT NOT NULL,
    config_json TEXT NOT NULL
);
CREATE TABLE prompt_evidence (
    id INTEGER PRIMARY KEY,
    machine_judgement_id INTEGER NOT NULL REFERENCES machine_judgement(id),
    ordinal INTEGER NOT NULL,
    evidence_json TEXT NOT NULL,
    UNIQUE(machine_judgement_id,ordinal)
);
ALTER TABLE machine_judgement ADD COLUMN missing_information TEXT NOT NULL DEFAULT '[]';
ALTER TABLE llm_call ADD COLUMN request_json TEXT;
ALTER TABLE llm_call ADD COLUMN response_json TEXT;
ALTER TABLE llm_call ADD COLUMN accounting_state TEXT;
ALTER TABLE llm_call ADD COLUMN budget_charge REAL NOT NULL DEFAULT 0;
UPDATE llm_call SET budget_charge=COALESCE(cost_usd,0),
    accounting_state=CASE WHEN cost_usd IS NULL AND cache_hit=0 THEN 'unknown' ELSE 'settled' END;
-- Global across reviews, restarts, variants and repetitions. Never reset per run.
CREATE TABLE prompt_budget (
    id INTEGER PRIMARY KEY CHECK (id=1),
    cap_usd REAL NOT NULL CHECK (cap_usd > 0 AND cap_usd <= 20)
);
INSERT INTO prompt_budget VALUES (1,18.0);
