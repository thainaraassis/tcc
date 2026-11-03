-- Additive agent state; the existing ledger remains the accounting authority.
CREATE TABLE agent_job (
    task_id INTEGER PRIMARY KEY REFERENCES task(id),
    policy_json TEXT NOT NULL,
    tools_json TEXT NOT NULL,
    definition_sha256 TEXT NOT NULL,
    cancel_requested INTEGER NOT NULL DEFAULT 0 CHECK (cancel_requested IN (0,1)),
    checkpoint_json TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE agent_event (
    id INTEGER PRIMARY KEY,
    task_id INTEGER NOT NULL REFERENCES agent_job(task_id),
    kind TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX agent_event_task ON agent_event(task_id,id);
-- Legacy text_strategy='bm25_selection' means selected text. This field records
-- the agent's exact selection mode and coverage instead of claiming full input.
ALTER TABLE llm_call ADD COLUMN coverage_json TEXT;
