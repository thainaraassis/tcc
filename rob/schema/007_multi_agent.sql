-- Additive persistence only; this migration does not enable model execution.
CREATE TABLE multi_agent_job (
    task_id INTEGER PRIMARY KEY REFERENCES prompt_job(task_id),
    policy_json TEXT NOT NULL CHECK (json_valid(policy_json)),
    definition_json TEXT NOT NULL CHECK (json_valid(definition_json)),
    definition_sha256 TEXT NOT NULL,
    input_sha256 TEXT NOT NULL,
    candidate_order_json TEXT NOT NULL CHECK (
        candidate_order_json IN ('["reviewer_a","reviewer_b"]','["reviewer_b","reviewer_a"]')
    ),
    phase TEXT NOT NULL DEFAULT 'prepared' CHECK (
        phase IN ('prepared','reviewer_a','reviewer_b','adjudicator','finalizing','finished')
    ),
    cancel_requested INTEGER NOT NULL DEFAULT 0 CHECK (cancel_requested IN (0,1)),
    deadline_at TEXT,
    final_candidate_sha256 TEXT,
    CHECK (final_candidate_sha256 IS NULL OR phase='finished')
);

CREATE TABLE multi_agent_participant (
    id INTEGER PRIMARY KEY,
    task_id INTEGER NOT NULL REFERENCES multi_agent_job(task_id),
    role TEXT NOT NULL CHECK (role IN ('reviewer_a','reviewer_b','adjudicator')),
    state TEXT NOT NULL DEFAULT 'pending' CHECK (
        state IN ('pending','running','completed','failed','cancelled','skipped')
    ),
    checkpoint_json TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(checkpoint_json)),
    result_json TEXT CHECK (result_json IS NULL OR json_valid(result_json)),
    report_json TEXT CHECK (report_json IS NULL OR json_valid(report_json)),
    candidate_sha256 TEXT,
    stop_reason TEXT,
    started_at TEXT,
    finished_at TEXT,
    UNIQUE (task_id,role),
    UNIQUE (task_id,id),
    CHECK (state!='completed' OR (
        result_json IS NOT NULL AND report_json IS NOT NULL AND candidate_sha256 IS NOT NULL
        AND finished_at IS NOT NULL
    ))
);
CREATE UNIQUE INDEX multi_agent_one_running ON multi_agent_participant(task_id)
    WHERE state='running';

CREATE TABLE multi_agent_event (
    id INTEGER PRIMARY KEY,
    task_id INTEGER NOT NULL REFERENCES multi_agent_job(task_id),
    participant_id INTEGER,
    kind TEXT NOT NULL,
    payload_json TEXT NOT NULL CHECK (json_valid(payload_json)),
    created_at TEXT NOT NULL,
    FOREIGN KEY (task_id,participant_id) REFERENCES multi_agent_participant(task_id,id)
);
CREATE INDEX multi_agent_event_task ON multi_agent_event(task_id,id);

ALTER TABLE llm_call ADD COLUMN multi_agent_participant_id INTEGER
    REFERENCES multi_agent_participant(id);
CREATE INDEX llm_call_multi_agent_participant ON llm_call(multi_agent_participant_id)
    WHERE multi_agent_participant_id IS NOT NULL;
CREATE UNIQUE INDEX llm_call_multi_agent_attempt ON llm_call(run_id,attempt)
    WHERE multi_agent_participant_id IS NOT NULL;

-- Ownership must be present BEFORE dispatch, not attached after an untracked call.
CREATE TRIGGER llm_call_multi_agent_insert BEFORE INSERT ON llm_call BEGIN
    SELECT RAISE(ABORT,'Chamada multiagente sem participante.')
    WHERE NEW.multi_agent_participant_id IS NULL
      AND EXISTS (SELECT 1 FROM run WHERE id=NEW.run_id AND strategy='multi_agent');
    SELECT RAISE(ABORT,'Vínculo ou estado inválido para chamada multiagente.')
    WHERE NEW.multi_agent_participant_id IS NOT NULL AND NOT EXISTS (
        SELECT 1 FROM multi_agent_participant p
        JOIN multi_agent_job m ON m.task_id=p.task_id
        JOIN prompt_job j ON j.task_id=p.task_id
        JOIN task t ON t.id=p.task_id JOIN run r ON r.id=t.run_id
        WHERE p.id=NEW.multi_agent_participant_id AND t.run_id=NEW.run_id
          AND j.document_id=NEW.document_id AND r.strategy='multi_agent'
          AND r.kind='experiment' AND r.split='dev' AND r.state='running'
          AND t.state='running' AND p.state='running' AND m.phase=p.role
          AND m.cancel_requested=0 AND NEW.cache_hit=0
    );
    SELECT RAISE(ABORT,'Tentativa multiagente fora de sequência.')
    WHERE NEW.multi_agent_participant_id IS NOT NULL AND (
        NEW.attempt IS NULL OR NEW.attempt !=
        (SELECT COALESCE(MAX(attempt),0)+1 FROM llm_call WHERE run_id=NEW.run_id)
    );
END;

-- Settlement after cancellation is allowed, reassignment to another owner is not.
CREATE TRIGGER llm_call_multi_agent_owner_update
BEFORE UPDATE OF multi_agent_participant_id,run_id,document_id,attempt ON llm_call
WHEN (OLD.multi_agent_participant_id IS NOT NULL OR NEW.multi_agent_participant_id IS NOT NULL
      OR EXISTS (SELECT 1 FROM run WHERE id=NEW.run_id AND strategy='multi_agent'))
 AND (OLD.multi_agent_participant_id IS NOT NEW.multi_agent_participant_id
      OR OLD.run_id IS NOT NEW.run_id OR OLD.document_id IS NOT NEW.document_id
      OR OLD.attempt IS NOT NEW.attempt)
BEGIN
    SELECT RAISE(ABORT,'Não é permitido alterar a origem de uma chamada multiagente.');
END;
