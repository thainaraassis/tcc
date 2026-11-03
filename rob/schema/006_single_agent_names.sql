-- Migration 005 was already applied: preserve it and rename its tables here.
-- Historical run.strategy and JSON snapshots retain their original values.
ALTER TABLE agent_job RENAME TO single_agent_job;
ALTER TABLE agent_event RENAME TO single_agent_event;
DROP INDEX agent_event_task;
CREATE INDEX single_agent_event_task ON single_agent_event(task_id,id);
