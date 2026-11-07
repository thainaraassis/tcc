"""Transactional multi-agent persistence; no model calls or automatic resumption."""

import json
import sqlite3
from datetime import datetime, timedelta
from typing import Any

from rob import data
from rob.domain import Domain
from rob.judgement.contracts import Answer
from rob.judgement.input import ArticleInput
from rob.judgement.multi_agent_contracts import (
    MultiAgentCallContext,
    MultiAgentPolicy,
    ParticipantRole,
)
from rob.judgement.multi_agent_review import (
    CheckedAdjudication,
    check_adjudication,
    final_comparison,
    input_digest,
    make_context,
    technical_projection,
)
from rob.judgement.prompt import prompt_hash
from rob.judgement.publication import insert_answer
from rob.judgement.single_agent_review import check_assessment
from rob.model.cache import canonical_json

ROLES: tuple[ParticipantRole, ...] = ("reviewer_a", "reviewer_b", "adjudicator")


def _job(connection: sqlite3.Connection, task_id: int) -> sqlite3.Row:
    row: sqlite3.Row | None = connection.execute(
        "SELECT m.*,t.run_id,t.state AS task_state,t.review_id,t.article_id,"
        "j.document_id,j.input_json,j.scope,j.config_json,j.repetition FROM multi_agent_job m "
        "JOIN task t ON t.id=m.task_id JOIN prompt_job j ON j.task_id=t.id WHERE t.id=?",
        (task_id,),
    ).fetchone()
    if row is None:
        raise ValueError("Execução multiagente não encontrada.")
    return row


def _participant(connection: sqlite3.Connection, task_id: int, role: str) -> sqlite3.Row:
    row: sqlite3.Row | None = connection.execute(
        "SELECT * FROM multi_agent_participant WHERE task_id=? AND role=?", (task_id, role)
    ).fetchone()
    if row is None:
        raise ValueError("Participante não encontrado nesta execução.")
    return row


def _event(
    connection: sqlite3.Connection,
    task_id: int,
    participant_id: int | None,
    kind: str,
    payload: dict[str, Any],
) -> None:
    connection.execute(
        "INSERT INTO multi_agent_event (task_id,participant_id,kind,payload_json,created_at) "
        "VALUES (?,?,?,?,?)",
        (task_id, participant_id, kind, canonical_json(payload), data.now()),
    )


def _active(job: sqlite3.Row) -> None:
    _policy(job)
    if job["task_state"] not in {"pending", "running"} or job["cancel_requested"]:
        raise ValueError("A execução foi encerrada ou recebeu pedido de cancelamento.")
    if job["deadline_at"] and datetime.fromisoformat(data.now()) >= datetime.fromisoformat(
        job["deadline_at"]
    ):
        raise ValueError("O prazo da execução multiagente foi esgotado.")


def _policy(job: sqlite3.Row) -> MultiAgentPolicy:
    """Reject stale or modified definitions rather than reinterpret saved limits."""
    policy = MultiAgentPolicy.model_validate_json(job["policy_json"])
    definition = json.loads(job["definition_json"])
    if (
        prompt_hash(job["definition_json"]) != job["definition_sha256"]
        or definition["policy"] != policy.model_dump(mode="json")
        or definition["config"] != json.loads(job["config_json"])
        or definition["candidate_order"] != json.loads(job["candidate_order_json"])
        or definition["input_sha256"] != job["input_sha256"]
        or definition["scope"] != job["scope"]
        or definition["repetition"] != job["repetition"]
    ):
        raise ValueError("A definição foi alterada após a preparação; crie uma nova execução.")
    return policy


def remaining_seconds(job: sqlite3.Row, participant: sqlite3.Row) -> float:
    """Both deadlines include waits; remaining time never transfers between roles."""
    policy = _policy(job)
    role: ParticipantRole = participant["role"]
    deadline = min(
        datetime.fromisoformat(job["deadline_at"]),
        datetime.fromisoformat(participant["started_at"])
        + timedelta(seconds=policy.limits(role).max_seconds),
    )
    remaining = (deadline - datetime.fromisoformat(data.now())).total_seconds()
    if remaining <= 0:
        raise ValueError("O prazo do participante ou da execução foi esgotado.")
    return remaining


def _input(job: sqlite3.Row) -> ArticleInput:
    article = ArticleInput.restore(job["input_json"])
    if input_digest(article, job["scope"]) != job["input_sha256"]:
        raise ValueError("A entrada foi alterada após a preparação.")
    return article


def definition_snapshot(
    article: ArticleInput,
    scope: str,
    corpus_version: str,
    repetition: int,
    config: dict[str, Any],
    policy: dict[str, Any],
    definition: dict[str, Any],
) -> str:
    """Share the exact frozen envelope between read-only preparation and enrollment."""
    digest = input_digest(article, scope)
    order_hash = prompt_hash(
        canonical_json(["candidate-order-v1", corpus_version, digest, repetition])
    )
    order = list(ROLES[:2])
    if int(order_hash[:2], 16) % 2:
        order.reverse()
    return canonical_json(
        {
            "definition": definition,
            "policy": policy,
            "input_sha256": digest,
            "candidate_order": order,
            "config": config,
            "scope": scope,
            "corpus_version": corpus_version,
            "repetition": repetition,
        }
    )


def enroll(
    connection: sqlite3.Connection,
    task_id: int,
    *,
    policy: dict[str, Any],
    definition: dict[str, Any],
) -> None:
    """Enroll all three roles in the caller's preparation transaction.

    The public preparation layer additionally validates prompt/tool definitions,
    model capabilities and the first requests before calling this internal method.
    """
    if not connection.in_transaction:
        raise ValueError("A preparação exige uma transação aberta.")
    row = connection.execute(
        "SELECT t.*,j.input_json,j.scope,j.config_json,j.document_id,j.repetition,"
        "r.kind AS run_kind,r.strategy,r.state AS run_state,r.split,r.corpus_version,"
        "r.cost_cap_usd "
        "FROM task t JOIN run r ON r.id=t.run_id JOIN prompt_job j ON j.task_id=t.id "
        "WHERE t.id=?",
        (task_id,),
    ).fetchone()
    checked_policy = MultiAgentPolicy.model_validate(policy)
    policy = checked_policy.model_dump(mode="json")
    if (
        row is None
        or row["kind"] != "judge"
        or row["state"] != "pending"
        or row["run_state"] != "pending"
        or row["strategy"] != "multi_agent"
        or row["run_kind"] != "experiment"
        or row["split"] != "dev"
        or not row["corpus_version"]
        or set(json.loads(row["domains"])) != set(Domain)
    ):
        raise ValueError("A preparação exige uma execução experimental dev dos sete domínios.")
    global_cap = connection.execute("SELECT cap_usd FROM prompt_budget WHERE id=1").fetchone()[0]
    if (
        row["cost_cap_usd"] != checked_policy.cost_cap_usd
        or checked_policy.cost_cap_usd > global_cap
    ):
        raise ValueError("O teto registrado deve coincidir com a política e caber no teto global.")
    if (
        connection.execute("SELECT count(*) FROM task WHERE run_id=?", (row["run_id"],)).fetchone()[
            0
        ]
        != 1
    ):
        raise ValueError("Cada execução multiagente exige uma única tarefa.")
    if not connection.execute(
        "SELECT 1 FROM article a JOIN document d ON d.article_id=a.id "
        "JOIN corpus_split s ON s.study_id=a.study_id WHERE a.id=? AND d.id=? "
        "AND s.corpus_version=? AND s.split='dev'",
        (row["article_id"], row["document_id"], row["corpus_version"]),
    ).fetchone():
        raise ValueError("O artigo deve pertencer ao conjunto dev informado.")
    article = ArticleInput.restore(row["input_json"])
    snapshot = definition_snapshot(
        article,
        row["scope"],
        row["corpus_version"],
        row["repetition"],
        json.loads(row["config_json"]),
        policy,
        definition,
    )
    envelope = json.loads(snapshot)
    connection.execute(
        "INSERT INTO multi_agent_job (task_id,policy_json,definition_json,definition_sha256,"
        "input_sha256,candidate_order_json) VALUES (?,?,?,?,?,?)",
        (
            task_id,
            canonical_json(policy),
            snapshot,
            prompt_hash(snapshot),
            envelope["input_sha256"],
            canonical_json(envelope["candidate_order"]),
        ),
    )
    connection.executemany(
        "INSERT INTO multi_agent_participant (task_id,role) VALUES (?,?)",
        [(task_id, role) for role in ROLES],
    )
    _event(connection, task_id, None, "prepared", {"definition_sha256": prompt_hash(snapshot)})


def snapshot(database: data.Database, task_id: int) -> dict[str, Any]:
    """Return a consistent controller/audit view, not an agent's model context."""
    with database.write() as connection:
        return {
            "job": dict(_job(connection, task_id)),
            "participants": [dict(_participant(connection, task_id, role)) for role in ROLES],
            "events": [
                dict(row)
                for row in connection.execute(
                    "SELECT * FROM multi_agent_event WHERE task_id=? ORDER BY id", (task_id,)
                )
            ],
        }


def start_participant(database: data.Database, task_id: int, role: str) -> int:
    with database.write() as connection:
        job = _job(connection, task_id)
        _active(job)
        participant = _participant(connection, task_id, role)
        preceding = ROLES[: ROLES.index(role)]
        if participant["state"] != "pending" or any(
            _participant(connection, task_id, earlier)["state"] != "completed"
            for earlier in preceding
        ):
            raise ValueError("Os participantes devem iniciar na ordem A, B e adjudicador.")
        _input(job)
        stamp = data.now()
        if job["deadline_at"] is None:
            deadline = datetime.fromisoformat(stamp) + timedelta(
                seconds=json.loads(job["policy_json"])["max_seconds"]
            )
            connection.execute(
                "UPDATE multi_agent_job SET deadline_at=? WHERE task_id=?",
                (deadline.isoformat().replace("+00:00", "Z"), task_id),
            )
            connection.execute(
                "UPDATE task SET started_at=COALESCE(started_at,?),"
                "attempts=attempts+CASE WHEN state='pending' THEN 1 ELSE 0 END,"
                "state='running' WHERE id=?",
                (stamp, task_id),
            )
            connection.execute(
                "UPDATE run SET state='running',started_at=? WHERE id=?", (stamp, job["run_id"])
            )
        connection.execute("UPDATE multi_agent_job SET phase=? WHERE task_id=?", (role, task_id))
        connection.execute(
            "UPDATE multi_agent_participant SET state='running',started_at=? WHERE id=?",
            (stamp, participant["id"]),
        )
        _event(connection, task_id, participant["id"], "started", {})
        return int(participant["id"])


def record_event(
    database: data.Database,
    task_id: int,
    role: str,
    kind: str,
    payload: dict[str, Any],
    *,
    checkpoint: dict[str, Any] | None = None,
) -> None:
    """Append controller checks/invalidation/tool events; never overwrite history."""
    if kind.startswith("budget_"):
        raise ValueError("Eventos de consumo devem passar pelo controle de limites.")
    with database.write() as connection:
        job = _job(connection, task_id)
        _active(job)
        participant = _participant(connection, task_id, role)
        if participant["state"] != "running" or job["phase"] != role:
            raise ValueError("O participante não está em execução.")
        remaining_seconds(job, participant)
        _event(connection, task_id, participant["id"], kind, payload)
        if checkpoint is not None:
            connection.execute(
                "UPDATE multi_agent_participant SET checkpoint_json=? WHERE id=?",
                (canonical_json(checkpoint), participant["id"]),
            )


def _complete(
    connection: sqlite3.Connection,
    participant: sqlite3.Row,
    result_json: str,
    report: dict[str, Any],
    digest: str,
) -> None:
    connection.execute(
        "UPDATE multi_agent_participant SET state='completed',result_json=?,report_json=?,"
        "candidate_sha256=?,finished_at=?,checkpoint_json=? WHERE id=?",
        (
            result_json,
            canonical_json(report),
            digest,
            data.now(),
            canonical_json({"status": "confirmed", "candidate_sha256": digest}),
            participant["id"],
        ),
    )
    _event(
        connection,
        participant["task_id"],
        participant["id"],
        "confirmed",
        {
            "result": json.loads(result_json),
            "report": report,
            "candidate_sha256": digest,
        },
    )


def confirm_reviewer(
    database: data.Database,
    task_id: int,
    role: str,
    answer: Answer,
    candidate_sha256: str,
) -> None:
    """Persist a controller-confirmed reviewer candidate, rechecking it against saved input."""
    if role not in ROLES[:2]:
        raise ValueError("A adjudicação deve ser entregue pela publicação final.")
    with database.write() as connection:
        job = _job(connection, task_id)
        _active(job)
        participant = _participant(connection, task_id, role)
        if participant["state"] != "running" or job["phase"] != role:
            raise ValueError("O avaliador não está em execução.")
        remaining_seconds(job, participant)
        _within_limits(connection, job, participant)
        article = _input(job)
        raw = canonical_json(answer.model_dump())
        _, report = check_assessment(article, raw, {s.id for s in article.segments})
        if not report["can_submit"] or report["assessment_sha256"] != candidate_sha256:
            raise ValueError("A avaliação não corresponde à candidata validada.")
        remaining_seconds(job, participant)
        _complete(connection, participant, raw, report, candidate_sha256)


def publish(
    database: data.Database,
    task_id: int,
    candidate: CheckedAdjudication,
) -> CheckedAdjudication:
    """Atomically publish a controller-confirmed packet; retries of its hash are idempotent."""
    with database.write() as connection:
        job = _job(connection, task_id)
        participant = _participant(connection, task_id, "adjudicator")
        if job["task_state"] == "done":
            if (
                job["final_candidate_sha256"] != candidate.candidate_sha256
                or participant["result_json"] != candidate.package_json
            ):
                raise ValueError("A execução já foi concluída com outro resultado.")
            return CheckedAdjudication(participant["result_json"], participant["candidate_sha256"])
        _active(job)
        if participant["state"] != "running" or job["phase"] != "adjudicator":
            raise ValueError("O adjudicador não está em execução.")
        remaining_seconds(job, participant)
        article = _input(job)
        candidates = []
        reviewers = {}
        reports = {}
        for role in json.loads(job["candidate_order_json"]):
            reviewer = _participant(connection, task_id, role)
            if (
                reviewer["state"] != "completed"
                or prompt_hash(reviewer["result_json"]) != reviewer["candidate_sha256"]
            ):
                raise ValueError("A publicação exige os dois avaliadores confirmados.")
            candidates.append(Answer.model_validate_json(reviewer["result_json"]))
            reviewers[role] = candidates[-1]
            reports[role] = technical_projection(json.loads(reviewer["report_json"]))
        context = make_context(article, job["scope"], (candidates[0], candidates[1]))
        checked, report = check_adjudication(
            article, candidate.draft_json(), {s.id for s in article.segments}, context
        )
        if checked is None or checked != candidate:
            raise ValueError(
                "O pacote final não corresponde à entrada e às candidatas confirmadas."
            )
        if connection.execute(
            "SELECT 1 FROM llm_call WHERE run_id=? AND "
            "(accounting_state IS NULL OR accounting_state!='settled')",
            (job["run_id"],),
        ).fetchone():
            raise ValueError("Há cobrança pendente ou desconhecida nesta execução.")
        # Recheck the deadline after validation, immediately before writing the result.
        _active(job)
        remaining_seconds(job, participant)
        _within_limits(connection, job, participant)
        connection.execute(
            "UPDATE multi_agent_job SET phase='finalizing' WHERE task_id=?", (task_id,)
        )
        insert_answer(connection, job["run_id"], job["document_id"], article, checked.answer())
        _complete(connection, participant, checked.package_json, report, checked.candidate_sha256)
        _event(
            connection,
            task_id,
            participant["id"],
            "adjudication_comparison",
            {
                "candidate_order": json.loads(job["candidate_order_json"]),
                "domains": final_comparison(
                    reviewers["reviewer_a"], reviewers["reviewer_b"], checked.answer()
                ),
                "reviewer_reports": reports,
                "final_report": technical_projection(report["assessment_report"]),
            },
        )
        connection.execute(
            "UPDATE multi_agent_job SET phase='finished',final_candidate_sha256=? WHERE task_id=?",
            (checked.candidate_sha256, task_id),
        )
        connection.execute(
            "UPDATE task SET state='done',finished_at=?,error=NULL WHERE id=?",
            (data.now(), task_id),
        )
        data.finish_run_in_transaction(connection, job["run_id"])
        _event(
            connection, task_id, None, "completed", {"candidate_sha256": checked.candidate_sha256}
        )
        return checked


def _within_limits(
    connection: sqlite3.Connection,
    job: sqlite3.Row,
    participant: sqlite3.Row,
) -> None:
    from rob.judgement.multi_agent_budget import allowance

    if connection.execute(
        "SELECT 1 FROM llm_call WHERE run_id=? AND "
        "(accounting_state IS NULL OR accounting_state!='settled')",
        (job["run_id"],),
    ).fetchone():
        raise ValueError("Há cobrança pendente ou desconhecida nesta execução.")
    allowance(
        connection,
        MultiAgentCallContext(
            task_id=job["task_id"],
            participant_id=participant["id"],
            role=participant["role"],
        ),
    )


def stop_in_transaction(
    connection: sqlite3.Connection,
    task_id: int,
    reason: str,
    *,
    interrupted: bool = False,
) -> None:
    """Stop without losing confirmed reviewers, checkpoints, events or uncertain charges."""
    job = _job(connection, task_id)
    if job["task_state"] not in {"pending", "running"}:
        return
    state = "cancelled" if job["cancel_requested"] else "failed"
    stamp = data.now()
    if interrupted:
        connection.execute(
            "UPDATE llm_call SET accounting_state='unknown',error=? "
            "WHERE run_id=? AND accounting_state='pending'",
            (reason, job["run_id"]),
        )
    for role in ROLES:
        participant = _participant(connection, task_id, role)
        if participant["state"] not in {"pending", "running"}:
            continue
        target = "skipped" if state == "failed" and participant["state"] == "pending" else state
        connection.execute(
            "UPDATE multi_agent_participant SET state=?,stop_reason=?,finished_at=? WHERE id=?",
            (target, reason, stamp, participant["id"]),
        )
        _event(connection, task_id, participant["id"], target, {"reason": reason})
    connection.execute("UPDATE multi_agent_job SET phase='finished' WHERE task_id=?", (task_id,))
    connection.execute(
        "UPDATE task SET state=?,error=?,finished_at=? WHERE id=?", (state, reason, stamp, task_id)
    )
    data.finish_run_in_transaction(connection, job["run_id"], state=state)
    _event(connection, task_id, None, "interrupted" if interrupted else state, {"reason": reason})


def stop(database: data.Database, task_id: int, reason: str) -> None:
    with database.write() as connection:
        stop_in_transaction(connection, task_id, reason)


def cancel(database: data.Database, review_id: int, article_id: int, task_id: int) -> None:
    """Pending jobs stop now; active jobs retain accounting until their call returns."""
    with database.write() as connection:
        job = _job(connection, task_id)
        if job["review_id"] != review_id or job["article_id"] != article_id:
            raise ValueError("Análise não encontrada nesta revisão e artigo.")
        if job["task_state"] not in {"pending", "running"} or job["cancel_requested"]:
            return
        connection.execute(
            "UPDATE multi_agent_job SET cancel_requested=1 WHERE task_id=?", (task_id,)
        )
        _event(connection, task_id, None, "cancel_requested", {})
        if job["task_state"] == "pending":
            stop_in_transaction(connection, task_id, "Análise cancelada antes do envio.")


def usage(database: data.Database, task_id: int) -> list[dict[str, Any]]:
    """Derive role totals from the authoritative ledger; unknown is never free."""
    return [
        dict(row)
        for row in database.query(
            "SELECT p.role,count(c.id) AS calls,COALESCE(sum(c.budget_charge),0) AS budget_charge,"
            "CASE WHEN count(c.id)>count(c.cost_usd) THEN NULL "
            "ELSE COALESCE(sum(c.cost_usd),0) END "
            "AS cost_usd,CASE WHEN count(c.id)>count(c.input_tokens) THEN NULL "
            "ELSE COALESCE(sum(c.input_tokens),0) END AS input_tokens,"
            "CASE WHEN count(c.id)>count(c.output_tokens) THEN NULL "
            "ELSE COALESCE(sum(c.output_tokens),0) END AS output_tokens,"
            "sum(CASE WHEN c.id IS NOT NULL AND (c.accounting_state IS NULL "
            "OR c.accounting_state!='settled') THEN 1 ELSE 0 END) AS uncertain "
            "FROM multi_agent_participant p "
            "LEFT JOIN llm_call c ON c.multi_agent_participant_id=p.id "
            "WHERE p.task_id=? GROUP BY p.id ORDER BY p.id",
            (task_id,),
        )
    ]
