"""Persistent multi-agent limits; shared ledger reservations stay in the service."""

import json
import sqlite3
from dataclasses import dataclass
from typing import Any

from rob import data
from rob.domain import Domain
from rob.judgement import multi_agent_store as store
from rob.judgement.config import PromptConfig
from rob.judgement.multi_agent_contracts import MultiAgentCallContext, MultiAgentPolicy
from rob.judgement.single_agent import parameters
from rob.model.client import Parameters


@dataclass(frozen=True)
class Allowance:
    calls: int
    tools: int
    repairs: int
    seconds: float
    finalizing: bool
    exploration_batch: int


def active(
    connection: sqlite3.Connection,
    context: MultiAgentCallContext,
) -> tuple[sqlite3.Row, sqlite3.Row, MultiAgentPolicy]:
    job = store._job(connection, context.task_id)
    store._active(job)
    participant = store._participant(connection, context.task_id, context.role)
    run = connection.execute("SELECT * FROM run WHERE id=?", (job["run_id"],)).fetchone()
    policy = store._policy(job)
    if (
        participant["id"] != context.participant_id
        or participant["state"] != "running"
        or job["phase"] != context.role
        or job["task_state"] != "running"
        or run["state"] != "running"
        or run["strategy"] != "multi_agent"
        or run["kind"] != "experiment"
        or run["split"] != "dev"
        or run["cost_cap_usd"] != policy.cost_cap_usd
        or run["corpus_version"] != json.loads(job["definition_json"])["corpus_version"]
        or not connection.execute(
            "SELECT 1 FROM article a JOIN corpus_split s ON s.study_id=a.study_id "
            "WHERE a.id=? AND s.corpus_version=? AND s.split='dev'",
            (job["article_id"], run["corpus_version"]),
        ).fetchone()
    ):
        raise ValueError("O participante não está ativo nesta execução experimental.")
    store.remaining_seconds(job, participant)
    return job, participant, policy


def _totals(
    connection: sqlite3.Connection,
    task_id: int,
    run_id: int,
    participant_id: int | None,
) -> dict[str, Any]:
    row = connection.execute(
        "SELECT count(*) AS calls,COALESCE(sum(budget_charge),0) AS cost,"
        "COALESCE(sum(max(COALESCE(input_tokens,0),"
        "COALESCE(json_extract(coverage_json,'$.input_token_bound'),0))),0) AS tokens "
        "FROM llm_call WHERE run_id=? AND (? IS NULL OR multi_agent_participant_id=?)",
        (run_id, participant_id, participant_id),
    ).fetchone()
    result = dict(row)
    for name in ("tools", "repairs"):
        result[name] = connection.execute(
            "SELECT COALESCE(sum(json_extract(payload_json,'$.count')),0) "
            "FROM multi_agent_event WHERE task_id=? AND kind=? "
            "AND (? IS NULL OR participant_id=?)",
            (task_id, f"budget_{name}", participant_id, participant_id),
        ).fetchone()[0]
    return result


def allowance(
    connection: sqlite3.Connection,
    context: MultiAgentCallContext,
    *,
    response: bool = False,
) -> Allowance:
    """Read remaining allowances atomically with the action that consumes them."""
    job, participant, policy = active(connection, context)
    local = _totals(connection, context.task_id, job["run_id"], context.participant_id)
    total = _totals(connection, context.task_id, job["run_id"], None)
    limits = policy.limits(context.role)
    remaining = {}
    for name in ("calls", "tools", "repairs"):
        remaining[name] = min(
            getattr(limits, f"max_{name}") - local[name],
            getattr(policy, f"max_{name}") - total[name],
        )
        if remaining[name] < 0:
            raise ValueError("Um limite operacional multiagente foi excedido.")
    if local["cost"] > policy.cost_cap(context.role) or total["cost"] > policy.cost_cap_usd:
        raise ValueError("O custo registrado excedeu o teto do participante ou da execução.")
    if local["tokens"] > limits.max_input_tokens or total["tokens"] > policy.max_input_tokens:
        raise ValueError("O limite acumulado de tokens foi excedido.")
    # Tool dispatch follows its already charged model response: do not spend one
    # more response slot when deciding whether exploration was allowed on that call.
    finalizing = (
        remaining["calls"] + int(response) <= 3 or remaining["tools"] <= 3 or local["repairs"] > 0
    )
    return Allowance(
        **remaining,
        seconds=store.remaining_seconds(job, participant),
        finalizing=finalizing,
        exploration_batch=0 if finalizing else min(3, remaining["tools"] - 3),
    )


def authorize_call(
    connection: sqlite3.Connection,
    context: MultiAgentCallContext,
    job: dict[str, Any],
    config: PromptConfig,
    params: Parameters,
    domains: list[Domain],
    attempt: int,
    coverage: dict[str, Any] | None,
    bound: int,
    reservation: float,
) -> Allowance:
    """Validate identity and limits in the same transaction that inserts the ledger row."""
    saved, _, policy = active(connection, context)
    if job.get("id") != context.task_id or any(
        job.get(key) != saved[key]
        for key in ("run_id", "document_id", "input_json", "config_json", "scope", "repetition")
    ):
        raise ValueError("Os dados da chamada não correspondem à tarefa registrada.")
    if config.snapshot() != json.loads(saved["config_json"]) or set(domains) != set(Domain):
        raise ValueError("A chamada exige o perfil registrado e os sete domínios.")
    expected = parameters(config, params.tools).canonical()
    actual = params.canonical()
    # Tool schemas and delivery choice belong to the future session. Other request
    # parameters (including output/price/provider) must match the frozen profile.
    expected.pop("tool_choice", None)
    actual.pop("tool_choice", None)
    if not params.tools or actual != expected:
        raise ValueError("Os parâmetros da chamada não correspondem ao perfil registrado.")
    article = store._input(saved)
    if coverage is None or coverage.get("fully_supplied") is not True:
        raise ValueError("A chamada multiagente exige cobertura registrada do artigo completo.")
    position = 0
    for start, end in coverage.get("sent_ranges", []):
        if type(start) is not int or type(end) is not int or start != position or end <= start:
            raise ValueError("Os intervalos de cobertura são inválidos.")
        position = end
    if position != len(article.markdown) or coverage.get("sent_chars") != position:
        raise ValueError("A cobertura não corresponde ao artigo completo.")
    available = allowance(connection, context)
    if available.calls == 0 or available.tools == 0:
        raise ValueError("O limite de chamadas ou ferramentas foi atingido.")
    delivery = (
        {"check_adjudication", "submit_adjudication"}
        if context.role == "adjudicator"
        else {"check_assessment", "submit_assessment"}
    )
    choice = params.tool_choice
    if choice != "required" and not (
        isinstance(choice, dict)
        and choice.get("type") == "function"
        and choice.get("function", {}).get("name") in delivery
    ):
        raise ValueError("A chamada exige uma ferramenta válida de exploração ou entrega.")
    if available.finalizing and choice == "required":
        raise ValueError("As últimas oportunidades estão reservadas à checagem e confirmação.")
    local = _totals(connection, context.task_id, saved["run_id"], context.participant_id)
    total = _totals(connection, context.task_id, saved["run_id"], None)
    if type(attempt) is not int or attempt != total["calls"] + 1:
        raise ValueError("A tentativa deve seguir a sequência global da execução.")
    if (
        local["tokens"] + bound > policy.limits(context.role).max_input_tokens
        or total["tokens"] + bound > policy.max_input_tokens
    ):
        raise ValueError("O limite de tokens do participante ou da execução seria excedido.")
    if (
        local["cost"] + reservation > policy.cost_cap(context.role)
        or total["cost"] + reservation > policy.cost_cap_usd
    ):
        raise ValueError("O teto do participante ou da execução seria excedido.")
    global_cap = connection.execute("SELECT cap_usd FROM prompt_budget WHERE id=1").fetchone()[0]
    if policy.cost_cap_usd > global_cap:
        raise ValueError("O teto da execução supera o teto global vigente.")
    return available


def record_call(
    connection: sqlite3.Connection,
    context: MultiAgentCallContext,
    call_id: int,
    attempt: int,
) -> None:
    job = store._job(connection, context.task_id)
    local = _totals(connection, context.task_id, job["run_id"], context.participant_id)
    store._event(
        connection,
        context.task_id,
        context.participant_id,
        "budget_call",
        {
            "call_id": call_id,
            "attempt": attempt,
            "participant_attempt": local["calls"],
        },
    )


def consume_tools(
    database: data.Database,
    context: MultiAgentCallContext,
    names: list[str],
) -> None:
    """Reserve attempts before executing tools, including malformed/failed invocations.

    The session must call this once per response batch. It owns argument validation,
    matching tool-call IDs and proving which check/submit is currently expected.
    """
    if not names or any(not isinstance(name, str) or not name for name in names):
        raise ValueError("Informe as ferramentas que serão tentadas.")
    with database.write() as connection:
        available = allowance(connection, context, response=True)
        delivery = (
            {"check_adjudication", "submit_adjudication"}
            if context.role == "adjudicator"
            else {"check_assessment", "submit_assessment"}
        )
        is_delivery = len(names) == 1 and names[0] in delivery
        if len(names) > available.tools or (
            not is_delivery
            and (len(names) > available.exploration_batch or bool(delivery.intersection(names)))
        ):
            raise ValueError("O lote excede o limite de ferramentas ou exige entrega isolada.")
        store._event(
            connection,
            context.task_id,
            context.participant_id,
            "budget_tools",
            {
                "count": len(names),
                "names": names,
            },
        )


def reject_delivery_batch(
    database: data.Database, context: MultiAgentCallContext, names: list[str]
) -> None:
    """Account for a rejected mixed delivery without authorizing any tool execution."""
    delivery = (
        {"check_adjudication", "submit_adjudication"}
        if context.role == "adjudicator"
        else {"check_assessment", "submit_assessment"}
    )
    if len(names) < 2 or not delivery.intersection(names):
        raise ValueError("O reparo exige um lote com entrega não isolada.")
    with database.write() as connection:
        available = allowance(connection, context, response=True)
        # A fresh check and its later confirmation must still fit after rejection.
        if available.repairs == 0 or available.calls < 2 or len(names) + 2 > available.tools:
            raise ValueError("Não há limite disponível para reparar a entrega não isolada.")
        store._event(
            connection,
            context.task_id,
            context.participant_id,
            "budget_tools",
            {"count": len(names), "names": names, "rejected": True},
        )


def consume_repair(database: data.Database, context: MultiAgentCallContext) -> None:
    """Reserve one invalid-delivery repair, without granting additional model calls."""
    with database.write() as connection:
        available = allowance(connection, context)
        if available.repairs == 0 or available.calls == 0 or available.tools == 0:
            raise ValueError("Não há limite disponível para outro reparo.")
        store._event(
            connection,
            context.task_id,
            context.participant_id,
            "budget_repairs",
            {
                "count": 1,
            },
        )
