"""Sequential controller for prepared, development-only multi-agent jobs."""

from __future__ import annotations

import asyncio
import json
import os
from typing import TYPE_CHECKING, Any

from rob.judgement import multi_agent_session as session
from rob.judgement import multi_agent_store as store
from rob.judgement.contracts import Answer
from rob.judgement.multi_agent_confirmation import confirmation_instruction, confirmation_tools
from rob.judgement.multi_agent_contracts import (
    AdjudicationContext,
    MultiAgentCallContext,
    adjudication_tool_schemas,
)
from rob.judgement.multi_agent_review import (
    CheckedAdjudication,
    compare_answers,
    make_context,
    technical_projection,
)
from rob.judgement.prompt import PROMPTS, agent_rubric, instruction, prompt_hash
from rob.judgement.single_agent_tools import tool_schemas
from rob.model.cache import canonical_json

if TYPE_CHECKING:
    from rob import data
    from rob.judgement.service import JudgementService


def build_definition(
    clinical_text: str | None = None,
    adjudicator_operation: str | None = None,
) -> dict[str, Any]:
    """Freeze complete instructions and tool contracts before enrolling a job."""
    if clinical_text is None:
        template = os.environ.get("ROB_PROMPT_TEMPLATE", "structured")
        if template not in {"base", "structured"}:
            raise ValueError("ROB_PROMPT_TEMPLATE deve ser base ou structured.")
        clinical_text = (PROMPTS / f"{template}.txt").read_text(encoding="utf-8")
    if adjudicator_operation is None:
        adjudicator_operation = (PROMPTS / "multi_agent_adjudicator.txt").read_text(
            encoding="utf-8"
        )
    if not clinical_text.strip() or not adjudicator_operation.strip():
        raise ValueError("As instruções dos participantes não podem estar vazias.")
    reviewer = confirmation_instruction(instruction(clinical_text, single_agent=True))
    adjudicator = confirmation_instruction(
        agent_rubric(clinical_text)
        .replace("check_assessment", "check_adjudication")
        .replace("submit_assessment", "submit_adjudication")
        .replace("domain is the top-level key", "domain is the key inside assessment")
        + "\n"
        + adjudicator_operation
    )
    return {
        "version": "multi-agent-session-v4-confirmation-id",
        "clinical_prompt": clinical_text,
        "adjudicator_operation": adjudicator_operation,
        "reviewer_instruction": reviewer,
        "adjudicator_instruction": adjudicator,
        "reviewer_instruction_sha256": prompt_hash(reviewer),
        "adjudicator_instruction_sha256": prompt_hash(adjudicator),
        "reviewer_tools": list(confirmation_tools(tool_schemas())),
        "adjudicator_tools": list(confirmation_tools(adjudication_tool_schemas())),
    }


def _definition(database: data.Database, task_id: int) -> dict[str, Any]:
    with database.write() as connection:
        job = store._job(connection, task_id)
        store._active(job)
        store._input(job)
        definition = json.loads(job["definition_json"])["definition"]
    if not isinstance(definition, dict) or not all(
        isinstance(definition.get(k), str) for k in ("clinical_prompt", "adjudicator_operation")
    ):
        raise ValueError("A execução não contém instruções completas dos participantes.")
    expected = build_definition(
        definition["clinical_prompt"],
        definition["adjudicator_operation"],
    )
    if canonical_json(expected) != canonical_json(definition):
        raise ValueError("As instruções ou ferramentas mudaram; prepare uma nova execução.")
    return definition


def adjudicator_input(
    database: data.Database, task_id: int
) -> tuple[dict[str, Any], AdjudicationContext]:
    """Project only complete confirmed candidates and technical reports, in saved order."""
    with database.write() as connection:
        job = store._job(connection, task_id)
        store._active(job)
        article = store._input(job)
        candidates = []
        answers = []
        for index, role in enumerate(json.loads(job["candidate_order_json"]), 1):
            row = store._participant(connection, task_id, role)
            if (
                row["state"] != "completed"
                or prompt_hash(row["result_json"]) != row["candidate_sha256"]
            ):
                raise ValueError("O adjudicador exige duas candidatas confirmadas e íntegras.")
            answer = Answer.model_validate_json(row["result_json"])
            answers.append(answer)
            candidates.append(
                {
                    "candidate_id": f"candidate_{index}",
                    "assessment_sha256": row["candidate_sha256"],
                    "assessment": answer.model_dump(mode="json"),
                    "technical_report": technical_projection(json.loads(row["report_json"])),
                }
            )
        context = make_context(article, job["scope"], (answers[0], answers[1]))
        if tuple(c["assessment_sha256"] for c in candidates) != context.candidate_hashes:
            raise ValueError("As candidatas não correspondem à checagem atual.")
        return {
            "version": "adjudicator-input-v1",
            "input_sha256": context.input_sha256,
            "candidates": candidates,
            "comparison": compare_answers(answers[0], answers[1]),
        }, context


async def evaluate(service: JudgementService, task_id: int) -> CheckedAdjudication:
    """Own one fresh execution; only the confirmed adjudication can publish judgements.

    The service owns enrollment and queue claims. This controller also accepts
    prepared pending jobs for internal callers, but never resumes conversations.
    """
    # Claim outside the exception handler: a competing invocation must not stop the owner.
    participant_id = store.start_participant(service.db, task_id, "reviewer_a")
    try:
        for role in store.ROLES:
            if role != "reviewer_a":
                participant_id = store.start_participant(service.db, task_id, role)
            definition = _definition(service.db, task_id)
            context = MultiAgentCallContext(
                task_id=task_id, participant_id=participant_id, role=role
            )
            payload, adjudication_context = (
                adjudicator_input(service.db, task_id) if role == "adjudicator" else (None, None)
            )
            if payload is not None:
                store.record_event(service.db, task_id, role, "adjudication_input", payload)
            prefix = "adjudicator" if role == "adjudicator" else "reviewer"
            result = await session.run(
                service,
                context,
                system=definition[f"{prefix}_instruction"],
                schemas=tuple(definition[f"{prefix}_tools"]),
                adjudication_input=payload,
                adjudication_context=adjudication_context,
            )
            store.record_event(
                service.db,
                task_id,
                role,
                "session_result",
                {
                    "candidate_sha256": result.candidate_sha256,
                    "coverage": json.loads(result.coverage_json),
                    "counters": json.loads(result.counters_json),
                },
            )
            if role == "adjudicator":
                if result.adjudication is None:
                    raise ValueError("O adjudicador não confirmou um pacote completo.")
                return store.publish(service.db, task_id, result.adjudication)
            store.confirm_reviewer(
                service.db, task_id, role, result.answer(), result.candidate_sha256
            )
        raise AssertionError("Missing adjudicator role")
    except BaseException as exc:
        if isinstance(exc, asyncio.CancelledError):
            reason = "A execução multiagente foi interrompida."
        elif isinstance(exc, TimeoutError):
            reason = "O prazo da execução multiagente foi esgotado."
        elif isinstance(exc, ValueError):
            reason = str(exc)
        else:
            reason = "Não foi possível concluir a execução multiagente."
        store.stop(service.db, task_id, reason)
        raise
