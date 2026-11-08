"""Bounded single-agent strategy; all network work goes through the shared ledger."""

from __future__ import annotations

import asyncio
import copy
import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from rob import data
from rob.domain import Domain
from rob.judgement.config import PromptConfig
from rob.judgement.contracts import Answer
from rob.judgement.input import ArticleInput, segment_markdown
from rob.judgement.prompt import messages, prompt_hash
from rob.judgement.single_agent_review import check_assessment
from rob.judgement.single_agent_tools import (
    ArticleTools,
    SingleAgentPolicy,
    SubmitAssessment,
    tool_schemas,
)
from rob.model.cache import canonical_json
from rob.model.client import Message, ModelError, Parameters

if TYPE_CHECKING:
    from rob.judgement.service import JudgementService


def parameters(
    config: PromptConfig,
    schemas: tuple[dict[str, Any], ...],
    *,
    required_tool: str | None = None,
    available_segment_ids: set[str] | None = None,
    image_ids: set[str] | None = None,
) -> Parameters:
    if not config.tool_calling:
        raise ValueError("O perfil selecionado não declara suporte a ferramentas.")
    base = config.parameters()
    extra = dict(base.extra_body or {})
    if config.tool_reasoning_continuity and "reasoning" in extra:
        extra["reasoning"] = {**extra["reasoning"], "exclude": False}
    # Keep large seven-domain schemas compact. All identifiers remain locally checked;
    # only the small optional quotation tool includes the supplied segment enum.
    if available_segment_ids:
        schemas = copy.deepcopy(schemas)
        for tool in schemas:
            function = tool["function"]
            if function["name"] == "verify_citations":
                function["parameters"]["properties"]["citations"]["items"]["properties"][
                    "segment_id"
                ]["enum"] = sorted(available_segment_ids)
    # Submission itself supplies the output schema. Avoid assuming that tools and
    # response_format can be combined by every endpoint with require_parameters.
    return replace(
        base,
        response_format=None,
        tools=schemas,
        extra_body=extra,
        tool_choice={"type": "function", "function": {"name": required_tool}}
        if required_tool
        else "required",
    )


def record(
    service: JudgementService,
    job: dict[str, Any],
    kind: str,
    payload: dict[str, Any],
    checkpoint: dict[str, Any],
) -> None:
    with service.db.write() as connection:
        connection.execute(
            "INSERT INTO single_agent_event (task_id,kind,payload_json,created_at) "
            "VALUES (?,?,?,?)",
            (job["id"], kind, canonical_json(payload), data.now()),
        )
        connection.execute(
            "UPDATE single_agent_job SET checkpoint_json=? WHERE task_id=?",
            (canonical_json(checkpoint), job["id"]),
        )


async def evaluate(service: JudgementService, job: dict[str, Any]) -> None:
    saved = service.db.query_one("SELECT * FROM single_agent_job WHERE task_id=?", (job["id"],))
    if saved is None:
        raise ValueError("A configuração do agente não foi registrada.")
    policy = SingleAgentPolicy.model_validate_json(saved["policy_json"])
    deadline = asyncio.get_running_loop().time() + policy.max_seconds
    if prompt_hash(saved["policy_json"] + saved["tools_json"]) != saved["definition_sha256"]:
        raise ValueError("A definição do agente foi alterada após o agendamento.")
    if not policy.is_current:
        raise ValueError("A política do agente mudou; solicite uma nova análise com checagem.")
    schemas = tuple(json.loads(saved["tools_json"]))
    if canonical_json(schemas) != canonical_json(tool_schemas()):
        raise ValueError("As ferramentas mudaram; solicite uma nova análise.")
    article = ArticleInput.restore(job["input_json"])
    if (
        prompt_hash(article.markdown) != article.markdown_sha256
        or segment_markdown(article.markdown) != article.segments
    ):
        raise ValueError("O texto não corresponde aos segmentos registrados.")
    config = PromptConfig.restore(job["config_json"])
    run = service.db.query_one(
        "SELECT parameters,prompt_sha256 FROM run WHERE id=?", (job["run_id"],)
    )
    assert run is not None
    system = json.loads(run["parameters"]).get("instruction")
    if not isinstance(system, str) or prompt_hash(system) != run["prompt_sha256"]:
        raise ValueError("As instruções salvas não correspondem ao registro da análise.")
    domains = [Domain(d) for d in json.loads(job["domains"])]
    if set(domains) != set(Domain):
        raise ValueError("O agente exige os sete domínios.")
    items = messages(
        article,
        job["scope"],
        domains,
        system_instruction=system,
        navigation_only=not policy.full_markdown,
    )
    tools = ArticleTools(article, full_markdown=policy.full_markdown)
    calls = 0
    invocations = 0
    repairs = 0
    force_final = False
    checked_digest: str | None = None
    checked_answer: Answer | None = None
    last_review: dict[str, Any] | None = None
    used_ids: set[str] = set()

    def check_cancelled() -> None:
        if asyncio.get_running_loop().time() >= deadline:
            raise TimeoutError
        if service.db.scalar(
            "SELECT cancel_requested FROM single_agent_job WHERE task_id=?", (job["id"],)
        ):
            raise ValueError("Análise cancelada. Nenhuma nova chamada será enviada.")

    def checkpoint(status: str) -> dict[str, Any]:
        return {
            "status": status,
            "model_calls": calls,
            "tool_calls": invocations,
            "coverage": tools.coverage(),
            "messages": [m.as_record() for m in items],
            "repair_used": repairs > 0,
            "repair_count": repairs,
            "remaining_calls": policy.max_calls - calls,
            "checked_assessment_sha256": checked_digest,
            "checked_assessment": checked_answer.model_dump() if checked_answer else None,
            "last_review": last_review,
        }

    async def loop() -> None:
        nonlocal \
            calls, \
            invocations, \
            repairs, \
            force_final, \
            checked_digest, \
            checked_answer, \
            last_review
        for attempt in range(1, policy.max_calls + 1):
            check_cancelled()
            if invocations >= policy.max_tools:
                raise ValueError("O limite de ferramentas foi atingido sem entrega checada.")
            final = (
                force_final or attempt > policy.max_calls - 3 or invocations >= policy.max_tools - 3
            )
            next_step = "submit_assessment" if checked_digest else "check_assessment"
            batch_limit = 1 if final else min(3, policy.max_tools - invocations - 3)
            params = parameters(
                config,
                schemas,
                required_tool=next_step if final else None,
                available_segment_ids=tools.available_ids,
                image_ids={im.id for im in article.images},
            )
            items.append(
                Message(
                    "user",
                    canonical_json(
                        {
                            "application_limits": {
                                "remaining_model_calls": policy.max_calls - calls,
                                "remaining_tool_calls": policy.max_tools - invocations,
                                "max_tools_this_response": batch_limit,
                                "remaining_repairs": policy.max_repairs - repairs,
                                "draft_must_include_domains": [str(d) for d in domains],
                                "required_tool": next_step if final else None,
                                "checked_assessment_sha256": checked_digest,
                            },
                        }
                    ),
                )
            )
            coverage = tools.coverage()
            # Track supplied full passages, separately from optional tool reads/snippets.
            ranges = [[s.start, s.end] for s in article.segments if s.id in tools.available_ids]
            coverage.update(sent_ranges=ranges, sent_chars=sum(b - a for a, b in ranges))
            record(
                service,
                job,
                "request",
                {"attempt": attempt, "final": final},
                checkpoint("requesting"),
            )
            calls += 1
            try:
                response, _ = await service.call(
                    job, items, params, config, domains, attempt, coverage=coverage
                )
            except ModelError as exc:
                if not exc.retryable or exc.charge_unknown or attempt == policy.max_calls:
                    raise
                record(service, job, "rate_limit", {"attempt": attempt}, checkpoint("waiting"))
                # Cancellation is checked at least once a second during backoff.
                remaining = max(exc.retry_after, min(30, 2**attempt))
                while remaining > 0:
                    check_cancelled()
                    delay = min(1.0, remaining)
                    await asyncio.sleep(delay)
                    remaining -= delay
                continue
            check_cancelled()
            items.append(
                Message(
                    "assistant",
                    response.text,
                    tool_calls=response.tool_calls,
                    reasoning_details=response.reasoning_details,
                )
            )
            record(
                service,
                job,
                "response",
                {"finish_reason": response.finish_reason},
                checkpoint("processing"),
            )
            if response.cost_usd is None:
                raise ValueError(
                    "Há cobrança pendente de conferência. A execução foi interrompida."
                )
            if response.finish_reason not in {"stop", "tool_calls"}:
                raise ValueError("O serviço não concluiu uma resposta de ferramentas utilizável.")
            batch = response.tool_calls
            if not batch:
                if repairs >= policy.max_repairs:
                    raise ValueError("Resposta inválida após o limite de reparos.")
                repairs += 1
                force_final = True
                items.append(
                    Message(
                        "user",
                        (
                            "Call submit_assessment alone using ONLY assessment_sha256 "
                            "from the last cleared report. Do not resend the domains."
                            if checked_digest
                            else "Call check_assessment alone with all seven domains. "
                            "Do not invent evidence."
                        )
                        + " No prose.",
                    )
                )
                record(service, job, "repair", {"next_tool": next_step}, checkpoint("repairing"))
                continue
            ids = [call.id for call in batch]
            if (
                any(not ident or len(ident) > 200 for ident in ids)
                or len(set(ids)) != len(ids)
                or used_ids.intersection(ids)
            ):
                raise ValueError(
                    "O serviço retornou identificadores de ferramentas inválidos ou repetidos."
                )
            used_ids.update(ids)
            if (
                any(call.name in {"check_assessment", "submit_assessment"} for call in batch)
                and len(batch) != 1
            ):
                # Reject the whole batch and revoke clearance, even when repair cannot fit.
                checked_digest = None
                checked_answer = None
                last_review = None
                repairable = (
                    repairs < policy.max_repairs
                    and policy.max_calls - calls >= 2
                    and policy.max_tools - invocations >= len(batch) + 2
                )
                if repairable:
                    invocations += len(batch)
                    repairs += 1
                    force_final = True
                    rejected = {
                        "error": "delivery_must_be_alone",
                        "executed": False,
                        "can_submit": False,
                        "message": "No tool was executed. Send one complete check alone.",
                    }
                    for call in batch:
                        items.append(
                            Message("tool", canonical_json(rejected), tool_call_id=call.id)
                        )
                    items.append(
                        Message(
                            "user",
                            "Call check_assessment alone with the complete corrected draft. "
                            "Read the report before confirming. Do not invent evidence.",
                        )
                    )
                record(
                    service,
                    job,
                    "rejected_tool_batch",
                    {
                        "tool_names": [call.name for call in batch],
                        "reason": "delivery_must_be_alone",
                        "executed": False,
                        "repairable": repairable,
                        "counted_tools": len(batch) if repairable else 0,
                    },
                    checkpoint("repairing" if repairable else "invalidated"),
                )
                if not repairable:
                    raise ValueError("Não há limite disponível para reparar a entrega não isolada.")
                continue
            is_submission = len(batch) == 1 and batch[0].name in {
                "check_assessment",
                "submit_assessment",
            }
            if (len(batch) > batch_limit and not is_submission) or invocations + len(
                batch
            ) > policy.max_tools:
                raise ValueError(
                    "O limite de ferramentas foi excedido; nenhuma consulta deste "
                    "lote foi executada."
                )
            for call in batch:
                check_cancelled()
                invocations += 1
                if call.name in {"check_assessment", "submit_assessment"}:
                    if call.name == "check_assessment":
                        answer, result = check_assessment(
                            article, call.arguments, tools.available_ids, tool_format=True
                        )
                        checked_answer = answer if result["can_submit"] else None
                        # Invalidate any previous candidate, even when this draft is malformed.
                        last_review = result
                        checked_digest = (
                            result["assessment_sha256"] if result["can_submit"] else None
                        )
                        status = "reviewed" if result["can_submit"] else "repairing"
                    else:
                        try:
                            submitted = SubmitAssessment.model_validate_json(call.arguments)
                            matches = bool(
                                checked_digest and submitted.assessment_sha256 == checked_digest
                            )
                        except ValidationError:
                            matches = False
                        if matches and checked_answer is not None:
                            answer, result = check_assessment(
                                article,
                                canonical_json(checked_answer.model_dump()),
                                tools.available_ids,
                            )
                            if result["assessment_sha256"] != checked_digest:
                                result["can_submit"] = False
                                result["issues"]["check_required"] = True
                        else:
                            answer = None
                            result = {
                                "can_submit": False,
                                "issues": {"check_required": True},
                                "message": (
                                    "Confirme somente o hash da última candidata liberada; "
                                    "alterações exigem nova checagem."
                                ),
                                "support": "not_assessed",
                            }
                        if result["can_submit"]:
                            assert answer is not None
                            items.append(Message("tool", '{"accepted":true}', tool_call_id=call.id))
                            check_cancelled()
                            # Recheck the exact submitted candidate before publication.
                            service.publish(job, article, answer)
                            record(
                                service,
                                job,
                                "completed",
                                {"coverage": tools.coverage(), "assessment_sha256": checked_digest},
                                checkpoint("completed"),
                            )
                            return
                        checked_digest = None
                        checked_answer = None
                        status = "repairing"
                    if not result["can_submit"]:
                        result["error"] = "invalid_assessment"
                    items.append(Message("tool", canonical_json(result), tool_call_id=call.id))
                    record(
                        service,
                        job,
                        "tool",
                        {"name": call.name, "call_id": call.id, "result": result},
                        checkpoint(status),
                    )
                    if not result["can_submit"]:
                        if repairs >= policy.max_repairs:
                            raise ValueError("Resposta inválida após o limite de reparos.")
                        repairs += 1
                    continue
                result = (
                    {
                        "error": "finalization_required",
                        "message": (
                            f"O limite de exploração foi atingido. Use {next_step} "
                            "com as limitações encontradas."
                        ),
                    }
                    if final
                    else tools.execute(call.name, call.arguments)
                )
                items.append(Message("tool", canonical_json(result), tool_call_id=call.id))
                record(
                    service,
                    job,
                    "tool",
                    {"name": call.name, "call_id": call.id, "result": result},
                    checkpoint("exploring"),
                )
        raise ValueError(
            "O limite de chamadas foi atingido sem uma entrega válida dos sete domínios."
        )

    try:
        record(service, job, "started", {"policy": policy.model_dump()}, checkpoint("started"))
        async with asyncio.timeout_at(deadline):
            await loop()
    except TimeoutError:
        record(service, job, "stopped", {"reason": "time_limit"}, checkpoint("stopped"))
        raise ValueError(
            "O limite de tempo do agente foi atingido; confira o registro de custos."
        ) from None
    except BaseException as exc:
        record(
            service,
            job,
            "stopped",
            {
                "reason": "cancelled"
                if isinstance(exc, asyncio.CancelledError)
                else "execution_error"
            },
            checkpoint("stopped"),
        )
        raise
    finally:
        tools.close()
