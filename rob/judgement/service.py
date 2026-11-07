"""Shared execution, accounting and publication for prompt and bounded agent runs.

Every network attempt is journalled before dispatch. Unknown charges block further
paid work until reconciled; neither a restart nor a new review resets the budget.
"""

from __future__ import annotations

import asyncio
import json
import math
from dataclasses import asdict
from typing import Any

from rob import data
from rob.domain import Domain
from rob.judgement import multi_agent_budget
from rob.judgement.config import PromptConfig
from rob.judgement.contracts import Answer
from rob.judgement.input import ArticleInput, load_input
from rob.judgement.multi_agent_contracts import MultiAgentCallContext, MultiAgentPolicy
from rob.judgement.prompt import instruction, messages, prompt_hash
from rob.judgement.publication import insert_answer
from rob.judgement.single_agent_tools import SingleAgentPolicy, tool_schemas
from rob.model.budget import token_bound
from rob.model.cache import CacheStore, cache_key, canonical_json
from rob.model.client import Message, ModelClient, ModelError, ModelResponse, Parameters


def budget(database: data.Database) -> dict[str, Any]:
    return {
        "cap": database.scalar("SELECT cap_usd FROM prompt_budget WHERE id=1"),
        "charged": database.scalar("SELECT COALESCE(sum(budget_charge),0) FROM llm_call"),
        "uncertain": database.scalar(
            "SELECT count(*) FROM llm_call WHERE accounting_state IN ('pending','unknown')"
        ),
    }


def canonical_strategy(strategy: str) -> str:
    """Read historical names while writing explicit names for new executions."""
    if strategy == "agent":
        return "single_agent"
    if strategy not in {"direct", "single_agent", "multi_agent"}:
        raise ValueError("Estratégia de análise desconhecida ou ainda não implementada.")
    return strategy


def enqueue(
    database: data.Database,
    review_id: int,
    article_id: int,
    config: PromptConfig,
    *,
    prompt_text: str | None = None,
    scope: str = "",
    repetition: int = 0,
    domains: list[Domain] | None = None,
    experiment: bool = False,
    corpus_version: str | None = None,
    strategy: str = "direct",
    single_agent_policy: SingleAgentPolicy | None = None,
    multi_agent_policy: MultiAgentPolicy | None = None,
    adjudicator_prompt: str | None = None,
) -> int:
    strategy = canonical_strategy(strategy)
    if strategy == "multi_agent":
        if not experiment or not corpus_version or multi_agent_policy is None:
            raise ValueError("O multiagente exige experimento dev e política explícita de limites.")
        if single_agent_policy is not None or set(domains or list(Domain)) != set(Domain):
            raise ValueError("O multiagente exige sete domínios e sua própria política de limites.")
        from rob.judgement.multi_agent_prepare import enqueue as enqueue_multi_agent

        return enqueue_multi_agent(
            database,
            review_id,
            article_id,
            config,
            policy=multi_agent_policy,
            corpus_version=corpus_version,
            prompt_text=prompt_text,
            adjudicator_prompt=adjudicator_prompt,
            scope=scope,
            repetition=repetition,
        )
    if multi_agent_policy is not None or adjudicator_prompt is not None:
        raise ValueError("Política e instruções de adjudicação exigem a estratégia multi_agent.")
    if strategy == "single_agent" and (single_agent_policy is None or not config.tool_calling):
        raise ValueError("O agente exige um teto por execução e um perfil com ferramentas.")
    if strategy == "direct" and single_agent_policy is not None:
        raise ValueError("Limites de agente não se aplicam ao prompt direto.")
    if single_agent_policy is not None and not single_agent_policy.is_current:
        raise ValueError("Novas análises exigem Markdown completo e checagem antes da entrega.")
    if (
        single_agent_policy is not None
        and single_agent_policy.version == "single-agent-checked-v5"
        and not experiment
    ):
        raise ValueError("A política v5 exige uma execução experimental.")
    if (
        single_agent_policy is not None
        and single_agent_policy.max_input_tokens is None
        and not experiment
    ):
        raise ValueError("Desativar o limite acumulado de tokens exige uma execução experimental.")
    if repetition not in (0, 1, 2):
        raise ValueError("A repetição deve ser 0, 1 ou 2.")
    if experiment and not corpus_version:
        raise ValueError("Informe a versão do conjunto de desenvolvimento.")
    if prompt_text is not None and not experiment:
        raise ValueError("Instruções alternativas exigem uma execução experimental.")
    domains = sorted(set(domains or list(Domain)))
    if strategy == "single_agent" and set(domains) != set(Domain):
        raise ValueError("O agente avalia os sete domínios na mesma execução.")
    system_instruction = instruction(prompt_text, single_agent=strategy == "single_agent")
    schemas = tool_schemas() if strategy == "single_agent" else ()
    request_params = config.parameters()
    if strategy == "single_agent":
        from rob.judgement.single_agent import parameters as single_agent_parameters

        request_params = single_agent_parameters(config, schemas)
    digest = prompt_hash(system_instruction)
    row = database.query_one(
        "SELECT document_id FROM review_article WHERE review_id=? AND article_id=?",
        (review_id, article_id),
    )
    if row is None or row["document_id"] is None:
        raise ValueError("Conclua a leitura do artigo antes de solicitar a análise.")
    article = load_input(database, row["document_id"])
    if (
        token_bound(
            messages(
                article,
                scope,
                domains,
                system_instruction=system_instruction,
            ),
            config.images,
            response_format=request_params.response_format,
            tools=schemas,
            tool_choice=request_params.tool_choice,
        )
        + config.max_tokens
        > config.context_limit
    ):
        raise ValueError(
            "O artigo excede o contexto configurado. Nenhum trecho foi cortado ou enviado."
        )
    if experiment:
        study = database.scalar("SELECT study_id FROM article WHERE id=?", (article_id,))
        if (
            database.scalar(
                "SELECT split FROM corpus_split WHERE study_id=? AND corpus_version=?",
                (study, corpus_version),
            )
            != "dev"
        ):
            raise ValueError("Experimentos de ajuste exigem artigo cadastrado no conjunto dev.")
    with database.write() as connection:
        active = connection.execute(
            "SELECT t.id,t.domains,r.strategy,r.kind,r.prompt_sha256,j.scope,j.repetition,"
            "j.config_json,a.policy_json FROM task t JOIN run r ON r.id=t.run_id "
            "JOIN prompt_job j ON j.task_id=t.id LEFT JOIN single_agent_job a ON a.task_id=t.id "
            "WHERE t.kind='judge' "
            "AND t.review_id=? AND t.article_id=? AND t.state IN ('pending','running')",
            (review_id, article_id),
        ).fetchone()
        if active:
            if (
                canonical_strategy(active["strategy"]) != strategy
                or active["scope"] != scope
                or active["kind"] != ("experiment" if experiment else "platform")
                or active["prompt_sha256"] != digest
                or active["repetition"] != repetition
                or active["domains"] != json.dumps(domains)
                or active["config_json"] != canonical_json(config.snapshot())
                or active["policy_json"]
                != (
                    canonical_json(single_agent_policy.model_dump())
                    if single_agent_policy
                    else None
                )
            ):
                raise ValueError("Já existe outra análise deste artigo em andamento.")
            return int(active[0])
        cursor = connection.execute(
            "INSERT INTO run (kind,strategy,model,provider,prompt_version,prompt_sha256,"
            "extractor,extractor_version,corpus_version,split,parameters,repetition,"
            "cost_cap_usd,state,started_at,article_count) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,1)",
            (
                "experiment" if experiment else "platform",
                strategy,
                config.model,
                "openrouter",
                f"sha256:{digest}",
                digest,
                article.extractor,
                article.extractor_version,
                corpus_version,
                "dev" if experiment else None,
                canonical_json(
                    {
                        "config": config.snapshot(),
                        "instruction": system_instruction,
                        "scope": scope,
                        "parameters": request_params.canonical(),
                    }
                ),
                repetition,
                single_agent_policy.cost_cap_usd
                if single_agent_policy
                else budget(database)["cap"],
                "pending",
                data.now(),
            ),
        )
        run_id = cursor.lastrowid
        cursor = connection.execute(
            "INSERT INTO task (kind,review_id,article_id,run_id,domains,state,created_at) "
            "VALUES ('judge',?,?,?,?, 'pending',?)",
            (review_id, article_id, run_id, json.dumps(domains), data.now()),
        )
        task_id = int(cursor.lastrowid or 0)
        connection.execute(
            "INSERT INTO prompt_job VALUES (?,?,?,?,?,?,?)",
            (
                task_id,
                row["document_id"],
                # Retain the legacy column without using it to select instructions.
                "custom" if prompt_text is not None else "active",
                scope,
                repetition,
                article.snapshot(),
                canonical_json(config.snapshot()),
            ),
        )
        # Keep the previous displayed run until publication succeeds. Human rows never change.
        if single_agent_policy:
            policy_json = canonical_json(single_agent_policy.model_dump())
            tools_json = canonical_json(schemas)
            connection.execute(
                "INSERT INTO single_agent_job (task_id,policy_json,tools_json,definition_sha256) "
                "VALUES (?,?,?,?)",
                (task_id, policy_json, tools_json, prompt_hash(policy_json + tools_json)),
            )
        if not experiment:
            connection.execute(
                "UPDATE review_article SET state='judging',error_code=NULL,error_detail=NULL "
                "WHERE review_id=? AND article_id=?",
                (review_id, article_id),
            )
    return task_id


def claim(database: data.Database, *, task_id: int | None = None) -> dict[str, Any] | None:
    with database.write() as connection:
        row = connection.execute(
            "UPDATE task SET state='running',started_at=?,attempts=attempts+1 WHERE id="
            "(SELECT t.id FROM task t JOIN prompt_job j ON j.task_id=t.id "
            "WHERE t.state='pending' AND (? IS NULL OR t.id=?) "
            "AND (NOT EXISTS (SELECT 1 FROM run r WHERE r.id=t.run_id "
            "AND r.strategy='multi_agent') OR EXISTS "
            "(SELECT 1 FROM multi_agent_job m WHERE m.task_id=t.id)) "
            "ORDER BY t.id LIMIT 1) RETURNING *",
            (data.now(), task_id, task_id),
        ).fetchone()
        if row is None:
            return None
        job = dict(
            connection.execute("SELECT * FROM prompt_job WHERE task_id=?", (row["id"],)).fetchone()
        )
        job.update(dict(row))
        run = connection.execute(
            "SELECT kind,strategy FROM run WHERE id=?", (row["run_id"],)
        ).fetchone()
        job.update(dict(run))
        connection.execute("UPDATE run SET state='running' WHERE id=?", (row["run_id"],))
    return job


def recover(database: data.Database) -> None:
    """Never replay a possibly billed request automatically after a crash."""
    with database.write() as connection:
        connection.execute(
            "UPDATE llm_call SET accounting_state='unknown',error='Processo interrompido' "
            "WHERE accounting_state='pending'"
        )
        rows = connection.execute(
            "SELECT t.* FROM task t JOIN prompt_job j ON j.task_id=t.id WHERE t.state='running'"
        ).fetchall()
        for row in rows:
            if connection.execute(
                "SELECT 1 FROM multi_agent_job WHERE task_id=?", (row["id"],)
            ).fetchone():
                from rob.judgement.multi_agent_store import stop_in_transaction

                stop_in_transaction(
                    connection,
                    row["id"],
                    "Análise interrompida; confira o custo antes de repetir.",
                    interrupted=True,
                )
                continue
            connection.execute(
                "UPDATE single_agent_job SET checkpoint_json="
                "json_set(checkpoint_json,'$.status','interrupted') WHERE task_id=?",
                (row["id"],),
            )
            connection.execute(
                "INSERT INTO single_agent_event (task_id,kind,payload_json,created_at) "
                "SELECT task_id,'interrupted','{}',? FROM single_agent_job WHERE task_id=?",
                (data.now(), row["id"]),
            )
            connection.execute(
                "UPDATE task SET state='failed',error=? WHERE id=?",
                ("Análise interrompida; confira o custo antes de repetir.", row["id"]),
            )
            connection.execute(
                "UPDATE run SET state='failed',finished_at=? WHERE id=?",
                (data.now(), row["run_id"]),
            )
            connection.execute(
                "UPDATE review_article SET state='partial',error_detail=? "
                "WHERE review_id=? AND article_id=? AND EXISTS "
                "(SELECT 1 FROM run WHERE id=? AND kind='platform')",
                (
                    "Análise interrompida. Nenhuma decisão humana foi alterada.",
                    row["review_id"],
                    row["article_id"],
                    row["run_id"],
                ),
            )


def cancel_multi_agent(
    database: data.Database, review_id: int, article_id: int, task_id: int
) -> None:
    """Persist cancellation for the identified experimental execution."""
    from rob.judgement.multi_agent_store import cancel

    cancel(database, review_id, article_id, task_id)


def cancel_single_agent(
    database: data.Database, review_id: int, article_id: int, task_id: int
) -> None:
    """Stop future calls; an in-flight request is still accounted for when it returns."""
    with database.write() as connection:
        row = connection.execute(
            "SELECT t.* FROM task t JOIN single_agent_job a ON a.task_id=t.id "
            "WHERE t.id=? AND t.review_id=? AND t.article_id=?",
            (task_id, review_id, article_id),
        ).fetchone()
        if row is None:
            raise ValueError("Análise não encontrada.")
        if row["state"] not in {"pending", "running"}:
            return
        connection.execute(
            "UPDATE single_agent_job SET cancel_requested=1 WHERE task_id=?", (task_id,)
        )
        connection.execute(
            "INSERT INTO single_agent_event (task_id,kind,payload_json,created_at) "
            "VALUES (?,?,?,?)",
            (task_id, "cancel_requested", "{}", data.now()),
        )
        if row["state"] == "pending":
            connection.execute(
                "UPDATE task SET state='cancelled',finished_at=? WHERE id=?",
                (data.now(), task_id),
            )
            connection.execute(
                "UPDATE run SET state='cancelled',finished_at=? WHERE id=?",
                (data.now(), row["run_id"]),
            )
            connection.execute(
                "UPDATE review_article SET state='partial',error_detail=? "
                "WHERE review_id=? AND article_id=? AND EXISTS "
                "(SELECT 1 FROM run WHERE id=? AND kind='platform')",
                ("Análise cancelada antes do envio.", review_id, article_id, row["run_id"]),
            )


class JudgementService:
    def __init__(self, database: data.Database, client: ModelClient, cache: CacheStore) -> None:
        self.db = database
        self.client = client
        self.cache = cache

    async def call(
        self,
        job: dict[str, Any],
        items: list[Message],
        params: Parameters,
        config: PromptConfig,
        domains: list[Domain],
        attempt: int,
        *,
        coverage: dict[str, Any] | None = None,
        participant: MultiAgentCallContext | None = None,
    ) -> tuple[ModelResponse, str]:
        strategy = self.db.scalar("SELECT strategy FROM run WHERE id=?", (job["run_id"],))
        if (strategy == "multi_agent") != (participant is not None):
            raise ValueError("A chamada multiagente exige identificação explícita do participante.")
        if strategy in {"single_agent", "agent"} and coverage is None:
            raise ValueError("A chamada do agente exige cobertura registrada.")
        if strategy == "direct" and coverage is not None:
            raise ValueError("Cobertura de agente não se aplica ao prompt direto.")
        bound = token_bound(
            items,
            config.images,
            response_format=params.response_format,
            tools=params.tools,
            tool_choice=params.tool_choice,
        )
        if bound + (params.max_tokens or 0) > config.context_limit:
            raise ValueError("O contexto seria excedido. O artigo não foi cortado.")
        key = cache_key(self.client.provider, items, params, job["repetition"])
        # Agent trajectories and development repetitions must make independent requests.
        experimental = (
            self.db.scalar("SELECT kind FROM run WHERE id=?", (job["run_id"],)) == "experiment"
        )
        cached = None if coverage is not None or experimental else self.cache.get(key)
        reservation = 0.0 if cached else config.price.cost(bound, params.max_tokens or 0) * 1.10
        available = None
        with self.db.write() as connection:
            account = budget(self.db)
            if participant is not None:
                available = multi_agent_budget.authorize_call(
                    connection,
                    participant,
                    job,
                    config,
                    params,
                    domains,
                    attempt,
                    coverage,
                    bound,
                    reservation,
                )
            elif strategy in {"single_agent", "agent"}:
                single_agent = connection.execute(
                    "SELECT * FROM single_agent_job WHERE task_id=?", (job["id"],)
                ).fetchone()
                if single_agent is None or single_agent["cancel_requested"]:
                    raise ValueError("Análise cancelada; nenhuma nova chamada foi enviada.")
                policy = SingleAgentPolicy.model_validate_json(single_agent["policy_json"])
                totals = connection.execute(
                    "SELECT count(*),COALESCE(sum(budget_charge),0),"
                    "COALESCE(sum(max(COALESCE(input_tokens,0),"
                    "COALESCE(json_extract(coverage_json,'$.input_token_bound'),0))),0) "
                    "FROM llm_call WHERE run_id=?",
                    (job["run_id"],),
                ).fetchone()
                if totals[0] >= policy.max_calls or (
                    policy.max_input_tokens is not None
                    and totals[2] + bound > policy.max_input_tokens
                ):
                    raise ValueError(
                        "O limite de chamadas ou tokens acumulados do agente foi atingido."
                    )
                if totals[1] + reservation > policy.cost_cap_usd:
                    raise ValueError(
                        "O teto desta execução foi atingido. Nenhuma chamada foi enviada."
                    )
            if not cached and account["uncertain"]:
                raise ValueError(
                    "Há uma cobrança pendente de conferência. Novas chamadas estão pausadas."
                )
            if not cached and account["charged"] + reservation > account["cap"]:
                raise ValueError(
                    "O saldo reservado para análises foi atingido. Nenhuma chamada foi enviada."
                )
            cursor = connection.execute(
                "INSERT INTO llm_call (run_id,document_id,domains,cache_key,cache_hit,attempt,"
                "text_strategy,original_chars,sent_chars,sent_ranges,created_at,request_json,"
                "accounting_state,budget_charge,coverage_json,multi_agent_participant_id) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,'pending',?,?,?)",
                (
                    job["run_id"],
                    job["document_id"],
                    json.dumps(domains),
                    key,
                    int(cached is not None),
                    attempt,
                    "bm25_selection"
                    if coverage is not None and not coverage["fully_supplied"]
                    else "full",
                    len(ArticleInput.restore(job["input_json"]).markdown),
                    coverage["sent_chars"]
                    if coverage is not None
                    else len(ArticleInput.restore(job["input_json"]).markdown),
                    json.dumps(
                        coverage["sent_ranges"]
                        if coverage is not None
                        else [[0, len(ArticleInput.restore(job["input_json"]).markdown)]]
                    ),
                    data.now(),
                    canonical_json(
                        {
                            "messages": [m.as_record() for m in items],
                            "parameters": params.canonical(),
                        }
                    ),
                    reservation,
                    canonical_json({**coverage, "input_token_bound": bound})
                    if coverage is not None
                    else None,
                    participant.participant_id if participant is not None else None,
                ),
            )
            call_id = cursor.lastrowid
            if participant is not None:
                assert call_id is not None
                multi_agent_budget.record_call(connection, participant, call_id, attempt)
        try:
            if available is not None:
                async with asyncio.timeout(available.seconds):
                    response = await self.client.complete(items, params)
                if response.cost_usd is not None and (
                    not math.isfinite(response.cost_usd) or response.cost_usd < 0
                ):
                    raise ValueError("O provedor retornou um custo inválido; confira a cobrança.")
            else:
                response = (
                    cached.as_cached() if cached else await self.client.complete(items, params)
                )
        except BaseException as exc:
            unknown = not isinstance(exc, ModelError) or exc.charge_unknown
            with self.db.write() as connection:
                connection.execute(
                    "UPDATE llm_call SET error=?,accounting_state=?,budget_charge=?,cost_usd=? "
                    "WHERE id=?",
                    (
                        str(exc) if isinstance(exc, ModelError) else "Chamada interrompida.",
                        "unknown" if unknown else "settled",
                        reservation if unknown else 0,
                        None if unknown else 0,
                        call_id,
                    ),
                )
            raise
        unknown = response.cost_usd is None
        with self.db.write() as connection:
            connection.execute(
                "UPDATE llm_call SET input_tokens=?,output_tokens=?,cost_usd=?,avoided_cost_usd=?,"
                "cost_source=?,latency_ms=?,response_json=?,accounting_state=?,budget_charge=? "
                "WHERE id=?",
                (
                    response.input_tokens,
                    response.output_tokens,
                    response.cost_usd,
                    cached.cost_usd if cached else None,
                    str(response.cost_source),
                    response.latency_ms,
                    canonical_json(asdict(response)),
                    "unknown" if unknown else "settled",
                    reservation if unknown else response.cost_usd,
                    call_id,
                ),
            )
        if participant is not None:
            # Account first, even when cancellation/deadline/cost overrun arrived in flight.
            with self.db.write() as connection:
                multi_agent_budget.allowance(connection, participant)
                account = budget(self.db)
                if account["uncertain"]:
                    raise ValueError("Há cobrança desconhecida; confira antes de continuar.")
                if account["charged"] > account["cap"]:
                    raise ValueError("O custo registrado excedeu o teto global.")
        return response, key

    async def process_one(self, *, task_id: int | None = None) -> bool:
        job = claim(self.db, task_id=task_id)
        if job is None:
            return False
        try:
            await self.evaluate(job)
        except asyncio.CancelledError:
            self.fail(job, "Análise interrompida; confira a cobrança antes de repetir.")
            raise
        except Exception as exc:
            # Provider errors and our validation messages contain no credential/request payload.
            detail = (
                str(exc)
                if isinstance(exc, (ValueError, ModelError))
                else "Falha ao concluir a análise."
            )
            self.fail(job, detail)
        return True

    async def evaluate(self, job: dict[str, Any]) -> None:
        strategy = canonical_strategy(
            self.db.scalar("SELECT strategy FROM run WHERE id=?", (job["run_id"],))
        )
        if strategy == "single_agent":
            from rob.judgement.single_agent import evaluate as evaluate_single_agent

            await evaluate_single_agent(self, job)
        elif strategy == "direct":
            from rob.judgement.direct import evaluate as evaluate_direct

            await evaluate_direct(self, job)
        elif strategy == "multi_agent":
            from rob.judgement.multi_agent import evaluate as evaluate_multi_agent

            await evaluate_multi_agent(self, job["id"])
        else:
            raise ValueError("Estratégia de análise desconhecida.")

    def publish(self, job: dict[str, Any], article: ArticleInput, answer: Answer) -> None:
        if self.db.scalar("SELECT strategy FROM run WHERE id=?", (job["run_id"],)) == "multi_agent":
            raise ValueError("A execução multiagente exige publicação do pacote adjudicado.")
        with self.db.write() as connection:
            # Partial retries inherit only matching input, prompt, scope and configuration.
            previous = connection.execute(
                "SELECT r.run_id FROM review_article r JOIN task t ON t.run_id=r.run_id "
                "JOIN prompt_job j ON j.task_id=t.id "
                "JOIN run previous_run ON previous_run.id=r.run_id "
                "WHERE r.review_id=? AND r.article_id=? "
                "AND j.input_json=? AND j.scope=? AND previous_run.prompt_sha256="
                "(SELECT prompt_sha256 FROM run WHERE id=?) AND j.config_json=? "
                "AND j.repetition=? AND previous_run.strategy="
                "(SELECT strategy FROM run WHERE id=?) LIMIT 1",
                (
                    job["review_id"],
                    job["article_id"],
                    job["input_json"],
                    job["scope"],
                    job["run_id"],
                    job["config_json"],
                    job["repetition"],
                    job["run_id"],
                ),
            ).fetchone()
            requested = set(json.loads(job["domains"]))
            if previous and requested != set(Domain) and job.get("kind") != "experiment":
                for old in connection.execute(
                    "SELECT * FROM machine_judgement WHERE run_id=?",
                    (previous[0],),
                ).fetchall():
                    if old["domain"] in requested:
                        continue
                    columns = [k for k in dict(old) if k != "id"]
                    values = [job["run_id"] if k == "run_id" else old[k] for k in columns]
                    cursor = connection.execute(
                        f"INSERT INTO machine_judgement ({','.join(columns)}) "
                        f"VALUES ({','.join('?' for _ in columns)})",
                        values,
                    )
                    connection.execute(
                        "INSERT INTO prompt_evidence (machine_judgement_id,ordinal,evidence_json) "
                        "SELECT ?,ordinal,evidence_json FROM prompt_evidence "
                        "WHERE machine_judgement_id=?",
                        (cursor.lastrowid, old["id"]),
                    )
            insert_answer(connection, job["run_id"], job["document_id"], article, answer)
            count = connection.execute(
                "SELECT count(*) FROM machine_judgement WHERE run_id=?",
                (job["run_id"],),
            ).fetchone()[0]
            state = "ready" if count == 7 else "partial"
            if self.db.scalar("SELECT kind FROM run WHERE id=?", (job["run_id"],)) == "platform":
                connection.execute(
                    "UPDATE review_article SET run_id=?,state=?,error_detail=NULL,error_code=NULL "
                    "WHERE review_id=? AND article_id=?",
                    (job["run_id"], state, job["review_id"], job["article_id"]),
                )
            connection.execute(
                "UPDATE task SET state='done',finished_at=? WHERE id=?", (data.now(), job["id"])
            )
        data.finish_run(self.db, job["run_id"], state="done" if count == 7 else "partial")

    def fail(self, job: dict[str, Any], detail: str) -> None:
        if self.db.scalar("SELECT 1 FROM multi_agent_job WHERE task_id=?", (job["id"],)):
            from rob.judgement.multi_agent_store import stop

            stop(self.db, job["id"], detail)
            return
        cancelled = self.db.scalar(
            "SELECT cancel_requested FROM single_agent_job WHERE task_id=?", (job["id"],)
        )
        state = "cancelled" if cancelled else "failed"
        with self.db.write() as connection:
            connection.execute(
                "UPDATE task SET state=?,finished_at=?,error=? WHERE id=?",
                (state, data.now(), detail, job["id"]),
            )
            connection.execute(
                "UPDATE review_article SET state='partial',"
                "error_code='judgement_failed',error_detail=? "
                "WHERE review_id=? AND article_id=? AND EXISTS "
                "(SELECT 1 FROM run WHERE id=? AND kind='platform')",
                (detail, job["review_id"], job["article_id"], job["run_id"]),
            )
        data.finish_run(self.db, job["run_id"], state=state)

    async def consume(self) -> None:
        while True:
            if not await self.process_one():
                await asyncio.sleep(0.5)


# Compatibility for existing callers; both strategies use the same execution core.
DirectService = JudgementService
