"""Read-only preparation and atomic enrollment for development multi-agent runs."""

import json
from dataclasses import dataclass
from typing import Any

from rob import data
from rob.domain import Domain
from rob.judgement import multi_agent
from rob.judgement import multi_agent_store as store
from rob.judgement.config import PromptConfig
from rob.judgement.input import ArticleInput, load_input
from rob.judgement.multi_agent_contracts import MultiAgentPolicy
from rob.judgement.prompt import messages, prompt_hash
from rob.judgement.single_agent import parameters
from rob.model.budget import token_bound
from rob.model.cache import canonical_json


@dataclass(frozen=True)
class PreparedMultiAgent:
    document_id: int
    input_json: str
    definition_json: str
    manifest_json: str

    def manifest(self) -> dict[str, Any]:
        result: dict[str, Any] = json.loads(self.manifest_json)
        return result


def prepare(
    database: data.Database,
    review_id: int,
    article_id: int,
    config: PromptConfig,
    *,
    policy: MultiAgentPolicy,
    corpus_version: str,
    prompt_text: str | None = None,
    adjudicator_prompt: str | None = None,
    scope: str = "",
    repetition: int = 0,
) -> PreparedMultiAgent:
    """Validate and describe a run without creating tasks, calls or reservations."""
    if type(repetition) is not int or repetition not in (0, 1, 2):
        raise ValueError("A repetição deve ser 0, 1 ou 2.")
    if not corpus_version or not config.tool_calling:
        raise ValueError("O multiagente exige versão do conjunto dev e perfil com ferramentas.")
    document_id = database.scalar(
        "SELECT ra.document_id FROM review_article ra JOIN article a ON a.id=ra.article_id "
        "JOIN corpus_split s ON s.study_id=a.study_id "
        "WHERE ra.review_id=? AND ra.article_id=? AND s.corpus_version=? AND s.split='dev'",
        (review_id, article_id, corpus_version),
    )
    if document_id is None:
        raise ValueError(
            "O artigo exige extração nesta revisão e cadastro no conjunto dev informado."
        )
    from rob.judgement.service import budget

    account = budget(database)
    if policy.cost_cap_usd > account["cap"]:
        raise ValueError("O teto da execução supera o teto global vigente.")
    article = load_input(database, document_id)
    definition = multi_agent.build_definition(prompt_text, adjudicator_prompt)
    initial = {}
    for role in ("reviewer", "adjudicator"):
        schemas = tuple(definition[f"{role}_tools"])
        params = parameters(config, schemas)
        bound = token_bound(
            messages(
                article, scope, list(Domain), system_instruction=definition[f"{role}_instruction"]
            ),
            config.images,
            tools=schemas,
            tool_choice=params.tool_choice,
        )
        if bound + config.max_tokens > config.context_limit:
            raise ValueError("O artigo excede o contexto configurado; nenhum trecho foi cortado.")
        limits = policy.reviewer if role == "reviewer" else policy.adjudicator
        if bound > min(limits.max_input_tokens, policy.max_input_tokens):
            raise ValueError("A entrada inicial excede o limite acumulado de tokens.")
        estimate = config.price.cost(bound, config.max_tokens) * 1.1
        cap = (
            policy.reviewer_cost_cap_usd if role == "reviewer" else policy.adjudicator_cost_cap_usd
        )
        if estimate > cap:
            raise ValueError("A reserva da entrada inicial excede o teto de um participante.")
        initial[role] = {
            "tokens_entrada_sem_histórico_ou_candidatas": bound,
            "reserva_usd_sem_histórico_ou_candidatas": estimate,
        }
    snapshot = store.definition_snapshot(
        article,
        scope,
        corpus_version,
        repetition,
        config.snapshot(),
        policy.model_dump(mode="json"),
        definition,
    )
    envelope = json.loads(snapshot)
    manifest = {
        "estratégia": "multi_agent",
        "conjunto": "dev",
        "versão_corpus": corpus_version,
        "repetição": repetition,
        "escopo": scope,
        "documento": document_id,
        "modelo": config.model,
        "provedor": config.endpoint,
        "perfil": config.profile_version,
        "configuração": config.snapshot(),
        "política": policy.model_dump(mode="json"),
        "definição_sha256": prompt_hash(snapshot),
        "entrada_sha256": envelope["input_sha256"],
        "markdown_sha256": article.markdown_sha256,
        "ordem_candidatas": envelope["candidate_order"],
        "prompts_sha256": {role: definition[f"{role}_instruction_sha256"] for role in initial},
        "schemas_sha256": {
            role: prompt_hash(canonical_json(definition[f"{role}_tools"])) for role in initial
        },
        "imagens_anexadas": len(article.images),
        "bytes_imagens": sum(i.size for i in article.images),
        "estimativas_iniciais": initial,
        "orçamento": account,
        "observação": "As estimativas não incluem candidatas nem histórico futuro; "
        "não estimam o custo total. Cada pedido será conferido antes do envio.",
    }
    return PreparedMultiAgent(document_id, article.snapshot(), snapshot, canonical_json(manifest))


def enqueue(
    database: data.Database,
    review_id: int,
    article_id: int,
    config: PromptConfig,
    *,
    policy: MultiAgentPolicy,
    corpus_version: str,
    prompt_text: str | None = None,
    adjudicator_prompt: str | None = None,
    scope: str = "",
    repetition: int = 0,
) -> int:
    prepared = prepare(
        database,
        review_id,
        article_id,
        config,
        policy=policy,
        corpus_version=corpus_version,
        prompt_text=prompt_text,
        adjudicator_prompt=adjudicator_prompt,
        scope=scope,
        repetition=repetition,
    )
    envelope = json.loads(prepared.definition_json)
    definition = envelope["definition"]
    digest = prompt_hash(prepared.definition_json)
    article = ArticleInput.restore(prepared.input_json)
    with database.write() as connection:
        current = connection.execute(
            "SELECT document_id FROM review_article WHERE review_id=? AND article_id=?",
            (review_id, article_id),
        ).fetchone()
        if current is None or current["document_id"] != prepared.document_id:
            raise ValueError("A extração mudou durante a preparação; prepare novamente.")
        active = connection.execute(
            "SELECT t.id,t.state,t.domains,r.strategy,r.kind,r.corpus_version,r.split,"
            "r.prompt_sha256,r.cost_cap_usd,j.document_id,j.input_json,j.config_json,"
            "m.definition_json,m.definition_sha256,r.state AS run_state "
            "FROM task t JOIN run r ON r.id=t.run_id JOIN prompt_job j ON j.task_id=t.id "
            "LEFT JOIN multi_agent_job m ON m.task_id=t.id "
            "WHERE t.review_id=? AND t.article_id=? AND t.kind='judge' "
            "AND t.state IN ('pending','running')",
            (review_id, article_id),
        ).fetchone()
        if active:
            if not (
                active["state"] == "pending"
                and active["run_state"] == "pending"
                and active["strategy"] == "multi_agent"
                and active["kind"] == "experiment"
                and active["split"] == "dev"
                and active["corpus_version"] == corpus_version
                and active["document_id"] == prepared.document_id
                and active["input_json"] == prepared.input_json
                and active["config_json"] == canonical_json(config.snapshot())
                and active["definition_json"] == prepared.definition_json
                and active["definition_sha256"] == digest
                and active["prompt_sha256"] == digest
                and active["cost_cap_usd"] == policy.cost_cap_usd
                and set(json.loads(active["domains"])) == set(Domain)
            ):
                raise ValueError("Já existe outra análise deste artigo em andamento.")
            saved = store._job(connection, active["id"])
            store._active(saved)
            if saved["phase"] != "prepared" or saved["deadline_at"] is not None:
                raise ValueError("A tarefa pendente não corresponde a uma preparação íntegra.")
            participants = connection.execute(
                "SELECT role,state FROM multi_agent_participant WHERE task_id=?", (active["id"],)
            ).fetchall()
            if sorted((r["role"], r["state"]) for r in participants) != sorted(
                (r, "pending") for r in store.ROLES
            ):
                raise ValueError("A tarefa pendente não corresponde a uma preparação íntegra.")
            return int(active["id"])
        run_id = connection.execute(
            "INSERT INTO run (kind,strategy,model,provider,prompt_version,prompt_sha256,"
            "extractor,extractor_version,corpus_version,split,parameters,repetition,"
            "cost_cap_usd,state,article_count) VALUES "
            "('experiment','multi_agent',?,'openrouter',?,?,?,?,?,'dev',?,?,?,'pending',1)",
            (
                config.model,
                f"sha256:{digest}",
                digest,
                article.extractor,
                article.extractor_version,
                corpus_version,
                prepared.definition_json,
                repetition,
                policy.cost_cap_usd,
            ),
        ).lastrowid
        task_id = int(
            connection.execute(
                "INSERT INTO task (kind,review_id,article_id,run_id,domains,state,created_at) "
                "VALUES ('judge',?,?,?,?,'pending',?)",
                (review_id, article_id, run_id, json.dumps(list(Domain)), data.now()),
            ).lastrowid
            or 0
        )
        connection.execute(
            "INSERT INTO prompt_job VALUES (?,?,?,?,?,?,?)",
            (
                task_id,
                prepared.document_id,
                "custom" if prompt_text is not None else "active",
                scope,
                repetition,
                prepared.input_json,
                canonical_json(config.snapshot()),
            ),
        )
        store.enroll(
            connection, task_id, policy=policy.model_dump(mode="json"), definition=definition
        )
        return task_id
