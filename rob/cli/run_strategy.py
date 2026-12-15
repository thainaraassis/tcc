"""Prepare or explicitly run one judgement strategy through the shared execution service.

The command line names the direct strategy "prompt"; stored runs keep the identifier "direct".
Choosing multi_agent switches to the development-set options that strategy requires.
"""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from rob import data
from rob.domain import Domain
from rob.extraction.worker import acquire_worker_lock
from rob.judgement.config import PromptConfig
from rob.judgement.input import load_input
from rob.judgement.multi_agent_contracts import MultiAgentPolicy
from rob.judgement.multi_agent_prepare import prepare as prepare_multi_agent
from rob.judgement.multi_agent_review import _parse
from rob.judgement.prompt import instruction, messages, prompt_hash
from rob.judgement.service import JudgementService, budget, canonical_strategy, enqueue, recover
from rob.judgement.single_agent import parameters as single_agent_parameters
from rob.judgement.single_agent_tools import SingleAgentPolicy, tool_schemas
from rob.model.budget import token_bound
from rob.model.cache import CacheStore
from rob.model.client import OpenRouterClient


async def run(args: argparse.Namespace) -> int:
    prompt_text = args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else None
    is_single_agent = args.strategy == "single_agent"
    is_multi_agent = args.strategy == "multi_agent"
    policy_file = getattr(args, "multi_agent_policy_file", None)
    adjudicator_file = getattr(args, "adjudicator_prompt_file", None)
    if not is_multi_agent and (policy_file or adjudicator_file):
        raise ValueError("Os arquivos multiagentes exigem --strategy multi_agent.")
    if is_multi_agent and (not args.experiment or policy_file is None):
        raise ValueError("O multiagente exige modo experimental e --multi-agent-policy-file.")
    multi_policy = (
        MultiAgentPolicy.model_validate(_parse(policy_file.read_text(encoding="utf-8")))
        if policy_file
        else None
    )
    if (
        multi_policy
        and args.cost_cap_usd is not None
        and args.cost_cap_usd != multi_policy.cost_cap_usd
    ):
        raise ValueError("--cost-cap-usd deve coincidir com o teto da política multiagente.")
    adjudicator_prompt = adjudicator_file.read_text(encoding="utf-8") if adjudicator_file else None
    if is_single_agent and args.cost_cap_usd is None:
        raise ValueError("Informe --cost-cap-usd para definir o teto desta execução do agente.")
    policy = SingleAgentPolicy(cost_cap_usd=args.cost_cap_usd) if is_single_agent else None
    system_instruction = instruction(prompt_text, single_agent=is_single_agent)
    config = PromptConfig.from_environment()
    params = (
        single_agent_parameters(config, tool_schemas()) if is_single_agent else config.parameters()
    )
    directory = Path(os.environ.get("ROB_DATA_DIR", "data")).resolve()
    db = data.open_database(directory / "app.sqlite3")
    lock = None
    cache = None
    client = None
    try:
        review = data.find_review_by_token(db, args.review)
        if review is None:
            raise ValueError("Revisão não encontrada.")
        # Same outcome the platform sends: the one recorded for the review.
        scope = review.outcome
        if multi_policy:
            prepared = prepare_multi_agent(
                db,
                review.id,
                args.article,
                config,
                policy=multi_policy,
                corpus_version=args.corpus_version,
                prompt_text=prompt_text,
                adjudicator_prompt=adjudicator_prompt,
                scope=scope,
                repetition=args.repetition,
            )
            print(
                json.dumps(
                    {
                        "modo": "execução" if args.execute else "preparação sem chamada de API",
                        **prepared.manifest(),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        else:
            document_id = db.scalar(
                "SELECT document_id FROM review_article WHERE review_id=? AND article_id=?",
                (review.id, args.article),
            )
            if document_id is None:
                raise ValueError("Artigo sem extração nesta revisão.")
            article = load_input(db, document_id)
            bound = token_bound(
                messages(
                    article,
                    scope,
                    list(Domain),
                    system_instruction=system_instruction,
                ),
                config.images,
                response_format=params.response_format,
                tools=params.tools,
                tool_choice=params.tool_choice,
            )
            print(
                json.dumps(
                    {
                        "modo": "execução" if args.execute else "preparação sem chamada de API",
                        "modelo": config.model,
                        "estratégia": args.strategy,
                        "limites_agente": policy.model_dump() if policy else None,
                        "provedor": config.endpoint,
                        "perfil": config.profile_version,
                        "prompt_sha256": prompt_hash(system_instruction),
                        "configuração": config.snapshot(),
                        "markdown_sha256": article.markdown_sha256,
                        "imagens_anexadas": len(article.images),
                        "bytes_imagens": sum(image.size for image in article.images),
                        "limite_conservador_tokens_entrada": bound,
                        "cabe_no_contexto": bound + config.max_tokens <= config.context_limit,
                        "reserva_estimada_usd_por_tentativa": config.price.cost(
                            bound, config.max_tokens
                        )
                        * 1.1,
                        "orçamento": budget(db),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        if not args.execute:
            return 0
        if multi_policy:
            account = budget(db)
            initial = prepared.manifest()["estimativas_iniciais"]["reviewer"][
                "reserva_usd_sem_histórico_ou_candidatas"
            ]
            if account["uncertain"] or account["charged"] + initial > account["cap"]:
                raise ValueError(
                    "Há cobrança incerta ou saldo insuficiente; nenhuma tarefa foi criada."
                )
        key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not key:
            raise ValueError("Configure OPENROUTER_API_KEY antes de executar.")
        lock = acquire_worker_lock(directory / "judgements")
        recover(db)
        # Refuse before enqueuing: an unsuccessful CLI invocation must not leave new paid work.
        other = db.scalar(
            "SELECT count(*) FROM task t JOIN prompt_job j ON j.task_id=t.id "
            "WHERE t.state='pending' AND (t.review_id<>? OR t.article_id<>?)",
            (review.id, args.article),
        )
        if other:
            raise ValueError(
                "Há outras análises na fila. Retome pela plataforma antes de usar a CLI."
            )
        # Initialize local resources before enqueue: setup failure must leave no paid work.
        cache = CacheStore(directory / "cache.sqlite3")
        client = OpenRouterClient(key, prices={config.model: config.price})
        service = JudgementService(db, client, cache)
        task_id = enqueue(
            db,
            review.id,
            args.article,
            config,
            prompt_text=prompt_text,
            scope=scope,
            repetition=args.repetition,
            experiment=args.experiment,
            corpus_version=args.corpus_version,
            strategy="direct" if args.strategy == "prompt" else args.strategy,
            single_agent_policy=policy,
            multi_agent_policy=multi_policy,
            adjudicator_prompt=adjudicator_prompt,
        )
        await service.process_one(task_id=task_id)
        task = db.query_one("SELECT * FROM task WHERE id=?", (task_id,))
        assert task is not None
        print(
            json.dumps(
                {
                    "execução": task["run_id"],
                    "estado": task["state"],
                    "erro": task["error"],
                    "orçamento": budget(db),
                },
                ensure_ascii=False,
            )
        )
        return 0 if task["state"] == "done" else 1
    finally:
        if client:
            await client.close()
        if cache:
            cache.close()
        if lock:
            lock.close()
        db.close()


def _cli_strategy(value: str) -> str:
    """Keep the public name "prompt"; historical aliases still resolve to stored names."""
    return value if value == "prompt" else canonical_strategy(value)


def argument_parser(*, experimental: bool = False) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Preparar ou executar julgamento RoB 1 por prompt ou agente."
    )
    parser.add_argument("--env-file", default=".env", help="Arquivo local de configuração.")
    parser.add_argument("--review", required=True, help="Token da revisão, presente na URL.")
    parser.add_argument("--article", required=True, type=int, help="Identificador do artigo.")
    parser.add_argument(
        "--strategy",
        type=_cli_strategy,
        choices=["prompt", "single_agent", "multi_agent"]
        if experimental
        else ["prompt", "single_agent"],
        default="prompt",
        help="prompt (padrão), single_agent ou multi_agent (experimental, no conjunto dev).",
    )
    parser.add_argument(
        "--cost-cap-usd",
        type=float,
        help="Teto do single agent; no multiagente, deve coincidir com a política JSON.",
    )
    parser.add_argument(
        "--repetition", type=int, choices=[0, 1, 2], default=0, required=experimental
    )
    parser.set_defaults(
        experiment=experimental,
        corpus_version=None,
        prompt_file=None,
        multi_agent_policy_file=None,
        adjudicator_prompt_file=None,
    )
    if experimental:
        parser.description = "Preparar ou executar julgamentos experimentais no conjunto dev."
        parser.add_argument(
            "--prompt-file",
            type=Path,
            required=True,
            help="Instruções clínicas experimentais; base comum dos participantes no multiagente.",
        )
        parser.add_argument("--corpus-version", required=True)
        parser.add_argument(
            "--multi-agent-policy-file",
            type=Path,
            help="Política JSON obrigatória para multi_agent, com tetos explícitos.",
        )
        parser.add_argument(
            "--adjudicator-prompt-file",
            type=Path,
            help="Instrução operacional alternativa do adjudicador em desenvolvimento.",
        )
    parser.add_argument(
        "--execute", action="store_true", help="Executar chamadas pagas. Sem isso, apenas prepara."
    )
    return parser


def _selects_multi_agent(argv: list[str]) -> bool:
    """Multi-agent runs need the development-set options, so the choice picks the parser."""
    probe = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    probe.add_argument("--strategy")
    return bool(probe.parse_known_args(argv)[0].strategy == "multi_agent")


def main(*, experimental: bool = False) -> None:
    experimental = experimental or _selects_multi_agent(sys.argv[1:])
    parser = argument_parser(experimental=experimental)
    args = parser.parse_args()
    load_dotenv(args.env_file, override=False)
    try:
        raise SystemExit(asyncio.run(run(args)))
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
