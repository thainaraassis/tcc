"""Public multi-agent preparation, queue dispatch and CLI with synthetic artifacts only."""

import json
from dataclasses import replace

import pytest
from test_judgement import answer_for, fixture_messages
from test_judgement import seeded as seeded
from test_multi_agent_budget import NoCache, policy
from test_multi_agent_flow import ScriptedClient
from test_multi_agent_store import platform_snapshot

from rob.cli import run_strategy
from rob.domain import Domain
from rob.judgement import multi_agent_prepare as preparation
from rob.judgement import multi_agent_store as store
from rob.judgement.config import PromptConfig
from rob.judgement.contracts import Answer
from rob.judgement.input import load_input
from rob.judgement.multi_agent_contracts import ParticipantLimits
from rob.judgement.prompt import PROMPTS, prompt_hash
from rob.judgement.service import JudgementService, claim, enqueue, recover
from rob.judgement.single_agent_tools import SingleAgentPolicy
from rob.model.cache import canonical_json


@pytest.fixture
def public_case(seeded):
    db, review, article_id, document_id, cache = seeded
    with db.write() as connection:
        connection.execute("UPDATE article SET study_id='synthetic' WHERE id=?", (article_id,))
        connection.execute("INSERT INTO corpus_split VALUES ('synthetic','v1','dev')")
        connection.execute("INSERT INTO corpus_split VALUES ('synthetic','v2','dev')")
    answer = Answer.model_validate_json(answer_for(fixture_messages(db, document_id)))
    return {
        "db": db,
        "review": review,
        "review_id": review.id,
        "article_id": article_id,
        "document_id": document_id,
        "source": load_input(db, document_id),
        "cache": cache,
        "answers": {r: answer.model_copy(deep=True) for r in store.ROLES},
        "config": PromptConfig.for_model(),
    }


def schedule(case, **overrides):
    return enqueue(
        case["db"],
        case["review_id"],
        case["article_id"],
        overrides.pop("config", case["config"]),
        **{
            "strategy": "multi_agent",
            "experiment": True,
            "corpus_version": "v1",
            "multi_agent_policy": policy(),
        }
        | overrides,
    )


def prepare(case, **overrides):
    return preparation.prepare(
        case["db"],
        case["review_id"],
        case["article_id"],
        overrides.pop("config", case["config"]),
        **{"policy": policy(), "corpus_version": "v1"} | overrides,
    )


def cli_args(case, tmp_path, *extra):
    path = tmp_path / "policy.json"
    path.write_text(canonical_json(policy().model_dump(mode="json")))
    return run_strategy.argument_parser(experimental=True).parse_args(
        [
            f"--review={case['review'].token}",
            "--article",
            str(case["article_id"]),
            "--strategy",
            "multi_agent",
            "--multi-agent-policy-file",
            str(path),
            "--prompt-file",
            str(PROMPTS / "structured.txt"),
            "--corpus-version",
            "v1",
            "--repetition",
            "0",
            *extra,
        ]
    )


def test_preparation_is_read_only_and_matches_frozen_enrollment(public_case):
    case = public_case
    db = case["db"]
    before = db.connect().total_changes
    result = prepare(case)
    assert db.connect().total_changes == before
    assert db.scalar("SELECT count(*) FROM prompt_job") == 0
    assert (
        result.manifest()["estimativas_iniciais"]["adjudicator"][
            "tokens_entrada_sem_histórico_ou_candidatas"
        ]
        > 0
    )
    task = schedule(case)
    saved = store.snapshot(db, task)["job"]
    assert saved["definition_json"] == result.definition_json
    assert saved["definition_sha256"] == result.manifest()["definição_sha256"]
    assert saved["input_json"] == result.input_json
    assert db.scalar("SELECT prompt_sha256 FROM run WHERE strategy='multi_agent'") == prompt_hash(
        result.definition_json
    )
    assert schedule(case) == task
    assert db.scalar("SELECT count(*) FROM multi_agent_participant") == 3
    assert db.scalar("SELECT count(*) FROM multi_agent_job") == 1


@pytest.mark.parametrize(
    "change",
    [
        "scope",
        "repetition",
        "clinical",
        "adjudicator",
        "policy",
        "config",
        "corpus",
        "source",
        "running",
    ],
)
def test_pending_identity_conflicts_never_reuse_or_create_another_task(
    public_case, monkeypatch, change
):
    case = public_case
    task = schedule(case)
    updates = {}
    if change == "scope":
        updates["scope"] = "Different scope"
    elif change == "repetition":
        updates["repetition"] = 1
    elif change == "clinical":
        updates["prompt_text"] = "Different clinical instructions"
    elif change == "adjudicator":
        updates["adjudicator_prompt"] = "Different operation"
    elif change == "policy":
        updates["multi_agent_policy"] = policy(max_calls=17)
    elif change == "config":
        updates["config"] = PromptConfig.for_model(temperature=0.1)
    elif change == "corpus":
        updates["corpus_version"] = "v2"
    elif change == "source":
        source = replace(case["source"], manifest_sha256="different")
        monkeypatch.setattr(preparation, "load_input", lambda *a: source)
    else:
        claim(case["db"], task_id=task)
    with pytest.raises(ValueError, match="outra análise"):
        schedule(case, **updates)
    assert case["db"].scalar("SELECT count(*) FROM multi_agent_job") == 1


@pytest.mark.parametrize(
    "overrides",
    [
        {"experiment": False},
        {"corpus_version": None},
        {"multi_agent_policy": None},
        {"domains": [Domain.D1]},
        {"single_agent_policy": SingleAgentPolicy(cost_cap_usd=1.0)},
        {"strategy": "direct"},
        {"strategy": "single_agent"},
        {"repetition": True},
    ],
)
def test_service_rejects_invalid_combinations_without_tasks(public_case, overrides):
    with pytest.raises(ValueError):
        schedule(public_case, **overrides)
    assert public_case["db"].scalar("SELECT count(*) FROM prompt_job") == 0


@pytest.mark.parametrize(
    "change", ["test", "missing_dev", "no_tools", "context", "tokens", "money", "global_cap"]
)
def test_preparation_guards_run_before_enrollment(public_case, change):
    case = public_case
    updates = {}
    with case["db"].write() as connection:
        if change == "test":
            connection.execute("UPDATE corpus_split SET split='test'")
        elif change == "missing_dev":
            connection.execute("DELETE FROM corpus_split")
        elif change == "global_cap":
            connection.execute("UPDATE prompt_budget SET cap_usd=0.5")
    if change == "no_tools":
        updates["config"] = PromptConfig.for_model(tool_calling=False)
    elif change == "context":
        updates["config"] = PromptConfig.for_model(context_limit=10000)
    elif change == "tokens":
        updates["multi_agent_policy"] = policy(reviewer=ParticipantLimits(max_input_tokens=1))
    elif change == "money":
        updates["multi_agent_policy"] = policy().model_copy(
            update={
                "reviewer_cost_cap_usd": 0.000001,
                "adjudicator_cost_cap_usd": 0.000001,
                "cost_cap_usd": 0.000003,
            }
        )
    with pytest.raises(ValueError):
        schedule(case, **updates)
    assert case["db"].scalar("SELECT count(*) FROM prompt_job") == 0


async def test_public_worker_runs_all_roles_once_and_preserves_platform(public_case):
    case = public_case
    before = platform_snapshot(case["db"])
    case["id"] = schedule(case)
    client = ScriptedClient(case, {})
    service = JudgementService(case["db"], client, NoCache())
    assert await service.process_one()
    assert not await service.process_one()
    assert len(client.calls) == 6
    assert case["db"].scalar("SELECT attempts FROM task WHERE id=?", (case["id"],)) == 1
    assert case["db"].scalar("SELECT count(*) FROM machine_judgement") == 7
    assert platform_snapshot(case["db"]) == before
    assert all(
        p["state"] == "completed" for p in store.snapshot(case["db"], case["id"])["participants"]
    )


async def test_worker_rechecks_dev_membership_before_dispatch(public_case):
    case = public_case
    case["id"] = schedule(case)
    with case["db"].write() as connection:
        connection.execute("UPDATE corpus_split SET split='test'")
    client = ScriptedClient(case, {})
    assert await JudgementService(case["db"], client, NoCache()).process_one()
    assert not client.calls
    assert store.snapshot(case["db"], case["id"])["job"]["task_state"] == "failed"


def test_crash_after_claim_is_failed_without_replaying_or_publishing(public_case):
    case = public_case
    task = schedule(case)
    assert claim(case["db"])["id"] == task
    recover(case["db"])
    assert claim(case["db"]) is None
    assert store.snapshot(case["db"], task)["job"]["task_state"] == "failed"
    assert case["db"].scalar("SELECT count(*) FROM llm_call") == 0


def test_enrollment_rolls_back_run_task_and_participants_together(public_case, monkeypatch):
    original = store.enroll

    def crash(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError("synthetic crash")

    monkeypatch.setattr(store, "enroll", crash)
    with pytest.raises(RuntimeError):
        schedule(public_case)
    db = public_case["db"]
    assert db.scalar("SELECT count(*) FROM run") == 0
    for table in ("prompt_job", "multi_agent_job", "multi_agent_participant", "multi_agent_event"):
        assert db.scalar(f"SELECT count(*) FROM {table}") == 0


async def test_cli_dry_run_uses_no_client_key_cache_or_queue(
    public_case, tmp_path, monkeypatch, capsys
):
    case = public_case
    monkeypatch.setenv("ROB_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    for name in ("OpenRouterClient", "CacheStore", "enqueue", "acquire_worker_lock"):
        monkeypatch.setattr(
            run_strategy, name, lambda *a, **kw: pytest.fail("Dry run must not dispatch")
        )
    args = cli_args(case, tmp_path)
    assert await run_strategy.run(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["estratégia"] == "multi_agent"
    assert report["modo"] == "preparação sem chamada de API"
    assert set(report["prompts_sha256"]) == {"reviewer", "adjudicator"}
    assert case["db"].scalar("SELECT count(*) FROM prompt_job") == 0
    assert case["db"].scalar("SELECT count(*) FROM llm_call") == 0


@pytest.mark.parametrize(
    "change", ["missing_policy", "wrong_cap", "wrong_strategy", "duplicate_json", "nan", "not_dev"]
)
async def test_cli_invalid_preparations_do_not_schedule(public_case, tmp_path, monkeypatch, change):
    case = public_case
    monkeypatch.setenv("ROB_DATA_DIR", str(tmp_path))
    args = cli_args(case, tmp_path)
    if change == "missing_policy":
        args.multi_agent_policy_file = None
    elif change == "wrong_cap":
        args.cost_cap_usd = 0.2
    elif change == "wrong_strategy":
        args.strategy = "direct"
    elif change == "duplicate_json":
        raw = args.multi_agent_policy_file.read_text()
        args.multi_agent_policy_file.write_text(raw[:-1] + ',"cost_cap_usd":1.0}')
    elif change == "nan":
        args.multi_agent_policy_file.write_text('{"cost_cap_usd":NaN}')
    else:
        with case["db"].write() as connection:
            connection.execute("UPDATE corpus_split SET split='test'")
    with pytest.raises(ValueError):
        await run_strategy.run(args)
    assert case["db"].scalar("SELECT count(*) FROM prompt_job") == 0


async def test_cli_execute_dispatches_requested_task_with_simulated_client(
    public_case, tmp_path, monkeypatch, capsys
):
    case = public_case
    monkeypatch.setenv("ROB_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OPENROUTER_API_KEY", "synthetic-not-a-real-key")
    client = ScriptedClient(case, {})
    closed = []

    async def close():
        closed.append(True)

    client.close = close
    complete = client.complete

    async def complete_enqueued(items, params):
        case["id"] = case["db"].scalar("SELECT task_id FROM multi_agent_job")
        return await complete(items, params)

    client.complete = complete_enqueued

    def factory(*args, **kwargs):
        return client

    monkeypatch.setattr(run_strategy, "OpenRouterClient", factory)
    assert await run_strategy.run(cli_args(case, tmp_path, "--execute")) == 0
    assert len(client.calls) == 6 and closed == [True]
    assert case["db"].scalar("SELECT state FROM task WHERE id=?", (case["id"],)) == "done"
    assert '"estado": "done"' in capsys.readouterr().out


async def test_cli_missing_key_does_not_leave_pending_work(public_case, tmp_path, monkeypatch):
    monkeypatch.setenv("ROB_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        await run_strategy.run(cli_args(public_case, tmp_path, "--execute"))
    assert public_case["db"].scalar("SELECT count(*) FROM prompt_job") == 0


def test_platform_cli_does_not_offer_multi_agent():
    with pytest.raises(SystemExit):
        run_strategy.argument_parser().parse_args(
            ["--review", "synthetic", "--article", "1", "--strategy", "multi_agent"]
        )


async def test_real_transport_adapter_with_mock_http_runs_three_sessions(public_case):
    import httpx2 as httpx
    from openai import AsyncOpenAI

    from rob.model.client import Message, OpenRouterClient

    case = public_case
    case["id"] = schedule(case)
    scripted = ScriptedClient(case, {})
    wire_requests = []

    async def handler(request):
        body = json.loads(request.content)
        wire_requests.append(body)
        items = [Message(m["role"], m.get("content") or "") for m in body["messages"]]
        result = await scripted.complete(items, None)
        assert body["provider"]["allow_fallbacks"] is False
        assert "response_format" not in body
        return httpx.Response(
            200,
            json={
                "id": "synthetic",
                "model": case["config"].model,
                "object": "chat.completion",
                "created": 0,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [c.as_payload() for c in result.tool_calls],
                            "reasoning_details": list(result.reasoning_details),
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                    "cost": 0.001,
                },
            },
        )

    client = OpenRouterClient("synthetic")
    await client.close()
    client._client = AsyncOpenAI(
        api_key="synthetic",
        base_url="https://test.invalid/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    try:
        assert await JudgementService(case["db"], client, NoCache()).process_one()
    finally:
        await client.close()
    assert store.snapshot(case["db"], case["id"])["job"]["task_state"] == "done"
    assert len(wire_requests) == 6
    assert "check_assessment" in {t["function"]["name"] for t in wire_requests[0]["tools"]}
    assert "check_adjudication" in {t["function"]["name"] for t in wire_requests[4]["tools"]}
    assert case["db"].scalar("SELECT SUM(budget_charge) FROM llm_call") == pytest.approx(0.006)


async def test_cli_client_setup_failure_does_not_enqueue(public_case, tmp_path, monkeypatch):
    monkeypatch.setenv("ROB_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OPENROUTER_API_KEY", "synthetic")

    def fail(*args, **kwargs):
        raise RuntimeError("Synthetic setup failure")

    monkeypatch.setattr(run_strategy, "OpenRouterClient", fail)
    with pytest.raises(RuntimeError):
        await run_strategy.run(cli_args(public_case, tmp_path, "--execute"))
    assert public_case["db"].scalar("SELECT count(*) FROM prompt_job") == 0


@pytest.mark.parametrize("change", ["uncertain", "insufficient_balance"])
async def test_cli_unavailable_budget_does_not_create_paid_work(
    public_case, tmp_path, monkeypatch, change
):
    case = public_case
    monkeypatch.setenv("ROB_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OPENROUTER_API_KEY", "synthetic")
    monkeypatch.setattr(
        run_strategy,
        "budget",
        lambda db: {
            "cap": 15.0,
            "charged": 0.0 if change == "uncertain" else 15.0,
            "uncertain": int(change == "uncertain"),
        },
    )
    with pytest.raises(ValueError, match="saldo insuficiente"):
        await run_strategy.run(cli_args(case, tmp_path, "--execute"))
    assert case["db"].scalar("SELECT count(*) FROM prompt_job") == 0


def test_concurrent_identical_enqueues_create_one_run(public_case):
    from concurrent.futures import ThreadPoolExecutor

    case = public_case

    def add():
        try:
            return schedule(case)
        finally:
            case["db"].close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks = list(pool.map(lambda _: add(), range(2)))
    assert tasks[0] == tasks[1]
    assert case["db"].scalar("SELECT count(*) FROM multi_agent_job") == 1
    assert case["db"].scalar("SELECT count(*) FROM multi_agent_participant") == 3


def test_targeted_claim_does_not_take_a_different_pending_task(public_case):
    case = public_case
    task = schedule(case)
    assert claim(case["db"], task_id=task + 1000) is None
    assert store.snapshot(case["db"], task)["job"]["task_state"] == "pending"
    assert claim(case["db"], task_id=task)["id"] == task


@pytest.mark.parametrize(
    "sql",
    [
        "UPDATE multi_agent_job SET cancel_requested=1",
        "UPDATE multi_agent_job SET phase='reviewer_a'",
        "UPDATE multi_agent_participant SET state='skipped' WHERE role='reviewer_b'",
        "UPDATE prompt_job SET scope='altered'",
    ],
)
def test_corrupted_pending_state_cannot_be_reused(public_case, sql):
    case = public_case
    schedule(case)
    with case["db"].write() as connection:
        connection.execute(sql)
    with pytest.raises(ValueError):
        schedule(case)
    assert case["db"].scalar("SELECT count(*) FROM multi_agent_job") == 1
