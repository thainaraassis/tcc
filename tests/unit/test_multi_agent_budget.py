"""Offline budget/dispatch integration with a synthetic client and temporary ledger."""

import asyncio
import json
from dataclasses import replace

import pytest
from pydantic import ValidationError
from test_multi_agent_store import prepare

from rob import data
from rob.domain import Domain
from rob.judgement import multi_agent_budget as limits
from rob.judgement import multi_agent_store as store
from rob.judgement.config import PromptConfig
from rob.judgement.multi_agent_contracts import (
    MultiAgentCallContext,
    MultiAgentPolicy,
    ParticipantLimits,
    adjudication_tool_schemas,
)
from rob.judgement.prompt import prompt_hash
from rob.judgement.service import JudgementService, budget, cancel_multi_agent, recover
from rob.judgement.single_agent import parameters
from rob.judgement.single_agent_tools import tool_schemas
from rob.model.budget import token_bound
from rob.model.cache import canonical_json
from rob.model.client import Message, ModelError, ModelResponse
from rob.model.cost import CostSource


class NoCache:
    def get(self, key):
        raise AssertionError("Multi-agent calls must never consult the response cache")


class Client:
    provider = "synthetic"

    def __init__(self, action=None):
        self.calls = []
        self.action = action

    async def complete(self, items, params):
        self.calls.append((items, params))
        if self.action:
            result = self.action()
            if asyncio.iscoroutine(result):
                return await result
            return result
        return response()


def response(**changes):
    return replace(
        ModelResponse("synthetic", 10, 5, 0.001, CostSource.PROVIDER, 1, "synthetic"), **changes
    )


def policy(**changes):
    return MultiAgentPolicy(
        reviewer_cost_cap_usd=0.5, adjudicator_cost_cap_usd=0.5, cost_cap_usd=1.0, **changes
    )


@pytest.fixture
def setup(tmp_path):
    databases = []

    def build(selected=None, action=None):
        db = data.open_database(tmp_path / f"case-{len(databases)}.sqlite3")
        databases.append(db)
        case = prepare(db, enroll=False)
        selected = selected or policy()
        config = PromptConfig.for_model(
            max_tokens=512,
            input_price=1.0,
            output_price=1.0,
            reasoning_mode="omit",
            reasoning_tokens=None,
            reasoning_effort=None,
        )
        with db.write() as connection:
            connection.execute(
                "UPDATE prompt_job SET config_json=? WHERE task_id=?",
                (canonical_json(config.snapshot()), case["id"]),
            )
            connection.execute(
                "UPDATE run SET cost_cap_usd=? WHERE id=?", (selected.cost_cap_usd, case["run_id"])
            )
            store.enroll(
                connection,
                case["id"],
                policy=selected.model_dump(mode="json"),
                definition={"synthetic": True},
            )
        participant_id = store.start_participant(db, case["id"], "reviewer_a")
        job = dict(store.snapshot(db, case["id"])["job"])
        job["id"] = case["id"]
        ctx = MultiAgentCallContext(
            task_id=case["id"], participant_id=participant_id, role="reviewer_a"
        )
        client = Client(action)
        case.update(
            job=job,
            ctx=ctx,
            config=config,
            client=client,
            service=JudgementService(db, client, NoCache()),
            items=[Message("user", case["source"].markdown)],
            params=parameters(config, tool_schemas()),
            coverage={
                "fully_supplied": True,
                "sent_chars": len(case["source"].markdown),
                "sent_ranges": [[0, len(case["source"].markdown)]],
            },
        )
        return case

    yield build
    for db in databases:
        db.close()


async def call(case, attempt=None, **changes):
    if attempt is None:
        attempt = (
            case["db"].scalar("SELECT count(*) FROM llm_call WHERE run_id=?", (case["run_id"],)) + 1
        )
    values = {
        "job": case["job"],
        "items": case["items"],
        "params": case["params"],
        "config": case["config"],
        "domains": list(Domain),
        "attempt": attempt,
        "coverage": case["coverage"],
        "participant": case["ctx"],
    } | changes
    return await case["service"].call(**values)


def next_role(case, role):
    old = case["ctx"]
    digest = prompt_hash(canonical_json(case["answer"].model_dump()))
    store.confirm_reviewer(case["db"], case["id"], old.role, case["answer"], digest)
    participant_id = store.start_participant(case["db"], case["id"], role)
    case["ctx"] = MultiAgentCallContext(
        task_id=case["id"], participant_id=participant_id, role=role
    )
    schemas = adjudication_tool_schemas() if role == "adjudicator" else tool_schemas()
    case["params"] = parameters(case["config"], schemas)


def estimate(case):
    bound = token_bound(
        case["items"],
        case["config"].images,
        tools=case["params"].tools,
        tool_choice=case["params"].tool_choice,
    )
    return bound, case["config"].price.cost(bound, case["params"].max_tokens) * 1.1


@pytest.mark.parametrize("value", [None, 0, -1, float("inf"), float("nan"), "1", True, 16])
@pytest.mark.parametrize(
    "field", ["reviewer_cost_cap_usd", "adjudicator_cost_cap_usd", "cost_cap_usd"]
)
def test_money_must_be_explicit_finite_positive_and_bounded(field, value):
    raw = policy().model_dump()
    raw[field] = value
    with pytest.raises(ValidationError):
        MultiAgentPolicy.model_validate(raw)


@pytest.mark.parametrize("individual,total", [(0.3, 0.9), (0.1, 0.3), (0.22, 0.66)])
def test_decimal_cap_sum_accepts_equality_without_allowing_a_real_excess(individual, total):
    import math

    amounts = dict(reviewer_cost_cap_usd=individual, adjudicator_cost_cap_usd=individual)
    assert MultiAgentPolicy(**amounts, cost_cap_usd=total).cost_cap_usd == total
    with pytest.raises(ValidationError):
        MultiAgentPolicy(**amounts, cost_cap_usd=math.nextafter(total, math.inf))


def test_money_has_no_defaults_and_relationships_are_enforced():
    with pytest.raises(ValidationError):
        MultiAgentPolicy()
    for amounts in [(2, 1, 1), (1, 2, 1), (1, 1, 4)]:
        with pytest.raises(ValidationError):
            MultiAgentPolicy(
                reviewer_cost_cap_usd=amounts[0],
                adjudicator_cost_cap_usd=amounts[1],
                cost_cap_usd=amounts[2],
            )
    assert (
        policy().cost_cap_usd
        < 2 * policy().reviewer_cost_cap_usd + policy().adjudicator_cost_cap_usd
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("max_calls", 7),
        ("max_tools", 13),
        ("max_repairs", 3),
        ("max_input_tokens", None),
        ("max_input_tokens", 1800001),
        ("max_input_tokens", float("inf")),
        ("max_seconds", 601),
        ("max_seconds", float("nan")),
        ("max_calls", True),
        ("max_tools", "12"),
    ],
)
def test_local_limits_are_strict_and_finite(field, value):
    with pytest.raises(ValidationError):
        ParticipantLimits.model_validate({field: value})


@pytest.mark.parametrize(
    "field,value",
    [
        ("max_calls", 19),
        ("max_tools", 37),
        ("max_repairs", 7),
        ("max_input_tokens", None),
        ("max_input_tokens", 1800001),
        ("max_seconds", 1801),
        ("version", "unbounded"),
        ("reviewer_a", {}),
    ],
)
def test_total_policy_cannot_expand_v1_or_separate_reviewer_limits(field, value):
    with pytest.raises(ValidationError):
        MultiAgentPolicy.model_validate(policy().model_dump() | {field: value})


@pytest.mark.parametrize("role", ["reviewer", "adjudicator"])
def test_v1_cannot_silently_accept_v2_participant_token_limits(role):
    with pytest.raises(ValidationError):
        policy(**{role: ParticipantLimits(max_input_tokens=600001)})


def test_v2_explicitly_accepts_bounded_larger_cumulative_input():
    selected = policy(
        version="multi-agent-adjudicated-v2",
        reviewer=ParticipantLimits(max_input_tokens=1800000),
        adjudicator=ParticipantLimits(max_input_tokens=1800000),
        max_input_tokens=5400000,
    )
    assert selected.reviewer == selected.adjudicator
    assert selected.max_calls == 18 and selected.max_repairs == 6
    assert selected.cost_cap_usd == policy().cost_cap_usd
    with pytest.raises(ValidationError):
        MultiAgentPolicy.model_validate(selected.model_dump() | {"max_input_tokens": 5400001})
    assert policy().reviewer.max_input_tokens == 600000
    assert policy().version == "multi-agent-adjudicated-v1"


async def test_v2_cumulative_input_limit_still_blocks_before_dispatch(setup):
    case = setup(
        policy(
            version="multi-agent-adjudicated-v2",
            reviewer=ParticipantLimits(max_input_tokens=1),
        )
    )
    with pytest.raises(ValueError, match="tokens"):
        await call(case)
    assert not case["client"].calls
    assert case["db"].scalar("SELECT count(*) FROM llm_call") == 0


def test_equal_reviewer_limits_and_frozen_policy():
    selected = policy(reviewer=ParticipantLimits(max_calls=4, max_repairs=0))
    assert selected.limits("reviewer_a") == selected.limits("reviewer_b")
    assert selected.cost_cap("reviewer_a") == selected.cost_cap("reviewer_b")
    with pytest.raises(ValidationError):
        selected.reviewer.max_calls = 6


async def test_reservation_precedes_dispatch_and_settlement_preserves_real_cost(setup):
    case = setup()
    bound, reserved = estimate(case)

    def inspect():
        row = case["db"].query_one("SELECT * FROM llm_call")
        assert row["multi_agent_participant_id"] == case["ctx"].participant_id
        assert row["accounting_state"] == "pending"
        assert row["budget_charge"] == pytest.approx(reserved)
        assert json.loads(row["coverage_json"])["input_token_bound"] == bound
        assert (
            case["db"].scalar("SELECT count(*) FROM multi_agent_event WHERE kind='budget_call'")
            == 1
        )
        return response(cost_usd=0.002)

    case["client"].action = inspect
    await call(case)
    row = case["db"].query_one("SELECT * FROM llm_call")
    assert row["accounting_state"] == "settled"
    assert row["budget_charge"] == row["cost_usd"] == 0.002
    assert json.loads(row["response_json"])["text"] == "synthetic"
    assert row["cache_hit"] == 0
    assert budget(case["db"])["cap"] == 15.0


@pytest.mark.parametrize(
    "change",
    [
        "no_context",
        "no_coverage",
        "partial_coverage",
        "wrong_ranges",
        "participant",
        "task",
        "role",
        "document",
        "input",
        "config",
        "params",
        "domains",
        "attempt",
        "strategy",
    ],
)
async def test_invalid_context_cannot_dispatch_or_reserve(setup, change):
    case = setup()
    args = {}
    if change == "no_context":
        args["participant"] = None
    elif change == "no_coverage":
        args["coverage"] = None
    elif change == "partial_coverage":
        args["coverage"] = {**case["coverage"], "fully_supplied": False}
    elif change == "wrong_ranges":
        args["coverage"] = {**case["coverage"], "sent_ranges": [[1, 20]]}
    elif change in {"participant", "task", "role"}:
        field = {"participant": "participant_id", "task": "task_id", "role": "role"}[change]
        args["participant"] = case["ctx"].model_copy(
            update={field: "reviewer_b" if change == "role" else 999}
        )
    elif change in {"document", "input"}:
        field = "document_id" if change == "document" else "input_json"
        args["job"] = case["job"] | {field: 999 if change == "document" else "{}"}
    elif change == "config":
        args["config"] = case["config"].model_copy(update={"input_price": 0.0})
    elif change == "params":
        args["params"] = replace(case["params"], max_tokens=None)
    elif change == "domains":
        args["domains"] = [Domain.D1]
    elif change == "attempt":
        args["attempt"] = 2
    else:
        with case["db"].write() as connection:
            connection.execute("UPDATE run SET strategy='direct'")
    with pytest.raises(ValueError):
        await call(case, **args)
    assert not case["client"].calls
    assert case["db"].scalar("SELECT count(*) FROM llm_call") == 0


@pytest.mark.parametrize("target", ["local_calls", "total_calls", "local_tokens", "total_tokens"])
async def test_operational_limits_stop_before_next_dispatch(setup, target):
    if target == "local_calls":
        selected = policy(reviewer=ParticipantLimits(max_calls=3))
    elif target == "total_calls":
        selected = policy(max_calls=3)
    elif target == "local_tokens":
        selected = policy(reviewer=ParticipantLimits(max_input_tokens=1))
    else:
        selected = policy(max_input_tokens=1)
    case = setup(selected)
    if "calls" in target:
        case["params"] = parameters(
            case["config"], tool_schemas(), required_tool="check_assessment"
        )
        for _ in range(3):
            await call(case)
        if target == "total_calls":
            next_role(case, "reviewer_b")
    count = len(case["client"].calls)
    with pytest.raises(ValueError):
        await call(case)
    assert len(case["client"].calls) == count


@pytest.mark.parametrize("cap", ["local", "total", "global", "global_lowered"])
async def test_financial_reservations_respect_every_cap(setup, cap):
    if cap == "local":
        selected = MultiAgentPolicy(
            reviewer_cost_cap_usd=0.000001, adjudicator_cost_cap_usd=1.0, cost_cap_usd=1.0
        )
    elif cap == "total":
        selected = MultiAgentPolicy(
            reviewer_cost_cap_usd=0.000001, adjudicator_cost_cap_usd=0.000001, cost_cap_usd=0.000001
        )
    else:
        selected = policy()
    case = setup(selected)
    if cap == "global":
        data.record_call(
            case["db"], cache_key="old", cache_hit=False, text_strategy="full", cost_usd=15
        )
        with case["db"].write() as connection:
            connection.execute("UPDATE llm_call SET budget_charge=15,accounting_state='settled'")
    elif cap == "global_lowered":
        with case["db"].write() as connection:
            connection.execute("UPDATE prompt_budget SET cap_usd=0.5")
    with pytest.raises(ValueError, match=r"teto|saldo"):
        await call(case)
    assert not case["client"].calls


async def test_aggregate_spending_and_attempts_span_all_roles(setup):
    case = setup(policy())
    case["client"].action = lambda: response(cost_usd=0.49)
    await call(case)
    next_role(case, "reviewer_b")
    await call(case)
    next_role(case, "adjudicator")
    case["client"].action = lambda: response(cost_usd=0.001)
    await call(case)
    assert [r[0] for r in case["db"].query("SELECT attempt FROM llm_call ORDER BY id")] == [1, 2, 3]
    assert [
        r[0]
        for r in case["db"].query("SELECT multi_agent_participant_id FROM llm_call ORDER BY id")
    ] == [1, 2, 3]
    # The next request's reservation no longer fits the total, even though this role has room.
    with case["db"].write() as connection:
        connection.execute("UPDATE llm_call SET cost_usd=0.499,budget_charge=0.499 WHERE attempt<3")
    with pytest.raises(ValueError, match="teto"):
        await call(case)
    assert len(case["client"].calls) == 3


async def test_unused_reviewer_budget_is_not_transferred(setup):
    case = setup()
    await call(case)
    next_role(case, "reviewer_b")
    case["client"].action = lambda: response(cost_usd=0.499)
    await call(case)
    with pytest.raises(ValueError, match="teto"):
        await call(case)
    assert len(case["client"].calls) == 2


@pytest.mark.parametrize("reported", [None, 1, 20000])
async def test_cumulative_input_uses_larger_of_bound_and_reported_usage(setup, reported):
    case = setup()
    bound, _ = estimate(case)
    case["client"].action = lambda: response(input_tokens=reported)
    await call(case)
    with case["db"].write() as connection:
        totals = limits._totals(connection, case["id"], case["run_id"], case["ctx"].participant_id)
    assert totals["tokens"] == max(bound, reported or 0)


@pytest.mark.parametrize("kind", ["known_error", "unknown_error", "unknown_response"])
async def test_errors_remain_charged_and_unknown_cost_blocks_retry(setup, kind):
    case = setup()
    _, reserved = estimate(case)

    def fail():
        if kind == "unknown_response":
            return response(cost_usd=None)
        raise ModelError("Falha sintética", retryable=True, charge_unknown=kind == "unknown_error")

    case["client"].action = fail
    with pytest.raises((ValueError, ModelError)):
        await call(case)
    row = case["db"].query_one("SELECT * FROM llm_call")
    if kind == "known_error":
        assert row["accounting_state"] == "settled"
        assert row["budget_charge"] == 0
        case["client"].action = None
        await call(case)
        assert case["db"].scalar("SELECT max(attempt) FROM llm_call") == 2
    else:
        assert row["accounting_state"] == "unknown"
        assert row["cost_usd"] is None
        assert row["budget_charge"] == pytest.approx(reserved)
        with pytest.raises(ValueError):
            await call(case)
        assert len(case["client"].calls) == 1


@pytest.mark.parametrize("cost", [float("nan"), float("inf"), -1.0])
async def test_invalid_provider_cost_is_uncertain_not_free(setup, cost):
    case = setup(action=lambda: response(cost_usd=cost))
    with pytest.raises(ValueError):
        await call(case)
    row = case["db"].query_one("SELECT * FROM llm_call")
    assert row["accounting_state"] == "unknown"
    assert row["budget_charge"] > 0
    assert row["cost_usd"] is None


async def test_provider_overrun_is_saved_and_blocks_further_work(setup):
    case = setup(action=lambda: response(cost_usd=0.6))
    with pytest.raises(ValueError, match="custo"):
        await call(case)
    assert case["db"].scalar("SELECT cost_usd FROM llm_call") == 0.6
    with pytest.raises(ValueError):
        await call(case)
    with pytest.raises(ValueError):
        next_role(case, "reviewer_b")
    assert len(case["client"].calls) == 1


@pytest.mark.parametrize("inflight", [False, True])
async def test_cancel_blocks_dispatch_but_preserves_inflight_settlement(setup, inflight):
    case = setup()

    def cancel():
        cancel_multi_agent(case["db"], case["review_id"], case["article_id"], case["id"])
        return response(cost_usd=0.01)

    if inflight:
        case["client"].action = cancel
    else:
        cancel()
    with pytest.raises(ValueError):
        await call(case)
    assert len(case["client"].calls) == int(inflight)
    if inflight:
        assert case["db"].scalar("SELECT cost_usd FROM llm_call") == 0.01
        assert case["db"].scalar("SELECT accounting_state FROM llm_call") == "settled"


@pytest.mark.parametrize("scope", ["participant", "total"])
async def test_deadlines_block_sends_and_tools(setup, monkeypatch, scope):
    case = setup(policy(reviewer=ParticipantLimits(max_seconds=2), max_seconds=5))
    start = case["db"].scalar(
        "SELECT started_at FROM multi_agent_participant WHERE role='reviewer_a'"
    )
    from datetime import datetime, timedelta

    instant = datetime.fromisoformat(start) + timedelta(seconds=3 if scope == "participant" else 6)
    monkeypatch.setattr(data, "now", lambda: instant.isoformat())
    with pytest.raises(ValueError, match="prazo"):
        await call(case)
    with pytest.raises(ValueError, match="prazo"):
        limits.consume_tools(case["db"], case["ctx"], ["search_article"])
    assert not case["client"].calls


async def test_timeout_retains_uncertain_reservation(setup, monkeypatch):
    # Isolate network timeout accounting from the second-resolution wall clock.
    monkeypatch.setattr(data, "now", lambda: "2026-11-06T12:00:00Z")

    async def hang():
        await asyncio.Event().wait()

    case = setup(policy(reviewer=ParticipantLimits(max_seconds=0.01)), action=hang)
    with pytest.raises(TimeoutError):
        await call(case)
    assert case["db"].scalar("SELECT accounting_state FROM llm_call") == "unknown"
    assert case["db"].scalar("SELECT budget_charge FROM llm_call") > 0


async def test_simultaneous_calls_cannot_both_reserve_or_dispatch(setup):
    entered, release = asyncio.Event(), asyncio.Event()

    async def wait():
        entered.set()
        await release.wait()
        return response()

    case = setup(action=wait)
    first = asyncio.create_task(call(case))
    await asyncio.wait_for(entered.wait(), timeout=2)
    try:
        with pytest.raises(ValueError):
            await call(case)
    finally:
        release.set()
        await first
    assert len(case["client"].calls) == 1
    assert case["db"].scalar("SELECT count(*) FROM llm_call") == 1


async def test_ledger_and_dispatch_event_rollback_together(setup, monkeypatch):
    case = setup()

    def crash(*args, **kwargs):
        raise RuntimeError("Simulated reservation event failure")

    monkeypatch.setattr(limits, "record_call", crash)
    with pytest.raises(RuntimeError):
        await call(case)
    assert not case["client"].calls
    assert case["db"].scalar("SELECT count(*) FROM llm_call") == 0


def test_tools_count_errors_and_reserve_last_three_slots(setup):
    case = setup()
    for _ in range(3):
        limits.consume_tools(
            case["db"], case["ctx"], ["unknown_tool", "read_segments", "search_article"]
        )
    with pytest.raises(ValueError):
        limits.consume_tools(case["db"], case["ctx"], ["search_article"])
    for name in ["check_assessment", "check_assessment", "submit_assessment"]:
        limits.consume_tools(case["db"], case["ctx"], [name])
    with pytest.raises(ValueError):
        limits.consume_tools(case["db"], case["ctx"], ["submit_assessment"])
    with case["db"].write() as connection:
        assert limits.allowance(connection, case["ctx"]).tools == 0
    with pytest.raises(ValueError):
        store.record_event(case["db"], case["id"], "reviewer_a", "budget_tools", {"count": -9})


@pytest.mark.parametrize(
    "names", [["search_article"] * 4, ["check_assessment", "search_article"], []]
)
def test_tool_batches_are_bounded_and_delivery_is_alone(setup, names):
    case = setup()
    with pytest.raises(ValueError):
        limits.consume_tools(case["db"], case["ctx"], names)
    with case["db"].write() as connection:
        assert limits.allowance(connection, case["ctx"]).tools == 12


async def test_repairs_are_persistent_bounded_and_do_not_add_calls(setup):
    case = setup(policy(max_repairs=1))
    limits.consume_repair(case["db"], case["ctx"])
    case["db"].close()
    with pytest.raises(ValueError):
        limits.consume_repair(case["db"], case["ctx"])
    with case["db"].write() as connection:
        remaining = limits.allowance(connection, case["ctx"])
    assert remaining.calls == 6
    assert remaining.repairs == 0
    assert remaining.finalizing
    with pytest.raises(ValueError, match="reservadas"):
        await call(case)
    case["params"] = parameters(case["config"], tool_schemas(), required_tool="check_assessment")
    await call(case)
    next_role(case, "reviewer_b")
    with pytest.raises(ValueError):
        limits.consume_repair(case["db"], case["ctx"])


def test_rejected_delivery_counts_attempts_without_authorizing_execution(setup):
    case = setup()
    limits.reject_delivery_batch(case["db"], case["ctx"], ["check_assessment"] * 2)
    with case["db"].write() as connection:
        remaining = limits.allowance(connection, case["ctx"])
    assert remaining.tools == 10
    assert remaining.calls == 6
    event = case["db"].query_one(
        "SELECT payload_json FROM multi_agent_event WHERE kind='budget_tools'"
    )
    assert json.loads(event["payload_json"])["rejected"] is True


@pytest.mark.parametrize(
    "names", [[], ["check_assessment"], ["search_article"] * 2, ["check_assessment"] * 11]
)
def test_unrepairable_delivery_batch_does_not_consume_extra_capacity(setup, names):
    case = setup()
    with pytest.raises(ValueError):
        limits.reject_delivery_batch(case["db"], case["ctx"], names)
    with case["db"].write() as connection:
        remaining = limits.allowance(connection, case["ctx"])
    assert remaining.tools == 12


async def test_last_three_model_opportunities_require_delivery(setup):
    case = setup()
    for _ in range(3):
        await call(case)
        limits.consume_tools(case["db"], case["ctx"], ["search_article"])
    with pytest.raises(ValueError, match="reservadas"):
        await call(case)
    case["params"] = parameters(case["config"], tool_schemas(), required_tool="check_assessment")
    await call(case)
    with pytest.raises(ValueError):
        limits.consume_tools(case["db"], case["ctx"], ["search_article"])
    limits.consume_tools(case["db"], case["ctx"], ["check_assessment"])


def test_total_tool_limit_applies_across_reviewers(setup):
    case = setup(policy(max_tools=4))
    for _ in range(2):
        limits.consume_tools(case["db"], case["ctx"], ["check_assessment"])
    next_role(case, "reviewer_b")
    for _ in range(2):
        limits.consume_tools(case["db"], case["ctx"], ["check_assessment"])
    with pytest.raises(ValueError):
        limits.consume_tools(case["db"], case["ctx"], ["check_assessment"])


@pytest.mark.parametrize("field", ["policy_json", "definition_sha256"])
async def test_modified_snapshots_are_not_reinterpreted(setup, field):
    case = setup()
    with case["db"].write() as connection:
        replacement = (
            canonical_json(policy(max_calls=17).model_dump())
            if field == "policy_json"
            else "0" * 64
        )
        connection.execute(f"UPDATE multi_agent_job SET {field}=?", (replacement,))
    with pytest.raises(ValueError):
        await call(case)
    assert not case["client"].calls


async def test_recovery_does_not_refund_reserved_unknown_charge(setup):
    case = setup()

    def interrupted():
        raise asyncio.CancelledError

    case["client"].action = interrupted
    with pytest.raises(asyncio.CancelledError):
        await call(case)
    before = budget(case["db"])["charged"]
    case["db"].close()
    recover(case["db"])
    assert budget(case["db"])["charged"] == before > 0
    with pytest.raises(ValueError):
        await call(case)
    assert len(case["client"].calls) == 1


async def test_unknown_charge_cannot_be_bypassed_by_confirming_reviewer(setup):
    case = setup(action=lambda: response(cost_usd=None))
    with pytest.raises(ValueError):
        await call(case)
    with pytest.raises(ValueError, match="cobrança"):
        next_role(case, "reviewer_b")
    assert (
        case["db"].scalar("SELECT state FROM multi_agent_participant WHERE role='reviewer_a'")
        == "running"
    )


def test_confirmation_checks_deadline_after_validation(setup, monkeypatch):
    case = setup()
    original = store.check_assessment

    def expired(*args, **kwargs):
        result = original(*args, **kwargs)
        monkeypatch.setattr(data, "now", lambda: "2099-01-01T00:00:00Z")
        return result

    monkeypatch.setattr(store, "check_assessment", expired)
    with pytest.raises(ValueError, match="prazo"):
        next_role(case, "reviewer_b")
    assert (
        case["db"].scalar("SELECT state FROM multi_agent_participant WHERE role='reviewer_a'")
        == "running"
    )
