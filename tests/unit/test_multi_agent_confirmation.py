"""Confirmation protocol regressions with synthetic evidence and no provider calls."""

import json

import pytest
from test_multi_agent import adjudication as base_adjudication
from test_multi_agent_flow import draft, events, states
from test_multi_agent_flow import flow as base_flow

from rob.judgement import multi_agent
from rob.judgement.multi_agent_confirmation import ConfirmationGate
from rob.judgement.multi_agent_review import AdjudicationGate
from rob.judgement.multi_agent_session import AssessmentGate
from rob.model.cache import canonical_json

flow = base_flow
adjudication = base_adjudication


@pytest.fixture(params=["reviewer", "adjudicator"])
def delivery(request, adjudication):
    article, ids, value, context = adjudication
    if request.param == "reviewer":
        inner = AssessmentGate(article, ids)
        field, check, value = "assessment_sha256", "check_assessment", value["assessment"]
    else:
        inner = AdjudicationGate(article, ids, context)
        field, check = "candidate_sha256", "check_adjudication"
    return ConfirmationGate(inner, field, check), inner, field, canonical_json(value)


def submission(report):
    return canonical_json({"confirmation_id": report["confirmation_id"]})


def test_short_id_delivers_exact_immutable_hash_and_is_single_use(delivery):
    gate, _, field, raw = delivery
    report = gate.check(raw, response_index=1)
    digest = report[field]
    payload = submission(report)
    assert len(report["confirmation_id"]) == 12 and len(digest) == 64
    # Mutating the caller-owned report cannot redirect the internal binding.
    report[field] = "0" * 64
    answer, confirmed = gate.confirm(payload, response_index=2)
    assert answer is not None and confirmed["can_submit"] and confirmed[field] == digest
    answer, replay = gate.confirm(payload, response_index=3)
    assert answer is None and replay["issues"]["check_required"]


@pytest.mark.parametrize("bad", ["truncated", "hash", "extra", "duplicate", "wrong", "non_json"])
def test_invalid_delivery_revokes_ticket_and_requires_fresh_check(delivery, bad):
    gate, _, field, raw = delivery
    report = gate.check(raw, response_index=1)
    valid = submission(report)
    payload = {
        "truncated": canonical_json({"confirmation_id": report["confirmation_id"][:-1]}),
        "hash": canonical_json({field: report[field][:-1]}),
        "extra": canonical_json({"confirmation_id": report["confirmation_id"], "extra": True}),
        "duplicate": valid[:-1] + ',"confirmation_id":"' + report["confirmation_id"] + '"}',
        "wrong": canonical_json({"confirmation_id": "0" * 12}),
        "non_json": "{",
    }[bad]
    answer, rejected = gate.confirm(payload, response_index=2)
    assert answer is None and not rejected["can_submit"]
    assert rejected["issues"]["check_required"]
    assert gate.confirm(valid, response_index=3)[0] is None
    new = gate.check(raw, response_index=4)
    assert new["confirmation_id"] != report["confirmation_id"]
    assert gate.confirm(submission(new), response_index=5)[0] is not None


@pytest.mark.parametrize("changed", [False, True])
def test_every_new_check_revokes_previous_id_even_for_identical_draft(delivery, changed):
    gate, _, field, raw = delivery
    first = gate.check(raw, response_index=1)
    second = gate.check(raw.replace("conservada", "mantida") if changed else raw, response_index=2)
    assert second["can_submit"]
    assert first["confirmation_id"] != second["confirmation_id"]
    if not changed:
        assert first[field] == second[field]
    assert gate.confirm(submission(first), response_index=3)[0] is None
    assert gate.confirm(submission(second), response_index=4)[0] is None


@pytest.mark.parametrize("index", [0, 1, True])
def test_separate_later_response_still_required(delivery, index):
    gate, _, _, raw = delivery
    report = gate.check(raw, response_index=1)
    assert gate.confirm(submission(report), response_index=index)[0] is None
    assert gate.confirm(submission(report), response_index=2)[0] is None


def test_failed_recheck_and_explicit_invalidation_revoke_id(delivery):
    gate, _, _, raw = delivery
    first = gate.check(raw, response_index=1)
    assert not gate.check("{}", response_index=2)["can_submit"]
    assert gate.confirm(submission(first), response_index=3)[0] is None
    second = gate.check(raw, response_index=4)
    gate.invalidate()
    assert gate.confirm(submission(second), response_index=5)[0] is None


def test_local_digest_still_revalidated(delivery):
    gate, _, _, raw = delivery
    first = gate.check(raw, response_index=1)
    gate._digest = "0" * 64  # Simulate a corrupted mapping, never a model-controlled field.
    assert gate.confirm(submission(first), response_index=2)[0] is None


def test_two_cleared_conversations_do_not_share_ids(adjudication):
    article, ids, value, context = adjudication
    first, other = (
        ConfirmationGate(
            AdjudicationGate(article, ids, context), "candidate_sha256", "check_adjudication"
        )
        for _ in range(2)
    )
    a = first.check(canonical_json(value), response_index=1)
    b = other.check(canonical_json(value), response_index=1)
    assert a["candidate_sha256"] == b["candidate_sha256"]
    assert other.confirm(submission(a), response_index=2)[0] is None
    assert first.confirm(submission(a), response_index=2)[0] is not None


async def test_all_participants_use_new_contract_but_keep_full_hash_provenance(flow):
    case = flow()
    await multi_agent.evaluate(case["service"], case["id"])
    assert states(case) == ["completed"] * 3
    assert len(case["client"].calls) == 6
    assert not events(case, "budget_repairs")
    for role, messages, params in case["client"].calls:
        submit = "submit_adjudication" if role == "adjudicator" else "submit_assessment"
        schema = next(
            t["function"]["parameters"] for t in params.tools if t["function"]["name"] == submit
        )
        assert schema["required"] == ["confirmation_id"]
        assert "confirmation_id" in messages[0].content
        assert "<hash from report>" not in messages[0].content
        assert params.tool_choice == "required" or params.tool_choice["type"] == "function"
    for event in events(case, "confirmation"):
        payload = json.loads(event["arguments"])
        assert list(payload) == ["confirmation_id"] and len(payload["confirmation_id"]) == 12
        report = event["report"]
        field = (
            "candidate_sha256" if event["tool"] == "submit_adjudication" else "assessment_sha256"
        )
        assert len(report[field]) == 64 and report["confirmation_id"] == payload["confirmation_id"]


async def test_old_frozen_definition_is_rejected_before_model_call(flow):
    definition = multi_agent.build_definition()
    definition["version"] = "multi-agent-session-v3"
    case = flow(definition=definition)
    with pytest.raises(ValueError, match="prepare uma nova execução"):
        await multi_agent.evaluate(case["service"], case["id"])
    assert not case["client"].calls


def test_legacy_truncated_hash_is_not_completed_by_new_protocol(flow):
    case = flow()
    gate = ConfirmationGate(
        AssessmentGate(case["source"], {s.id for s in case["source"].segments}),
        "assessment_sha256",
        "check_assessment",
    )
    report = gate.check(canonical_json(draft(case["answer"])), response_index=1)
    broken = canonical_json({"assessment_sha256": report["assessment_sha256"][:-1]})
    assert gate.confirm(broken, response_index=2)[0] is None
