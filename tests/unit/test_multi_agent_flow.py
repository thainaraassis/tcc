"""Offline three-participant execution, using synthetic articles and scripted responses."""

import asyncio
import copy
import json
from dataclasses import replace

import pytest
from test_multi_agent_budget import NoCache, policy, response
from test_multi_agent_store import platform_snapshot, prepare

from rob import data
from rob.domain import Domain, Judgement
from rob.judgement import multi_agent, multi_agent_session
from rob.judgement import multi_agent_store as store
from rob.judgement.config import PromptConfig
from rob.judgement.input import segment_markdown
from rob.judgement.multi_agent_confirmation import confirmation_instruction
from rob.judgement.multi_agent_contracts import ParticipantLimits
from rob.judgement.multi_agent_review import final_comparison, technical_projection
from rob.judgement.multi_agent_session import AssessmentGate
from rob.judgement.prompt import PROMPTS, instruction, prompt_hash
from rob.judgement.service import JudgementService, cancel_multi_agent
from rob.model.cache import canonical_json
from rob.model.client import ModelError, ToolCall


def draft(answer):
    return {
        str(a.domain): a.model_dump(mode="json", exclude={"domain"}) for a in answer.assessments
    }


class ScriptedClient:
    provider = "synthetic"

    def __init__(self, case, scripts):
        self.case = case
        self.scripts = scripts
        self.calls = []
        self.counts = dict.fromkeys(store.ROLES, 0)

    async def complete(self, items, params):
        case = self.case
        role = case["db"].scalar(
            "SELECT role FROM multi_agent_participant WHERE task_id=? AND state='running'",
            (case["id"],),
        )
        number = self.counts[role]
        self.counts[role] += 1
        self.calls.append((role, copy.deepcopy(items), params))
        # No intermediate candidate is allowed to leak into platform publication.
        assert case["db"].scalar("SELECT count(*) FROM machine_judgement") == 0
        actions = self.scripts.get(role, ["check", "submit"])
        action = actions[number] if number < len(actions) else "submit"
        if isinstance(action, BaseException):
            raise action
        if callable(action):
            result = action(self, role, items, params)
            return await result if asyncio.iscoroutine(result) else result
        return self.result(action, role, items, number)

    def result(self, action, role, items, number):
        is_adjudicator = role == "adjudicator"
        check = "check_adjudication" if is_adjudicator else "check_assessment"
        submit = "submit_adjudication" if is_adjudicator else "submit_assessment"
        field = "confirmation_id"
        answer = self.case["answers"][role]
        value = draft(answer)
        if is_adjudicator:
            value = {
                "assessment": value,
                "review": {
                    str(d): {
                        "evidence_review": "Evidência sintética confrontada com as candidatas.",
                        "resolution": "Categoria sintética mantida após revisão.",
                        "considered_segment_ids": [self.case["source"].segments[0].id],
                        "considered_image_ids": [],
                    }
                    for d in Domain
                },
            }
        name = check
        if action == "invalid":
            value = {}
        elif action in {"submit", "wrong_hash", "short_hash"}:
            name = submit
            reports = [json.loads(m.content) for m in items if m.role == "tool"]
            digest = next((r[field] for r in reversed(reports) if r.get("can_submit")), "0" * 12)
            value = {field: "0" * 12 if action == "wrong_hash" else digest}
            if action == "short_hash":
                value[field] = digest[:-1]
        elif action == "search":
            name, value = "search_article", {"terms": ["random"]}
        elif action == "unknown":
            name, value = "open_file", {"path": "/synthetic/not-accessible"}
        calls = (ToolCall(f"call-{number}", name, canonical_json(value)),)
        if action == "mixed":
            calls += (ToolCall("second", submit, canonical_json({field: "0" * 64})),)
        if action == "duplicate":
            calls += calls
        return response(
            text="free prose" if action == "prose" else "",
            finish_reason="length" if action == "truncated" else "tool_calls",
            tool_calls=() if action == "prose" else calls,
            reasoning_details=({"type": "reasoning.encrypted", "data": f"private-{role}"},),
        )


@pytest.fixture
def flow(tmp_path):
    databases = []

    def build(scripts=None, *, selected=None, definition=None, config=None, change_source=None):
        db = data.open_database(tmp_path / f"flow-{len(databases)}.sqlite3")
        databases.append(db)
        case = prepare(db, enroll=False)
        selected = selected or policy()
        config = config or PromptConfig.for_model()
        definition = multi_agent.build_definition() if definition is None else definition
        if change_source:
            case["source"] = change_source(case["source"])
        with db.write() as connection:
            connection.execute(
                "UPDATE prompt_job SET config_json=?,input_json=? WHERE task_id=?",
                (canonical_json(config.snapshot()), case["source"].snapshot(), case["id"]),
            )
            connection.execute(
                "UPDATE run SET cost_cap_usd=? WHERE id=?", (selected.cost_cap_usd, case["run_id"])
            )
            store.enroll(
                connection,
                case["id"],
                policy=selected.model_dump(mode="json"),
                definition=definition,
            )
        case["answers"] = {r: case["answer"].model_copy(deep=True) for r in store.ROLES}
        case["answers"]["reviewer_b"].assessments[0].judgement = Judgement.LOW
        case["answers"]["adjudicator"].assessments[0].judgement = Judgement.HIGH
        client = ScriptedClient(case, scripts or {})
        case.update(client=client, service=JudgementService(db, client, NoCache()), config=config)
        return case

    yield build
    for db in databases:
        db.close()


def states(case):
    return [p["state"] for p in store.snapshot(case["db"], case["id"])["participants"]]


def events(case, kind):
    return [
        json.loads(r["payload_json"])
        for r in case["db"].query(
            "SELECT payload_json FROM multi_agent_event WHERE task_id=? AND kind=? ORDER BY id",
            (case["id"], kind),
        )
    ]


async def test_complete_flow_publishes_only_final_and_isolates_sessions(flow):
    case = flow()
    db = case["db"]
    platform = platform_snapshot(db)
    packet = await multi_agent.evaluate(case["service"], case["id"])
    assert packet.answer() == case["answers"]["adjudicator"]
    assert states(case) == ["completed"] * 3
    assert db.scalar("SELECT state FROM task WHERE id=?", (case["id"],)) == "done"
    assert db.scalar("SELECT count(*) FROM machine_judgement") == 7
    assert platform_snapshot(db) == platform
    assert len(case["client"].calls) == 6
    requests = case["client"].calls
    assert requests[0][1] == requests[2][1]  # Same instructions/article/local limits.
    assert requests[0][2] == requests[2][2]  # Same model parameters and tool contracts.
    assert requests[0][1][1] == requests[4][1][1]  # Adjudicator gets identical full source.
    for role, items, _ in requests:
        wire = canonical_json([m.as_record() for m in items])
        for other in set(store.ROLES) - {role}:
            assert f"private-{other}" not in wire
    assert "private-reviewer_a" in canonical_json([m.as_record() for m in requests[1][1]])
    payload = events(case, "adjudication_input")[0]
    assert len(payload["candidates"]) == 2
    assert all(len(c["assessment"]["assessments"]) == 7 for c in payload["candidates"])
    assert [c["assessment_sha256"] for c in payload["candidates"]] == packet.package()[
        "candidate_hashes"
    ]
    assert not any(
        k in canonical_json(payload)
        for k in (
            "reviewer_a",
            "reviewer_b",
            "private-",
            "cost_usd",
            "checkpoint",
            "remaining_model_calls",
        )
    )
    assert payload["comparison"]["D1"]["same_fields"]["judgement"] is False
    comparison = events(case, "adjudication_comparison")[0]
    assert comparison["domains"]["D1"]["reviewer_a_judgement"] == "unclear"
    assert comparison["domains"]["D1"]["reviewer_b_judgement"] == "low"
    assert comparison["domains"]["D1"]["classification"] == "selected_neither"
    assert comparison["domains"]["D2"]["classification"] == "kept_agreement"
    assert len(comparison["final_report"]["domains"]) == 7
    assert len(events(case, "budget_call")) == 6
    assert sum(e["count"] for e in events(case, "budget_tools")) == 6
    assert store.publish(db, case["id"], packet) == packet
    assert len(events(case, "adjudication_comparison")) == 1


async def test_exploration_state_is_local_and_repeated_search_is_counted(flow):
    case = flow({r: ["search", "search", "check", "submit"] for r in store.ROLES})
    await multi_agent.evaluate(case["service"], case["id"])
    observations = events(case, "tool")
    assert len(observations) == 6
    for i in (0, 2, 4):
        assert "error" not in observations[i]["result"]
        assert "error" in observations[i + 1]["result"]
    assert sum(e["count"] for e in events(case, "budget_tools")) == 12


@pytest.mark.parametrize("role", store.ROLES)
@pytest.mark.parametrize("failure", ["truncated", "mixed", "duplicate", "unknown_charge", "fatal"])
async def test_failure_preserves_completed_reviewers_without_fallback(flow, role, failure):
    action = failure
    if failure in {"fatal", "unknown_charge"}:
        action = ModelError(
            "Falha sintética", retryable=True, charge_unknown=failure == "unknown_charge"
        )
        if failure == "fatal":
            action = ModelError("Falha sintética")
    case = flow({role: [action]})
    with pytest.raises((ValueError, ModelError)):
        await multi_agent.evaluate(case["service"], case["id"])
    index = store.ROLES.index(role)
    assert states(case) == ["completed"] * index + ["failed"] + ["skipped"] * (2 - index)
    assert case["db"].scalar("SELECT count(*) FROM machine_judgement") == 0
    assert len(case["client"].calls) == index * 2 + (3 if failure == "mixed" else 1)
    if failure == "unknown_charge":
        assert (
            case["db"].scalar("SELECT accounting_state FROM llm_call ORDER BY id DESC LIMIT 1")
            == "unknown"
        )


@pytest.mark.parametrize("role", store.ROLES)
@pytest.mark.parametrize(
    "actions",
    [
        ["invalid", "check", "submit"],
        ["check", "wrong_hash", "check", "submit"],
        ["check", "prose", "check", "submit"],
        ["invalid", "invalid", "check", "submit"],
    ],
)
async def test_repair_rechecks_complete_draft_before_confirmation(flow, role, actions):
    case = flow({role: actions})
    await multi_agent.evaluate(case["service"], case["id"])
    assert states(case) == ["completed"] * 3
    assert len(events(case, "budget_repairs")) == sum(
        a in {"invalid", "wrong_hash", "prose"} for a in actions
    )


@pytest.mark.parametrize("role", ["reviewer_a", "reviewer_b"])
async def test_short_confirmation_feedback_reaches_reviewer_without_relaxing_limits(flow, role):
    case = flow({role: ["check", "short_hash", "check", "submit"]})
    await multi_agent.evaluate(case["service"], case["id"])
    assert states(case) == ["completed"] * 3
    assert len(events(case, "budget_repairs")) == 1
    attempts = [items for r, items, _ in case["client"].calls if r == role]
    assert len(attempts) == 4
    reports = [json.loads(m.content) for m in attempts[2] if m.role == "tool"]
    rejection = reports[-1]
    assert rejection["issues"]["invalid_confirmation_format"]
    assert rejection["issues"]["check_required"] and not rejection["can_submit"]
    assert "12 caracteres" in rejection["message"]
    assert "check_assessment novamente" in rejection["message"]
    assert "copie exatamente" in rejection["message"]


async def test_repeated_short_confirmation_still_exhausts_repair_budget(flow):
    case = flow({"reviewer_b": ["check", "short_hash"] * 3})
    with pytest.raises(ValueError):
        await multi_agent.evaluate(case["service"], case["id"])
    assert states(case) == ["completed", "failed", "skipped"]
    assert len(events(case, "budget_repairs")) == 2
    assert case["db"].scalar("SELECT count(*) FROM machine_judgement") == 0


@pytest.mark.parametrize("role", store.ROLES)
@pytest.mark.parametrize("kind", ["duplicate_check", "mixed_submit", "mixed_search"])
async def test_nonisolated_delivery_is_rejected_and_repaired_without_executing_batch(
    flow, role, kind
):
    def invalid(client, role, items, params):
        result = client.result("check", role, items, client.counts[role] - 1)
        original = result.tool_calls[0]
        if kind == "duplicate_check":
            second = ToolCall("extra", original.name, original.arguments)
        elif kind == "mixed_submit":
            name = "submit_adjudication" if role == "adjudicator" else "submit_assessment"
            second = ToolCall("extra", name, "{}")
        else:
            second = ToolCall("extra", "search_article", '{"terms":["random"]}')
        return replace(result, tool_calls=(original, second))

    case = flow({role: [invalid, "check", "submit"]})
    await multi_agent.evaluate(case["service"], case["id"])
    assert states(case) == ["completed"] * 3
    assert len(case["client"].calls) == 7
    assert len(events(case, "budget_repairs")) == 1
    assert len(events(case, "rejected_tool_batch")) == 1
    assert len(events(case, "checked")) == 3
    assert not events(case, "tool")
    assert sum(e["count"] for e in events(case, "budget_tools")) == 8
    retry = [items for r, items, _ in case["client"].calls if r == role][1]
    feedback = [json.loads(m.content) for m in retry if m.role == "tool"]
    assert len(feedback) == 2
    assert all(r["executed"] is False and r["can_submit"] is False for r in feedback)


async def test_rejected_batch_revokes_previously_checked_candidate(flow):
    case = flow({"reviewer_a": ["check", "mixed", "submit", "submit"]})
    with pytest.raises(ValueError):
        await multi_agent.evaluate(case["service"], case["id"])
    assert case["db"].scalar("SELECT count(*) FROM machine_judgement") == 0
    assert len(events(case, "budget_repairs")) == 2
    assert len(events(case, "checked")) == 1
    assert not any(e["report"]["can_submit"] for e in events(case, "confirmation"))


@pytest.mark.parametrize("limit", [0, 1])
async def test_nonisolated_delivery_cannot_extend_repair_budget(flow, limit):
    case = flow(
        {"reviewer_a": ["mixed", "mixed", "check", "submit"]},
        selected=policy(reviewer=ParticipantLimits(max_repairs=limit)),
    )
    with pytest.raises(ValueError):
        await multi_agent.evaluate(case["service"], case["id"])
    assert len(events(case, "budget_repairs")) == limit
    assert len(case["client"].calls) == limit + 1
    assert not events(case, "checked")


@pytest.mark.parametrize("role", store.ROLES)
async def test_missing_source_marker_is_reported_without_accepting_or_rewriting_quote(flow, role):
    def source_with_marker(source):
        text = source.markdown.replace("computer generated", "computer $^{25}$ generated")
        return replace(
            source,
            markdown=text,
            markdown_sha256=prompt_hash(text),
            segments=segment_markdown(text),
            blocks=[{**source.blocks[0], "text": text}],
        )

    def missing_marker(client, current_role, items, params):
        result = client.result("check", current_role, items, 0)
        call = result.tool_calls[0]
        raw = json.loads(call.arguments)
        assessment = raw["assessment"] if current_role == "adjudicator" else raw
        citation = assessment["D6"]["citations"][0]
        citation["quote"] = citation["quote"].replace("$^{25}$ ", "")
        return replace(result, tool_calls=(replace(call, arguments=canonical_json(raw)),))

    case = flow({role: [missing_marker, "check", "submit"]}, change_source=source_with_marker)
    for answer in case["answers"].values():
        for assessment in answer.assessments:
            assessment.citations[0].quote = case["source"].markdown
    await multi_agent.evaluate(case["service"], case["id"])
    assert states(case) == ["completed"] * 3
    feedback = events(case, "citation_difference_feedback")
    assert len(feedback) == 1
    difference = feedback[0]["differences"][0]
    assert difference["domain"] == "D6"
    assert difference["omitted_source_text"].strip() == "$^{25}$"
    assert len(events(case, "budget_repairs")) == 1
    checks = events(case, "checked")
    assert sum(not e["report"]["can_submit"] for e in checks) == 1
    request = [items for r, items, _ in case["client"].calls if r == role][1]
    assert any("untrusted_citation_differences" in m.content for m in request)


@pytest.mark.parametrize("fragment", [" ", "x" * 81])
def test_citation_feedback_ignores_whitespace_and_long_fragments(fragment):
    quote = "First sentence. Second sentence."
    raw = canonical_json({"D1": {"citations": [{"segment_id": "s1", "quote": quote}]}})
    report = {
        "citation_repairs": [
            {
                "domain": "D1",
                "citation_index": 0,
                "source_passages": [
                    {
                        "segment_id": "s1",
                        "source_text": "First sentence." + fragment + " Second sentence.",
                    }
                ],
            }
        ]
    }
    assert not multi_agent_session.citation_differences(raw, report, adjudicator=False)


@pytest.mark.parametrize("actions", [["invalid"] * 3, ["check", "prose", "submit", "submit"]])
async def test_exhausted_repairs_and_revoked_hashes_do_not_publish(flow, actions):
    case = flow({"reviewer_a": actions})
    with pytest.raises(ValueError):
        await multi_agent.evaluate(case["service"], case["id"])
    assert states(case) == ["failed", "skipped", "skipped"]
    assert len(events(case, "budget_repairs")) == 2


@pytest.mark.parametrize("limit", [0, 1])
async def test_tighter_repair_budget_is_enforced(flow, limit):
    case = flow(
        {"reviewer_a": ["invalid"] * 3},
        selected=policy(reviewer=ParticipantLimits(max_repairs=limit)),
    )
    with pytest.raises(ValueError):
        await multi_agent.evaluate(case["service"], case["id"])
    assert len(case["client"].calls) == limit + 1
    assert len(events(case, "budget_repairs")) == limit


async def test_known_retry_is_charged_and_stays_in_same_session(flow, monkeypatch):
    waits = []

    async def sleep(seconds):
        waits.append(seconds)

    monkeypatch.setattr(multi_agent_session.asyncio, "sleep", sleep)
    case = flow({"reviewer_a": [ModelError("Aguarde", retryable=True), "check", "submit"]})
    await multi_agent.evaluate(case["service"], case["id"])
    assert sum(waits) == 2
    assert len(events(case, "budget_call")) == 7
    assert case["db"].scalar("SELECT budget_charge FROM llm_call ORDER BY id LIMIT 1") == 0


async def test_cancel_during_inflight_response_accounts_cost_and_stops(flow):
    def cancel(client, role, items, params):
        case = client.case
        cancel_multi_agent(case["db"], case["review_id"], case["article_id"], case["id"])
        return client.result("check", role, items, 0)

    case = flow({"reviewer_b": [cancel]})
    with pytest.raises(ValueError):
        await multi_agent.evaluate(case["service"], case["id"])
    assert states(case) == ["completed", "cancelled", "cancelled"]
    assert case["db"].scalar("SELECT SUM(budget_charge) FROM llm_call") == pytest.approx(0.003)
    assert case["db"].scalar("SELECT count(*) FROM machine_judgement") == 0


async def test_competing_controller_does_not_stop_owner(flow):
    entered, release = asyncio.Event(), asyncio.Event()

    async def block(client, role, items, params):
        entered.set()
        await release.wait()
        return client.result("check", role, items, 0)

    case = flow({"reviewer_a": [block, "submit"]})
    owner = asyncio.create_task(multi_agent.evaluate(case["service"], case["id"]))
    await entered.wait()
    try:
        with pytest.raises(ValueError):
            await multi_agent.evaluate(case["service"], case["id"])
        assert states(case) == ["running", "pending", "pending"]
    finally:
        release.set()
        await owner
    assert len(case["client"].calls) == 6


async def test_async_cancellation_preserves_unknown_charge_and_does_not_resume(flow):
    entered = asyncio.Event()

    async def block(client, role, items, params):
        entered.set()
        await asyncio.Event().wait()

    case = flow({"reviewer_a": [block]})
    task = asyncio.create_task(multi_agent.evaluate(case["service"], case["id"]))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert states(case) == ["failed", "skipped", "skipped"]
    assert case["db"].scalar("SELECT accounting_state FROM llm_call") == "unknown"
    with pytest.raises(ValueError):
        await multi_agent.evaluate(case["service"], case["id"])
    assert len(case["client"].calls) == 1


@pytest.mark.parametrize("field", ["version", "reviewer_instruction", "adjudicator_tools"])
async def test_incompatible_frozen_definition_fails_before_dispatch(flow, field):
    definition = multi_agent.build_definition()
    definition[field] = "incompatible"
    case = flow(definition=definition)
    with pytest.raises(ValueError):
        await multi_agent.evaluate(case["service"], case["id"])
    assert case["client"].calls == []
    assert states(case) == ["failed", "skipped", "skipped"]


@pytest.mark.parametrize(
    ("version", "extra"),
    [
        ("multi-agent-session-v5-domain-evidence", {}),
        ("multi-agent-session-v6-source-first", {}),
        ("multi-agent-session-v7-source-feedback", {}),
        ("multi-agent-session-v4-confirmation-id", {"adjudicator_presentation": "retired"}),
        ("multi-agent-session-v4-confirmation-id", {"adjudicator_workflow": "retired"}),
    ],
)
async def test_retired_configuration_is_not_silently_run_as_control(flow, version, extra):
    definition = {**multi_agent.build_definition(), **extra, "version": version}
    case = flow(definition=definition)
    with pytest.raises(ValueError, match="prepare uma nova execução"):
        await multi_agent.evaluate(case["service"], case["id"])
    assert case["client"].calls == []
    assert states(case) == ["failed", "skipped", "skipped"]
    assert case["db"].scalar("SELECT count(*) FROM machine_judgement") == 0


@pytest.mark.parametrize(
    ("template", "digest"),
    [
        ("base", "42b389fd68dfab17932313be3a946c20d8b216af2f652d8a4b4afb9c48ee2a37"),
        ("structured", "c3f71824f1e22ad5b7fe0b90d5611561e1d48b77a696056d47284ffba0553f0d"),
    ],
)
def test_reviewer_instructions_only_change_confirmation_contract(template, digest):
    clinical = (PROMPTS / f"{template}.txt").read_text()
    definition = multi_agent.build_definition(clinical)
    assert prompt_hash(instruction(clinical, single_agent=True)) == digest
    assert definition["reviewer_instruction"] == confirmation_instruction(
        instruction(clinical, single_agent=True)
    )
    assert "check_assessment" not in definition["adjudicator_instruction"]
    assert "submit_assessment" not in definition["adjudicator_instruction"]


@pytest.mark.parametrize(
    ("a", "b", "f", "expected"),
    [
        ("low", "low", "low", "kept_agreement"),
        ("low", "low", "high", "changed_agreement"),
        ("low", "high", "low", "selected_a"),
        ("low", "high", "high", "selected_b"),
        ("low", "high", "unclear", "selected_neither"),
    ],
)
def test_final_classification_is_derived_from_saved_answers(flow, a, b, f, expected):
    case = flow()
    answers = list(case["answers"].values())
    for answer, category in zip(answers, (a, b, f), strict=True):
        answer.assessments[0].judgement = Judgement(category)
    result = final_comparison(*answers)
    assert result["D1"]["classification"] == expected


def test_technical_projection_is_detached_and_excludes_controller_fields():
    original = {"can_submit": True, "domains": [{"warnings": []}], "cost": 1, "history": "secret"}
    projected = technical_projection(original)
    projected["domains"][0]["warnings"].append("changed")
    assert original["domains"][0]["warnings"] == []
    assert set(projected) == {"can_submit", "domains"}


@pytest.mark.parametrize(
    ("submission", "reason"),
    [
        ({"assessment_sha256": "0" * 61}, "invalid_confirmation_format"),
        ({"assessment_sha256": "0" * 64}, "confirmation_hash_mismatch"),
        ({"assessment_sha256": "0" * 64, "extra": True}, "invalid_confirmation_format"),
        ("not-json", "invalid_confirmation_format"),
    ],
)
def test_confirmation_feedback_does_not_restore_revoked_candidate(flow, submission, reason):
    case = flow()
    gate = AssessmentGate(case["source"], {s.id for s in case["source"].segments})
    raw = canonical_json(draft(case["answer"]))
    checked = gate.check(raw, response_index=1)
    assert checked["can_submit"]
    answer, report = gate.confirm(canonical_json(submission), response_index=2)
    assert answer is None and not report["can_submit"]
    assert report["issues"][reason] and report["issues"]["check_required"]
    assert "Nenhuma entrega foi aceita" in report["message"]
    confirmation = canonical_json({"assessment_sha256": checked["assessment_sha256"]})
    answer, report = gate.confirm(confirmation, response_index=3)
    assert answer is None and report["issues"]["missing_checked_assessment"]
    assert gate.check(raw, response_index=4)["can_submit"]
    answer, report = gate.confirm(confirmation, response_index=5)
    assert answer is not None and report["can_submit"]


@pytest.mark.parametrize("mutation", ["extra", "missing_visual", "duplicate_key", "nan"])
def test_reviewer_gate_rejects_non_v4_and_revokes_previous_candidate(flow, mutation):
    case = flow()
    gate = AssessmentGate(case["source"], {s.id for s in case["source"].segments})
    value = draft(case["answer"])
    valid = gate.check(canonical_json(value), response_index=1)
    if mutation == "extra":
        value["extra"] = {}
    elif mutation == "missing_visual":
        del value["D1"]["visual_evidence"]
    raw = canonical_json(value)
    if mutation == "duplicate_key":
        raw = raw[:-1] + ',"D1":{}}'
    elif mutation == "nan":
        raw = raw.replace('"unclear"', "NaN", 1)
    assert not gate.check(raw, response_index=2)["can_submit"]
    answer, report = gate.confirm(
        canonical_json({"assessment_sha256": valid["assessment_sha256"]}), response_index=3
    )
    assert answer is None and not report["can_submit"]


async def test_cancel_during_retry_wait_prevents_another_call(flow, monkeypatch):
    case = flow({"reviewer_a": [ModelError("Aguarde", retryable=True)]})

    async def sleep(seconds):
        cancel_multi_agent(case["db"], case["review_id"], case["article_id"], case["id"])

    monkeypatch.setattr(multi_agent_session.asyncio, "sleep", sleep)
    with pytest.raises(ValueError):
        await multi_agent.evaluate(case["service"], case["id"])
    assert states(case) == ["cancelled"] * 3
    assert len(case["client"].calls) == 1


async def test_network_timeout_keeps_charge_unknown(flow, monkeypatch):
    # Keep wall-clock rounding out of this test of the asynchronous network timeout.
    monkeypatch.setattr(data, "now", lambda: "2026-11-06T12:00:00Z")

    async def block(client, role, items, params):
        await asyncio.Event().wait()

    case = flow(
        {"reviewer_a": [block]}, selected=policy(reviewer=ParticipantLimits(max_seconds=0.2))
    )
    with pytest.raises(TimeoutError):
        await multi_agent.evaluate(case["service"], case["id"])
    assert states(case) == ["failed", "skipped", "skipped"]
    assert case["db"].scalar("SELECT accounting_state FROM llm_call") == "unknown"
    assert case["db"].scalar("SELECT budget_charge FROM llm_call") > 0


@pytest.mark.parametrize("failure", [False, True])
async def test_tool_resources_are_closed_on_success_and_failure(flow, monkeypatch, failure):
    closed = []
    base = multi_agent_session.ArticleTools

    class TrackedTools(base):
        def close(self):
            closed.append(self)
            super().close()

    monkeypatch.setattr(multi_agent_session, "ArticleTools", TrackedTools)
    case = flow({"reviewer_b": ["truncated"]} if failure else {})
    if failure:
        with pytest.raises(ValueError):
            await multi_agent.evaluate(case["service"], case["id"])
    else:
        await multi_agent.evaluate(case["service"], case["id"])
    assert len(closed) == (2 if failure else 3)
    assert len({id(t) for t in closed}) == len(closed)


async def test_combined_candidates_over_context_fail_without_truncation_or_adjudicator_call(flow):
    case = flow(config=PromptConfig.for_model(context_limit=140000))
    for role in ("reviewer_a", "reviewer_b"):
        for assessment in case["answers"][role].assessments:
            assessment.justification = "x" * 11000
    with pytest.raises(ValueError, match="contexto"):
        await multi_agent.evaluate(case["service"], case["id"])
    assert states(case) == ["completed", "completed", "failed"]
    assert case["client"].counts["adjudicator"] == 0
    assert case["db"].scalar("SELECT count(*) FROM machine_judgement") == 0


@pytest.mark.parametrize("tamper", [False, True])
async def test_all_images_are_preserved_and_reverified_for_each_participant(flow, tmp_path, tamper):
    from rob.judgement.images import ArticleImage

    path = tmp_path / "synthetic.png"
    payload = b"synthetic image attachment"
    path.write_bytes(payload)
    image = ArticleImage(
        "image-1",
        str(path),
        "synthetic.png",
        prompt_hash(payload.decode()),
        "image/png",
        100,
        100,
        len(payload),
        [],
    )

    def after_a(client, role, items, params):
        result = client.result("submit", role, items, 1)
        if tamper:
            path.write_bytes(b"altered")
        return result

    case = flow(
        {"reviewer_a": ["check", after_a]},
        change_source=lambda source: replace(source, images=[image]),
    )
    if tamper:
        with pytest.raises(ValueError, match="imagem"):
            await multi_agent.evaluate(case["service"], case["id"])
        assert states(case) == ["completed", "failed", "skipped"]
        assert case["client"].counts["reviewer_b"] == 0
    else:
        await multi_agent.evaluate(case["service"], case["id"])
        for _, items, _ in case["client"].calls:
            assert items[1].images[0].data == payload
            assert items[1].images[0].id == "image-1"


async def test_global_call_exhaustion_cannot_publish_checked_unconfirmed_final(flow):
    case = flow(selected=policy(max_calls=5))
    with pytest.raises(ValueError):
        await multi_agent.evaluate(case["service"], case["id"])
    assert len(case["client"].calls) == 5
    assert states(case) == ["completed", "completed", "failed"]
    assert case["db"].scalar("SELECT count(*) FROM machine_judgement") == 0
    assert len(events(case, "checked")) == 3


async def test_unknown_tool_is_counted_without_executing_and_can_be_corrected(flow):
    case = flow({"reviewer_a": ["unknown", "check", "submit"]})
    await multi_agent.evaluate(case["service"], case["id"])
    assert "error" in events(case, "tool")[0]["result"]
    assert sum(e["count"] for e in events(case, "budget_tools")) == 7


@pytest.mark.parametrize("kind", ["too_many", "reused_id", "forced_exploration"])
async def test_protocol_violations_stop_before_executing_unallowed_tools(flow, kind):
    def invalid(client, role, items, params):
        result = client.result("search", role, items, 0)
        if kind == "too_many":
            return replace(
                result,
                tool_calls=tuple(
                    ToolCall(f"batch-{i}", "search_article", '{"terms":["random"]}')
                    for i in range(4)
                ),
            )
        return result

    actions = [invalid] if kind == "too_many" else ["search", invalid]
    if kind == "forced_exploration":
        actions = ["invalid", invalid]
    case = flow({"reviewer_a": actions})
    with pytest.raises(ValueError):
        await multi_agent.evaluate(case["service"], case["id"])
    assert len(events(case, "tool")) == int(kind == "reused_id")
    assert states(case) == ["failed", "skipped", "skipped"]
