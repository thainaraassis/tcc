"""Offline regressions for tool feedback and bounded delivery-batch recovery."""

import json
from dataclasses import replace

import pytest
from test_single_agent import (
    QUOTE,
    ArticleTools,
    JudgementService,
    SingleAgentClient,
    SingleAgentPolicy,
    budget,
    response,
    setup_single_agent,
    synthetic_article,
    tool_reply,
    tool_schemas,
)
from test_single_agent import seeded as seeded

from rob.judgement.multi_agent_confirmation import confirmation_tools
from rob.judgement.multi_agent_contracts import adjudication_tool_schemas
from rob.judgement.prompt import prompt_hash
from rob.model.cache import canonical_json
from rob.model.client import ToolCall


def checkpoint(db, task):
    return json.loads(
        db.scalar("SELECT checkpoint_json FROM single_agent_job WHERE task_id=?", (task,))
    )


def mixed(answer, ident, kind="mixed_submit"):
    check = tool_reply("check_assessment", answer, f"{ident}-check")
    if kind == "duplicate_check":
        other = tool_reply("check_assessment", answer, f"{ident}-other").tool_calls[0]
    elif kind == "mixed_submit":
        other = tool_reply("submit_assessment", answer, f"{ident}-other").tool_calls[0]
    else:
        other = ToolCall(f"{ident}-other", "search_article", '{"terms":["statistician"]}')
    return replace(check, tool_calls=(*check.tool_calls, other))


def test_shared_descriptions_expose_limits_without_nonportable_schema_keywords():
    single = tool_schemas()
    assert single[:3] == confirmation_tools(single)[:3]
    assert single[:3] == confirmation_tools(adjudication_tool_schemas())[:3]
    descriptions = {t["function"]["name"]: t["function"]["description"] for t in single}
    assert "1 to 8" in descriptions["search_article"]
    assert "1 to 100 characters" in descriptions["search_article"]
    assert "1 to 10 (default 5)" in descriptions["search_article"]
    assert "0 to 100000 (default 0)" in descriptions["search_article"]
    assert "1 to 8" in descriptions["read_segments"]
    assert "0 to 2 (default 0)" in descriptions["read_segments"]
    assert "1 to 12 objects" in descriptions["verify_citations"]
    schemas = json.dumps([t["function"]["parameters"] for t in single])
    for keyword in ("maximum", "maxItems", "maxLength", "default", "$ref"):
        assert keyword not in schemas


@pytest.mark.parametrize(
    "name,args,field,code,limit",
    [
        ("search_article", {"terms": ["x"] * 16}, ["terms"], "too_long", "8"),
        ("search_article", {"terms": ["x"], "limit": 20}, ["limit"], "less_than_equal", "10"),
        ("search_article", {"terms": ["secret" * 20]}, ["terms", 0], "string_too_long", "100"),
        ("read_segments", {"segment_ids": ["s00000"] * 9}, ["segment_ids"], "too_long", "8"),
        (
            "read_segments",
            {"segment_ids": ["s00000"], "neighbors": 3},
            ["neighbors"],
            "less_than_equal",
            "2",
        ),
        (
            "verify_citations",
            {"citations": [{"segment_id": "s00000", "quote": QUOTE}] * 13},
            ["citations"],
            "too_long",
            "12",
        ),
    ],
)
def test_argument_feedback_identifies_field_and_bound_without_echoing_input(
    name, args, field, code, limit
):
    tools = ArticleTools(synthetic_article(QUOTE), full_markdown=True)
    try:
        result = tools.execute(name, json.dumps(args))
        assert result["error"] == "invalid_arguments"
        error = json.loads(json.dumps(result))["errors"][0]
        assert error["field"] == field and error["code"] == code
        assert limit in error["message"]
        assert "secret" not in json.dumps(result)
        assert not tools.search_ids and not tools.read_ids and not tools.seen
        # Corrected requests still work; rejection does not poison repetition detection.
        assert "error" not in tools.execute("search_article", '{"terms":["statistician"]}')
    finally:
        tools.close()


def test_argument_feedback_is_bounded_and_defaults_and_boundaries_still_work():
    tools = ArticleTools(synthetic_article(QUOTE), full_markdown=True)
    try:
        result = tools.execute("search_article", json.dumps({"terms": [""] * 8}))
        assert result["error_count"] == 8 and len(result["errors"]) == 8
        result = tools.execute(
            "search_article", json.dumps({f"extra{i}": "secret" for i in range(20)})
        )
        assert result["error_count"] == 21 and len(result["errors"]) == 8
        assert "secret" not in json.dumps(result)
        assert tools.execute("search_article", "{")["errors"][0]["code"] == "json_invalid"
        assert "error" not in tools.execute("search_article", '{"terms":["statistician"]}')
        assert (
            tools.execute("search_article", '{"terms":["statistician"],"limit":5,"offset":0}')[
                "error"
            ]
            == "repeated_request"
        )
        assert "error" not in tools.execute(
            "search_article",
            json.dumps({"terms": ["statistician"] * 8, "limit": 10, "offset": 100000}),
        )
        assert "error" not in tools.execute(
            "read_segments", '{"segment_ids":["s00000"],"neighbors":2}'
        )
        assert "error" not in tools.execute(
            "verify_citations",
            json.dumps({"citations": [{"segment_id": "s00000", "quote": QUOTE}] * 12}),
        )
    finally:
        tools.close()


@pytest.mark.parametrize("cleared", [False, True])
async def test_prose_feedback_matches_the_current_delivery_step(seeded, cleared):
    db, _, _, _, cache = seeded
    task, _, answer, _ = setup_single_agent(seeded)
    check = tool_reply("check_assessment", answer, "check")
    prose = response("Ready", "stop")
    client = SingleAgentClient(
        ([check, prose] if cleared else [prose, check])
        + [tool_reply("submit_assessment", answer, "submit")]
    )
    await JudgementService(db, client, cache).process_one()
    assert db.scalar("SELECT state FROM task WHERE id=?", (task,)) == "done"
    feedback = "\n".join(
        m.content for m in client.calls[2 if cleared else 1][0] if m.role == "user"
    )
    expected = (
        "submit_assessment alone using ONLY assessment_sha256"
        if cleared
        else "check_assessment alone with all seven domains"
    )
    assert expected in feedback
    assert "submit_assessment alone with all seven domains" not in feedback
    assert checkpoint(db, task)["repair_count"] == 1
    assert checkpoint(db, task)["tool_calls"] == 2


@pytest.mark.parametrize("kind", ["mixed_submit", "duplicate_check", "mixed_search"])
async def test_delivery_batch_is_rejected_in_full_then_repaired_within_limits(seeded, kind):
    db, _, _, _, cache = seeded
    task, _, answer, _ = setup_single_agent(
        seeded,
        single_agent_policy=SingleAgentPolicy(cost_cap_usd=1.0, max_calls=3, max_tools=4),
    )
    client = SingleAgentClient(
        [
            mixed(answer, "mixed", kind),
            tool_reply("check_assessment", answer, "fresh"),
            tool_reply("submit_assessment", answer, "submit"),
        ]
    )
    await JudgementService(db, client, cache).process_one()
    assert db.scalar("SELECT state FROM task WHERE id=?", (task,)) == "done"
    cp = checkpoint(db, task)
    assert (cp["model_calls"], cp["tool_calls"], cp["repair_count"]) == (3, 4, 1)
    assert not cp["coverage"]["search_segment_ids"]
    assert budget(db)["charged"] == pytest.approx(0.03)
    reports = [json.loads(m.content) for m in client.calls[1][0] if m.role == "tool"]
    assert len(reports) == 2
    assert all(r["executed"] is False and r["can_submit"] is False for r in reports)
    assert client.calls[1][1].tool_choice["function"]["name"] == "check_assessment"
    assert client.calls[2][1].tool_choice["function"]["name"] == "submit_assessment"
    assert db.scalar("SELECT count(*) FROM machine_judgement") == 7


async def test_fresh_check_after_revocation_publishes_only_the_new_candidate(seeded):
    db, _, _, _, cache = seeded
    task, _, answer, _ = setup_single_agent(
        seeded,
        single_agent_policy=SingleAgentPolicy(cost_cap_usd=1.0, max_calls=4, max_tools=5),
    )
    corrected = json.loads(json.dumps(answer))
    corrected["assessments"][0]["justification"] = "Justificativa sintética revisada."
    client = SingleAgentClient(
        [
            tool_reply("check_assessment", answer, "first"),
            mixed(answer, "mixed"),
            tool_reply("check_assessment", corrected, "fresh"),
            tool_reply("submit_assessment", corrected, "submit"),
        ]
    )
    await JudgementService(db, client, cache).process_one()
    assert db.scalar("SELECT state FROM task WHERE id=?", (task,)) == "done"
    assert db.scalar("SELECT justification FROM machine_judgement WHERE domain='D1'") == (
        "Justificativa sintética revisada."
    )
    cp = checkpoint(db, task)
    assert (cp["model_calls"], cp["tool_calls"], cp["repair_count"]) == (4, 5, 1)


async def test_mixed_batch_revokes_clearance_and_old_hash_cannot_publish(seeded):
    db, _, _, _, cache = seeded
    task, _, answer, _ = setup_single_agent(seeded)
    client = SingleAgentClient(
        [
            tool_reply("check_assessment", answer, "first"),
            mixed(answer, "mixed"),
            tool_reply("submit_assessment", answer, "stale"),
        ]
    )
    await JudgementService(db, client, cache).process_one()
    assert db.scalar("SELECT state FROM task WHERE id=?", (task,)) == "failed"
    assert len(client.calls) == 3 and db.scalar("SELECT count(*) FROM machine_judgement") == 0
    cp = checkpoint(db, task)
    assert cp["checked_assessment"] is None and cp["checked_assessment_sha256"] is None
    assert cp["last_review"] is None
    assert (cp["tool_calls"], cp["repair_count"]) == (4, 1)


@pytest.mark.parametrize("limit", ["repairs", "calls", "tools"])
async def test_delivery_batch_cannot_extend_existing_budgets(seeded, limit):
    db, _, _, _, cache = seeded
    policy = SingleAgentPolicy(
        cost_cap_usd=1.0,
        max_repairs=1,
        **({"max_calls": 3} if limit == "calls" else {"max_tools": 3} if limit == "tools" else {}),
    )
    task, _, answer, _ = setup_single_agent(seeded, single_agent_policy=policy)
    prefix = (
        [mixed(answer, "first")]
        if limit == "repairs"
        else [tool_reply("check_assessment", answer, "first")]
        if limit == "calls"
        else []
    )
    client = SingleAgentClient([*prefix, mixed(answer, "last")])
    await JudgementService(db, client, cache).process_one()
    assert db.scalar("SELECT state FROM task WHERE id=?", (task,)) == "failed"
    assert len(client.calls) == len(prefix) + 1
    assert "Não há limite disponível" in db.scalar("SELECT error FROM task WHERE id=?", (task,))
    assert db.scalar("SELECT count(*) FROM machine_judgement") == 0
    cp = checkpoint(db, task)
    assert cp["repair_count"] == (1 if limit == "repairs" else 0)
    assert cp["tool_calls"] == {"repairs": 2, "calls": 1, "tools": 0}[limit]
    assert cp["checked_assessment"] is None


async def test_old_tool_definition_is_rejected_before_model_call_even_with_valid_digest(seeded):
    db, _, _, _, cache = seeded
    task, _, _, _ = setup_single_agent(seeded)
    saved = db.query_one("SELECT * FROM single_agent_job WHERE task_id=?", (task,))
    old = json.loads(saved["tools_json"])
    old[0]["function"]["description"] = "Previous search contract without limits."
    raw = canonical_json(old)
    with db.write() as con:
        con.execute(
            "UPDATE single_agent_job SET tools_json=?,definition_sha256=? WHERE task_id=?",
            (raw, prompt_hash(saved["policy_json"] + raw), task),
        )
    client = SingleAgentClient([])
    await JudgementService(db, client, cache).process_one()
    assert not client.calls
    assert "ferramentas mudaram" in db.scalar("SELECT error FROM task WHERE id=?", (task,))
