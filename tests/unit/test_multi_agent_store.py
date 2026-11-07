"""Offline SQLite lifecycle tests; fixtures are synthetic, never corpus/gold data."""

import json
import shutil
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier

import pytest

from rob import data
from rob.domain import DecisionState, Domain, Judgement
from rob.judgement import multi_agent_store as store
from rob.judgement.contracts import Answer
from rob.judgement.input import ArticleInput, segment_markdown
from rob.judgement.multi_agent_contracts import MultiAgentPolicy
from rob.judgement.multi_agent_review import CheckedAdjudication, check_adjudication, make_context
from rob.judgement.prompt import prompt_hash
from rob.judgement.service import JudgementService, cancel_multi_agent, claim, recover
from rob.model.cache import canonical_json

POLICY = MultiAgentPolicy(
    reviewer_cost_cap_usd=1.0, adjudicator_cost_cap_usd=1.0, cost_cap_usd=1.0
).model_dump(mode="json")

QUOTE = "Synthetic participants were assigned using a computer generated random sequence."


def prepare(db, *, enroll=True, repetition=0):
    review = data.create_review(db)
    article, _ = data.find_or_create_article(db, "synthetic", study_id="synthetic-study")
    document = data.insert_document(
        db,
        article.id,
        extractor="synthetic",
        extractor_version="1",
        text=QUOTE,
        text_sha256=prompt_hash(QUOTE),
        page_offsets=[0],
    )
    data.attach_article(db, review.id, article.id)
    data.save_human_decision(
        db,
        review.id,
        article.id,
        Domain.D1,
        state=DecisionState.CONFIRMED,
        judgement=Judgement.HIGH,
    )
    source = ArticleInput(
        QUOTE,
        prompt_hash(QUOTE),
        "synthetic-manifest",
        "synthetic",
        "1",
        segment_markdown(QUOTE),
        [{"text": QUOTE, "page": 1, "bbox": [0, 0, 1, 1], "locator": "/synthetic", "start": 0}],
    )
    with db.write() as connection:
        connection.execute(
            "INSERT OR IGNORE INTO corpus_split VALUES ('synthetic-study','synthetic-v1','dev')"
        )
        run_id = connection.execute(
            "INSERT INTO run (kind,strategy,model,provider,prompt_version,prompt_sha256,"
            "corpus_version,split,parameters,repetition,cost_cap_usd,state) "
            "VALUES ('experiment','multi_agent','synthetic','offline','v1','synthetic',"
            "'synthetic-v1','dev','{}',?,1.0,'pending')",
            (repetition,),
        ).lastrowid
        task_id = connection.execute(
            "INSERT INTO task (kind,review_id,article_id,run_id,domains,state,created_at) "
            "VALUES ('judge',?,?,?,?,'pending',?)",
            (review.id, article.id, run_id, canonical_json(list(Domain)), data.now()),
        ).lastrowid
        connection.execute(
            "INSERT INTO prompt_job VALUES (?,?,'synthetic','synthetic-scope',?,?,?)",
            (task_id, document.id, repetition, source.snapshot(), '{"model":"synthetic"}'),
        )
        if enroll:
            store.enroll(connection, task_id, policy=POLICY, definition={"synthetic": True})
    answer = Answer.model_validate(
        {
            "assessments": [
                {
                    "domain": str(domain),
                    "judgement": "unclear",
                    "justification": "Teste sintético.",
                    "citations": [{"segment_id": source.segments[0].id, "quote": QUOTE}],
                    "visual_evidence": [],
                    "missing_information": ["Informação sintética insuficiente."],
                }
                for domain in Domain
            ]
        }
    )
    return {
        "db": db,
        "id": task_id,
        "run_id": run_id,
        "review_id": review.id,
        "article_id": article.id,
        "document_id": document.id,
        "source": source,
        "answer": answer,
    }


@pytest.fixture
def case(tmp_path):
    db = data.open_database(tmp_path / "app.sqlite3")
    yield prepare(db)
    db.close()


def confirm(case, role):
    store.start_participant(case["db"], case["id"], role)
    # Distinct candidates let the finalization tests detect order/hash mix-ups.
    answer = case["answer"].model_copy(deep=True)
    if role == "reviewer_b":
        answer.assessments[0].judgement = Judgement.LOW
    store.confirm_reviewer(
        case["db"], case["id"], role, answer, prompt_hash(canonical_json(answer.model_dump()))
    )


def ready(case):
    confirm(case, "reviewer_a")
    confirm(case, "reviewer_b")
    store.start_participant(case["db"], case["id"], "adjudicator")
    view = store.snapshot(case["db"], case["id"])
    by_role = {p["role"]: p for p in view["participants"]}
    ordered = [
        Answer.model_validate_json(by_role[r]["result_json"])
        for r in json.loads(view["job"]["candidate_order_json"])
    ]
    context = make_context(case["source"], "synthetic-scope", tuple(ordered))
    draft = {
        "assessment": {
            str(a.domain): a.model_dump(exclude={"domain"}) for a in case["answer"].assessments
        },
        "review": {
            str(d): {
                "evidence_review": "Trecho sintético conferido.",
                "resolution": "Resultado sintético para verificar a persistência.",
                "considered_segment_ids": [case["source"].segments[0].id],
                "considered_image_ids": [],
            }
            for d in Domain
        },
    }
    checked, report = check_adjudication(
        case["source"], canonical_json(draft), {s.id for s in case["source"].segments}, context
    )
    assert checked and report["can_submit"]
    return checked


def insert_call(case, role="reviewer_a", **overrides):
    db = case["db"]
    participant_id = db.scalar(
        "SELECT id FROM multi_agent_participant WHERE task_id=? AND role=?", (case["id"], role)
    )
    values = {
        "run_id": case["run_id"],
        "document_id": case["document_id"],
        "multi_agent_participant_id": participant_id,
        "cache_key": "synthetic",
        "cache_hit": 0,
        "text_strategy": "full",
        "created_at": data.now(),
        "accounting_state": "pending",
        "budget_charge": 0.2,
        "attempt": 1,
    } | overrides
    with db.write() as connection:
        return connection.execute(
            f"INSERT INTO llm_call ({','.join(values)}) VALUES ({','.join('?' for _ in values)})",
            list(values.values()),
        ).lastrowid


def platform_snapshot(db):
    return [
        [tuple(r) for r in db.query(f"SELECT * FROM {table}")]
        for table in ("review_article", "human_decision")
    ]


def test_migration_preserves_legacy_rows_and_is_repeatable(tmp_path):
    legacy = tmp_path / "schema"
    legacy.mkdir()
    for version, path in data.migrations():
        if version <= 6:
            shutil.copy(path, legacy / path.name)
    db = data.open_database(tmp_path / "legacy.sqlite3", legacy)
    try:
        run_id = data.create_run(
            db,
            kind="experiment",
            strategy="single_agent",
            model="m",
            provider="p",
            prompt_version="v4",
            prompt_sha256="sha",
        )
        task_id = data.enqueue(db, data.TaskKind.JUDGE, run_id=run_id)
        with db.write() as connection:
            connection.execute(
                "INSERT INTO single_agent_job (task_id,policy_json,tools_json,"
                "definition_sha256) VALUES (?,'{}','[]','sha')",
                (task_id,),
            )
            connection.execute(
                "INSERT INTO single_agent_event (task_id,kind,payload_json,created_at)"
                " VALUES (?,'synthetic','{}',?)",
                (task_id, data.now()),
            )
        data.record_call(
            db, run_id=run_id, cache_key="old", cache_hit=False, text_strategy="full", cost_usd=0.1
        )
        tables = ("run", "task", "single_agent_job", "single_agent_event", "llm_call")
        before = {t: [dict(r) for r in db.query(f"SELECT * FROM {t}")] for t in tables}
        assert data.migrate(db) == 7
        assert data.migrate(db) == 7
        for table in tables:
            after = [dict(r) for r in db.query(f"SELECT * FROM {table}")]
            if table == "llm_call":
                assert after[0].pop("multi_agent_participant_id") is None
            assert after == before[table]
        assert db.query("PRAGMA foreign_key_check") == []
    finally:
        db.close()


def test_enrollment_is_atomic_and_creates_exactly_three_roles(case):
    db = case["db"]
    view = store.snapshot(db, case["id"])
    assert [p["role"] for p in view["participants"]] == list(store.ROLES)
    assert all(p["state"] == "pending" for p in view["participants"])
    assert view["job"]["phase"] == "prepared"
    assert prompt_hash(view["job"]["definition_json"]) == view["job"]["definition_sha256"]
    other = prepare(db, enroll=False)
    with pytest.raises(RuntimeError), db.write() as connection:
        store.enroll(connection, other["id"], policy=POLICY, definition={})
        raise RuntimeError("Simulated crash")
    assert (
        db.scalar("SELECT count(*) FROM multi_agent_participant WHERE task_id=?", (other["id"],))
        == 0
    )
    assert db.scalar("SELECT count(*) FROM multi_agent_job WHERE task_id=?", (other["id"],)) == 0
    assert db.scalar("SELECT count(*) FROM multi_agent_event WHERE task_id=?", (other["id"],)) == 0


@pytest.mark.parametrize(
    "mutation",
    ["platform", "test", "direct", "missing_dev", "partial", "wrong_document", "shared_run"],
)
def test_enrollment_rejects_ineligible_jobs(case, mutation):
    db = case["db"]
    other = prepare(db, enroll=False)
    with db.write() as connection:
        if mutation in {"platform", "test", "direct"}:
            column = {"platform": "kind", "test": "split", "direct": "strategy"}[mutation]
            connection.execute(f"UPDATE run SET {column}=? WHERE id=?", (mutation, other["run_id"]))
        elif mutation == "missing_dev":
            connection.execute("DELETE FROM corpus_split")
        elif mutation == "partial":
            connection.execute("UPDATE task SET domains='[\"D1\"]' WHERE id=?", (other["id"],))
        elif mutation == "wrong_document":
            connection.execute("UPDATE task SET article_id=NULL WHERE id=?", (other["id"],))
        else:
            connection.execute(
                "INSERT INTO task (kind,run_id,state,created_at) VALUES ('judge',?,'pending',?)",
                (other["run_id"], data.now()),
            )
    with pytest.raises(ValueError), db.write() as connection:
        store.enroll(connection, other["id"], policy=POLICY, definition={})


@pytest.mark.parametrize("seconds", [None, 0, -1, 1801, True, float("inf")])
def test_enrollment_requires_bounded_deadline(case, seconds):
    with pytest.raises(ValueError), case["db"].write() as connection:
        store.enroll(
            connection, case["id"], policy={**POLICY, "max_seconds": seconds}, definition={}
        )


def test_candidate_order_is_fixed_before_responses_and_reproducible(case):
    first = store.snapshot(case["db"], case["id"])["job"]
    other = prepare(case["db"])
    second = store.snapshot(case["db"], other["id"])["job"]
    expected = list(store.ROLES[:2])
    order_hash = prompt_hash(
        canonical_json(
            [
                "candidate-order-v1",
                "synthetic-v1",
                first["input_sha256"],
                0,
            ]
        )
    )
    if int(order_hash[:2], 16) % 2:
        expected.reverse()
    assert json.loads(first["candidate_order_json"]) == expected
    assert second["candidate_order_json"] == first["candidate_order_json"]


def test_sessions_are_ordered_and_checkpoints_do_not_replace_events(case):
    db, task_id = case["db"], case["id"]
    with pytest.raises(ValueError):
        store.start_participant(db, task_id, "reviewer_b")
    store.start_participant(db, task_id, "reviewer_a")
    for index in range(2):
        store.record_event(
            db, task_id, "reviewer_a", "checked", {"draft": index}, checkpoint={"step": index}
        )
    view = store.snapshot(db, task_id)
    assert [
        json.loads(e["payload_json"])["draft"] for e in view["events"] if e["kind"] == "checked"
    ] == [0, 1]
    assert json.loads(view["participants"][0]["checkpoint_json"]) == {"step": 1}
    with pytest.raises(ValueError):
        store.record_event(db, task_id, "reviewer_b", "checked", {})
    with pytest.raises(ValueError):
        store.start_participant(db, task_id, "reviewer_a")


@pytest.mark.parametrize("bad", ["hash", "citation", "partial"])
def test_reviewer_confirmation_revalidates_and_never_publishes(case, bad):
    db, task_id = case["db"], case["id"]
    store.start_participant(db, task_id, "reviewer_a")
    answer = case["answer"].model_copy(deep=True)
    if bad == "citation":
        answer.assessments[0].citations[0].quote = "Inventada"
    elif bad == "partial":
        answer.assessments.pop()
    digest = "0" * 64 if bad == "hash" else prompt_hash(canonical_json(answer.model_dump()))
    with pytest.raises(ValueError):
        store.confirm_reviewer(db, task_id, "reviewer_a", answer, digest)
    assert db.scalar("SELECT count(*) FROM machine_judgement") == 0
    assert store.snapshot(db, task_id)["participants"][0]["state"] == "running"


def test_publication_saves_seven_domains_evidence_and_is_idempotent(case, monkeypatch):
    db, task_id = case["db"], case["id"]
    before = platform_snapshot(db)
    packet = ready(case)
    assert db.scalar("SELECT count(*) FROM machine_judgement") == 0
    assert store.publish(db, task_id, packet) == packet
    first = store.snapshot(db, task_id)
    assert first["job"]["phase"] == "finished"
    assert first["job"]["task_state"] == "done"
    assert all(p["state"] == "completed" for p in first["participants"])
    assert db.scalar("SELECT count(*) FROM machine_judgement") == 7
    assert db.scalar("SELECT count(*) FROM prompt_evidence") == 7
    assert db.scalar("SELECT sum(evidence_located) FROM machine_judgement") == 7
    assert db.scalar("SELECT state FROM run WHERE id=?", (case["run_id"],)) == "done"
    monkeypatch.setattr(data, "now", lambda: "2099-01-01T00:00:00Z")
    assert store.publish(db, task_id, packet) == packet
    store.stop(db, task_id, "Late exception")
    recover(db)
    cancel_multi_agent(db, case["review_id"], case["article_id"], task_id)
    assert store.snapshot(db, task_id) == first
    assert platform_snapshot(db) == before
    with pytest.raises(ValueError):
        store.publish(db, task_id, replace(packet, candidate_sha256="0" * 64))


def test_publication_rolls_back_even_when_failure_occurs_after_judgement_inserts(case, monkeypatch):
    db, task_id = case["db"], case["id"]
    packet = ready(case)
    before = store.snapshot(db, task_id)
    original = data.finish_run_in_transaction

    def crash(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError("Simulated crash before commit")

    monkeypatch.setattr(data, "finish_run_in_transaction", crash)
    with pytest.raises(RuntimeError):
        store.publish(db, task_id, packet)
    assert db.scalar("SELECT count(*) FROM machine_judgement") == 0
    assert db.scalar("SELECT count(*) FROM prompt_evidence") == 0
    assert db.scalar("SELECT state FROM run WHERE id=?", (case["run_id"],)) == "running"
    assert store.snapshot(db, task_id) == before
    monkeypatch.setattr(data, "finish_run_in_transaction", original)
    store.publish(db, task_id, packet)


def test_two_publishers_cannot_duplicate_results(case):
    db = case["db"]
    packet = ready(case)
    barrier = Barrier(2)

    def publish():
        try:
            barrier.wait(timeout=5)
            return store.publish(db, case["id"], packet)
        finally:
            db.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(publish) for _ in range(2)]
        assert [f.result(timeout=10) for f in futures] == [packet, packet]
    assert db.scalar("SELECT count(*) FROM machine_judgement") == 7
    assert db.scalar("SELECT count(*) FROM multi_agent_event WHERE kind='completed'") == 1


@pytest.mark.parametrize(
    "change",
    ["hash", "input", "candidate_order", "reviewer_hash", "deadline", "uncertain", "cancel"],
)
def test_publication_rejects_mismatches_and_stopped_work(case, change):
    db, task_id = case["db"], case["id"]
    packet = ready(case)
    if change == "hash":
        packet = replace(packet, candidate_sha256="0" * 64)
    elif change == "input":
        with db.write() as connection:
            connection.execute("UPDATE prompt_job SET scope='changed' WHERE task_id=?", (task_id,))
    elif change == "candidate_order":
        package = packet.package()
        package["candidate_hashes"].reverse()
        raw = canonical_json(package)
        packet = CheckedAdjudication(raw, prompt_hash(raw))
    elif change == "reviewer_hash":
        with db.write() as connection:
            connection.execute(
                "UPDATE multi_agent_participant SET candidate_sha256='wrong' "
                "WHERE task_id=? AND role='reviewer_a'",
                (task_id,),
            )
    elif change == "deadline":
        with db.write() as connection:
            connection.execute(
                "UPDATE multi_agent_job SET deadline_at='2000-01-01T00:00:00Z' WHERE task_id=?",
                (task_id,),
            )
    elif change == "uncertain":
        insert_call(case, "adjudicator")
    else:
        cancel_multi_agent(db, case["review_id"], case["article_id"], task_id)
    with pytest.raises(ValueError):
        store.publish(db, task_id, packet)
    assert db.scalar("SELECT count(*) FROM machine_judgement") == 0


@pytest.mark.parametrize(
    "changes",
    [
        {"multi_agent_participant_id": None},
        {"multi_agent_participant_id": 999},
        {"run_id": None},
        {"document_id": None},
        {"document_id": 999},
        {"attempt": 0},
        {"attempt": None},
        {"attempt": 2},
        {"cache_hit": 1},
    ],
)
def test_ledger_rejects_invalid_ownership_and_attempts_before_dispatch(case, changes):
    store.start_participant(case["db"], case["id"], "reviewer_a")
    with pytest.raises(sqlite3.IntegrityError):
        insert_call(case, **changes)
    assert case["db"].scalar("SELECT count(*) FROM llm_call") == 0


def test_ledger_rejects_other_task_participant_and_preserves_owner(case):
    db = case["db"]
    other = prepare(db)
    first = store.start_participant(db, case["id"], "reviewer_a")
    second = store.start_participant(db, other["id"], "reviewer_a")
    with pytest.raises(sqlite3.IntegrityError):
        insert_call(case, multi_agent_participant_id=second)
    call_id = insert_call(case)
    with pytest.raises(sqlite3.IntegrityError), db.write() as connection:
        connection.execute(
            "UPDATE llm_call SET multi_agent_participant_id=? WHERE id=?", (second, call_id)
        )
    with pytest.raises(sqlite3.IntegrityError), db.write() as connection:
        connection.execute(
            "UPDATE llm_call SET multi_agent_participant_id=NULL WHERE id=?", (call_id,)
        )
    assert (
        db.scalar("SELECT multi_agent_participant_id FROM llm_call WHERE id=?", (call_id,)) == first
    )
    with pytest.raises(sqlite3.IntegrityError), db.write() as connection:
        connection.execute(
            "INSERT INTO multi_agent_event (task_id,participant_id,kind,payload_json,"
            "created_at) VALUES (?,?,'checked','{}',?)",
            (case["id"], second, data.now()),
        )


def test_costs_and_attempts_are_derived_from_same_ledger_per_role(case):
    db, task_id = case["db"], case["id"]
    store.start_participant(db, task_id, "reviewer_a")
    insert_call(
        case,
        accounting_state="settled",
        cost_usd=0.1,
        budget_charge=0.1,
        input_tokens=20,
        output_tokens=10,
    )
    store.confirm_reviewer(
        db,
        task_id,
        "reviewer_a",
        case["answer"],
        prompt_hash(canonical_json(case["answer"].model_dump())),
    )
    store.start_participant(db, task_id, "reviewer_b")
    with pytest.raises(sqlite3.IntegrityError):
        insert_call(case, "reviewer_b", attempt=1)
    insert_call(case, "reviewer_b", attempt=2)
    usage = store.usage(db, task_id)
    assert usage[0] == {
        "role": "reviewer_a",
        "calls": 1,
        "budget_charge": 0.1,
        "cost_usd": 0.1,
        "input_tokens": 20,
        "output_tokens": 10,
        "uncertain": 0,
    }
    assert usage[1]["budget_charge"] == 0.2
    assert usage[1]["cost_usd"] is None
    assert usage[1]["input_tokens"] is None
    assert usage[1]["uncertain"] == 1
    assert usage[2]["calls"] == 0
    assert usage[2]["cost_usd"] == 0
    store.stop(db, task_id, "Falha sintética")
    assert db.scalar("SELECT cost_usd FROM run WHERE id=?", (case["run_id"],)) is None


def test_pending_cancel_is_immediate_scoped_and_idempotent(case):
    db, task_id = case["db"], case["id"]
    before = platform_snapshot(db)
    with pytest.raises(ValueError):
        cancel_multi_agent(db, case["review_id"] + 1, case["article_id"], task_id)
    cancel_multi_agent(db, case["review_id"], case["article_id"], task_id)
    first = store.snapshot(db, task_id)
    assert first["job"]["task_state"] == "cancelled"
    assert first["job"]["phase"] == "finished"
    assert all(p["state"] == "cancelled" for p in first["participants"])
    cancel_multi_agent(db, case["review_id"], case["article_id"], task_id)
    assert store.snapshot(db, task_id) == first
    assert platform_snapshot(db) == before
    with pytest.raises(ValueError):
        store.start_participant(db, task_id, "reviewer_a")


def test_running_cancel_allows_settlement_but_blocks_next_action(case):
    db, task_id = case["db"], case["id"]
    store.start_participant(db, task_id, "reviewer_a")
    call_id = insert_call(case)
    cancel_multi_agent(db, case["review_id"], case["article_id"], task_id)
    assert store.snapshot(db, task_id)["job"]["task_state"] == "running"
    with pytest.raises(sqlite3.IntegrityError):
        insert_call(case, attempt=2)
    with pytest.raises(ValueError):
        store.confirm_reviewer(
            db,
            task_id,
            "reviewer_a",
            case["answer"],
            prompt_hash(canonical_json(case["answer"].model_dump())),
        )
    with db.write() as connection:
        connection.execute(
            "UPDATE llm_call SET accounting_state='settled',cost_usd=0.12,"
            "budget_charge=0.12,input_tokens=30,output_tokens=10 WHERE id=?",
            (call_id,),
        )
    store.stop(db, task_id, "Análise cancelada.")
    assert db.scalar("SELECT cost_usd FROM run WHERE id=?", (case["run_id"],)) == 0.12
    assert all(p["state"] == "cancelled" for p in store.snapshot(db, task_id)["participants"])


def test_recovery_preserves_completed_reviewers_and_never_replays_or_publishes(case):
    db, task_id = case["db"], case["id"]
    before = platform_snapshot(db)
    confirm(case, "reviewer_a")
    first = store.snapshot(db, task_id)["participants"][0]
    store.start_participant(db, task_id, "reviewer_b")
    insert_call(case, "reviewer_b")
    assert data.requeue_stale_running_tasks(db) == 0
    db.close()
    recover(db)
    view = store.snapshot(db, task_id)
    assert [p["state"] for p in view["participants"]] == ["completed", "failed", "skipped"]
    assert view["participants"][0] == first
    assert view["job"]["phase"] == "finished"
    assert view["job"]["task_state"] == "failed"
    assert db.scalar("SELECT accounting_state FROM llm_call") == "unknown"
    assert db.scalar("SELECT budget_charge FROM llm_call") == 0.2
    assert db.scalar("SELECT count(*) FROM machine_judgement") == 0
    assert claim(db) is None
    recover(db)
    assert store.snapshot(db, task_id) == view
    assert platform_snapshot(db) == before


def test_only_judgement_worker_claims_registered_multi_agent_strategy(case):
    assert data.claim_next_task(case["db"]) is None
    assert claim(case["db"])["id"] == case["id"]
    assert store.snapshot(case["db"], case["id"])["job"]["task_state"] == "running"
    assert claim(case["db"]) is None


def test_legacy_publication_cannot_bypass_adjudication_and_late_failure_is_harmless(case):
    # No client/cache operation is used by these persistence-only methods.
    service = JudgementService(case["db"], None, None)
    with pytest.raises(ValueError):
        service.publish(case, case["source"], case["answer"])
    packet = ready(case)
    store.publish(case["db"], case["id"], packet)
    before = store.snapshot(case["db"], case["id"])
    service.fail(case, "Late exception")
    assert store.snapshot(case["db"], case["id"]) == before


def test_publication_aggregates_actual_ledger_costs_and_tokens(case):
    packet = ready(case)
    insert_call(
        case,
        "adjudicator",
        accounting_state="settled",
        cost_usd=0.13,
        budget_charge=0.13,
        input_tokens=41,
        output_tokens=17,
    )
    store.publish(case["db"], case["id"], packet)
    run = case["db"].query_one("SELECT * FROM run WHERE id=?", (case["run_id"],))
    assert (run["cost_usd"], run["input_tokens"], run["output_tokens"]) == (0.13, 41, 17)
    assert case["db"].scalar("SELECT cap_usd FROM prompt_budget") == 15.0


def test_deadline_is_rechecked_after_validation(case, monkeypatch):
    packet = ready(case)
    original = store.check_adjudication

    def expire_after_check(*args, **kwargs):
        result = original(*args, **kwargs)
        monkeypatch.setattr(data, "now", lambda: "2099-01-01T00:00:00Z")
        return result

    monkeypatch.setattr(store, "check_adjudication", expire_after_check)
    with pytest.raises(ValueError, match="prazo"):
        store.publish(case["db"], case["id"], packet)
    assert case["db"].scalar("SELECT count(*) FROM machine_judgement") == 0


def test_recovery_after_both_reviewers_never_promotes_their_results(case):
    db, task_id = case["db"], case["id"]
    confirm(case, "reviewer_a")
    confirm(case, "reviewer_b")
    recover(db)
    view = store.snapshot(db, task_id)
    assert [p["state"] for p in view["participants"]] == ["completed", "completed", "skipped"]
    assert view["job"]["task_state"] == "failed"
    assert db.scalar("SELECT count(*) FROM machine_judgement") == 0


def test_enrollment_requires_transaction_and_unique_roles(case):
    db, task_id = case["db"], case["id"]
    with pytest.raises(ValueError, match="transação"):
        store.enroll(db.connect(), task_id, policy=POLICY, definition={})
    for role in ("reviewer_a", "unknown"):
        with pytest.raises(sqlite3.IntegrityError), db.write() as connection:
            connection.execute(
                "INSERT INTO multi_agent_participant (task_id,role) VALUES (?,?)", (task_id, role)
            )


def test_confirmation_cannot_accept_another_articles_evidence(case):
    store.start_participant(case["db"], case["id"], "reviewer_a")
    answer = case["answer"].model_copy(deep=True)
    answer.assessments[0].citations[
        0
    ].quote = "Another unrelated synthetic study reports a different method."
    with pytest.raises(ValueError):
        store.confirm_reviewer(
            case["db"],
            case["id"],
            "reviewer_a",
            answer,
            prompt_hash(canonical_json(answer.model_dump())),
        )


def test_ledger_cannot_record_call_for_inactive_participant(case):
    with pytest.raises(sqlite3.IntegrityError):
        insert_call(case)
    confirm(case, "reviewer_a")
    with pytest.raises(sqlite3.IntegrityError):
        insert_call(case)


def test_pending_preparation_survives_reopening_without_starting_any_work(case):
    db = case["db"]
    before = store.snapshot(db, case["id"])
    db.close()
    recover(db)
    assert store.snapshot(db, case["id"]) == before
    assert claim(db)["id"] == case["id"]
    assert db.scalar("SELECT count(*) FROM llm_call") == 0
