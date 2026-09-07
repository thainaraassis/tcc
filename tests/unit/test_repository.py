"""Tests for the repository functions: upload, queue, judgement and decisions."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest

from rob import data
from rob.data import ArticleState, Database, DecisionState, TaskKind, TaskState
from rob.domain import Citation, Domain, DomainJudgement, Judgement, Match


@pytest.fixture
def database(tmp_path: Path) -> Iterator[Database]:
    db = data.open_database(tmp_path / "app.sqlite3")
    yield db
    db.close()


@dataclass(frozen=True)
class Fixture:
    """A review with one article, one extraction and one open run."""

    review_id: int
    article_id: int
    document_id: int
    run_id: int


@pytest.fixture
def seeded(database: Database) -> Fixture:
    review = data.create_review(database, title="Piloto")
    article, _ = data.find_or_create_article(
        database, "sha-1", original_name="Silva-2019.pdf", size_bytes=1024
    )
    data.attach_article(database, review.id, article.id)
    document = data.insert_document(
        database,
        article.id,
        extractor="markdown",
        extractor_version="1",
        text="Participants and investigators were not informed of the treatment assignment.",
        text_sha256="sha-text",
        page_offsets=[0],
    )
    run_id = data.create_run(
        database,
        kind="experiment",
        strategy="direct",
        model="m",
        provider="p",
        prompt_version="v1",
        prompt_sha256="sha-prompt",
    )
    return Fixture(review.id, article.id, document.id, run_id)


def judgement(domain: Domain, *, located: bool = True) -> DomainJudgement:
    quote = "Participants and investigators were not informed of the assignment."
    return DomainJudgement(
        domain=domain,
        judgement=Judgement.LOW,
        justification="O estudo descreve cegamento.",
        citation=Citation(
            quote=quote if located else "",
            start_char=0 if located else None,
            end_char=len(quote) if located else None,
            page=5 if located else None,
            match=Match.EXACT if located else Match.ABSENT,
            similarity=1.0 if located else 0.0,
        ),
    )


# ---------------------------------------------------------------- reviews


def test_review_round_trips_by_token(database: Database) -> None:
    review = data.create_review(database, title="Piloto")
    assert data.find_review_by_token(database, review.token) == review
    assert data.find_review_by_token(database, "nao-existe") is None


def test_tokens_are_unique_per_review(database: Database) -> None:
    tokens = {data.create_review(database).token for _ in range(20)}
    assert len(tokens) == 20


# ---------------------------------------------------------------- articles


def test_the_same_pdf_is_one_article(database: Database) -> None:
    """Content-addressed, so a re-send costs no second extraction."""
    first, created_first = data.find_or_create_article(database, "sha-1", original_name="a.pdf")
    second, created_second = data.find_or_create_article(database, "sha-1", original_name="b.pdf")

    assert created_first is True
    assert created_second is False
    assert first.id == second.id
    assert second.original_name == "a.pdf", "the first name wins; the row is not overwritten"


def test_attaching_the_same_article_twice_is_not_an_error(database: Database) -> None:
    review = data.create_review(database)
    article, _ = data.find_or_create_article(database, "sha-1")

    assert data.attach_article(database, review.id, article.id) is True
    assert data.attach_article(database, review.id, article.id) is False
    assert data.count_by_state(database, review.id)[ArticleState.QUEUED] == 1


def test_removing_an_article_keeps_it_for_other_reviews(database: Database) -> None:
    one = data.create_review(database)
    two = data.create_review(database)
    article, _ = data.find_or_create_article(database, "sha-1")
    data.attach_article(database, one.id, article.id)
    data.attach_article(database, two.id, article.id)

    data.remove_article(database, one.id, article.id)

    assert data.list_articles(database, one.id) == []
    assert len(data.list_articles(database, two.id)) == 1


def test_state_change_pins_the_document(database: Database, seeded: Fixture) -> None:
    data.set_article_state(
        database,
        seeded.review_id,
        seeded.article_id,
        ArticleState.READY,
        document_id=seeded.document_id,
        run_id=seeded.run_id,
    )
    [summary] = data.list_articles(database, seeded.review_id)
    assert summary.state is ArticleState.READY
    assert summary.document_id == seeded.document_id

    # A later state change must not drop the pin.
    data.set_article_state(database, seeded.review_id, seeded.article_id, ArticleState.PARTIAL)
    [summary] = data.list_articles(database, seeded.review_id)
    assert summary.document_id == seeded.document_id


def test_opened_at_is_stamped_once(database: Database, seeded: Fixture) -> None:
    data.mark_opened(database, seeded.review_id, seeded.article_id)
    first = database.scalar(
        "SELECT opened_at FROM review_article WHERE review_id = ? AND article_id = ?",
        (seeded.review_id, seeded.article_id),
    )
    data.mark_opened(database, seeded.review_id, seeded.article_id)
    second = database.scalar(
        "SELECT opened_at FROM review_article WHERE review_id = ? AND article_id = ?",
        (seeded.review_id, seeded.article_id),
    )
    assert first is not None
    assert first == second


# ---------------------------------------------------------------- documents


def test_re_extracting_with_the_same_tool_returns_the_first(database: Database) -> None:
    article, _ = data.find_or_create_article(database, "sha-1")
    first = data.insert_document(
        database,
        article.id,
        extractor="markdown",
        extractor_version="1",
        text="one",
        text_sha256="a",
        page_offsets=[0],
    )
    second = data.insert_document(
        database,
        article.id,
        extractor="markdown",
        extractor_version="1",
        text="two",
        text_sha256="b",
        page_offsets=[0],
    )
    assert first.id == second.id
    assert second.text == "one"


def test_two_extractors_give_two_documents(database: Database) -> None:
    """E3 is two rows for one article, not a second code path."""
    article, _ = data.find_or_create_article(database, "sha-1")
    own = data.insert_document(
        database,
        article.id,
        extractor="pymupdf",
        extractor_version="1",
        text="x",
        text_sha256="a",
        page_offsets=[0],
    )
    shelf = data.insert_document(
        database,
        article.id,
        extractor="docling",
        extractor_version="1",
        text="y",
        text_sha256="b",
        page_offsets=[0],
    )
    assert own.id != shelf.id
    assert data.find_document_by_extractor(database, article.id, "docling", "1") == shelf


def test_page_offsets_survive_the_round_trip(database: Database, seeded: Fixture) -> None:
    document = data.find_document(database, seeded.document_id)
    assert document is not None
    assert document.page_offsets == [0]


def test_reslicing_passages_does_not_double_the_index(database: Database, seeded: Fixture) -> None:
    passages = [data.Passage(0, 0, 40, 1, "participants were blinded to allocation")]
    data.insert_passages(database, seeded.document_id, passages)
    data.insert_passages(database, seeded.document_id, passages)

    assert len(data.find_passages(database, seeded.document_id)) == 1
    hits = database.query("SELECT rowid FROM passage_fts WHERE passage_fts MATCH 'blinded'")
    assert len(hits) == 1


# ---------------------------------------------------------------- queue


def test_claim_returns_tasks_in_priority_then_id_order(database: Database) -> None:
    low = data.enqueue(database, TaskKind.EXTRACT, priority=200)
    high = data.enqueue(database, TaskKind.EXTRACT, priority=10)

    first = data.claim_next_task(database)
    second = data.claim_next_task(database)

    assert first is not None and first.id == high
    assert second is not None and second.id == low
    assert data.claim_next_task(database) is None


def test_claim_is_atomic_across_threads(database: Database) -> None:
    """No two workers may claim the same task: every claim is a paid call."""
    for _ in range(40):
        data.enqueue(database, TaskKind.JUDGE)

    claimed: list[int] = []
    lock = threading.Lock()

    def worker() -> None:
        try:
            while (task := data.claim_next_task(database)) is not None:
                with lock:
                    claimed.append(task.id)
        finally:
            database.close()

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(claimed) == 40
    assert len(set(claimed)) == 40, "a task was claimed twice"


def test_claiming_counts_the_attempt(database: Database) -> None:
    data.enqueue(database, TaskKind.EXTRACT)
    first = data.claim_next_task(database)
    assert first is not None
    assert first.attempts == 1

    data.finish_task(database, first.id, state=TaskState.FAILED, error="tempo esgotado")
    assert data.claim_next_task(database) is None


def test_domains_survive_the_queue(database: Database) -> None:
    """Retries one domain, so the set has to come back as it went in."""
    wanted = frozenset({Domain.D3, Domain.D6})
    data.enqueue(database, TaskKind.JUDGE, domains=wanted)
    task = data.claim_next_task(database)
    assert task is not None
    assert task.domains == wanted


def test_cancelling_leaves_running_and_finished_work_alone(database: Database) -> None:
    review = data.create_review(database)
    running = data.enqueue(database, TaskKind.JUDGE, review_id=review.id)
    data.enqueue(database, TaskKind.JUDGE, review_id=review.id)
    data.enqueue(database, TaskKind.JUDGE, review_id=review.id)
    data.claim_next_task(database)  # takes `running`

    assert data.cancel_pending_tasks(database, review.id) == 2
    assert database.scalar("SELECT state FROM task WHERE id = ?", (running,)) == TaskState.RUNNING


def test_a_crash_puts_running_tasks_back(database: Database) -> None:
    data.enqueue(database, TaskKind.EXTRACT)
    task = data.claim_next_task(database)
    assert task is not None

    assert data.requeue_stale_running_tasks(database) == 1
    again = data.claim_next_task(database)
    assert again is not None
    assert again.id == task.id
    assert again.attempts == 2


# ---------------------------------------------------------------- judgements


def test_judgements_round_trip_with_their_citation(database: Database, seeded: Fixture) -> None:
    data.insert_judgements(
        database,
        seeded.run_id,
        seeded.document_id,
        [judgement(domain) for domain in Domain],
    )
    stored = data.find_judgements(database, seeded.run_id, seeded.document_id)

    assert set(stored) == set(Domain)
    d3 = stored[Domain.D3]
    assert d3.judgement.judgement is Judgement.LOW
    assert d3.judgement.citation.match is Match.EXACT
    assert d3.judgement.citation.evidence_located is True
    assert d3.partial_text is False


def test_a_judgement_without_evidence_is_still_stored(database: Database, seeded: Fixture) -> None:
    """The machine always emits one of the three, evidence or not."""
    data.insert_judgements(
        database,
        seeded.run_id,
        seeded.document_id,
        [judgement(Domain.D6, located=False)],
    )
    stored = data.find_judgements(database, seeded.run_id, seeded.document_id)[Domain.D6]

    assert stored.judgement.judgement is Judgement.LOW
    assert stored.judgement.citation.evidence_located is False
    assert stored.judgement.citation.start_char is None


def test_a_retry_supersedes_the_earlier_attempt(database: Database, seeded: Fixture) -> None:
    data.insert_judgements(
        database, seeded.run_id, seeded.document_id, [judgement(Domain.D3, located=False)]
    )
    data.insert_judgements(
        database, seeded.run_id, seeded.document_id, [judgement(Domain.D3)], attempt=2
    )

    stored = data.find_judgements(database, seeded.run_id, seeded.document_id)
    assert len(stored) == 1
    assert stored[Domain.D3].judgement.citation.evidence_located is True


def test_partial_text_is_recorded_on_every_judgement_of_the_call(
    database: Database, seeded: Fixture
) -> None:
    """A truncated read must be visible on the screen that shows it."""
    data.insert_judgements(
        database,
        seeded.run_id,
        seeded.document_id,
        [judgement(d) for d in (Domain.D1, Domain.D2)],
        partial_text=True,
    )
    stored = data.find_judgements(database, seeded.run_id, seeded.document_id)
    assert all(s.partial_text for s in stored.values())


# ---------------------------------------------------------------- decisions


def test_a_draft_is_not_a_decision(database: Database, seeded: Fixture) -> None:
    data.save_human_decision(
        database,
        seeded.review_id,
        seeded.article_id,
        Domain.D3,
        state=DecisionState.DRAFT,
        justification="ainda pensando",
    )
    stored = data.find_human_decisions(database, seeded.review_id, seeded.article_id)[Domain.D3]

    assert stored.state is DecisionState.DRAFT
    assert stored.decided_at is None
    assert data.list_articles(database, seeded.review_id)[0].decided_domains == 0


def test_confirming_over_a_draft_stamps_the_decision(database: Database, seeded: Fixture) -> None:
    data.save_human_decision(
        database, seeded.review_id, seeded.article_id, Domain.D3, state=DecisionState.DRAFT
    )
    data.save_human_decision(
        database,
        seeded.review_id,
        seeded.article_id,
        Domain.D3,
        state=DecisionState.CONFIRMED,
        judgement=Judgement.LOW,
        ms_to_decision=42_000,
    )
    stored = data.find_human_decisions(database, seeded.review_id, seeded.article_id)[Domain.D3]

    assert stored.state is DecisionState.CONFIRMED
    assert stored.judgement is Judgement.LOW
    assert stored.decided_at is not None
    assert stored.ms_to_decision == 42_000
    assert data.list_articles(database, seeded.review_id)[0].decided_domains == 1


def test_changed_and_confirmed_both_count_as_reviewed(database: Database, seeded: Fixture) -> None:
    for domain, state in (
        (Domain.D1, DecisionState.CONFIRMED),
        (Domain.D2, DecisionState.CHANGED),
        (Domain.D3, DecisionState.DRAFT),
    ):
        data.save_human_decision(
            database,
            seeded.review_id,
            seeded.article_id,
            domain,
            state=state,
            judgement=Judgement.HIGH,
        )
    assert data.list_articles(database, seeded.review_id)[0].decided_domains == 2


# ---------------------------------------------------------------- cost


def test_reserving_stops_at_the_cap(database: Database) -> None:
    run_id = data.create_run(
        database,
        kind="experiment",
        strategy="direct",
        model="m",
        provider="p",
        prompt_version="v1",
        prompt_sha256="sha",
        cost_cap_usd=1.0,
    )
    assert data.reserve_cost(database, run_id, 0.6) is True
    assert data.reserve_cost(database, run_id, 0.6) is False, "the cap must hold"

    data.release_cost(database, run_id, 0.6)
    assert data.reserve_cost(database, run_id, 0.6) is True


def test_a_run_without_a_cap_never_refuses(database: Database) -> None:
    run_id = data.create_run(
        database,
        kind="platform",
        strategy="direct",
        model="m",
        provider="p",
        prompt_version="v1",
        prompt_sha256="sha",
    )
    assert data.reserve_cost(database, run_id, 999.0) is True


def test_finishing_a_run_folds_in_the_ledger(database: Database, seeded: Fixture) -> None:
    for _ in range(3):
        data.record_call(
            database,
            run_id=seeded.run_id,
            document_id=seeded.document_id,
            cache_key="k",
            cache_hit=False,
            text_strategy="full",
            input_tokens=1000,
            output_tokens=100,
            cost_usd=0.01,
        )
    data.finish_run(database, seeded.run_id)

    row = database.query_one("SELECT * FROM run WHERE id = ?", (seeded.run_id,))
    assert row is not None
    assert row["input_tokens"] == 3000
    assert row["output_tokens"] == 300
    assert row["cost_usd"] == pytest.approx(0.03)
    assert row["state"] == "done"


def test_a_cache_hit_records_what_it_avoided(database: Database, seeded: Fixture) -> None:
    """Reports real cost and cost-without-cache; one column cannot do both."""
    data.record_call(
        database,
        run_id=seeded.run_id,
        cache_key="k",
        cache_hit=True,
        text_strategy="full",
        cost_usd=0.0,
        avoided_cost_usd=0.02,
    )
    data.finish_run(database, seeded.run_id)

    assert database.scalar("SELECT cost_usd FROM run WHERE id = ?", (seeded.run_id,)) == 0
    assert database.scalar(
        "SELECT sum(avoided_cost_usd) FROM llm_call WHERE run_id = ?", (seeded.run_id,)
    ) == pytest.approx(0.02)


# ---------------------------------------------------------------- metrics


def test_metrics_are_written_and_overwritten(database: Database, seeded: Fixture) -> None:
    data.write_metrics(
        database,
        seeded.run_id,
        kappa=0.41,
        agreement=0.62,
        n=25,
        per_domain={Domain.D3: (0.38, 0.41, 25)},
    )
    data.write_metrics(
        database,
        seeded.run_id,
        kappa=0.55,
        agreement=0.70,
        n=50,
        per_domain={Domain.D3: (0.50, 0.66, 50)},
    )

    kappa = database.scalar("SELECT kappa FROM run_metric WHERE run_id = ?", (seeded.run_id,))
    assert kappa == 0.55
    assert data.find_domain_agreement(database, seeded.run_id) == {Domain.D3: 0.66}
