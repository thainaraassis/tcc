"""Tests for receiving a batch of PDFs into a review."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pymupdf
import pytest

from rob import data, upload
from rob.data import ArticleState, Database, TaskKind
from rob.errors import ErrorCode
from rob.storage import PdfStore

EXTRACTOR = "markdown"
VERSION = "1"


def make_pdf(text: str) -> bytes:
    document = pymupdf.open()
    document.new_page().insert_text((72, 72), text)
    content: bytes = document.tobytes()
    document.close()
    return content


@pytest.fixture
def database(tmp_path: Path) -> Iterator[Database]:
    db = data.open_database(tmp_path / "app.sqlite3")
    yield db
    db.close()


@pytest.fixture
def store(tmp_path: Path) -> PdfStore:
    return PdfStore(tmp_path / "pdfs")


def receive(
    database: Database, store: PdfStore, review_id: int, files: list[tuple[str, bytes]]
) -> upload.Outcome:
    return upload.receive(
        database, store, review_id, files, extractor=EXTRACTOR, extractor_version=VERSION
    )


def test_a_clean_batch_is_stored_and_queued(database: Database, store: PdfStore) -> None:
    review = data.create_review(database)
    files = [(f"Silva-201{n}.pdf", make_pdf(f"estudo {n}")) for n in range(3)]

    outcome = receive(database, store, review.id, files)

    assert len(outcome.accepted) == 3
    assert outcome.refused == []
    assert outcome.queued == 3
    assert data.count_by_state(database, review.id)[ArticleState.QUEUED] == 3
    assert all(store.exists(a.sha256) for a in outcome.accepted)


def test_a_refusal_does_not_stop_the_batch(database: Database, store: PdfStore) -> None:
    """Fifty files with three refused stores forty-seven."""
    review = data.create_review(database)
    files = [
        ("bom-1.pdf", make_pdf("um")),
        ("ficha-tecnica.docx", b"PK\x03\x04 nao e pdf"),
        ("bom-2.pdf", make_pdf("dois")),
        ("Silva-2019.pdf", b"%PDF-1.7\nlixo\n"),
    ]

    outcome = receive(database, store, review.id, files)

    assert [a.original_name for a in outcome.accepted] == ["bom-1.pdf", "bom-2.pdf"]
    assert [(r.original_name, r.code) for r in outcome.refused] == [
        ("ficha-tecnica.docx", ErrorCode.NOT_A_PDF),
        ("Silva-2019.pdf", ErrorCode.PDF_CORRUPT),
    ]
    assert data.count_by_state(database, review.id)[ArticleState.QUEUED] == 2


def test_the_same_pdf_twice_in_one_batch_is_one_article(
    database: Database, store: PdfStore
) -> None:
    review = data.create_review(database)
    content = make_pdf("mesmo estudo")

    outcome = receive(database, store, review.id, [("a.pdf", content), ("copia-de-a.pdf", content)])

    assert len(outcome.accepted) == 2, "both files get a line in the report"
    assert outcome.accepted[1].already_in_review is True
    assert outcome.queued == 1, "but only one reading is queued"
    assert len(data.list_articles(database, review.id)) == 1


def test_a_pdf_already_read_for_another_review_skips_extraction(
    database: Database, store: PdfStore
) -> None:
    """Paying off: the second review starts at judging, not at reading."""
    content = make_pdf("estudo compartilhado")
    first = data.create_review(database)
    outcome = receive(database, store, first.id, [("Silva-2019.pdf", content)])

    data.insert_document(
        database,
        outcome.accepted[0].article_id,
        extractor=EXTRACTOR,
        extractor_version=VERSION,
        text="Participants were blinded.",
        text_sha256="sha",
        page_offsets=[0],
    )

    second = data.create_review(database)
    again = receive(database, store, second.id, [("Silva-2019.pdf", content)])

    assert again.accepted[0].reused_extraction is True
    assert [s.document_id for s in data.list_articles(database, second.id)] != [None]

    kinds = {
        row["kind"]
        for row in database.query("SELECT kind FROM task WHERE review_id = ?", (second.id,))
    }
    assert kinds == {str(TaskKind.JUDGE)}


def test_the_first_send_queues_a_reading(database: Database, store: PdfStore) -> None:
    review = data.create_review(database)
    receive(database, store, review.id, [("novo.pdf", make_pdf("inedito"))])

    kinds = {
        row["kind"]
        for row in database.query("SELECT kind FROM task WHERE review_id = ?", (review.id,))
    }
    assert kinds == {str(TaskKind.EXTRACT)}


def test_two_reviews_share_the_file_but_not_the_state(database: Database, store: PdfStore) -> None:
    content = make_pdf("compartilhado")
    one = data.create_review(database)
    two = data.create_review(database)
    receive(database, store, one.id, [("x.pdf", content)])
    receive(database, store, two.id, [("x.pdf", content)])

    article_id = data.list_articles(database, one.id)[0].article_id
    data.set_article_state(database, one.id, article_id, ArticleState.READY)

    assert data.list_articles(database, one.id)[0].state is ArticleState.READY
    assert data.list_articles(database, two.id)[0].state is ArticleState.QUEUED


def test_an_empty_batch_does_nothing(database: Database, store: PdfStore) -> None:
    review = data.create_review(database)
    outcome = receive(database, store, review.id, [])
    assert outcome.accepted == [] and outcome.refused == []


def test_the_original_name_is_kept_for_the_reviewer(database: Database, store: PdfStore) -> None:
    """She recognises her articles by filename, not by hash."""
    review = data.create_review(database)
    receive(database, store, review.id, [("Silva 2019 - adjuvant.pdf", make_pdf("x"))])
    assert data.list_articles(database, review.id)[0].original_name == "Silva 2019 - adjuvant.pdf"
