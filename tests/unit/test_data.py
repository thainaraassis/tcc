"""Tests for the connection machinery and the migration runner."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

from rob.data import Database, migrate, migrations, open_database

EXPECTED_TABLES = {
    "review",
    "article",
    "document",
    "review_article",
    "passage",
    "run",
    "machine_judgement",
    "human_decision",
    "llm_call",
    "task",
    "reference_standard",
    "corpus_split",
    "domain_metric",
    "run_metric",
    "annotation",
    "configuration",
}


@pytest.fixture
def database(tmp_path: Path) -> Iterator[Database]:
    db = open_database(tmp_path / "app.sqlite3")
    yield db
    db.close()


def test_migrations_are_numbered_in_order() -> None:
    found = migrations()
    assert found, "no migrations found in rob/schema"
    assert [version for version, _ in found] == sorted(version for version, _ in found)


def test_schema_creates_every_table(database: Database) -> None:
    names = {
        row["name"] for row in database.query("SELECT name FROM sqlite_master WHERE type = 'table'")
    }
    assert names >= EXPECTED_TABLES


def test_migrate_sets_user_version(tmp_path: Path) -> None:
    db = Database(tmp_path / "app.sqlite3")
    try:
        version = migrate(db)
        assert version == max(v for v, _ in migrations())
        assert db.scalar("PRAGMA user_version") == version
    finally:
        db.close()


def test_migrate_is_idempotent(tmp_path: Path) -> None:
    path = tmp_path / "app.sqlite3"
    first = open_database(path)
    first.close()
    # A second run must not re-execute the DDL, which would raise
    # "table review already exists".
    second = open_database(path)
    try:
        assert second.scalar("PRAGMA user_version") == max(v for v, _ in migrations())
    finally:
        second.close()


def test_pragmas_are_applied(database: Database) -> None:
    assert database.scalar("PRAGMA journal_mode") == "wal"
    assert database.scalar("PRAGMA foreign_keys") == 1
    assert database.scalar("PRAGMA busy_timeout") == 5000


def test_foreign_keys_are_enforced(database: Database) -> None:
    with pytest.raises(sqlite3.IntegrityError), database.write() as connection:
        connection.execute(
            "INSERT INTO document"
            " (article_id, extractor, extractor_version, text, text_sha256,"
            "  char_count, page_offsets, created_at)"
            " VALUES (9999, 'stub', '1', 'x', 'y', 1, '[0]', '2026-09-05T00:00:00Z')"
        )


def test_write_rolls_back_on_error(database: Database) -> None:
    with pytest.raises(RuntimeError), database.write() as connection:
        connection.execute(
            "INSERT INTO review (token, created_at) VALUES ('t', '2026-09-05T00:00:00Z')"
        )
        raise RuntimeError("boom")
    assert database.scalar("SELECT count(*) FROM review") == 0


def test_judgement_check_rejects_a_located_quote_without_a_span(database: Database) -> None:
    """RM-04 invariant: evidence_located = 1 implies a well-formed span."""
    with database.write() as connection:
        connection.execute(
            "INSERT INTO run (id, kind, strategy, model, provider,"
            " prompt_version, prompt_sha256, parameters)"
            " VALUES (1, 'experiment', 'direct', 'm', 'p', 'v1', 'sha', '{}')"
        )
        connection.execute(
            "INSERT INTO article (id, file_sha256, created_at)"
            " VALUES (1, 'abc', '2026-09-05T00:00:00Z')"
        )
        connection.execute(
            "INSERT INTO document (id, article_id, extractor, extractor_version,"
            " text, text_sha256, char_count, page_offsets, created_at)"
            " VALUES (1, 1, 'markdown', '1', 'x', 'y', 1, '[0]', '2026-09-05T00:00:00Z')"
        )

    with pytest.raises(sqlite3.IntegrityError), database.write() as connection:
        connection.execute(
            "INSERT INTO machine_judgement (run_id, document_id, domain, judgement,"
            " justification, evidence_located, created_at)"
            " VALUES (1, 1, 'D3', 'low', 'porque sim', 1, '2026-09-05T00:00:00Z')"
        )


def test_fts_index_follows_the_passage_table(database: Database) -> None:
    with database.write() as connection:
        connection.execute(
            "INSERT INTO article (id, file_sha256, created_at)"
            " VALUES (1, 'abc', '2026-09-05T00:00:00Z')"
        )
        connection.execute(
            "INSERT INTO document (id, article_id, extractor, extractor_version,"
            " text, text_sha256, char_count, page_offsets, created_at)"
            " VALUES (1, 1, 'markdown', '1', 'x', 'y', 1, '[0]', '2026-09-05T00:00:00Z')"
        )
        connection.execute(
            "INSERT INTO passage (id, document_id, ordinal, start_char, end_char, text)"
            " VALUES (1, 1, 0, 0, 40, 'participants were blinded to allocation')"
        )

    hits = database.query("SELECT rowid FROM passage_fts WHERE passage_fts MATCH 'blinded'")
    assert [row["rowid"] for row in hits] == [1]

    with database.write() as connection:
        connection.execute("DELETE FROM passage WHERE id = 1")
    assert database.query("SELECT rowid FROM passage_fts WHERE passage_fts MATCH 'blinded'") == []


def test_each_thread_gets_its_own_connection(database: Database) -> None:
    """A connection belongs to the thread that opened it, and closes there."""
    connections: list[int] = []

    def record() -> None:
        try:
            connections.append(id(database.connect()))
        finally:
            database.close()

    main = id(database.connect())
    thread = threading.Thread(target=record)
    thread.start()
    thread.join()

    assert connections and connections[0] != main
    # The main thread's connection survived the other thread closing its own.
    assert database.scalar("SELECT 1") == 1


def test_backup_produces_a_readable_copy(database: Database, tmp_path: Path) -> None:
    with database.write() as connection:
        connection.execute(
            "INSERT INTO review (token, created_at) VALUES ('tok', '2026-09-05T00:00:00Z')"
        )

    destination = tmp_path / "backup" / "app.sqlite3"
    database.backup_to(destination)

    copy = sqlite3.connect(destination)
    try:
        assert copy.execute("SELECT token FROM review").fetchone()[0] == "tok"
    finally:
        copy.close()
