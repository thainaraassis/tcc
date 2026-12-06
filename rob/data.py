"""SQLite access: connections, PRAGMAs, migrations and the write lock.

Hand-written SQL, one connection per thread, one writer at a time.
"""

from __future__ import annotations

import asyncio
import json
import secrets
import sqlite3
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

from rob.domain import Citation, DecisionState, Domain, DomainJudgement, Judgement, Match

SCHEMA_DIR: Final = Path(__file__).parent / "schema"

# WAL allows one writer at a time; serialising explicitly turns
# "database is locked" into an ordered wait.
BUSY_TIMEOUT_MS: Final = 5000

PRAGMAS: Final = (
    "PRAGMA journal_mode=WAL",
    f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}",
    "PRAGMA synchronous=NORMAL",
    "PRAGMA foreign_keys=ON",
)

TOKEN_BYTES: Final = 32


def now() -> str:
    """The current instant as UTC ISO-8601, which is how every column stores time."""
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


# ---------------------------------------------------------------- vocabulary


class ArticleState(StrEnum):
    """Where an article is inside one review."""

    QUEUED = "queued"
    EXTRACTING = "extracting"
    JUDGING = "judging"
    READY = "ready"
    PARTIAL = "partial"  # fewer than seven domains came back
    FAILED = "failed"


class TaskKind(StrEnum):
    EXTRACT = "extract"
    JUDGE = "judge"


class TaskState(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


# ---------------------------------------------------------------- records
#
# One dataclass per thing that crosses into the domain. The accounting tables
# (llm_call, run_metric, domain_metric) get none: nothing reads them back
# except aggregation.


@dataclass(frozen=True, slots=True)
class Review:
    id: int
    token: str
    title: str | None
    created_at: str
    outcome: str = ""


@dataclass(frozen=True, slots=True)
class Article:
    id: int
    file_sha256: str
    original_name: str | None
    size_bytes: int | None
    page_count: int | None
    doi: str | None
    study_id: str | None


@dataclass(frozen=True, slots=True)
class Document:
    """One extraction of one PDF. Judgement offsets are relative to `text`."""

    id: int
    article_id: int
    extractor: str
    extractor_version: str
    text: str
    text_sha256: str
    char_count: int
    page_offsets: list[int]
    warnings: str | None


@dataclass(frozen=True, slots=True)
class Passage:
    ordinal: int
    start_char: int
    end_char: int
    page: int | None
    text: str


@dataclass(frozen=True, slots=True)
class StoredJudgement:
    """A `DomainJudgement` plus what storage contributes to it."""

    id: int
    judgement: DomainJudgement
    partial_text: bool


@dataclass(frozen=True, slots=True)
class HumanDecision:
    """What the reviewer decided, kept apart from what the machine suggested."""

    domain: Domain
    judgement: Judgement | None
    justification: str | None
    state: DecisionState
    ms_to_decision: int | None
    decided_at: str | None


@dataclass(frozen=True, slots=True)
class Task:
    id: int
    kind: TaskKind
    review_id: int | None
    article_id: int | None
    run_id: int | None
    domains: frozenset[Domain] | None
    attempts: int


@dataclass(frozen=True, slots=True)
class ArticleSummary:
    """One line of the follow screen's lists."""

    article_id: int
    original_name: str | None
    state: ArticleState
    document_id: int | None
    error_code: str | None
    decided_domains: int


class Database:
    """A SQLite database with a connection per thread and a single writer.

    Reads may run concurrently; writes go through `write()`, which holds a
    transaction.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._local = threading.local()
        self._write_lock = asyncio.Lock()

    @property
    def write_lock(self) -> asyncio.Lock:
        """Held by the caller around a write that spans several statements."""
        return self._write_lock

    def connect(self) -> sqlite3.Connection:
        """Return this thread's connection, opening and configuring it once."""
        connection: sqlite3.Connection | None = getattr(self._local, "connection", None)
        if connection is not None:
            return connection

        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, isolation_level=None)
        connection.row_factory = sqlite3.Row
        for pragma in PRAGMAS:
            connection.execute(pragma)

        self._local.connection = connection
        return connection

    def close(self) -> None:
        """Close this thread's connection, if it opened one.

        Only the owning thread can close a connection
        so a worker thread closes its own on the way out.
        """
        connection: sqlite3.Connection | None = getattr(self._local, "connection", None)
        if connection is not None:
            connection.close()
            self._local.connection = None

    # ------------------------------------------------------------ reading

    def query(self, sql: str, parameters: Sequence[Any] = ()) -> list[sqlite3.Row]:
        """Run a SELECT and return every row."""
        return self.connect().execute(sql, parameters).fetchall()

    def query_one(self, sql: str, parameters: Sequence[Any] = ()) -> sqlite3.Row | None:
        """Run a SELECT and return the first row, or None."""
        row: sqlite3.Row | None = self.connect().execute(sql, parameters).fetchone()
        return row

    def scalar(self, sql: str, parameters: Sequence[Any] = ()) -> Any:
        """Run a SELECT and return the first column of the first row, or None."""
        row = self.query_one(sql, parameters)
        return None if row is None else row[0]

    # ------------------------------------------------------------ writing

    @contextmanager
    def write(self) -> Iterator[sqlite3.Connection]:
        """Run statements in one transaction, rolling back on any exception.

        `isolation_level=None` means sqlite3 opens no transaction of its own,
        so BEGIN/COMMIT here are the only ones and nesting is a programming
        error rather than a silent no-op.
        """
        connection = self.connect()
        connection.execute("BEGIN IMMEDIATE")
        try:
            yield connection
        except BaseException:
            connection.execute("ROLLBACK")
            raise
        connection.execute("COMMIT")

    def backup_to(self, destination: Path) -> None:
        """Copy the database with VACUUM INTO, which is WAL-aware.

        Copying the file with `cp` while WAL is active silently produces a
        stale database, because the uncheckpointed pages live in the -wal.
        """
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            destination.unlink()
        self.connect().execute("VACUUM INTO ?", (str(destination),))


# ---------------------------------------------------------------- migrations


def migrations(directory: Path = SCHEMA_DIR) -> list[tuple[int, Path]]:
    """Return the numbered .sql migrations in order, refusing duplicates."""
    found: dict[int, Path] = {}
    for path in sorted(directory.glob("*.sql")):
        version = int(path.name.split("_", 1)[0])
        if version in found:
            raise ValueError(
                f"two migrations numbered {version}: {found[version].name}, {path.name}"
            )
        found[version] = path
    return sorted(found.items())


def migrate(database: Database, directory: Path = SCHEMA_DIR) -> int:
    """Apply every migration newer than PRAGMA user_version; return the new one.

    Each migration runs in one transaction together with its version bump, so
    an interrupted startup leaves the version matching what actually ran.
    """
    connection = database.connect()
    current: int = connection.execute("PRAGMA user_version").fetchone()[0]

    for version, path in migrations(directory):
        if version <= current:
            continue
        # executescript() implicitly commits any pending transaction, so the
        # BEGIN/COMMIT have to live inside the script rather than around it.
        # `version` is an int parsed from a globbed filename, not input.
        script = (
            f"BEGIN;\n{path.read_text(encoding='utf-8')}\nPRAGMA user_version={version:d};\nCOMMIT;"
        )
        try:
            connection.executescript(script)
        except BaseException:
            connection.execute("ROLLBACK")
            raise
        current = version

    return current


def open_database(path: Path, directory: Path = SCHEMA_DIR) -> Database:
    """Open a database and bring it up to the latest schema version."""
    database = Database(path)
    migrate(database, directory)
    return database


# ---------------------------------------------------------------- reviews


_REVIEW = (
    "SELECT r.*, COALESCE(o.outcome, '') AS outcome"
    " FROM review r LEFT JOIN review_outcome o ON o.review_id = r.id"
)


def create_review(database: Database, title: str | None = None, outcome: str = "") -> Review:
    """Open a review. Its token is the only credential there is."""
    token = secrets.token_urlsafe(TOKEN_BYTES)
    created_at = now()
    with database.write() as connection:
        cursor = connection.execute(
            "INSERT INTO review (token, title, created_at) VALUES (?, ?, ?)",
            (token, title, created_at),
        )
        if outcome:
            connection.execute(
                "INSERT INTO review_outcome (review_id, outcome) VALUES (?, ?)",
                (cursor.lastrowid, outcome),
            )
    return Review(
        id=int(cursor.lastrowid or 0),
        token=token,
        title=title,
        created_at=created_at,
        outcome=outcome,
    )


def list_reviews(database: Database) -> list[Review]:
    """Every review, oldest first. The platform runs locally, for one person."""
    return [_review(row) for row in database.query(f"{_REVIEW} ORDER BY r.id")]


def set_review_outcome(database: Database, review_id: int, outcome: str) -> None:
    """Change what the review assesses. Analyses already made keep their scope."""
    with database.write() as connection:
        connection.execute(
            "INSERT INTO review_outcome (review_id, outcome) VALUES (?, ?)"
            " ON CONFLICT (review_id) DO UPDATE SET outcome = excluded.outcome",
            (review_id, outcome),
        )


def find_review_by_token(database: Database, token: str) -> Review | None:
    """The entry point of every request to /r/{token}/…, and the hot path."""
    row = database.query_one(f"{_REVIEW} WHERE r.token = ?", (token,))
    return None if row is None else _review(row)


# ---------------------------------------------------------------- articles


def find_or_create_article(
    database: Database,
    file_sha256: str,
    *,
    original_name: str | None = None,
    size_bytes: int | None = None,
    page_count: int | None = None,
    doi: str | None = None,
    study_id: str | None = None,
) -> tuple[Article, bool]:
    """Return the article for these bytes, creating it once.

    The second element says whether it was created, which is what lets the
    caller skip extraction for a PDF the system has already read.
    """
    with database.write() as connection:
        connection.execute(
            "INSERT INTO article"
            " (file_sha256, original_name, size_bytes, page_count, doi, study_id, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)"
            " ON CONFLICT (file_sha256) DO NOTHING",
            (file_sha256, original_name, size_bytes, page_count, doi, study_id, now()),
        )
        # changes() reports the last INSERT/UPDATE/DELETE; a SELECT does not
        # reset it, so this reads the row count of the insert above.
        created: int = connection.execute("SELECT changes()").fetchone()[0]
        row = connection.execute(
            "SELECT * FROM article WHERE file_sha256 = ?", (file_sha256,)
        ).fetchone()
    return _article(row), created == 1


def attach_article(
    database: Database,
    review_id: int,
    article_id: int,
    state: ArticleState = ArticleState.QUEUED,
) -> bool:
    """Put an article into a review. Returns False if it was already there.

    Sending the same PDF twice to the same review is a slip, not an error.
    The reviewer sees one line either way.
    """
    with database.write() as connection:
        connection.execute(
            "INSERT INTO review_article (review_id, article_id, state, added_at)"
            " VALUES (?, ?, ?, ?)"
            " ON CONFLICT (review_id, article_id) DO NOTHING",
            (review_id, article_id, str(state), now()),
        )
        attached: int = connection.execute("SELECT changes()").fetchone()[0]
    return attached == 1


def set_article_state(
    database: Database,
    review_id: int,
    article_id: int,
    state: ArticleState,
    *,
    error_code: str | None = None,
    error_detail: str | None = None,
    document_id: int | None = None,
    run_id: int | None = None,
) -> None:
    """Move an article to a new state, keeping the columns that go with it.

    `document_id` pins which extraction the result screen renders, so the
    highlight cannot land on a text the judgement was not made against.
    """
    with database.write() as connection:
        connection.execute(
            "UPDATE review_article SET"
            "  state = ?,"
            "  error_code = ?,"
            "  error_detail = ?,"
            "  document_id = COALESCE(?, document_id),"
            "  run_id = COALESCE(?, run_id)"
            " WHERE review_id = ? AND article_id = ?",
            (str(state), error_code, error_detail, document_id, run_id, review_id, article_id),
        )


def mark_opened(database: Database, review_id: int, article_id: int) -> None:
    """Record the first time the reviewer opened this article."""
    with database.write() as connection:
        connection.execute(
            "UPDATE review_article SET opened_at = ?"
            " WHERE review_id = ? AND article_id = ? AND opened_at IS NULL",
            (now(), review_id, article_id),
        )


def remove_review(database: Database, review_id: int) -> None:
    """Delete a review with its list of articles and the reviewer's decisions.

    Files, extractions and the model's past answers stay: other reviews may share them.
    """
    with database.write() as connection:
        connection.execute(
            "UPDATE task SET state='cancelled',finished_at=? WHERE review_id=? AND state='pending'",
            (now(), review_id),
        )
        # The task history survives without pointing at a review that is gone.
        connection.execute("UPDATE task SET review_id=NULL WHERE review_id=?", (review_id,))
        for table in ("human_decision", "review_article", "review_outcome"):
            connection.execute(f"DELETE FROM {table} WHERE review_id=?", (review_id,))
        connection.execute("DELETE FROM review WHERE id=?", (review_id,))


def remove_article(database: Database, review_id: int, article_id: int) -> None:
    """Take an article out of one review, never out of the system.

    The file stays, another review may be using the same extraction.
    """
    with database.write() as connection:
        connection.execute(
            "DELETE FROM review_article WHERE review_id = ? AND article_id = ?",
            (review_id, article_id),
        )


# ---------------------------------------------------------------- documents


def insert_document(
    database: Database,
    article_id: int,
    *,
    extractor: str,
    extractor_version: str,
    text: str,
    text_sha256: str,
    page_offsets: Sequence[int],
    warnings: str | None = None,
) -> Document:
    """Store one extraction. Re-extracting with the same tool returns the old one."""
    with database.write() as connection:
        connection.execute(
            "INSERT INTO document"
            " (article_id, extractor, extractor_version, text, text_sha256,"
            "  char_count, page_offsets, warnings, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
            " ON CONFLICT (article_id, extractor, extractor_version) DO NOTHING",
            (
                article_id,
                extractor,
                extractor_version,
                text,
                text_sha256,
                len(text),
                json.dumps(list(page_offsets)),
                warnings,
                now(),
            ),
        )
        row = connection.execute(
            "SELECT * FROM document"
            " WHERE article_id = ? AND extractor = ? AND extractor_version = ?",
            (article_id, extractor, extractor_version),
        ).fetchone()
    return _document(row)


def find_document(database: Database, document_id: int) -> Document | None:
    row = database.query_one("SELECT * FROM document WHERE id = ?", (document_id,))
    return None if row is None else _document(row)


def find_document_by_extractor(
    database: Database, article_id: int, extractor: str, extractor_version: str
) -> Document | None:
    """The lookup that makes re-sending a known PDF skip extraction entirely."""
    row = database.query_one(
        "SELECT * FROM document WHERE article_id = ? AND extractor = ? AND extractor_version = ?",
        (article_id, extractor, extractor_version),
    )
    return None if row is None else _document(row)


def insert_passages(database: Database, document_id: int, passages: Sequence[Passage]) -> None:
    """Replace this document's passages, keeping the FTS index in step."""
    with database.write() as connection:
        connection.execute("DELETE FROM passage WHERE document_id = ?", (document_id,))
        connection.executemany(
            "INSERT INTO passage (document_id, ordinal, start_char, end_char, page, text)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            [(document_id, p.ordinal, p.start_char, p.end_char, p.page, p.text) for p in passages],
        )


def find_passages(database: Database, document_id: int) -> list[Passage]:
    rows = database.query(
        "SELECT ordinal, start_char, end_char, page, text FROM passage"
        " WHERE document_id = ? ORDER BY ordinal",
        (document_id,),
    )
    return [_passage(row) for row in rows]


# ---------------------------------------------------------------- queue


def enqueue(
    database: Database,
    kind: TaskKind,
    *,
    review_id: int | None = None,
    article_id: int | None = None,
    run_id: int | None = None,
    domains: frozenset[Domain] | None = None,
    priority: int = 100,
    extraction_version: str | None = None,
) -> int:
    """Add one unit of work. Returns its id."""
    with database.write() as connection:
        cursor = connection.execute(
            "INSERT INTO task (kind, review_id, article_id, run_id, domains,"
            "                  state, priority, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                str(kind),
                review_id,
                article_id,
                run_id,
                _dump_domains(domains),
                str(TaskState.PENDING),
                priority,
                now(),
            ),
        )
        if extraction_version is not None:
            connection.execute(
                "INSERT INTO extraction_job VALUES (?,?)", (cursor.lastrowid, extraction_version)
            )
    return int(cursor.lastrowid or 0)


def claim_next_task(database: Database) -> Task | None:
    """Take the next pending task, atomically.

    One UPDATE … RETURNING, never SELECT-then-UPDATE: with two statements two
    workers can read the same pending row and judge the same article twice,
    and every judgement is a paid model call.
    """
    with database.write() as connection:
        row = connection.execute(
            "UPDATE task SET state = ?, started_at = ?, attempts = attempts + 1"
            " WHERE id = ("
            "   SELECT id FROM task WHERE state = ? AND NOT EXISTS"
            "   (SELECT 1 FROM run WHERE run.id=task.run_id AND strategy='multi_agent')"
            "   ORDER BY priority, id LIMIT 1"
            " )"
            " RETURNING *",
            (str(TaskState.RUNNING), now(), str(TaskState.PENDING)),
        ).fetchone()
    return None if row is None else _task(row)


def finish_task(
    database: Database,
    task_id: int,
    *,
    state: TaskState = TaskState.DONE,
    error: str | None = None,
) -> None:
    with database.write() as connection:
        connection.execute(
            "UPDATE task SET state = ?, finished_at = ?, error = ? WHERE id = ?",
            (str(state), now(), error, task_id),
        )


def cancel_pending_tasks(database: Database, review_id: int) -> int:
    """Stop the rest of a batch. What already ran stays; returns how many stopped."""
    with database.write() as connection:
        connection.execute(
            "UPDATE task SET state = ?, finished_at = ? WHERE review_id = ? AND state = ?",
            (str(TaskState.CANCELLED), now(), review_id, str(TaskState.PENDING)),
        )
        cancelled: int = connection.execute("SELECT changes()").fetchone()[0]
    return cancelled


def requeue_stale_running_tasks(database: Database) -> int:
    """Put tasks left `running` by a crash back in the queue. Called at startup.

    The queue is durable but the worker is not: a task that was in flight when
    the process died would otherwise sit `running` forever.
    """
    with database.write() as connection:
        connection.execute(
            "UPDATE task SET state = ?, started_at = NULL WHERE state = ? AND NOT EXISTS"
            " (SELECT 1 FROM run WHERE run.id=task.run_id AND strategy='multi_agent')",
            (str(TaskState.PENDING), str(TaskState.RUNNING)),
        )
        requeued: int = connection.execute("SELECT changes()").fetchone()[0]
    return requeued


# ---------------------------------------------------------------- runs


def create_run(
    database: Database,
    *,
    kind: str,
    strategy: str,
    model: str,
    provider: str,
    prompt_version: str,
    prompt_sha256: str,
    label: str | None = None,
    extractor: str | None = None,
    extractor_version: str | None = None,
    corpus_version: str | None = None,
    split: str | None = None,
    parameters: Mapping[str, Any] | None = None,
    repetition: int = 0,
    git_sha: str | None = None,
    cost_cap_usd: float | None = None,
) -> int:
    """Open a run."""
    with database.write() as connection:
        cursor = connection.execute(
            "INSERT INTO run"
            " (kind, label, strategy, model, provider, prompt_version, prompt_sha256,"
            "  extractor, extractor_version, corpus_version, split, parameters,"
            "  repetition, git_sha, cost_cap_usd, state, started_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'running', ?)",
            (
                kind,
                label,
                strategy,
                model,
                provider,
                prompt_version,
                prompt_sha256,
                extractor,
                extractor_version,
                corpus_version,
                split,
                json.dumps(dict(parameters or {}), sort_keys=True),
                repetition,
                git_sha,
                cost_cap_usd,
                now(),
            ),
        )
    return int(cursor.lastrowid or 0)


def finish_run(database: Database, run_id: int, *, state: str = "done") -> None:
    """Close a run and fold the call ledger into its totals."""
    with database.write() as connection:
        finish_run_in_transaction(connection, run_id, state=state)


def finish_run_in_transaction(
    connection: sqlite3.Connection, run_id: int, *, state: str = "done"
) -> None:
    """Fold the existing ledger into totals without opening a nested transaction."""
    connection.execute(
        "UPDATE run SET"
        "  state = ?, finished_at = ?,"
        "  input_tokens  = (SELECT CASE WHEN count(*) > count(input_tokens) THEN NULL"
        "                     ELSE COALESCE(sum(input_tokens), 0) END"
        "                     FROM llm_call WHERE run_id = run.id),"
        "  output_tokens = (SELECT CASE WHEN count(*) > count(output_tokens) THEN NULL"
        "                     ELSE COALESCE(sum(output_tokens), 0) END"
        "                     FROM llm_call WHERE run_id = run.id),"
        "  cost_usd      = (SELECT CASE WHEN count(*) > count(cost_usd) THEN NULL"
        "                     ELSE COALESCE(sum(cost_usd), 0) END"
        "                     FROM llm_call WHERE run_id = run.id)"
        " WHERE id = ?",
        (state, now(), run_id),
    )


def reserve_cost(database: Database, run_id: int, amount_usd: float) -> bool:
    """Reserve budget before dispatching a call; False means the cap would break.

    The check and the reservation are one UPDATE. Checking first and
    reserving after lets N calls in flight each pass and blow the cap
    together.
    """
    with database.write() as connection:
        connection.execute(
            "UPDATE run SET reserved_cost_usd = reserved_cost_usd + ?"
            " WHERE id = ?"
            "   AND (cost_cap_usd IS NULL"
            "        OR COALESCE(cost_usd, 0) + reserved_cost_usd + ? <= cost_cap_usd)",
            (amount_usd, run_id, amount_usd),
        )
        reserved: int = connection.execute("SELECT changes()").fetchone()[0]
    return reserved == 1


def release_cost(database: Database, run_id: int, amount_usd: float) -> None:
    """Give back a reservation once the call has landed in the ledger."""
    with database.write() as connection:
        connection.execute(
            "UPDATE run SET reserved_cost_usd = max(0, reserved_cost_usd - ?) WHERE id = ?",
            (amount_usd, run_id),
        )


def record_call(
    database: Database,
    *,
    cache_key: str,
    cache_hit: bool,
    text_strategy: str,
    run_id: int | None = None,
    document_id: int | None = None,
    domains: frozenset[Domain] | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    cost_usd: float | None = None,
    avoided_cost_usd: float | None = None,
    cost_source: str | None = None,
    latency_ms: int | None = None,
    attempt: int = 1,
    error: str | None = None,
    original_chars: int | None = None,
    sent_chars: int | None = None,
    sent_ranges: Sequence[tuple[int, int]] | None = None,
    passage_ids: Sequence[int] | None = None,
) -> None:
    """Write one line of the call ledger. Nothing reads it back except sums."""
    with database.write() as connection:
        connection.execute(
            "INSERT INTO llm_call"
            " (run_id, document_id, domains, cache_key, cache_hit, input_tokens,"
            "  output_tokens, cost_usd, avoided_cost_usd, cost_source, latency_ms,"
            "  attempt, error, text_strategy, original_chars, sent_chars,"
            "  sent_ranges, passage_ids, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                run_id,
                document_id,
                _dump_domains(domains),
                cache_key,
                int(cache_hit),
                input_tokens,
                output_tokens,
                cost_usd,
                avoided_cost_usd,
                cost_source,
                latency_ms,
                attempt,
                error,
                text_strategy,
                original_chars,
                sent_chars,
                None if sent_ranges is None else json.dumps([list(r) for r in sent_ranges]),
                None if passage_ids is None else json.dumps(list(passage_ids)),
                now(),
            ),
        )


# ---------------------------------------------------------------- judgements


def insert_judgements(
    database: Database,
    run_id: int,
    document_id: int,
    judgements: Sequence[DomainJudgement],
    *,
    partial_text: bool = False,
    attempt: int = 1,
) -> None:
    """Store what the machine said about each domain, evidence kept separate.

    `judgement` and `evidence_located` are independent columns, because a
    judgement with no located quote is a legitimate result and not a missing
    one.
    """
    with database.write() as connection:
        connection.executemany(
            "INSERT INTO machine_judgement"
            " (run_id, document_id, domain, judgement, justification, quote,"
            "  evidence_located, similarity, match, start_char, end_char, page,"
            "  partial_text, attempt, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    run_id,
                    document_id,
                    str(j.domain),
                    str(j.judgement),
                    j.justification,
                    j.citation.quote,
                    int(j.citation.evidence_located),
                    j.citation.similarity,
                    str(j.citation.match),
                    j.citation.start_char if j.citation.evidence_located else None,
                    j.citation.end_char if j.citation.evidence_located else None,
                    j.citation.page,
                    int(partial_text),
                    attempt,
                    now(),
                )
                for j in judgements
            ],
        )


def find_judgements(
    database: Database, run_id: int, document_id: int
) -> dict[Domain, StoredJudgement]:
    """The seven rows the result screen reads, latest attempt per domain."""
    rows = database.query(
        "SELECT * FROM machine_judgement m"
        " WHERE run_id = ? AND document_id = ?"
        "   AND attempt = (SELECT max(attempt) FROM machine_judgement"
        "                   WHERE run_id = m.run_id AND document_id = m.document_id"
        "                     AND domain = m.domain)"
        " ORDER BY domain",
        (run_id, document_id),
    )
    stored = [_stored_judgement(row) for row in rows]
    return {s.judgement.domain: s for s in stored}


# ---------------------------------------------------------------- decisions


def save_human_decision(
    database: Database,
    review_id: int,
    article_id: int,
    domain: Domain,
    *,
    state: DecisionState,
    judgement: Judgement | None = None,
    justification: str | None = None,
    machine_judgement_id: int | None = None,
    ms_to_decision: int | None = None,
) -> None:
    """Write the reviewer's decision, or her draft.

    A draft creates the row, so the existence of a row does not mean the
    domain was reviewed — `state <> 'draft'` does. `decided_at`
    is only stamped when she actually decides.
    """
    decided_at = None if state is DecisionState.DRAFT else now()
    with database.write() as connection:
        connection.execute(
            "INSERT INTO human_decision"
            " (review_id, article_id, domain, machine_judgement_id, human_judgement,"
            "  human_justification, state, ms_to_decision, decided_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
            " ON CONFLICT (review_id, article_id, domain) DO UPDATE SET"
            "  machine_judgement_id = COALESCE(excluded.machine_judgement_id,"
            "                                  human_decision.machine_judgement_id),"
            "  human_judgement = excluded.human_judgement,"
            "  human_justification = excluded.human_justification,"
            "  state = excluded.state,"
            "  ms_to_decision = COALESCE(excluded.ms_to_decision,"
            "                            human_decision.ms_to_decision),"
            "  decided_at = COALESCE(excluded.decided_at, human_decision.decided_at)",
            (
                review_id,
                article_id,
                str(domain),
                machine_judgement_id,
                None if judgement is None else str(judgement),
                justification,
                str(state),
                ms_to_decision,
                decided_at,
            ),
        )


def find_human_decisions(
    database: Database, review_id: int, article_id: int
) -> dict[Domain, HumanDecision]:
    rows = database.query(
        "SELECT * FROM human_decision WHERE review_id = ? AND article_id = ? ORDER BY domain",
        (review_id, article_id),
    )
    decisions = [_human_decision(row) for row in rows]
    return {d.domain: d for d in decisions}


# ---------------------------------------------------------------- the screens


def count_by_state(database: Database, review_id: int) -> dict[ArticleState, int]:
    """Counts for the follow screen. Asked every 3 s, so it rides an index."""
    rows = database.query(
        "SELECT state, count(*) AS n FROM review_article WHERE review_id = ? GROUP BY state",
        (review_id,),
    )
    counts = dict.fromkeys(ArticleState, 0)
    for row in rows:
        counts[ArticleState(row["state"])] = row["n"]
    return counts


def list_articles(
    database: Database, review_id: int, states: Sequence[ArticleState] | None = None
) -> list[ArticleSummary]:
    """One group of the follow screen, with how many domains she has settled."""
    wanted = list(states) if states is not None else list(ArticleState)
    placeholders = ", ".join("?" for _ in wanted)
    rows = database.query(
        "SELECT ra.article_id, ra.state, ra.document_id, ra.error_code,"
        "       a.original_name,"
        "       (SELECT count(*) FROM human_decision hd"
        "         WHERE hd.review_id = ra.review_id"
        "           AND hd.article_id = ra.article_id"
        "           AND hd.state <> ?) AS decided_domains"
        "  FROM review_article ra"
        "  JOIN article a ON a.id = ra.article_id"
        " WHERE ra.review_id = ?"
        f"   AND ra.state IN ({placeholders})"
        " ORDER BY a.original_name, ra.article_id",
        [str(DecisionState.DRAFT), review_id, *[str(s) for s in wanted]],
    )
    return [_article_summary(row) for row in rows]


# ---------------------------------------------------------------- metrics


def write_metrics(
    database: Database,
    run_id: int,
    *,
    kappa: float | None,
    agreement: float | None,
    n: int,
    exact_quotes: float | None = None,
    approximate_quotes: float | None = None,
    per_domain: Mapping[Domain, tuple[float | None, float | None, int]] | None = None,
) -> None:
    """Store the evaluation of one run: global first, then per domain."""
    measured_at = now()
    with database.write() as connection:
        connection.execute(
            "INSERT INTO run_metric"
            " (run_id, kappa, agreement, exact_quotes, approximate_quotes, n, measured_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)"
            " ON CONFLICT (run_id) DO UPDATE SET"
            "  kappa = excluded.kappa, agreement = excluded.agreement,"
            "  exact_quotes = excluded.exact_quotes,"
            "  approximate_quotes = excluded.approximate_quotes,"
            "  n = excluded.n, measured_at = excluded.measured_at",
            (run_id, kappa, agreement, exact_quotes, approximate_quotes, n, measured_at),
        )
        connection.executemany(
            "INSERT INTO domain_metric (domain, run_id, kappa, agreement, n, measured_at)"
            " VALUES (?, ?, ?, ?, ?, ?)"
            " ON CONFLICT (domain, run_id) DO UPDATE SET"
            "  kappa = excluded.kappa, agreement = excluded.agreement,"
            "  n = excluded.n, measured_at = excluded.measured_at",
            [
                (str(domain), run_id, domain_kappa, domain_agreement, domain_n, measured_at)
                for domain, (domain_kappa, domain_agreement, domain_n) in (per_domain or {}).items()
            ],
        )


def find_domain_agreement(database: Database, run_id: int) -> dict[Domain, float]:
    """How often this run matched humans."""
    rows = database.query(
        "SELECT domain, agreement FROM domain_metric WHERE run_id = ? AND agreement IS NOT NULL",
        (run_id,),
    )
    return {Domain(row["domain"]): row["agreement"] for row in rows}


# ---------------------------------------------------------------- row mapping


def _review(row: sqlite3.Row) -> Review:
    return Review(
        id=row["id"],
        token=row["token"],
        title=row["title"],
        created_at=row["created_at"],
        outcome=row["outcome"],
    )


def _article(row: sqlite3.Row) -> Article:
    return Article(
        id=row["id"],
        file_sha256=row["file_sha256"],
        original_name=row["original_name"],
        size_bytes=row["size_bytes"],
        page_count=row["page_count"],
        doi=row["doi"],
        study_id=row["study_id"],
    )


def _document(row: sqlite3.Row) -> Document:
    return Document(
        id=row["id"],
        article_id=row["article_id"],
        extractor=row["extractor"],
        extractor_version=row["extractor_version"],
        text=row["text"],
        text_sha256=row["text_sha256"],
        char_count=row["char_count"],
        page_offsets=json.loads(row["page_offsets"]),
        warnings=row["warnings"],
    )


def _passage(row: sqlite3.Row) -> Passage:
    return Passage(
        ordinal=row["ordinal"],
        start_char=row["start_char"],
        end_char=row["end_char"],
        page=row["page"],
        text=row["text"],
    )


def _task(row: sqlite3.Row) -> Task:
    return Task(
        id=row["id"],
        kind=TaskKind(row["kind"]),
        review_id=row["review_id"],
        article_id=row["article_id"],
        run_id=row["run_id"],
        domains=_load_domains(row["domains"]),
        attempts=row["attempts"],
    )


def _stored_judgement(row: sqlite3.Row) -> StoredJudgement:
    citation = Citation(
        quote=row["quote"] or "",
        start_char=row["start_char"],
        end_char=row["end_char"],
        page=row["page"],
        match=Match(row["match"]) if row["match"] else Match.ABSENT,
        similarity=row["similarity"] if row["similarity"] is not None else 0.0,
    )
    return StoredJudgement(
        id=row["id"],
        judgement=DomainJudgement(
            domain=Domain(row["domain"]),
            judgement=Judgement(row["judgement"]),
            justification=row["justification"],
            citation=citation,
        ),
        partial_text=bool(row["partial_text"]),
    )


def _human_decision(row: sqlite3.Row) -> HumanDecision:
    return HumanDecision(
        domain=Domain(row["domain"]),
        judgement=Judgement(row["human_judgement"]) if row["human_judgement"] else None,
        justification=row["human_justification"],
        state=DecisionState(row["state"]),
        ms_to_decision=row["ms_to_decision"],
        decided_at=row["decided_at"],
    )


def _article_summary(row: sqlite3.Row) -> ArticleSummary:
    return ArticleSummary(
        article_id=row["article_id"],
        original_name=row["original_name"],
        state=ArticleState(row["state"]),
        document_id=row["document_id"],
        error_code=row["error_code"],
        decided_domains=row["decided_domains"],
    )


def _dump_domains(domains: frozenset[Domain] | None) -> str | None:
    return None if domains is None else json.dumps(sorted(str(d) for d in domains))


def _load_domains(raw: str | None) -> frozenset[Domain] | None:
    return None if raw is None else frozenset(Domain(value) for value in json.loads(raw))
