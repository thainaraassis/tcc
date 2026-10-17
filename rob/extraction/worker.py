"""Single-slot durable queue consumer; publication is atomic in SQLite."""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import logging
import sqlite3
import uuid
from pathlib import Path
from typing import Protocol, TextIO

from rob import data
from rob.extraction.artifacts import (
    ADAPTER_VERSION,
    EXTRACTOR,
    read_artifacts,
    save_json,
    sha256,
    unpack,
)
from rob.storage import PdfStore

logger = logging.getLogger(__name__)


class Runner(Protocol):
    async def run(self, pdf: Path, directory: Path) -> Path: ...


def claim(database: data.Database) -> data.Task | None:
    with database.write() as connection:
        row = connection.execute(
            "UPDATE task SET state='running', started_at=?, attempts=attempts+1 "
            "WHERE id=(SELECT t.id FROM task t JOIN extraction_job j ON j.task_id=t.id "
            "WHERE t.state='pending' AND j.extractor_version=? ORDER BY t.priority,t.id LIMIT 1) "
            "RETURNING *",
            (data.now(), ADAPTER_VERSION),
        ).fetchone()
    if row is None:
        return None
    return data.Task(
        row["id"],
        data.TaskKind.EXTRACT,
        row["review_id"],
        row["article_id"],
        None,
        None,
        row["attempts"],
    )


def retry(database: data.Database, review_id: int, article_id: int) -> bool:
    with database.write() as connection:
        cursor = connection.execute(
            "UPDATE task SET state='pending', error=NULL, finished_at=NULL "
            "WHERE review_id=? AND article_id=? AND state='failed' AND id IN "
            "(SELECT task_id FROM extraction_job WHERE extractor_version=?)",
            (review_id, article_id, ADAPTER_VERSION),
        )
        if cursor.rowcount:
            connection.execute(
                "UPDATE review_article SET state='queued',error_code=NULL,"
                "error_detail=NULL WHERE review_id=? AND article_id=?",
                (review_id, article_id),
            )
        return cursor.rowcount > 0


def publish(database: data.Database, task: data.Task, directory: Path, page_count: int) -> int:
    result = read_artifacts(directory / "files", page_count)
    save_json(
        directory / "provenance.json",
        {
            "adapter": ADAPTER_VERSION,
            "input_page_to_source_page": result.page_map,
            "page_mapping_kind": "identity_uploaded_pdf",
            "blocks": result.blocks,
            "page_offsets": result.page_offsets,
            "text_sha256": hashlib.sha256(result.text.encode()).hexdigest(),
            "warnings": [
                "A extração pode conter erros; confira as evidências no PDF.",
                "Coordenadas referem-se ao bloco, não a cada palavra ou célula.",
            ],
        },
    )
    (directory / "text.txt").write_text(result.text)
    save_json(
        directory / "manifest.json",
        {
            "files": {
                str(p.relative_to(directory)): {"sha256": sha256(p), "bytes": p.stat().st_size}
                for p in sorted(directory.rglob("*"))
                if p.is_file()
            }
        },
    )
    with database.write() as connection:
        cursor = connection.execute(
            "INSERT INTO document (article_id,extractor,extractor_version,text,text_sha256,"
            "char_count,page_offsets,warnings,created_at) VALUES (?,?,?,?,?,?,?,?,?)",
            (
                task.article_id,
                EXTRACTOR,
                ADAPTER_VERSION,
                result.text,
                hashlib.sha256(result.text.encode()).hexdigest(),
                len(result.text),
                json.dumps(result.page_offsets),
                "Confira as evidências no PDF original.",
                data.now(),
            ),
        )
        document_id = int(cursor.lastrowid or 0)
        connection.execute(
            "INSERT INTO extraction_artifact VALUES (?,?,?)",
            (document_id, str(directory.resolve()), sha256(directory / "manifest.json")),
        )
        # One complete block per passage preserves tables and avoids arbitrary text cuts.
        for ordinal, block in enumerate(result.blocks):
            start, end = block["start_char"], block["end_char"]
            if start is not None:
                connection.execute(
                    "INSERT INTO passage "
                    "(document_id,ordinal,start_char,end_char,page,text) VALUES (?,?,?,?,?,?)",
                    (document_id, ordinal, start, end, block["page"], result.text[start:end]),
                )
        complete(connection, task, document_id)
    return document_id


def complete(connection: sqlite3.Connection, task: data.Task, document_id: int) -> None:
    # 'partial' makes no claim that the seven RoB judgements have been produced.
    connection.execute(
        "UPDATE review_article SET state='partial',document_id=?,"
        "error_code=NULL,error_detail=NULL WHERE review_id=? AND article_id=?",
        (document_id, task.review_id, task.article_id),
    )
    connection.execute(
        "UPDATE task SET state='done',finished_at=?,error=NULL WHERE id=?", (data.now(), task.id)
    )


async def process_one(database: data.Database, store: PdfStore, root: Path, runner: Runner) -> bool:
    task = claim(database)
    if task is None:
        return False
    assert task.article_id is not None and task.review_id is not None
    directory = root / f"task-{task.id}" / f"attempt-{task.attempts}-{uuid.uuid4().hex[:8]}"
    try:
        existing = data.find_document_by_extractor(
            database, task.article_id, EXTRACTOR, ADAPTER_VERSION
        )
        if existing is not None:
            with database.write() as connection:
                complete(connection, task, existing.id)
            return True
        article = database.query_one("SELECT * FROM article WHERE id=?", (task.article_id,))
        assert article is not None
        pdf = store.path_for(article["file_sha256"])
        if sha256(pdf) != article["file_sha256"]:
            raise ValueError("Stored PDF checksum mismatch")
        data.set_article_state(
            database, task.review_id, task.article_id, data.ArticleState.EXTRACTING
        )
        archive = await runner.run(pdf, directory)
        unpack(archive, directory / "files")
        publish(database, task, directory, article["page_count"])
        logger.info("Extraction completed task=%s artifacts=%s", task.id, directory)
    except asyncio.CancelledError:
        with database.write() as connection:
            connection.execute(
                "UPDATE task SET state='pending',started_at=NULL WHERE id=?", (task.id,)
            )
            connection.execute(
                "UPDATE review_article SET state='queued' WHERE review_id=? AND article_id=?",
                (task.review_id, task.article_id),
            )
        raise
    except Exception as exc:
        logger.exception("Extraction failed task=%s artifacts=%s", task.id, directory)
        directory.mkdir(parents=True, exist_ok=True)
        save_json(directory / "failure.json", {"error": repr(exc), "at": data.now()})
        code = "extraction_timeout" if isinstance(exc, TimeoutError) else "extraction_failed"
        with database.write() as connection:
            connection.execute(
                "UPDATE task SET state='failed',finished_at=?,error=? WHERE id=?",
                (data.now(), repr(exc), task.id),
            )
            connection.execute(
                "UPDATE review_article SET state='failed',error_code=?,error_detail=? "
                "WHERE review_id=? AND article_id=?",
                (code, repr(exc), task.review_id, task.article_id),
            )
    return True


async def consume(database: data.Database, store: PdfStore, root: Path, runner: Runner) -> None:
    while True:
        if not await process_one(database, store, root, runner):
            await asyncio.sleep(0.5)


def acquire_worker_lock(root: Path) -> TextIO:
    root.mkdir(parents=True, exist_ok=True)
    handle = (root / "worker.lock").open("a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise RuntimeError("Já existe um processo de extração neste diretório.") from None
    return handle
