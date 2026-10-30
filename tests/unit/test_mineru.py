"""Adapter, durable publication, retry, authorization and subprocess failure contracts."""

from __future__ import annotations

import asyncio
import json
import shutil
import sys
import zipfile
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient

from rob import data, upload
from rob.extraction.artifacts import ADAPTER_VERSION, EXTRACTOR, read_artifacts, save_json, unpack
from rob.extraction.mineru import MineruConfig, MineruRunner
from rob.extraction.pages import page_of
from rob.extraction.worker import acquire_worker_lock, process_one, retry
from rob.storage import PdfStore
from rob.web.app import Settings, create_app

TABLE = "| Group | Baseline (kg) | Week 6 (kg) |\n|---|---|---|\n| Drug | 62 | 60 |"


def make_pdf() -> bytes:
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((72, 72), "Trial")
        pdf.new_page()
        return bytes(pdf.tobytes())


@pytest.fixture
def package(tmp_path):
    root = tmp_path / "native"
    root.mkdir()
    pages = [
        {
            "page_idx": 0,
            "blocks": [
                {
                    "type": "text",
                    "content": "Randomized trial <script>alert(1)</script>",
                    "bbox": [0.1, 0.1, 0.8, 0.2],
                },
                {
                    "type": "table",
                    "content": TABLE,
                    "bbox": None,
                    "captions": [{"content": "Weight at week 6", "bbox": [0.1, 0.4, 0.8, 0.5]}],
                    "footnotes": [{"content": "kg; intention to treat"}],
                },
                {"type": "image", "content": "", "image_source": "images/figure.png"},
            ],
        },
        {"page_idx": 1, "blocks": []},
    ]
    save_json(
        root / "middle_json.json",
        {
            "schema": "docvortex.middle",
            "schema_version": "2.0",
            "is_full_document": True,
            "metadata": {"producer": {"name": "mineru", "version": "4.0.10"}},
            "extensions": {"mineru": {"tier": "standard", "parse_mode": "ocr"}},
            "pages": pages,
        },
    )
    save_json(root / "structured_content.json", {"pages": pages})
    (root / "markdown.md").write_text("Native Markdown is kept separately")
    (root / "images").mkdir()
    (root / "images/figure.png").write_bytes(b"preserved-image-bytes")
    archive = tmp_path / "native.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for p in root.rglob("*"):
            if p.is_file():
                z.write(p, p.relative_to(root))
    return archive


class RecordedRunner:
    def __init__(self, archive):
        self.archive = archive
        self.calls = 0

    async def run(self, pdf, directory):
        self.calls += 1
        directory.mkdir(parents=True)
        shutil.copyfile(self.archive, directory / "result.zip")
        save_json(directory / "execution.json", {"mode": "synthetic_recorded"})
        return directory / "result.zip"


def setup_job(tmp_path):
    db = data.open_database(tmp_path / "app.sqlite3")
    store = PdfStore(tmp_path / "pdfs")
    review = data.create_review(db)
    outcome = upload.receive(
        db,
        store,
        review.id,
        [("trial.pdf", make_pdf())],
        extractor=EXTRACTOR,
        extractor_version=ADAPTER_VERSION,
    )
    return db, store, review, outcome.accepted[0].article_id


def test_native_content_and_unknown_coordinates(package, tmp_path):
    unpack(package, tmp_path / "unpacked")
    result = read_artifacts(tmp_path / "unpacked", 2, [7, 9])
    assert TABLE in result.text
    assert "Weight at week 6" in result.text
    assert "kg; intention to treat" in result.text
    assert result.blocks[1]["bbox"] is None
    assert result.blocks[1]["native_id"] is None
    assert result.blocks[1]["source_page"] == 7
    assert result.blocks[2]["start_char"] is None
    assert page_of(result.page_offsets, result.text.index("Drug")) == 1
    assert result.text[result.page_offsets[1] :] == ""
    with pytest.raises(ValueError, match="pages"):
        read_artifacts(tmp_path / "unpacked", 3)


@pytest.mark.parametrize("name", ["../escaped", "/absolute", "sub/../../escaped", "x\\y"])
def test_zip_paths_are_rejected(tmp_path, name):
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr(name, "bad")
    with pytest.raises(ValueError, match="Unsafe"):
        unpack(archive, tmp_path / "files")
    assert not (tmp_path / "files").exists()


async def test_publication_fts_offsets_and_cross_review_reuse(tmp_path, package):
    db, store, review, article_id = setup_job(tmp_path)
    runner = RecordedRunner(package)
    try:
        # Unbound legacy extraction and judgement tasks must never be picked up.
        data.enqueue(db, data.TaskKind.EXTRACT)
        data.enqueue(db, data.TaskKind.JUDGE)
        assert await process_one(db, store, tmp_path / "extractions", runner)
        doc = data.find_document_by_extractor(db, article_id, EXTRACTOR, ADAPTER_VERSION)
        assert doc and TABLE in doc.text
        assert db.scalar("SELECT count(*) FROM passage_fts WHERE passage_fts MATCH 'Drug'") == 1
        for passage in data.find_passages(db, doc.id):
            assert doc.text[passage.start_char : passage.end_char] == passage.text
        other = data.create_review(db)
        content = store.read(db.scalar("SELECT file_sha256 FROM article WHERE id=?", (article_id,)))
        upload.receive(
            db,
            store,
            other.id,
            [("again.pdf", content)],
            extractor=EXTRACTOR,
            extractor_version=ADAPTER_VERSION,
        )
        assert not await process_one(db, store, tmp_path / "extractions", runner)
        assert runner.calls == 1
        assert db.scalar("SELECT count(*) FROM document") == 1
        assert db.scalar("SELECT count(*) FROM task WHERE state='pending'") == 2
        assert not retry(db, review.id, article_id)
    finally:
        db.close()


@pytest.mark.parametrize("error", [RuntimeError("exit code 1"), TimeoutError("deadline")])
async def test_failures_retry_without_duplicate_documents(tmp_path, package, error):
    db, store, review, article_id = setup_job(tmp_path)

    class Failing:
        async def run(self, pdf, directory):
            raise error

    try:
        assert await process_one(db, store, tmp_path / "extractions", Failing())
        assert db.scalar("SELECT state FROM review_article") == "failed"
        assert db.scalar("SELECT count(*) FROM document") == 0
        assert retry(db, review.id, article_id)
        assert not retry(db, review.id, article_id)
        assert await process_one(db, store, tmp_path / "extractions", RecordedRunner(package))
        assert db.scalar("SELECT count(*) FROM document") == 1
        assert db.scalar("SELECT attempts FROM task") == 2
    finally:
        db.close()


async def test_cancel_requeues_task(tmp_path):
    db, store, _, _ = setup_job(tmp_path)

    class Interrupted:
        async def run(self, pdf, directory):
            raise asyncio.CancelledError

    try:
        with pytest.raises(asyncio.CancelledError):
            await process_one(db, store, tmp_path / "extractions", Interrupted())
        assert db.scalar("SELECT state FROM task") == "pending"
        assert db.scalar("SELECT state FROM review_article") == "queued"
    finally:
        db.close()


def test_only_one_worker_per_store(tmp_path):
    lock = acquire_worker_lock(tmp_path)
    try:
        with pytest.raises(RuntimeError, match="processo"):
            acquire_worker_lock(tmp_path)
    finally:
        lock.close()


async def test_web_pdf_access_without_extracted_text(tmp_path, package):
    db, store, review, article_id = setup_job(tmp_path)
    await process_one(db, store, tmp_path / "extractions", RecordedRunner(package))
    other = data.create_review(db)
    db.close()
    with TestClient(create_app(Settings(data_dir=tmp_path, extraction_enabled=False))) as client:
        url = f"/r/{review.token}/articles/{article_id}"
        assert client.get(url).status_code == 200
        assert "Sua decisão" in client.get(url).text
        page = client.get(f"/r/{review.token}/")
        assert "Ver PDF original" in page.text
        assert url + "/pdf" in page.text
        assert "Conferir texto" not in page.text
        assert "&lt;script&gt;" not in page.text
        assert client.get(url + "/pdf").content.startswith(b"%PDF")
        assert "/artifacts/" not in page.text
        assert client.get(url + "/artifacts/result.zip").status_code == 404
        assert client.get(url + "/artifacts/provenance.json").status_code == 404
        assert client.get(f"/r/{other.token}/articles/{article_id}/pdf").status_code == 404
        assert client.get("/r/invalid/articles/1/artifacts/result.zip").status_code == 404


async def test_runner_deadline_logs_and_stops_process(tmp_path, monkeypatch):
    # Fake readiness avoids a socket permission requirement in CI. The parser is a real subprocess.
    import rob.extraction.mineru as module

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    python = bin_dir / "python"
    python.write_text('#!/bin/sh\nprintf "{}"\n')
    python.chmod(0o755)
    executable = bin_dir / "mineru-kit"
    executable.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(30)\n")
    executable.chmod(0o755)

    class Probe:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def bind(self, address):
            pass

        def getsockname(self):
            return ("127.0.0.1", 12345)

    # Patch only the runner's socket namespace, not asyncio's socket module.
    from types import SimpleNamespace

    monkeypatch.setattr(module, "socket", SimpleNamespace(socket=Probe))
    monkeypatch.setattr(module, "local_get", lambda *args: b"{}")
    monkeypatch.setattr(MineruConfig, "verify_models", lambda self: {"revisions": {}})
    runner = MineruRunner(MineruConfig(executable, tmp_path, tmp_path / "home", timeout=2))
    pdf = tmp_path / "input.pdf"
    pdf.write_bytes(make_pdf())
    with pytest.raises(TimeoutError):
        await runner.run(pdf, tmp_path / "attempt")
    record = json.loads((tmp_path / "attempt/execution.json").read_text())
    assert record["status"] == "timeout"
    assert record["elapsed_seconds"] < 10
    assert (tmp_path / "attempt/commands.json").exists()


def test_generic_validation_with_explicit_recorded_input(tmp_path, package, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from rob.extraction.artifacts import sha256
    from scripts.check_mineru_content import check
    from scripts.validate_mineru import load_inputs, main

    pdf = tmp_path / "arbitrary-name.pdf"
    pdf.write_bytes(make_pdf())
    manifest = tmp_path / "inputs-request.json"
    entry = {
        "pdf": pdf.name,
        "archive": str(package),
        "input_sha256": sha256(pdf),
        "archive_sha256": sha256(package),
    }
    save_json(manifest, [entry])
    output = tmp_path / "validation"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "validate_mineru",
            "--inputs",
            str(manifest),
            "--output",
            str(output),
            "--runtime",
            str(tmp_path / "unused-runtime"),
            "--recorded",
        ],
    )
    main()
    assert all(item["passed"] for item in check(output))
    entry["input_sha256"] = "invalid"
    save_json(manifest, [entry])
    with pytest.raises(ValueError, match="hash"):
        load_inputs(manifest, recorded=True)


def test_generic_validation_accepts_pdf_without_tables(tmp_path, package, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from rob.extraction.artifacts import sha256
    from scripts.validate_mineru import main

    native = tmp_path / "native/structured_content.json"
    document = json.loads(native.read_text())
    document["pages"][0]["blocks"] = []
    save_json(native, document)
    with zipfile.ZipFile(package, "w") as archive:
        for path in (tmp_path / "native").rglob("*"):
            if path.is_file():
                archive.write(path, path.relative_to(tmp_path / "native"))
    pdf = tmp_path / "empty.pdf"
    pdf.write_bytes(make_pdf())
    manifest = tmp_path / "request.json"
    save_json(
        manifest,
        [
            {
                "pdf": str(pdf),
                "archive": str(package),
                "input_sha256": sha256(pdf),
                "archive_sha256": sha256(package),
            }
        ],
    )
    output = tmp_path / "empty-validation"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "validate_mineru",
            "--inputs",
            str(manifest),
            "--output",
            str(output),
            "--runtime",
            str(tmp_path / "unused-runtime"),
            "--recorded",
        ],
    )
    main()
    assert json.loads((output / "validation.json").read_text())[0]["tables"] == 0
