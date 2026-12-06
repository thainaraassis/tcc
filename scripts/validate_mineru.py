"""Exercise upload -> worker -> artifacts -> PDF through the actual ASGI app.

Inputs are explicitly supplied in a JSON manifest; no external corpus is assumed.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import time
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from rob.extraction.artifacts import save_json, sha256
from rob.extraction.mineru import MineruRunner
from rob.extraction.pages import check_offsets, page_of
from rob.storage import inspect
from rob.web.app import Settings, create_app


def load_inputs(manifest: Path, *, recorded: bool) -> tuple[list[dict], dict[str, Path]]:
    """Bind each recorded package to an explicit PDF hash before replay."""
    entries = json.loads(manifest.read_text())
    if not isinstance(entries, list) or not entries:
        raise ValueError("Informe pelo menos um PDF no manifesto de entradas.")
    selected = []
    archives = {}
    for entry in entries:
        pdf = (manifest.resolve().parent / entry["pdf"]).resolve()
        content = pdf.read_bytes()
        digest = sha256(pdf)
        if digest in {item["input_sha256"] for item in selected}:
            raise ValueError("O manifesto contém PDFs duplicados.")
        if recorded:
            if entry.get("input_sha256") != digest:
                raise ValueError("O hash da entrada gravada não corresponde ao PDF.")
            archive = (manifest.resolve().parent / entry["archive"]).resolve()
            if entry.get("archive_sha256") != sha256(archive):
                raise ValueError("O hash do pacote gravado não corresponde ao arquivo.")
            archives[digest] = archive
        selected.append(
            {
                "id": digest,
                "filename": pdf.name,
                "input": str(pdf),
                "input_sha256": digest,
                "pages": inspect(content),
            }
        )
    return selected, archives


def new_review(client: TestClient) -> str:
    created = client.post("/api/reviews", json={"name": "Validação da leitura"})
    return f"/api/reviews/{created.json()['id']}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--recorded", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    runtime = args.runtime.resolve()
    os.environ.update(
        ROB_EXTRACTION="mineru",
        ROB_DATA_DIR=str(args.output.resolve()),
        ROB_MINERU_EXECUTABLE=str(runtime / ".venv/bin/mineru-kit"),
        ROB_MINERU_MODELS=str(runtime / "models"),
        ROB_MINERU_HOME=str(runtime / "home"),
    )
    selected, archives = load_inputs(args.inputs, recorded=args.recorded)
    save_json(args.output / "inputs.json", selected)

    async def replay(self: MineruRunner, pdf: Path, directory: Path) -> Path:
        directory.mkdir(parents=True)
        archive = archives[sha256(pdf)]
        shutil.copyfile(archive, directory / "result.zip")
        save_json(
            directory / "execution.json",
            {
                "mode": "recorded_output",
                "archive_sha256": sha256(archive),
                "input_sha256": sha256(pdf),
            },
        )
        return directory / "result.zip"

    results = []
    patcher = patch.object(MineruRunner, "run", replay) if args.recorded else None
    if patcher:
        patcher.start()
    try:
        # Without a key nothing is analysed: this validates the reading only.
        settings = replace(Settings.from_environment(), openrouter_api_key="")
        with TestClient(create_app(settings)) as client:
            url = new_review(client)
            connection = sqlite3.connect(args.output / "app.sqlite3")
            connection.row_factory = sqlite3.Row
            for item in selected:
                began = time.monotonic()
                pdf = Path(item["input"]).read_bytes()
                response = client.post(
                    url + "/files", files={"files": (item["filename"], pdf, "application/pdf")}
                )
                assert response.status_code == 200
                while True:
                    row = connection.execute(
                        "SELECT ra.*,a.file_sha256 FROM review_article ra "
                        "JOIN article a ON a.id=ra.article_id WHERE a.file_sha256=?",
                        (item["input_sha256"],),
                    ).fetchone()
                    assert row is not None
                    if row["state"] in ("failed", "partial"):
                        break
                    if time.monotonic() - began > 3700:
                        raise TimeoutError("Validation deadline")
                    time.sleep(1)
                result = {
                    "id": item["id"],
                    "state": row["state"],
                    "error": row["error_detail"],
                    "elapsed_seconds": time.monotonic() - began,
                    "mode": "recorded" if args.recorded else "real_mineru",
                }
                results.append(result)
                save_json(args.output / "validation.json", results)
                assert row["state"] == "partial", dict(row)
                article_url = url + f"/articles/{row['article_id']}"
                assert client.get(article_url).status_code == 200
                assert len(client.get(article_url).json()["domains"]) == 7
                assert client.get(article_url + "/pdf").content == pdf
                artifact = connection.execute(
                    "SELECT directory FROM extraction_artifact WHERE document_id=?",
                    (row["document_id"],),
                ).fetchone()
                artifact_dir = Path(artifact["directory"])
                assert (artifact_dir / "result.zip").is_file()
                provenance = json.loads((artifact_dir / "provenance.json").read_text())
                document = connection.execute(
                    "SELECT * FROM document WHERE id=?", (row["document_id"],)
                ).fetchone()
                offsets = json.loads(document["page_offsets"])
                check_offsets(document["text"], offsets)
                assert len(offsets) == item["pages"]
                for block in provenance["blocks"]:
                    if block["start_char"] is not None:
                        assert page_of(offsets, block["start_char"]) == block["page"]
                tables = [b for b in provenance["blocks"] if b["type"] == "table"]
                artifact_dir = Path(
                    connection.execute(
                        "SELECT directory FROM extraction_artifact WHERE document_id=?",
                        (row["document_id"],),
                    ).fetchone()[0]
                )
                native = json.loads(
                    next((artifact_dir / "files").rglob("structured_content.json")).read_text()
                )
                for page in native["pages"]:
                    for block in page["blocks"]:
                        if block.get("content"):
                            assert block["content"] in document["text"]
                assert connection.execute(
                    "SELECT count(*) FROM passage WHERE document_id=?", (row["document_id"],)
                ).fetchone()[0] == sum(b["start_char"] is not None for b in provenance["blocks"])
                # Re-upload and a second review reuse the same document and artifacts.
                assert (
                    client.post(
                        url + "/files", files={"files": ("again.pdf", pdf, "application/pdf")}
                    ).status_code
                    == 200
                )
                other = new_review(client)
                assert client.get(other + f"/articles/{row['article_id']}/pdf").status_code == 404
                assert (
                    client.post(
                        other + "/files", files={"files": ("again.pdf", pdf, "application/pdf")}
                    ).status_code
                    == 200
                )
                assert (
                    connection.execute(
                        "SELECT count(*) FROM document WHERE article_id=?", (row["article_id"],)
                    ).fetchone()[0]
                    == 1
                )
                result.update(
                    pages=len(offsets),
                    chars=len(document["text"]),
                    tables=len(tables),
                    blocks=len(provenance["blocks"]),
                    checks="passed",
                )
                save_json(args.output / "validation.json", results)
                print(json.dumps(result), flush=True)
            connection.close()
    finally:
        if patcher:
            patcher.stop()


if __name__ == "__main__":
    main()
