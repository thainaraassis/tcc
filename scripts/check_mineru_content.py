"""Check native content and page provenance in any local integration run."""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

from rob.extraction.artifacts import save_json
from rob.extraction.pages import page_span


def check(root: Path) -> list[dict[str, object]]:
    selected = json.loads((root / "inputs.json").read_text())
    connection = sqlite3.connect(root / "app.sqlite3")
    connection.row_factory = sqlite3.Row
    checks = []
    try:
        for item in selected:
            row = connection.execute(
                "SELECT d.*,e.directory FROM document d JOIN article a "
                "ON a.id=d.article_id JOIN extraction_artifact e ON e.document_id=d.id "
                "WHERE a.file_sha256=?",
                (item["input_sha256"],),
            ).fetchone()
            if row is None:
                raise ValueError("Extração não encontrada para a entrada informada.")
            directory = Path(row["directory"])
            native = json.loads(
                next((directory / "files").rglob("structured_content.json")).read_text()
            )
            provenance = json.loads((directory / "provenance.json").read_text())
            offsets = json.loads(row["page_offsets"])
            preserved = len(native["pages"]) == len(offsets) == item["pages"]
            for page in native["pages"]:
                start, end = page_span(offsets, page["page_idx"] + 1, len(row["text"]))
                for block in page["blocks"]:
                    parts = [block.get("content", "")]
                    for field in ("captions", "footnotes"):
                        parts.extend(
                            x.get("content", "") if isinstance(x, dict) else x
                            for x in block.get(field, []) or []
                        )
                    preserved = preserved and all(part in row["text"][start:end] for part in parts)
            for block in provenance["blocks"]:
                if block["start_char"] is not None:
                    start, end = page_span(offsets, block["page"], len(row["text"]))
                    preserved = (
                        preserved and start <= block["start_char"] < block["end_char"] <= end
                    )
            checks.append(
                {
                    "input_sha256": item["input_sha256"],
                    "passed": preserved,
                    "scope": "Conteúdo nativo, legendas e notas na página correspondente; "
                    "posições dos blocos dentro dos limites da página.",
                }
            )
    finally:
        connection.close()
    save_json(root / "content-checks.json", checks)
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir", type=Path)
    args = parser.parse_args()
    results = check(args.data_dir)
    print(json.dumps(results, indent=2))
    if not all(row["passed"] for row in results):
        raise SystemExit(1)
