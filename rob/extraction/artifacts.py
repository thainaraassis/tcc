"""Read native DocVortex 2.0 packages without discarding their provenance."""

from __future__ import annotations

import hashlib
import json
import stat
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from rob.extraction.pages import check_offsets, join_pages

EXTRACTOR = "mineru"
ADAPTER_VERSION = "4.0.10-adapter1"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


@dataclass
class Extraction:
    text: str
    page_offsets: list[int]
    blocks: list[dict[str, Any]]
    page_map: list[int]


def unpack(archive: Path, destination: Path) -> None:
    """Reject traversal, links, duplicate paths and oversized archives before writing."""
    with zipfile.ZipFile(archive) as package:
        seen: set[str] = set()
        total = 0
        for item in package.infolist():
            path = PurePosixPath(item.filename)
            if (
                path.is_absolute()
                or ".." in path.parts
                or "\\" in item.filename
                or stat.S_ISLNK(item.external_attr >> 16)
                or str(path) in seen
            ):
                raise ValueError("Unsafe ZIP member")
            seen.add(str(path))
            total += item.file_size
        if total > 2 * 1024**3 or len(seen) > 20000:
            raise ValueError("ZIP exceeds extraction limits")
        destination.mkdir(parents=True, exist_ok=False)
        package.extractall(destination)


def read_artifacts(
    directory: Path, page_count: int, page_map: list[int] | None = None
) -> Extraction:
    """Keep table HTML intact: flattening its cells would lose header/value associations.

    The structured block ordinal is an adapter locator, not an invented native ID.
    Character offsets address the uploaded PDF; source page mapping is separate.
    """

    def unique(name: str) -> Path:
        paths = list(directory.rglob(name))
        if len(paths) != 1:
            raise ValueError(f"Expected one {name}, found {len(paths)}")
        return paths[0]

    middle = json.loads(unique("middle_json.json").read_text())
    structured_path = unique("structured_content.json")
    structured = json.loads(structured_path.read_text())
    unique("markdown.md")
    if (
        middle.get("schema") != "docvortex.middle"
        or middle.get("schema_version") != "2.0"
        or middle.get("is_full_document") is not True
    ):
        raise ValueError("Unsupported or partial native schema")
    producer = middle.get("metadata", {}).get("producer", {})
    effective = middle.get("extensions", {}).get("mineru", {})
    if producer != {"name": "mineru", "version": "4.0.10"}:
        raise ValueError("Unexpected extractor version")
    if effective.get("tier") != "standard" or effective.get("parse_mode") != "ocr":
        raise ValueError("Output is not the selected Standard/OCR configuration")
    expected = list(range(page_count))
    for source in (middle, structured):
        if [p.get("page_idx") for p in source["pages"]] != expected:
            raise ValueError("Native pages do not match the entire input PDF")
    mapping = list(range(1, page_count + 1)) if page_map is None else page_map
    if len(mapping) != page_count or any(type(p) is not int or p < 1 for p in mapping):
        raise ValueError("Invalid source page mapping")
    texts: list[str] = []
    blocks: list[dict[str, Any]] = []
    global_offset = 0
    for page in structured["pages"]:
        chunks: list[str] = []
        local_offset = 0
        for ordinal, block in enumerate(page["blocks"]):
            parts = [block.get("content", "")]
            for field in ("captions", "footnotes"):
                for auxiliary in block.get(field) or []:
                    parts.append(
                        auxiliary.get("content", "") if isinstance(auxiliary, dict) else auxiliary
                    )
            if any(not isinstance(part, str) for part in parts):
                raise ValueError("Unsupported structured content; refusing silent data loss")
            text = "\n".join(part for part in parts if part)
            bbox = block.get("bbox")
            if bbox is not None and (
                len(bbox) != 4
                or not all(isinstance(v, (int, float)) and 0 <= v <= 1 for v in bbox)
                or bbox[2] <= bbox[0]
                or bbox[3] <= bbox[1]
            ):
                raise ValueError("Invalid normalized coordinates")
            start = global_offset + local_offset
            blocks.append(
                {
                    "locator": f"/pages/{page['page_idx']}/blocks/{ordinal}",
                    "native_id": block.get("id"),
                    "captions": block.get("captions"),
                    "footnotes": block.get("footnotes"),
                    "bbox_scope": "native_main_block_only",
                    "page": page["page_idx"] + 1,
                    "source_page": mapping[page["page_idx"]],
                    "bbox": bbox,
                    "coordinate_system": "normalized_top_left" if bbox else None,
                    "type": block["type"],
                    "start_char": start if text else None,
                    "end_char": start + len(text) if text else None,
                    "native_file": str(structured_path.relative_to(directory)),
                    "image_source": block.get("image_source"),
                }
            )
            if text:
                chunks.append(text)
                local_offset += len(text) + 2
        page_text = "\n\n".join(chunks)
        texts.append(page_text)
        global_offset += len(page_text) + 2
    text, offsets = join_pages(texts)
    check_offsets(text, offsets)
    return Extraction(text, offsets, blocks, mapping)
