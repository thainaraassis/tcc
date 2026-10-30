"""Immutable Markdown input and conservative, reversible evidence locations."""

import hashlib
import html
import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any

from rob import data
from rob.extraction.artifacts import sha256
from rob.judgement.images import ArticleImage, load_images

INPUT_VERSION = "markdown-images-v2"


@dataclass(frozen=True)
class Segment:
    id: str
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class ArticleInput:
    markdown: str
    markdown_sha256: str
    manifest_sha256: str
    extractor: str
    extractor_version: str
    segments: list[Segment]
    blocks: list[dict[str, Any]]
    version: str = INPUT_VERSION
    images: list[ArticleImage] = field(default_factory=list)

    def snapshot(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def restore(cls, value: str) -> "ArticleInput":
        raw = json.loads(value)
        raw["segments"] = [Segment(**s) for s in raw["segments"]]
        raw["images"] = [ArticleImage(**image) for image in raw.get("images", [])]
        return cls(**raw)


def segment_markdown(text: str) -> list[Segment]:
    """Split at blank lines outside tables/fences; every character remains addressable."""
    boundaries = [0]
    offset = 0
    table_depth = 0
    fence: str | None = None
    for line in text.splitlines(keepends=True):
        stripped = line.lstrip()
        if stripped.startswith(("```", "~~~")):
            marker = stripped[:3]
            fence = marker if fence is None else (None if fence == marker else fence)
        if fence is None:
            table_depth += len(re.findall(r"<table\b", line, re.I))
            table_depth -= len(re.findall(r"</table\s*>", line, re.I))
            table_depth = max(0, table_depth)
        offset += len(line)
        if not stripped.strip() and not fence and not table_depth:
            boundaries.append(offset)
    if boundaries[-1] != len(text):
        boundaries.append(len(text))
    return [
        Segment(f"s{i:05d}", start, end, text[start:end])
        for i, (start, end) in enumerate(pairwise(boundaries))
    ]


def load_input(database: data.Database, document_id: int) -> ArticleInput:
    row = database.query_one(
        "SELECT a.*,d.extractor,d.extractor_version,d.text FROM extraction_artifact a "
        "JOIN document d ON d.id=a.document_id WHERE document_id=?",
        (document_id,),
    )
    if row is None:
        raise ValueError("Este artigo ainda não possui Markdown preservado. Conclua a leitura.")
    root = Path(row["directory"]).resolve()
    if sha256(root / "manifest.json") != row["manifest_sha256"]:
        raise ValueError("Os arquivos da leitura foram alterados; a análise foi interrompida.")
    manifest = json.loads((root / "manifest.json").read_text())

    def verified(relative: str) -> Path:
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or sha256(path) != manifest["files"][relative]["sha256"]:
            raise ValueError("Um arquivo da leitura não corresponde à versão registrada.")
        return path

    candidates = [name for name in manifest["files"] if Path(name).name == "markdown.md"]
    if len(candidates) != 1:
        raise ValueError("Não foi possível identificar um único Markdown do artigo.")
    markdown = verified(candidates[0]).read_text(encoding="utf-8")
    if not markdown.strip():
        raise ValueError("O Markdown está vazio.")
    provenance = json.loads(verified("provenance.json").read_text())
    files: dict[str, Any] = {}
    blocks: list[dict[str, Any]] = []
    for block in provenance["blocks"]:
        native_file = "files/" + block["native_file"]
        if native_file not in files:
            files[native_file] = json.loads(verified(native_file).read_text())
        indices = block["locator"].split("/")
        native = files[native_file]["pages"][int(indices[2])]["blocks"][int(indices[4])]
        components = [(native.get("content", ""), block.get("bbox"), "main")]
        for component_field in ("captions", "footnotes"):
            for i, auxiliary in enumerate(native.get(component_field) or []):
                components.append(
                    (
                        auxiliary.get("content", "") if isinstance(auxiliary, dict) else auxiliary,
                        auxiliary.get("bbox") if isinstance(auxiliary, dict) else None,
                        f"{component_field}/{i}",
                    )
                )
        offset = block["start_char"]
        for content, bbox, component in components:
            if not content or offset is None:
                continue
            # Never attach coordinates to content that does not match the stored extraction.
            if row["text"][offset : offset + len(content)] != content:
                raise ValueError("A procedência do texto não corresponde à extração registrada.")
            valid_bbox = (
                isinstance(bbox, list)
                and len(bbox) == 4
                and all(isinstance(x, (float, int)) and 0 <= x <= 1 for x in bbox)
                and bbox[2] > bbox[0]
                and bbox[3] > bbox[1]
            )
            blocks.append(
                {
                    "text": content,
                    "start": offset,
                    "page": block["page"],
                    "bbox": bbox if valid_bbox else None,
                    "locator": block["locator"] + "/" + component,
                }
            )
            offset += len(content) + 1
    return ArticleInput(
        markdown,
        hashlib.sha256(markdown.encode()).hexdigest(),
        row["manifest_sha256"],
        row["extractor"],
        row["extractor_version"],
        segment_markdown(markdown),
        blocks,
        images=load_images(root, manifest, provenance["blocks"]),
    )


def normalized(text: str) -> tuple[str, list[int], list[int]]:
    """Normalize presentation only, retaining offsets and numeric signs/negations."""
    chars: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    # Strip recognized presentation tags, never a range such as "<2000 ... >28".
    # Unknown markup stays visible: a conservative mismatch is safer than lost evidence.
    tags = (
        r"</?(?:table|thead|tbody|tfoot|tr|th|td|caption|div|span|p|br|hr|"
        r"sup|sub|small|strong|em|b|i|u|a|img|h[1-6]|ul|ol|li|blockquote|pre|code)"
        r"(?:\s+[^<>]*?)?\s*/?>"
    )
    for token in re.finditer(rf"(?P<tag>{tags})|&(?:#\w+|\w+);|.", text, re.S | re.I):
        value = " " if token.lastgroup == "tag" else html.unescape(token[0])
        # NFKD decomposes ≠ into '=' plus a combining slash; removing that slash
        # would reverse the comparison, so keep this operator intact.
        folded = "".join(
            char if char == "≠" else unicodedata.normalize("NFKD", char) for char in value
        ).casefold()
        for char in folded:
            if unicodedata.combining(char):
                continue
            char = char if char.isalnum() or char in "+-%.<>=≤≥≠" else " "
            if char == " " and (not chars or chars[-1] == " "):
                continue
            chars.append(char)
            starts.append(token.start())
            ends.append(token.end())
    if chars and chars[-1] == " ":
        chars.pop()
        starts.pop()
        ends.pop()
    return "".join(chars), starts, ends


def spans(text: str, quote: str) -> list[tuple[int, int]]:
    haystack, starts, ends = normalized(text)
    needle = normalized(quote)[0]
    if not needle:
        return []
    found = []
    position = haystack.find(needle)
    while position >= 0:
        found.append((starts[position], ends[position + len(needle) - 1]))
        position = haystack.find(needle, position + 1)
    return found


def locate(article: ArticleInput, segment_id: str, quote: str) -> dict[str, Any]:
    segment = next((s for s in article.segments if s.id == segment_id), None)
    matches = spans(segment.text, quote) if segment else []
    locations: list[dict[str, Any]] = []
    if len(normalized(quote)[0]) >= 40 and matches:
        for block in article.blocks:
            for start, end in spans(block["text"], quote):
                locations.append(
                    {
                        "page": block["page"],
                        "bbox": block["bbox"],
                        "locator": block["locator"],
                        "start": block["start"] + start,
                        "end": block["start"] + end,
                    }
                )
    return {
        "kind": "text",
        "segment_id": segment_id,
        "quote": quote,
        "text_match": "exact" if matches and len(normalized(quote)[0]) >= 40 else "absent",
        "markdown_ranges": [[segment.start + a, segment.start + b] for a, b in matches]
        if segment
        else [],
        "locations": locations,
        "located": len(matches) == 1 and len(locations) == 1,
        "ambiguous": len(matches) > 1 or len(locations) > 1,
        "support": "not_assessed",
    }
