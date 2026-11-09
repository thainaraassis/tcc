"""Read-only, input-scoped tools over canonical Markdown, never the global corpus."""

from __future__ import annotations

import copy
import re
import sqlite3
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from rob.domain import Domain
from rob.judgement.contracts import CitationOutput, api_response_schema
from rob.judgement.input import ArticleInput, locate
from rob.model.cache import canonical_json

INDEX_VERSION = "markdown-fts5-porter-v1"


class Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Search(Arguments):
    terms: Annotated[
        list[Annotated[str, Field(min_length=1, max_length=100)]], Field(min_length=1, max_length=8)
    ]
    limit: Annotated[int, Field(ge=1, le=10)] = 5
    offset: Annotated[int, Field(ge=0, le=100000)] = 0


class Read(Arguments):
    segment_ids: Annotated[
        list[Annotated[str, Field(min_length=1, max_length=80)]], Field(min_length=1, max_length=8)
    ]
    neighbors: Annotated[int, Field(ge=0, le=2)] = 0


class Verify(Arguments):
    citations: Annotated[list[CitationOutput], Field(min_length=1, max_length=12)]


class SubmitAssessment(Arguments):
    assessment_sha256: Annotated[str, Field(min_length=64, max_length=64)]


class SingleAgentPolicy(Arguments):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)
    # Preserve reading immutable policies saved before the explicit strategy name.
    version: Literal[
        "single-agent-checked-v5",
        "single-agent-checked-v4",
        "single-agent-checked-v3",
        "single-agent-checked-v2",
        "single-agent-checked-v1",
        "single-agent-full-v1",
        "single-agent-v1",
        "agent-v1",
    ] = "single-agent-checked-v4"
    index_version: Literal["markdown-fts5-porter-v1"] = "markdown-fts5-porter-v1"
    max_calls: Annotated[int, Field(ge=3, le=6)] = 6
    max_tools: Annotated[int, Field(ge=3, le=12)] = 12
    max_repairs: Annotated[int, Field(ge=1, le=2)] = 2
    # None explicitly disables only the cumulative input cap for development pilots.
    max_input_tokens: Annotated[int, Field(gt=0, le=1800000)] | None = 600000
    max_seconds: Annotated[float, Field(gt=0, le=600)] = 600.0
    cost_cap_usd: Annotated[float, Field(gt=0, le=15)]

    @model_validator(mode="after")
    def validate_input_limit_version(self) -> SingleAgentPolicy:
        if self.version == "single-agent-checked-v5":
            if self.max_input_tokens is None:
                raise ValueError("A política v5 exige um limite acumulado finito de tokens.")
        elif self.max_input_tokens is not None and self.max_input_tokens > 600000:
            raise ValueError("Limites acima de 600000 tokens exigem a política explícita v5.")
        return self

    @property
    def full_markdown(self) -> bool:
        return self.version in {
            "single-agent-checked-v5",
            "single-agent-full-v1",
            "single-agent-checked-v1",
            "single-agent-checked-v2",
            "single-agent-checked-v4",
            "single-agent-checked-v3",
        }

    @property
    def requires_review(self) -> bool:
        return self.version in {
            "single-agent-checked-v5",
            "single-agent-checked-v1",
            "single-agent-checked-v2",
            "single-agent-checked-v4",
            "single-agent-checked-v3",
        }

    @property
    def is_current(self) -> bool:
        return self.version in {"single-agent-checked-v4", "single-agent-checked-v5"}


DESCRIPTIONS = {
    "search_article": (
        "Search literal words/phrases (OR) in this article. No hits do "
        "not prove absence. Paginate with offset. Cite complete passages supplied "
        "in the initial input or by read_segments, not search snippets alone. "
        "terms: 1 to 8 strings, each 1 to 100 characters. "
        "limit: integer 1 to 10 (default 5). offset: integer 0 to 100000 (default 0)."
    ),
    "read_segments": (
        "Read complete segments with up to two neighbors on each side. "
        "Returns an explicit error above 60000 characters; request fewer "
        "segments. Tables are never silently cut. "
        "segment_ids: 1 to 8 strings, each 1 to 80 characters. "
        "neighbors: integer 0 to 2 (default 0)."
    ),
    "verify_citations": (
        "Check quotations in segments supplied initially or by read_segments and attempt PDF "
        "location. Does NOT assess clinical support. citations: 1 to 12 objects, "
        "each with segment_id (1 to 80 characters) and quote (1 to 12000 characters). "
        "Textual verification requires at least 40 normalized characters in each quote."
    ),
}
ARGUMENTS: dict[str, type[Arguments]] = {
    "search_article": Search,
    "read_segments": Read,
    "verify_citations": Verify,
}


def _function_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Use a small, inline function schema; enforce the full contract locally."""
    definitions = schema.get("$defs", {})
    omitted = {
        "$defs",
        "title",
        "default",
        "additionalProperties",
        "minLength",
        "maxLength",
        "minItems",
        "maxItems",
        "minimum",
        "maximum",
    }

    def expand(value: Any) -> Any:
        if isinstance(value, dict):
            if "$ref" in value:
                name = value["$ref"].removeprefix("#/$defs/")
                return expand(
                    {**definitions[name], **{k: v for k, v in value.items() if k != "$ref"}}
                )
            return {k: expand(v) for k, v in value.items() if k not in omitted}
        if isinstance(value, list):
            return [expand(v) for v in value]
        return value

    result: dict[str, Any] = expand(schema)
    return result


def tool_schemas() -> tuple[dict[str, Any], ...]:
    # Fixed required keys prevent omitted/repeated domains without provider array bounds.
    assessment = _function_schema(api_response_schema())["properties"]["assessments"]["items"]
    del assessment["properties"]["domain"]
    assessment["required"].remove("domain")
    draft_schema = {
        "type": "object",
        "properties": {str(d): copy.deepcopy(assessment) for d in Domain},
        "required": [str(d) for d in Domain],
    }
    tools = [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": DESCRIPTIONS[name],
                "parameters": _function_schema(model.model_json_schema()),
            },
        }
        for name, model in ARGUMENTS.items()
    ]
    for name, description in (
        (
            "check_assessment",
            "Check one COMPLETE draft containing D1, D2, D3, D4, D5, D6 and D7 together. "
            "Never send a partial draft for individual domains. Does not publish. "
            "Call alone. Receive textual verification and location feedback, "
            "not clinical approval. "
            "Read the report before submitting. Any changed draft requires another check.",
        ),
        (
            "submit_assessment",
            "Confirm the last cleared draft using ONLY its assessment_sha256 from the report. "
            "Do not rewrite or resend the assessments. "
            "Call alone in a later response after reviewing its report. "
            "Cite only supplied segments and attached images.",
        ),
    ):
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": draft_schema
                    if name == "check_assessment"
                    else _function_schema(SubmitAssessment.model_json_schema()),
                },
            }
        )
    return tuple(tools)


class ArticleTools:
    def __init__(self, article: ArticleInput, *, full_markdown: bool = False) -> None:
        self.article = article
        self.segments = {s.id: s for s in article.segments}
        self.positions = {s.id: i for i, s in enumerate(article.segments)}
        self.initial_ids = set(self.segments) if full_markdown else set()
        self.read_ids: set[str] = set()
        self.search_ids: set[str] = set()
        self.seen: set[str] = set()
        self.db = sqlite3.connect(":memory:")
        try:
            self.db.execute(
                "CREATE VIRTUAL TABLE segments USING fts5(segment_id UNINDEXED, "
                "text, tokenize='porter unicode61')"
            )
            self.db.executemany(
                "INSERT INTO segments VALUES (?,?)", [(s.id, s.text) for s in article.segments]
            )
        except BaseException:
            self.db.close()
            raise

    def close(self) -> None:
        self.db.close()

    @property
    def available_ids(self) -> set[str]:
        return self.initial_ids | self.read_ids

    def coverage(self) -> dict[str, Any]:
        return {
            "mode": "single_agent_tools",
            "index_version": INDEX_VERSION,
            "sqlite_version": sqlite3.sqlite_version,
            "markdown_sha256": self.article.markdown_sha256,
            "total_segments": len(self.segments),
            "initial_segment_ids": sorted(self.initial_ids),
            "fully_supplied": len(self.available_ids) == len(self.segments),
            "read_segment_ids": sorted(self.read_ids),
            "search_segment_ids": sorted(self.search_ids),
            "fully_read": len(self.read_ids) == len(self.segments),
        }

    def execute(self, name: str, raw: str) -> dict[str, Any]:
        if name not in ARGUMENTS:
            return {"error": "unknown_tool", "message": "Ferramenta não disponível."}
        if len(raw) > 160000:
            return {"error": "arguments_too_large"}
        try:
            args = ARGUMENTS[name].model_validate_json(raw)
        except ValidationError as exc:
            # Explain the actual local constraint without echoing supplied passages or arguments.
            errors = exc.errors(include_url=False, include_input=False, include_context=False)
            return {
                "error": "invalid_arguments",
                "message": "Corrija os campos indicados e respeite os limites da ferramenta.",
                "errors": [
                    {"field": error["loc"], "code": error["type"], "message": error["msg"]}
                    for error in errors[:8]
                ],
                "error_count": len(errors),
            }
        key = canonical_json([name, args.model_dump()])
        if key in self.seen:
            return {
                "error": "repeated_request",
                "message": "Use o resultado anterior ou reformule a consulta.",
            }
        result: dict[str, Any]
        if isinstance(args, Search):
            result = self.search(args)
        elif isinstance(args, Read):
            result = self.read(args)
        else:
            assert isinstance(args, Verify)
            if any(c.segment_id not in self.available_ids for c in args.citations):
                return {
                    "error": "segment_not_read",
                    "message": "Leia os segmentos antes de conferir as citações.",
                }
            result = {
                "citations": [locate(self.article, c.segment_id, c.quote) for c in args.citations],
                "support": "not_assessed",
            }
        if "error" not in result:
            self.seen.add(key)
        return result

    def search(self, args: Search) -> dict[str, Any]:
        if any(not re.search(r"\w", term) for term in args.terms):
            return {"error": "empty_search_term"}
        # Literal phrases only: no model-supplied SQL, FTS operators or column names.
        query = " OR ".join('"' + term.replace('"', '""') + '"' for term in args.terms)
        total = self.db.execute(
            "SELECT count(*) FROM segments WHERE segments MATCH ?", (query,)
        ).fetchone()[0]
        rows = self.db.execute(
            "SELECT segment_id,snippet(segments,1,'','',' … ',32),bm25(segments) "
            "FROM segments WHERE segments MATCH ? ORDER BY bm25(segments),rowid LIMIT ? OFFSET ?",
            (query, args.limit, args.offset),
        ).fetchall()
        self.search_ids.update(row[0] for row in rows)
        return {
            "matches": [
                {
                    "segment_id": row[0],
                    "snippet": row[1][:1500],
                    "snippet_truncated": len(row[1]) > 1500,
                    "score": row[2],
                    "position": self.positions[row[0]],
                }
                for row in rows
            ],
            "total_matches": total,
            "next_offset": args.offset + len(rows) if args.offset + len(rows) < total else None,
            "coverage": "snippets_only",
            "absence_proven": False,
        }

    def read(self, args: Read) -> dict[str, Any]:
        if any(s not in self.segments for s in args.segment_ids):
            return {
                "error": "unknown_segment",
                "message": "Use identificadores do mapa deste artigo.",
            }
        positions: set[int] = set()
        for sid in args.segment_ids:
            index = self.positions[sid]
            positions.update(
                range(
                    max(0, index - args.neighbors),
                    min(len(self.segments), index + args.neighbors + 1),
                )
            )
        selected = [self.article.segments[i] for i in sorted(positions)]
        if sum(len(s.text) for s in selected) > 60000:
            return {
                "error": "read_too_large",
                "message": (
                    "A leitura excede 60000 caracteres. Nenhum trecho foi cortado; "
                    "solicite menos segmentos."
                ),
                "segment_lengths": {s.id: len(s.text) for s in selected},
            }
        self.read_ids.update(s.id for s in selected)
        return {
            "segments": [
                {"segment_id": s.id, "text": s.text, "start": s.start, "end": s.end}
                for s in selected
            ],
            "coverage": self.coverage(),
        }
