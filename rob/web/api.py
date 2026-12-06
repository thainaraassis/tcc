"""JSON routes for the React interface. Thin: validate, call the core, describe."""

from __future__ import annotations

import asyncio
import csv
import io
import json
from typing import Annotated, Any

import pymupdf
from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from rob import data, upload
from rob.domain import DecisionState, Domain, Judgement
from rob.errors import MESSAGES
from rob.extraction.artifacts import sha256
from rob.extraction.worker import retry as retry_extraction
from rob.judgement.service import budget
from rob.web.app import Context

router = APIRouter(prefix="/api")

LABELS = {"low": "Baixo risco", "high": "Alto risco", "unclear": "Risco incerto"}
DOMAINS = list(Domain)
# Errors written by the analysis, as opposed to the reading of the PDF.
ANALYSIS_ERRORS = {"judgement_failed", "analysis_refused"}


class NewReview(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    outcome: str = Field(default="", max_length=2000)


class ReviewChange(BaseModel):
    outcome: str = Field(max_length=2000)


class DecisionBody(BaseModel):
    judgement: Judgement
    justification: str = Field(default="", max_length=12000)
    suggestion_id: int | None = None


def context_of(request: Request) -> Context:
    return request.app.state.context  # type: ignore[no-any-return]


def review_of(request: Request, token: str) -> data.Review:
    review = data.find_review_by_token(context_of(request).database, token)
    if review is None:
        raise HTTPException(404, "Esta revisão não existe.")
    return review


def article_of(request: Request, token: str, article_id: int) -> tuple[data.Review, Any]:
    """The article as it stands inside this review, or 404."""
    review = review_of(request, token)
    row = context_of(request).database.query_one(
        "SELECT r.*,a.original_name,a.file_sha256,a.page_count FROM review_article r "
        "JOIN article a ON a.id=r.article_id WHERE r.review_id=? AND r.article_id=?",
        (review.id, article_id),
    )
    if row is None:
        raise HTTPException(404, "Artigo não encontrado.")
    return review, row


def analysis_stuck(db: data.Database) -> bool:
    """A finished call whose cost never arrived holds back every new analysis.

    A call still in flight is unsettled too, but that is the model working, not a stop.
    """
    working = db.scalar(
        "SELECT count(*) FROM task WHERE kind='judge' AND state IN ('pending','running')"
    )
    return bool(budget(db)["uncertain"]) and not working


def analysis_mode(request: Request) -> str:
    """Whether new analyses can start: on, off (no key) or paused (billing to check)."""
    if not request.app.state.judgement_enabled:
        return "off"
    return "paused" if analysis_stuck(context_of(request).database) else "on"


def shown_state(row: Any, suggestions: int, stuck: bool = False) -> str:
    """Collapse the stored state into what the interface distinguishes."""
    state = row["state"]
    if state in ("queued", "ready", "failed"):
        return str(state)
    if state == "extracting":
        return "reading"
    if state == "judging":
        return "analysing"
    # 'partial': read, with or without suggestions.
    if row["error_code"] in ANALYSIS_ERRORS:
        return "failed"
    if suggestions:
        return "ready"
    # Waiting for an analysis that cannot start is a problem, not progress.
    return "failed" if stuck else "analysing"


def describe_review(review: data.Review) -> dict[str, Any]:
    return {
        "id": review.token,
        "name": review.title or "Revisão sem nome",
        "outcome": review.outcome,
    }


def describe_articles(db: data.Database, review: data.Review) -> list[dict[str, Any]]:
    rows = db.query(
        "SELECT r.*,a.original_name FROM review_article r JOIN article a ON a.id=r.article_id "
        "WHERE r.review_id=? ORDER BY r.added_at,r.article_id",
        (review.id,),
    )
    suggested: dict[int, dict[str, str]] = {}
    for row in db.query(
        "SELECT r.article_id,m.domain,m.judgement FROM review_article r "
        "JOIN machine_judgement m ON m.run_id=r.run_id AND m.document_id=r.document_id "
        "WHERE r.review_id=?",
        (review.id,),
    ):
        suggested.setdefault(row["article_id"], {})[row["domain"]] = row["judgement"]
    decided: dict[int, dict[str, dict[str, str]]] = {}
    for row in db.query(
        "SELECT article_id,domain,human_judgement,human_justification FROM human_decision "
        "WHERE review_id=? AND state<>?",
        (review.id, str(DecisionState.DRAFT)),
    ):
        decided.setdefault(row["article_id"], {})[row["domain"][1:]] = {
            "judgement": row["human_judgement"],
            "reason": row["human_justification"] or "",
        }
    stuck = analysis_stuck(db)
    articles = []
    for row in rows:
        mine = suggested.get(row["article_id"], {})
        state = shown_state(row, len(mine), stuck)
        read = row["document_id"] is not None
        articles.append(
            {
                "id": str(row["article_id"]),
                "title": row["original_name"] or "arquivo.pdf",
                "file": row["original_name"] or "arquivo.pdf",
                "state": state,
                "failedAt": "analysis" if read and state == "failed" else "reading",
                "suggestions": [mine.get(str(d)) for d in DOMAINS],
                "decisions": decided.get(row["article_id"], {}),
            }
        )
    return articles


# ---------------------------------------------------------------- reviews


@router.get("/reviews")
async def list_reviews(request: Request) -> list[dict[str, Any]]:
    db = context_of(request).database
    described = []
    for review in data.list_reviews(db):
        articles = describe_articles(db, review)
        described.append(
            {
                **describe_review(review),
                "articles": len(articles),
                "concluded": sum(1 for a in articles if len(a["decisions"]) == len(DOMAINS)),
            }
        )
    return described


@router.post("/reviews", status_code=201)
async def create_review(request: Request, body: NewReview) -> dict[str, Any]:
    review = data.create_review(
        context_of(request).database, body.name.strip(), body.outcome.strip()
    )
    return describe_review(review)


@router.get("/reviews/{token}")
async def show_review(request: Request, token: str) -> dict[str, Any]:
    review = review_of(request, token)
    return {
        "review": describe_review(review),
        "analysis": analysis_mode(request),
        "articles": describe_articles(context_of(request).database, review),
    }


@router.patch("/reviews/{token}")
async def change_review(request: Request, token: str, body: ReviewChange) -> dict[str, Any]:
    review = review_of(request, token)
    db = context_of(request).database
    data.set_review_outcome(db, review.id, body.outcome.strip())
    return describe_review(review_of(request, token))


@router.delete("/reviews/{token}", status_code=204)
async def remove_review(request: Request, token: str) -> Response:
    review = review_of(request, token)
    data.remove_review(context_of(request).database, review.id)
    return Response(status_code=204)


@router.post("/reviews/{token}/files")
async def receive_files(
    request: Request,
    token: str,
    files: Annotated[list[UploadFile], File()],
) -> dict[str, Any]:
    """Take the PDFs. A refusal never stops the rest of the batch."""
    review = review_of(request, token)
    context = context_of(request)
    payload = [(f.filename or "arquivo.pdf", await f.read()) for f in files]
    outcome = upload.receive(
        context.database,
        context.store,
        review.id,
        payload,
        extractor=context.settings.extractor,
        extractor_version=context.settings.extractor_version,
    )
    return {
        "accepted": [
            {"name": a.original_name, "alreadyInReview": a.already_in_review}
            for a in outcome.accepted
        ],
        "refused": [
            {
                "name": r.original_name,
                "title": MESSAGES[r.code].title,
                "whatToDo": MESSAGES[r.code].what_to_do,
            }
            for r in outcome.refused
        ],
    }


@router.get("/reviews/{token}/results.csv")
async def results_csv(request: Request, token: str) -> Response:
    """One line per article and domain: what the model suggested and what the reviewer decided."""
    review = review_of(request, token)
    db = context_of(request).database
    buffer = io.StringIO()
    writer = csv.writer(buffer, delimiter=";", lineterminator="\r\n")
    writer.writerow(
        [
            "Artigo",
            "Domínio",
            "Julgamento do modelo",
            "Justificativa do modelo",
            "Citações do modelo",
            "Julgamento do revisor",
            "Justificativa do revisor",
            "Concordam",
        ]
    )
    for article in describe_articles(db, review):
        if len(article["decisions"]) < len(DOMAINS):
            continue
        detail = describe_domains(db, review.id, int(article["id"]))
        for entry in detail:
            suggestion = entry["suggestion"]
            decision = article["decisions"][str(entry["id"])]
            model = suggestion["judgement"] if suggestion else None
            writer.writerow(
                [
                    article["file"],
                    Domain(f"D{entry['id']}").label,
                    LABELS[model] if model else "",
                    suggestion["reason"] if suggestion else "",
                    " | ".join(q["text"] for q in entry["quotes"]),
                    LABELS[decision["judgement"]],
                    decision["reason"],
                    ("Sim" if model == decision["judgement"] else "Não") if model else "",
                ]
            )
    return Response(
        # The byte-order mark makes Excel read the accents.
        "﻿" + buffer.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="risco-de-vies.csv"'},
    )


# ---------------------------------------------------------------- one article


def describe_domains(db: data.Database, review_id: int, article_id: int) -> list[dict[str, Any]]:
    """The seven domains with the model's suggestion and the evidence it cited."""
    row = db.query_one(
        "SELECT run_id,document_id FROM review_article WHERE review_id=? AND article_id=?",
        (review_id, article_id),
    )
    assert row is not None
    suggestions: dict[str, dict[str, Any]] = {}
    for result in db.query(
        "SELECT * FROM machine_judgement WHERE run_id=? AND document_id=?",
        (row["run_id"], row["document_id"]),
    ):
        quotes = []
        for stored in db.query(
            "SELECT * FROM prompt_evidence WHERE machine_judgement_id=? ORDER BY ordinal",
            (result["id"],),
        ):
            evidence = json.loads(stored["evidence_json"])
            visual = evidence["kind"] == "visual"
            located = bool(evidence["located"])
            quotes.append(
                {
                    "id": stored["id"],
                    "kind": "visual" if visual else "text",
                    "text": evidence["observation"] if visual else evidence["quote"],
                    "page": evidence["locations"][0]["page"] if located else None,
                    "located": located,
                }
            )
        suggestions[result["domain"]] = {
            "quotes": quotes,
            "suggestion": {
                "id": result["id"],
                "judgement": result["judgement"],
                "reason": result["justification"] or "",
                "missing": json.loads(result["missing_information"]),
            },
        }
    return [
        {
            "id": index,
            "quotes": suggestions.get(str(domain), {}).get("quotes", []),
            "suggestion": suggestions.get(str(domain), {}).get("suggestion"),
        }
        for index, domain in enumerate(DOMAINS, start=1)
    ]


@router.get("/reviews/{token}/articles/{article_id}")
async def show_article(request: Request, token: str, article_id: int) -> dict[str, Any]:
    review, row = article_of(request, token, article_id)
    db = context_of(request).database
    domains = describe_domains(db, review.id, article_id)
    data.mark_opened(db, review.id, article_id)
    return {
        "id": str(article_id),
        "title": row["original_name"] or "arquivo.pdf",
        "file": row["original_name"] or "arquivo.pdf",
        "pages": row["page_count"],
        "domains": domains,
    }


@router.delete("/reviews/{token}/articles/{article_id}", status_code=204)
async def remove_article(request: Request, token: str, article_id: int) -> Response:
    review, _ = article_of(request, token, article_id)
    db = context_of(request).database
    with db.write() as connection:
        # Work not started yet has no reason to run for an article that left.
        connection.execute(
            "UPDATE task SET state='cancelled',finished_at=? "
            "WHERE review_id=? AND article_id=? AND state='pending'",
            (data.now(), review.id, article_id),
        )
        connection.execute(
            "DELETE FROM human_decision WHERE review_id=? AND article_id=?",
            (review.id, article_id),
        )
    data.remove_article(db, review.id, article_id)
    return Response(status_code=204)


@router.post("/reviews/{token}/articles/{article_id}/retry", status_code=204)
async def retry_article(request: Request, token: str, article_id: int) -> Response:
    """Try again whatever failed: the reading of the PDF or the analysis."""
    review, row = article_of(request, token, article_id)
    db = context_of(request).database
    if row["error_code"] in ANALYSIS_ERRORS:
        # Clearing the error hands the article back to the dispatcher.
        with db.write() as connection:
            connection.execute(
                "UPDATE review_article SET error_code=NULL,error_detail=NULL "
                "WHERE review_id=? AND article_id=?",
                (review.id, article_id),
            )
    else:
        retry_extraction(db, review.id, article_id)
    return Response(status_code=204)


@router.put("/reviews/{token}/articles/{article_id}/decisions/{domain}")
async def decide(
    request: Request, token: str, article_id: int, domain: Domain, body: DecisionBody
) -> dict[str, Any]:
    review, _ = article_of(request, token, article_id)
    db = context_of(request).database
    justification = body.justification.strip()
    if not justification:
        raise HTTPException(422, "Escreva a sua justificativa antes de confirmar.")
    current = db.query_one(
        "SELECT m.* FROM machine_judgement m JOIN review_article r ON r.run_id=m.run_id "
        "AND r.document_id=m.document_id WHERE r.review_id=? AND r.article_id=? AND m.domain=?",
        (review.id, article_id, str(domain)),
    )
    if body.suggestion_id is not None and (current is None or body.suggestion_id != current["id"]):
        raise HTTPException(409, "A sugestão mudou. Atualize a página antes de confirmar.")
    agrees = current is not None and current["judgement"] == body.judgement
    data.save_human_decision(
        db,
        review.id,
        article_id,
        domain,
        state=DecisionState.CONFIRMED if agrees else DecisionState.CHANGED,
        judgement=body.judgement,
        justification=justification,
        machine_judgement_id=body.suggestion_id,
    )
    return {"judgement": str(body.judgement), "reason": justification}


@router.get("/reviews/{token}/articles/{article_id}/pdf")
async def original_pdf(request: Request, token: str, article_id: int) -> FileResponse:
    _, row = article_of(request, token, article_id)
    return FileResponse(
        context_of(request).store.path_for(row["file_sha256"]), media_type="application/pdf"
    )


@router.get("/reviews/{token}/articles/{article_id}/evidence/{evidence_id}.png")
async def evidence_page(
    request: Request, token: str, article_id: int, evidence_id: int
) -> Response:
    """The page of the PDF a located quote came from, with its block marked."""
    review, _ = article_of(request, token, article_id)
    context = context_of(request)
    row = context.database.query_one(
        "SELECT e.evidence_json,a.file_sha256 FROM prompt_evidence e "
        "JOIN machine_judgement m ON m.id=e.machine_judgement_id "
        "JOIN review_article r ON r.run_id=m.run_id AND r.document_id=m.document_id "
        "JOIN article a ON a.id=r.article_id WHERE e.id=? AND r.review_id=? AND r.article_id=?",
        (evidence_id, review.id, article_id),
    )
    if row is None:
        raise HTTPException(404, "Citação não encontrada.")
    evidence = json.loads(row["evidence_json"])
    if not evidence["located"]:
        raise HTTPException(409, "A localização desta citação precisa de conferência manual.")
    location = evidence["locations"][0]
    pdf_path = context.store.path_for(row["file_sha256"])

    def render() -> bytes:
        if sha256(pdf_path) != row["file_sha256"]:
            raise HTTPException(409, "O PDF foi alterado após a leitura. Confira o arquivo.")
        with pymupdf.open(pdf_path) as pdf:
            page = pdf[location["page"] - 1]
            if location["bbox"]:
                x0, y0, x1, y1 = location["bbox"]
                rect = pymupdf.Rect(
                    x0 * page.rect.width,
                    y0 * page.rect.height,
                    x1 * page.rect.width,
                    y1 * page.rect.height,
                )
                page.draw_rect(rect, color=(0.8, 0.4, 0), fill=(1, 0.9, 0.2), fill_opacity=0.2)
            return bytes(page.get_pixmap(matrix=pymupdf.Matrix(1.6, 1.6)).tobytes("png"))

    return Response(
        await asyncio.to_thread(render),
        media_type="image/png",
        headers={"Cache-Control": "private, no-store"},
    )
