"""Human review and explicit dispatch of direct prompt analyses."""

import asyncio
import json
from typing import Annotated

import pymupdf
from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response

from rob import data
from rob.domain import DecisionState, Domain, Judgement
from rob.extraction.artifacts import sha256
from rob.judgement.service import budget, enqueue
from rob.web.routes import _article_access, _render, context_of

router = APIRouter()
LABELS = {"low": "Baixo risco", "high": "Alto risco", "unclear": "Risco incerto"}


@router.get("/r/{token}/articles/{article_id}", response_class=HTMLResponse)
async def show_article(request: Request, token: str, article_id: int) -> HTMLResponse:
    review, document_id = _article_access(request, token, article_id)
    db = context_of(request).database
    row = db.query_one(
        "SELECT r.*,a.original_name FROM review_article r JOIN article a ON a.id=r.article_id "
        "WHERE r.review_id=? AND r.article_id=?",
        (review.id, article_id),
    )
    assert row is not None
    suggestions = {}
    for result in db.query("SELECT * FROM machine_judgement WHERE run_id=?", (row["run_id"],)):
        entry = dict(result)
        entry["missing"] = json.loads(entry["missing_information"])
        entry["evidence"] = [
            {"id": e["id"], **json.loads(e["evidence_json"])}
            for e in db.query(
                "SELECT * FROM prompt_evidence WHERE machine_judgement_id=? ORDER BY ordinal",
                (entry["id"],),
            )
        ]
        suggestions[entry["domain"]] = entry
    job = db.query_one(
        "SELECT j.*,t.state task_state FROM prompt_job j JOIN task t ON t.id=j.task_id "
        "JOIN run r ON r.id=t.run_id "
        "WHERE t.review_id=? AND t.article_id=? AND r.kind='platform' "
        "ORDER BY t.id DESC LIMIT 1",
        (review.id, article_id),
    )
    decisions = data.find_human_decisions(db, review.id, article_id)
    origins = {
        r["domain"]: r["machine_judgement_id"]
        for r in db.query(
            "SELECT domain,machine_judgement_id FROM human_decision "
            "WHERE review_id=? AND article_id=?",
            (review.id, article_id),
        )
    }
    displayed = db.query_one("SELECT parameters,model FROM run WHERE id=?", (row["run_id"],))
    return _render(
        request,
        "judgement.html",
        review=review,
        article=row,
        document_id=document_id,
        domains=list(Domain),
        labels=LABELS,
        suggestions=suggestions,
        decisions=decisions,
        decision_origins=origins,
        displayed_scope=json.loads(displayed["parameters"]).get("scope", "") if displayed else "",
        displayed_model=displayed["model"] if displayed else None,
        job=job,
        image_count=len(json.loads(job["input_json"]).get("images", [])) if job else None,
        account=budget(db),
        enabled=request.app.state.judgement_enabled,
        model=context_of(request).settings.prompt_config.model,
    )


@router.post("/r/{token}/articles/{article_id}/judge")
async def judge(
    request: Request,
    token: str,
    article_id: int,
    scope: Annotated[str, Form(max_length=2000)] = "",
    domain: Annotated[Domain | None, Form()] = None,
) -> RedirectResponse:
    review, _ = _article_access(request, token, article_id)
    if not request.app.state.judgement_enabled:
        raise HTTPException(409, "Configure a chave do serviço para iniciar a análise.")
    context = context_of(request)
    try:
        enqueue(
            context.database,
            review.id,
            article_id,
            context.settings.prompt_config,
            scope=scope.strip(),
            domains=[domain] if domain else None,
        )
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return RedirectResponse(f"/r/{token}/articles/{article_id}", status_code=303)


@router.post("/r/{token}/articles/{article_id}/decisions/{domain}")
async def decide(
    request: Request,
    token: str,
    article_id: int,
    domain: Domain,
    judgement: Annotated[Judgement, Form()],
    justification: Annotated[str, Form(max_length=12000)] = "",
    action: Annotated[str, Form()] = "draft",
    suggestion_id: Annotated[int | None, Form()] = None,
) -> RedirectResponse:
    review, _ = _article_access(request, token, article_id)
    db = context_of(request).database
    if action not in {"draft", "confirm"}:
        raise HTTPException(422, "Ação desconhecida.")
    current = db.query_one(
        "SELECT m.* FROM machine_judgement m JOIN review_article r ON r.run_id=m.run_id "
        "AND r.document_id=m.document_id WHERE r.review_id=? AND r.article_id=? AND m.domain=?",
        (review.id, article_id, str(domain)),
    )
    if suggestion_id is not None and (current is None or suggestion_id != current["id"]):
        raise HTTPException(409, "A sugestão mudou. Atualize a página antes de salvar.")
    if action == "confirm" and not justification.strip():
        raise HTTPException(422, "Escreva sua justificativa antes de confirmar a decisão.")
    state = DecisionState.DRAFT
    if action == "confirm":
        state = (
            DecisionState.CONFIRMED
            if current and current["judgement"] == judgement
            else DecisionState.CHANGED
        )
    data.save_human_decision(
        db,
        review.id,
        article_id,
        domain,
        state=state,
        judgement=judgement,
        justification=justification.strip(),
        machine_judgement_id=suggestion_id,
    )
    return RedirectResponse(f"/r/{token}/articles/{article_id}#{domain}", status_code=303)


@router.get("/r/{token}/articles/{article_id}/evidence/{evidence_id}.png")
async def evidence_page(
    request: Request, token: str, article_id: int, evidence_id: int
) -> Response:
    review, _ = _article_access(request, token, article_id)
    context = context_of(request)
    row = context.database.query_one(
        "SELECT e.evidence_json,a.file_sha256 FROM prompt_evidence e "
        "JOIN machine_judgement m ON m.id=e.machine_judgement_id "
        "JOIN review_article r ON r.run_id=m.run_id AND r.document_id=m.document_id "
        "JOIN article a ON a.id=r.article_id WHERE e.id=? AND r.review_id=? AND r.article_id=?",
        (evidence_id, review.id, article_id),
    )
    if row is None:
        raise HTTPException(404, "Evidência não encontrada.")
    evidence = json.loads(row["evidence_json"])
    if not evidence["located"]:
        raise HTTPException(409, "A localização desta citação precisa de conferência manual.")
    location = evidence["locations"][0]
    pdf_path = context.store.path_for(row["file_sha256"])

    def render() -> bytes:
        if sha256(pdf_path) != row["file_sha256"]:
            raise HTTPException(409, "O PDF foi alterado após a extração. Confira o arquivo.")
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
            return bytes(page.get_pixmap(matrix=pymupdf.Matrix(1.3, 1.3)).tobytes("png"))

    return Response(
        await asyncio.to_thread(render),
        media_type="image/png",
        headers={"Cache-Control": "private, no-store"},
    )
