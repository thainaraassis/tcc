"""HTTP handlers. Thin on purpose: they validate, call the core, and render."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse

from rob import data, upload
from rob.errors import MESSAGES
from rob.storage import MAX_BATCH_FILES
from rob.web.app import Context

router = APIRouter()

SEE_OTHER = 303


def context_of(request: Request) -> Context:
    return request.app.state.context  # type: ignore[no-any-return]


@router.get("/")
async def home(request: Request) -> RedirectResponse:
    """Open a new review and go to its address.

    There is no login and no list of reviews: the address *is* the review,
    which is why the first screen tells her to keep it.
    """
    context = context_of(request)
    review = data.create_review(context.database)
    return RedirectResponse(f"/r/{review.token}/", status_code=SEE_OTHER)


@router.get("/r/{token}/", response_class=HTMLResponse)
async def show_review(request: Request, token: str) -> HTMLResponse:
    context = context_of(request)
    review = data.find_review_by_token(context.database, token)
    if review is None:
        return _unknown_review(request)

    articles = data.list_articles(context.database, review.id)
    return _render(
        request,
        "upload.html",
        review=review,
        articles=articles,
        settings=context.settings,
        max_batch=MAX_BATCH_FILES,
    )


# response_model=None: the handler returns either the page or a redirect,
# and FastAPI cannot build a response model from that union.
@router.post("/r/{token}/", response_class=HTMLResponse, response_model=None)
async def receive_files(
    request: Request,
    token: str,
    files: Annotated[list[UploadFile], File()] = [],  # noqa: B006 — FastAPI reads the default
    confirmed: Annotated[str | None, Form()] = None,
    sha256: Annotated[list[str], Form()] = [],  # noqa: B006 — idem
) -> HTMLResponse | RedirectResponse:
    """Take the dropped PDFs. A refusal never stops the rest of the batch."""
    context = context_of(request)
    review = data.find_review_by_token(context.database, token)
    if review is None:
        return _unknown_review(request)

    if confirmed is not None:
        # Second pass: the files are already on disk from the first one, and
        # the form brought back their hashes. Nothing is read again.
        staged = upload.restage(context.database, context.store, sha256)
        refused: list[upload.Refused] = []
    else:
        payload = [(f.filename or "arquivo.pdf", await f.read()) for f in files]
        staged, refused = upload.stage(context.database, context.store, payload)

        if len(staged) > MAX_BATCH_FILES:
            return _render(
                request,
                "confirm_batch.html",
                review=review,
                staged=staged,
                count=len(staged),
                settings=context.settings,
            )

    accepted = upload.enrol(
        context.database,
        review.id,
        staged,
        extractor=context.settings.extractor,
        extractor_version=context.settings.extractor_version,
    )
    outcome = upload.Outcome(accepted=accepted, refused=refused)
    articles = data.list_articles(context.database, review.id)
    return _render(
        request,
        "upload.html",
        review=review,
        articles=articles,
        outcome=outcome,
        messages=MESSAGES,
        settings=context.settings,
        max_batch=MAX_BATCH_FILES,
    )


def _render(request: Request, template: str, **values: object) -> HTMLResponse:
    templates = request.app.state.templates
    response: HTMLResponse = templates.TemplateResponse(request, template, values)
    return response


def _unknown_review(request: Request) -> HTMLResponse:
    response = _render(request, "unknown_review.html")
    response.status_code = 404
    return response


def _article_access(
    request: Request, token: str, article_id: int
) -> tuple[data.Review, int | None]:
    from fastapi import HTTPException

    context = context_of(request)
    review = data.find_review_by_token(context.database, token)
    if review is None:
        raise HTTPException(404, "Este endereço não existe.")
    row = context.database.query_one(
        "SELECT document_id FROM review_article WHERE review_id=? AND article_id=?",
        (review.id, article_id),
    )
    if row is None:
        raise HTTPException(404, "Artigo não encontrado.")
    return review, row["document_id"]


@router.get("/r/{token}/articles/{article_id}/pdf")
async def original_pdf(request: Request, token: str, article_id: int) -> FileResponse:
    _article_access(request, token, article_id)
    context = context_of(request)
    row = context.database.query_one("SELECT file_sha256 FROM article WHERE id=?", (article_id,))
    assert row is not None
    return FileResponse(context.store.path_for(row["file_sha256"]), media_type="application/pdf")


@router.post("/r/{token}/articles/{article_id}/retry")
async def retry_article(request: Request, token: str, article_id: int) -> RedirectResponse:
    from rob.extraction.worker import retry

    review, _ = _article_access(request, token, article_id)
    retry(context_of(request).database, review.id, article_id)
    return RedirectResponse(f"/r/{token}/", status_code=SEE_OTHER)
