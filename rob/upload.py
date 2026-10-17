"""Receiving a batch of PDFs into a review.

The one place that knows the whole gesture: validate, store, register the
article, attach it and queue the reading.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from rob import data
from rob.data import ArticleState, Database, TaskKind
from rob.errors import ErrorCode
from rob.storage import PdfStore, RejectedFile


@dataclass(frozen=True, slots=True)
class Accepted:
    original_name: str
    article_id: int
    sha256: str
    page_count: int
    # True when this exact PDF was already in this review
    already_in_review: bool
    # True when the system had already read this PDF for some other review.
    reused_extraction: bool


@dataclass(frozen=True, slots=True)
class Staged:
    """On disk and registered as an article, but in no review and queued nowhere."""

    original_name: str
    article_id: int
    sha256: str
    page_count: int


@dataclass(frozen=True, slots=True)
class Refused:
    original_name: str
    code: ErrorCode


@dataclass(frozen=True, slots=True)
class Outcome:
    """What happened to a batch. Both lists are in the order sent."""

    accepted: list[Accepted]
    refused: list[Refused]

    @property
    def queued(self) -> int:
        return sum(1 for a in self.accepted if not a.already_in_review)


def stage(
    database: Database,
    store: PdfStore,
    files: Sequence[tuple[str, bytes]],
) -> tuple[list[Staged], list[Refused]]:
    """Validate, store and register. Touches no review and queues nothing.

    A refusal never stops the batch: fifty files with three refused stores
    forty-seven and reports three (RNF-33). That is the difference between a
    reviewer re-sending three articles and re-sending fifty.
    """
    staged: list[Staged] = []
    refused: list[Refused] = []

    for original_name, content in files:
        try:
            stored = store.store(content)
        except RejectedFile as rejection:
            refused.append(Refused(original_name, rejection.code))
            continue

        article, _ = data.find_or_create_article(
            database,
            stored.sha256,
            original_name=original_name,
            size_bytes=stored.size_bytes,
            page_count=stored.page_count,
        )
        staged.append(
            Staged(
                original_name=original_name,
                article_id=article.id,
                sha256=stored.sha256,
                page_count=stored.page_count,
            )
        )

    return staged, refused


def restage(database: Database, store: PdfStore, sha256s: Sequence[str]) -> list[Staged]:
    """Rebuild what `stage` produced, from hashes that came back on a form.

    Only hashes whose file is actually on disk are accepted: without that
    check a crafted request could register an article row for bytes the
    system has never seen.
    """
    staged: list[Staged] = []
    for sha256 in sha256s:
        if not store.exists(sha256):
            continue
        article, created = data.find_or_create_article(database, sha256)
        if created:  # nothing on disk should be unknown to the database
            continue
        staged.append(
            Staged(
                original_name=article.original_name or "arquivo.pdf",
                article_id=article.id,
                sha256=sha256,
                page_count=article.page_count or 0,
            )
        )
    return staged


def enrol(
    database: Database,
    review_id: int,
    staged: Sequence[Staged],
    *,
    extractor: str,
    extractor_version: str,
) -> list[Accepted]:
    """Put staged articles into a review and queue the work each one needs.

    This is the half that costs money, and the half RF-18 gates.
    """
    accepted: list[Accepted] = []

    for item in staged:
        # If this PDF has been read before with the same extractor, its text is
        # already there and only the judging is left to do.
        document = data.find_document_by_extractor(
            database, item.article_id, extractor, extractor_version
        )
        attached = data.attach_article(
            database, review_id, item.article_id, state=ArticleState.QUEUED
        )
        if attached:
            if document is not None:
                data.set_article_state(
                    database,
                    review_id,
                    item.article_id,
                    ArticleState.QUEUED,
                    document_id=document.id,
                )
            if extractor == "mineru" and document is not None:
                data.set_article_state(
                    database,
                    review_id,
                    item.article_id,
                    ArticleState.PARTIAL,
                    document_id=document.id,
                )
            else:
                data.enqueue(
                    database,
                    TaskKind.EXTRACT if document is None else TaskKind.JUDGE,
                    review_id=review_id,
                    article_id=item.article_id,
                    extraction_version=extractor_version if extractor == "mineru" else None,
                )

        accepted.append(
            Accepted(
                original_name=item.original_name,
                article_id=item.article_id,
                sha256=item.sha256,
                page_count=item.page_count,
                already_in_review=not attached,
                reused_extraction=document is not None,
            )
        )

    return accepted


def receive(
    database: Database,
    store: PdfStore,
    review_id: int,
    files: Sequence[tuple[str, bytes]],
    *,
    extractor: str,
    extractor_version: str,
) -> Outcome:
    """The whole gesture, for a batch small enough not to need confirming."""
    staged, refused = stage(database, store, files)
    accepted = enrol(
        database, review_id, staged, extractor=extractor, extractor_version=extractor_version
    )
    return Outcome(accepted=accepted, refused=refused)
