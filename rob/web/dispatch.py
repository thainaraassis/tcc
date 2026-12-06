"""Starts the analysis of each article as soon as its PDF has been read.

The reviewer does not ask for it article by article: sending the PDF is the request.
"""

from __future__ import annotations

import asyncio
import logging

from rob import data
from rob.judgement.config import PromptConfig
from rob.judgement.service import budget, enqueue

logger = logging.getLogger(__name__)

# Read, never analysed, and not waiting on a failure the reviewer has to see first.
WAITING = (
    "SELECT ra.review_id,ra.article_id,COALESCE(o.outcome,'') outcome FROM review_article ra "
    "LEFT JOIN review_outcome o ON o.review_id=ra.review_id "
    "WHERE ra.state='partial' AND ra.document_id IS NOT NULL "
    "AND ra.run_id IS NULL AND ra.error_code IS NULL "
    "ORDER BY ra.added_at,ra.article_id"
)


def dispatch_once(database: data.Database, config: PromptConfig) -> int:
    """Queue the analysis of every article that is ready for it; return how many."""
    # Unsettled billing pauses new paid calls until someone checks it.
    if budget(database)["uncertain"]:
        return 0
    queued = 0
    for row in database.query(WAITING):
        try:
            enqueue(database, row["review_id"], row["article_id"], config, scope=row["outcome"])
            queued += 1
        except ValueError as exc:
            # Refused before any call was made; the message is already the reviewer's.
            with database.write() as connection:
                connection.execute(
                    "UPDATE review_article SET error_code='analysis_refused',error_detail=? "
                    "WHERE review_id=? AND article_id=?",
                    (str(exc), row["review_id"], row["article_id"]),
                )
    return queued


async def consume(database: data.Database, config: PromptConfig) -> None:
    while True:
        try:
            dispatch_once(database, config)
        except Exception:
            logger.exception("Automatic analysis dispatch failed")
        await asyncio.sleep(1)
