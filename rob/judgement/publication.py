"""Shared judgement inserts inside a transaction owned by the caller."""

import json
import sqlite3

from rob import data
from rob.judgement.contracts import Answer
from rob.judgement.images import locate_image
from rob.judgement.input import ArticleInput, locate


def insert_answer(
    connection: sqlite3.Connection,
    run_id: int,
    document_id: int,
    article: ArticleInput,
    answer: Answer,
) -> None:
    """Persist evidence and seven-domain answers without committing or closing a run."""
    for assessment in answer.assessments:
        evidence = [locate(article, c.segment_id, c.quote) for c in assessment.citations]
        primary = next((e for e in evidence if e["located"]), None)
        location = primary["locations"][0] if primary else {}
        evidence.extend(
            locate_image(article.images, v.image_id, v.observation)
            for v in assessment.visual_evidence
        )
        cursor = connection.execute(
            "INSERT INTO machine_judgement "
            "(run_id,document_id,domain,judgement,justification,"
            "quote,evidence_located,similarity,match,start_char,end_char,page,created_at,"
            "missing_information) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                run_id,
                document_id,
                str(assessment.domain),
                str(assessment.judgement),
                assessment.justification,
                primary["quote"] if primary else (evidence[0]["quote"] if evidence else None),
                int(primary is not None),
                1.0 if primary else 0.0,
                "exact" if primary else "absent",
                location.get("start"),
                location.get("end"),
                location.get("page"),
                data.now(),
                json.dumps(assessment.missing_information),
            ),
        )
        connection.executemany(
            "INSERT INTO prompt_evidence (machine_judgement_id,ordinal,evidence_json) "
            "VALUES (?,?,?)",
            [
                (cursor.lastrowid, i, json.dumps(e, ensure_ascii=False))
                for i, e in enumerate(evidence)
            ],
        )
