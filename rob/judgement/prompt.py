"""Build the instructions and messages used for risk-of-bias assessment."""

import hashlib
import json
import os
from pathlib import Path

from rob.domain import Domain
from rob.judgement.contracts import response_schema
from rob.judgement.input import ArticleInput
from rob.model.client import Message

PROMPTS = Path(__file__).parent / "prompts"


def instruction(text: str | None = None) -> str:
    """Append the shared response contract to the selected or explicitly supplied text."""
    if text is None:
        template = os.environ.get("ROB_PROMPT_TEMPLATE", "structured")
        if template not in {"base", "structured"}:
            raise ValueError("ROB_PROMPT_TEMPLATE deve ser base ou structured.")
        text = (PROMPTS / f"{template}.txt").read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError("As instruções de julgamento não podem estar vazias.")
    return text + "\nResponse JSON schema:\n" + json.dumps(response_schema(), ensure_ascii=False)


def prompt_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def messages(
    article: ArticleInput,
    scope: str,
    domains: list[Domain],
    *,
    system_instruction: str | None = None,
) -> list[Message]:
    # JSON escaping prevents article text from breaking the segment envelope.
    payload = {
        "input_version": article.version,
        "markdown_sha256": article.markdown_sha256,
        "manifest_sha256": article.manifest_sha256,
        "extractor": article.extractor,
        "extractor_version": article.extractor_version,
        "coverage": "full",
        "assessment_scope": scope or "Outcome/time point not specified",
        "requested_domains": [str(d) for d in domains],
        "article_data": [{"segment_id": s.id, "text": s.text} for s in article.segments],
        "images": [image.descriptor() for image in article.images],
        "image_selection": "all_preserved_assets",
    }
    return [
        Message("system", instruction() if system_instruction is None else system_instruction),
        Message(
            "user",
            json.dumps(payload, ensure_ascii=False),
            tuple(image.attachment() for image in article.images),
        ),
    ]
