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


def instruction(text: str | None = None, *, single_agent: bool = False) -> str:
    """Append the shared response contract to the selected or explicitly supplied text."""
    if text is None:
        template = os.environ.get("ROB_PROMPT_TEMPLATE", "structured")
        if template not in {"base", "structured"}:
            raise ValueError("ROB_PROMPT_TEMPLATE deve ser base ou structured.")
        text = (PROMPTS / f"{template}.txt").read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError("As instruções de julgamento não podem estar vazias.")
    if single_agent:
        text = agent_rubric(text)
        text += "\n" + (PROMPTS / "single_agent.txt").read_text(encoding="utf-8")
        return text + (
            "\nTool argument contracts: follow the supplied function definitions. "
            "check_assessment takes exactly D1 through D7 as top-level keys. "
            "submit_assessment takes only assessment_sha256 from the last cleared report."
        )
    return text + "\nResponse JSON schema:\n" + json.dumps(response_schema(), ensure_ascii=False)


def agent_rubric(text: str) -> str:
    """Adapt delivery wording without changing the shared clinical criteria."""
    text = (
        text.replace(
            "Return only JSON conforming to the supplied schema.",
            "Prepare a complete draft with check_assessment, "
            "then confirm its hash with submit_assessment.",
        )
        .replace(
            "Do not request tools or supplement study facts with memories of other documents.",
            "Use only the supplied tools; do not supplement study facts with other documents.",
        )
        .replace(
            "Always include all six fields: domain, citations, visual_evidence, judgement,",
            "For each domain key, include all five fields: citations, visual_evidence, judgement,",
        )
        .replace(
            "has all six fields.",
            "has all five fields. The domain is the top-level key, not a field within its value.",
        )
    )
    return text


def prompt_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def messages(
    article: ArticleInput,
    scope: str,
    domains: list[Domain],
    *,
    system_instruction: str | None = None,
    navigation_only: bool = False,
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
    if navigation_only:
        # Retained only to reconstruct requests for immutable legacy job policies.
        payload.pop("article_data")
        payload["coverage"] = "navigation_only_full_markdown_available_via_tools"
        payload["segment_map"] = [
            {
                "segment_id": s.id,
                "characters": len(s.text),
                "heading": s.text.strip().splitlines()[0][:200]
                if s.text.lstrip().startswith("#")
                else None,
            }
            for s in article.segments
        ]
    return [
        Message("system", instruction() if system_instruction is None else system_instruction),
        Message(
            "user",
            json.dumps(payload, ensure_ascii=False),
            tuple(image.attachment() for image in article.images),
        ),
    ]
