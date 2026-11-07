"""Local adjudication checks and immutable confirmation; no network or publication."""

import json
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from rob.domain import Domain
from rob.judgement.contracts import Answer
from rob.judgement.input import ArticleInput, segment_markdown
from rob.judgement.multi_agent_contracts import (
    MAX_ADJUDICATION_CHARACTERS,
    MAX_ASSESSMENT_CHARACTERS,
    AdjudicationContext,
    AdjudicationDraft,
    SubmitAdjudication,
)
from rob.judgement.prompt import prompt_hash
from rob.judgement.single_agent_review import _unique_object, check_assessment
from rob.model.cache import canonical_json

OUTPUT_VERSION = "adjudication-output-v1"


def technical_projection(report: dict[str, Any]) -> dict[str, Any]:
    """Keep validation facts, excluding delivery instructions and controller state."""
    projection: dict[str, Any] = json.loads(
        canonical_json(
            {
                k: report[k]
                for k in ("can_submit", "assessment_sha256", "issues", "domains", "support")
                if k in report
            }
        )
    )
    return projection


def compare_answers(first: Answer, second: Answer) -> dict[str, Any]:
    """Describe observable changes; equality never implies clinical correctness."""
    left = {str(a.domain): a.model_dump(mode="json") for a in first.assessments}
    right = {str(a.domain): a.model_dump(mode="json") for a in second.assessments}
    result = {}
    for domain in Domain:
        a, b = left[domain], right[domain]
        changes = {}
        for field in ("citations", "visual_evidence"):
            before = {canonical_json(item) for item in a[field]}
            after = {canonical_json(item) for item in b[field]}
            changes[field] = {
                "removed": [json.loads(item) for item in sorted(before - after)],
                "added": [json.loads(item) for item in sorted(after - before)],
            }
            id_field = "segment_id" if field == "citations" else "image_id"
            before_ids = {item[id_field] for item in a[field]}
            after_ids = {item[id_field] for item in b[field]}
            changes[field]["removed_ids"] = sorted(before_ids - after_ids)
            changes[field]["added_ids"] = sorted(after_ids - before_ids)
        result[str(domain)] = {
            "first_judgement": a["judgement"],
            "second_judgement": b["judgement"],
            "same_fields": {
                field: a[field] == b[field]
                for field in (
                    "judgement",
                    "justification",
                    "missing_information",
                    "citations",
                    "visual_evidence",
                )
            },
            "evidence_changes": changes,
        }
    return result


def final_comparison(first: Answer, second: Answer, final: Answer) -> dict[str, Any]:
    """Compare reviewer A, reviewer B and final; roles here are execution order."""
    to_final = compare_answers(first, final), compare_answers(second, final)
    result = {}
    for domain in Domain:
        a = to_final[0][domain]["first_judgement"]
        b = to_final[1][domain]["first_judgement"]
        chosen = to_final[0][domain]["second_judgement"]
        if a == b:
            classification = "kept_agreement" if chosen == a else "changed_agreement"
        else:
            classification = (
                "selected_a" if chosen == a else "selected_b" if chosen == b else "selected_neither"
            )
        result[str(domain)] = {
            "classification": classification,
            "reviewer_a_judgement": a,
            "reviewer_b_judgement": b,
            "final_judgement": chosen,
            "initial_agreement": a == b,
            "matches_a": chosen == a,
            "matches_b": chosen == b,
            "reviewer_a_to_final": to_final[0][domain],
            "reviewer_b_to_final": to_final[1][domain],
        }
    return result


def _invalid_constant(value: str) -> None:
    raise ValueError("Constante inválida no JSON.")


def _parse(raw: str) -> Any:
    return json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)


def input_digest(article: ArticleInput, scope: str) -> str:
    """Bind the full saved input and scope without run IDs or timestamps."""
    if (
        prompt_hash(article.markdown) != article.markdown_sha256
        or segment_markdown(article.markdown) != article.segments
    ):
        raise ValueError("O texto não corresponde aos segmentos registrados.")
    return prompt_hash(
        canonical_json(
            {
                "article": json.loads(article.snapshot()),
                "scope": scope,
                "domains": [str(d) for d in Domain],
            }
        )
    )


def make_context(
    article: ArticleInput, scope: str, candidates: tuple[Answer, Answer]
) -> AdjudicationContext:
    """Recheck the two candidates in presentation order before binding their hashes.

    The orchestrator must additionally establish that both participants confirmed
    these candidates. Validation alone is not a participant's confirmation.
    """
    hashes = []
    for candidate in candidates:
        _, report = check_assessment(
            article, canonical_json(candidate.model_dump()), {s.id for s in article.segments}
        )
        if not report["can_submit"]:
            raise ValueError("A adjudicação exige duas candidatas completas e checadas.")
        hashes.append(report["assessment_sha256"])
    if len(hashes) != 2:
        raise ValueError("A adjudicação exige exatamente duas candidatas.")
    return AdjudicationContext(
        input_sha256=input_digest(article, scope),
        candidate_hashes=(hashes[0], hashes[1]),
        scope=scope,
    )


@dataclass(frozen=True)
class CheckedAdjudication:
    """Store immutable canonical bytes; return detached objects to callers."""

    package_json: str
    candidate_sha256: str

    def package(self) -> dict[str, Any]:
        value: dict[str, Any] = json.loads(self.package_json)
        return value

    def answer(self) -> Answer:
        return Answer.model_validate(self.package()["assessment"])

    def draft_json(self) -> str:
        package = self.package()
        return canonical_json(
            {
                "assessment": {
                    a["domain"]: {k: v for k, v in a.items() if k != "domain"}
                    for a in package["assessment"]["assessments"]
                },
                "review": package["review"],
            }
        )


def _report() -> dict[str, Any]:
    return {
        "can_submit": False,
        "candidate_sha256": None,
        "assessment_sha256": None,
        "issues": {},
        "assessment_report": None,
        "support": "not_assessed",
        "message": (
            "Confira a avaliação e o registro dos sete domínios. Alterações exigem nova "
            "check_adjudication. Após can_submit=true, confirme somente candidate_sha256 "
            "com submit_adjudication em resposta posterior. A checagem não comprova "
            "sustentação clínica."
        ),
    }


def check_adjudication(
    article: ArticleInput,
    raw: str,
    available_ids: set[str],
    context: AdjudicationContext,
) -> tuple[CheckedAdjudication | None, dict[str, Any]]:
    """Validate both halves without correcting text or inferring clinical support."""
    report = _report()
    issues = report["issues"]
    if len(raw) > MAX_ADJUDICATION_CHARACTERS:
        issues["arguments_too_large"] = True
        return None, report
    if input_digest(article, context.scope) != context.input_sha256:
        issues["input_mismatch"] = True
        return None, report
    try:
        draft = AdjudicationDraft.model_validate(_parse(raw))
    except ValidationError as exc:
        issues["schema_errors"] = [
            {"field": e["loc"], "type": e["type"]} for e in exc.errors(include_input=False)[:20]
        ]
        return None, report
    except (ValueError, RecursionError):
        issues["invalid_json"] = True
        return None, report
    assessment_raw = canonical_json(draft.assessment)
    if len(assessment_raw) > MAX_ASSESSMENT_CHARACTERS:
        issues["assessment_too_large"] = True
        return None, report
    available = available_ids & {s.id for s in article.segments}
    answer, assessment_report = check_assessment(
        article, assessment_raw, available, tool_format=True
    )
    # Preserve the shared checker. Its report is nested; only delivery guidance changes.
    assessment_report["message"] = report["message"]
    report["assessment_report"] = assessment_report
    report["assessment_sha256"] = assessment_report["assessment_sha256"]
    if not assessment_report["can_submit"]:
        issues["assessment_invalid"] = True
    images = {image.id for image in article.images}
    for domain, review in draft.review.items():
        unknown_segments = set(review.considered_segment_ids) - available
        unknown_images = set(review.considered_image_ids) - images
        if unknown_segments or unknown_images:
            issues.setdefault("review_references", {})[domain] = {
                "unavailable_segment_ids": sorted(unknown_segments),
                "unknown_image_ids": sorted(unknown_images),
            }
    if issues:
        return None, report
    assert answer is not None
    package_json = canonical_json(
        {
            "package_version": OUTPUT_VERSION,
            "input_sha256": context.input_sha256,
            "candidate_hashes": list(context.candidate_hashes),
            "assessment": answer.model_dump(mode="json"),
            "review": {str(d): draft.review[str(d)].model_dump() for d in Domain},
        }
    )
    candidate = CheckedAdjudication(package_json, prompt_hash(package_json))
    report.update(can_submit=True, candidate_sha256=candidate.candidate_sha256)
    return candidate, report


class AdjudicationGate:
    """Own the last cleared candidate for one conversation, never a shared cache.

    Response indices come from the controller's model-call counter. A delivery
    tool must run alone in its response; batch enforcement belongs to the session.
    Checkpoints and publication belong to the orchestrator, not this validator.
    """

    def __init__(
        self, article: ArticleInput, available_ids: set[str], context: AdjudicationContext
    ) -> None:
        self._article = ArticleInput.restore(article.snapshot())
        self._available_ids = frozenset(available_ids)
        self._context = context
        self._candidate: CheckedAdjudication | None = None
        self._last_response = -1

    def invalidate(self) -> None:
        """Revoke a cleared candidate after an invalid session-level delivery."""
        self._candidate = None

    def _advance(self, response_index: int) -> bool:
        if type(response_index) is not int or response_index < 1:
            return False
        if response_index <= self._last_response:
            return False
        self._last_response = response_index
        return True

    def check(self, raw: str, *, response_index: int) -> dict[str, Any]:
        self._candidate = None
        if not self._advance(response_index):
            report = _report()
            report["issues"]["invalid_response_order"] = True
            return report
        self._candidate, report = check_adjudication(
            self._article, raw, set(self._available_ids), self._context
        )
        return report

    def confirm(
        self, raw: str, *, response_index: int
    ) -> tuple[CheckedAdjudication | None, dict[str, Any]]:
        candidate, self._candidate = self._candidate, None
        report = _report()
        if not self._advance(response_index):
            report["issues"]["invalid_response_order"] = True
            return None, report
        try:
            if len(raw) > 256:
                raise ValueError("Confirmação excede o limite.")
            submission = SubmitAdjudication.model_validate(_parse(raw))
        except (ValueError, RecursionError):
            report["issues"]["check_required"] = True
            return None, report
        if (
            candidate is None
            or submission.candidate_sha256 != candidate.candidate_sha256
            or prompt_hash(candidate.package_json) != candidate.candidate_sha256
        ):
            report["issues"]["check_required"] = True
            return None, report
        checked, report = check_adjudication(
            self._article, candidate.draft_json(), set(self._available_ids), self._context
        )
        if checked is None or checked.candidate_sha256 != candidate.candidate_sha256:
            report.update(can_submit=False, candidate_sha256=None)
            report["issues"]["check_required"] = True
            return None, report
        return checked, report
