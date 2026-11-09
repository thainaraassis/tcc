"""Adjudication contract tests using synthetic text only; no API or corpus access."""

import json
from copy import deepcopy
from dataclasses import FrozenInstanceError, replace

import pytest
from pydantic import ValidationError

from rob.domain import Domain, Judgement
from rob.judgement.contracts import Answer
from rob.judgement.images import ArticleImage
from rob.judgement.input import ArticleInput, segment_markdown
from rob.judgement.multi_agent_contracts import (
    MAX_ADJUDICATION_CHARACTERS,
    AdjudicationContext,
    DomainAdjudication,
    SubmitAdjudication,
    adjudication_tool_schemas,
)
from rob.judgement.multi_agent_review import (
    AdjudicationGate,
    check_adjudication,
    input_digest,
    make_context,
)
from rob.judgement.prompt import prompt_hash
from rob.judgement.single_agent_review import check_assessment
from rob.judgement.single_agent_tools import tool_schemas
from rob.model.cache import canonical_json

QUOTE = "Synthetic participants were assigned using a computer generated random sequence."


@pytest.fixture
def adjudication():
    text = "# Synthetic study\n\n" + QUOTE
    article = ArticleInput(
        text,
        prompt_hash(text),
        "synthetic-manifest",
        "synthetic",
        "v1",
        segment_markdown(text),
        [],
    )
    segment = article.segments[-1].id
    draft = {
        "assessment": {
            str(d): {
                "citations": [{"segment_id": segment, "quote": QUOTE}],
                "visual_evidence": [],
                "judgement": "unclear",
                "justification": "Exemplo sintético para verificar o contrato, sem valor clínico.",
                "missing_information": ["Informações insuficientes neste exemplo sintético."],
            }
            for d in Domain
        },
        "review": {
            str(d): {
                "evidence_review": "Trecho sintético conferido; não se avalia correção clínica.",
                "resolution": "Categoria conservada somente para exercitar o contrato.",
                "considered_segment_ids": [segment],
                "considered_image_ids": [],
            }
            for d in Domain
        },
    }
    ids = {s.id for s in article.segments}
    answer, report = check_assessment(
        article, canonical_json(draft["assessment"]), ids, tool_format=True
    )
    assert report["can_submit"] and answer is not None
    context = make_context(article, "Desfecho sintético aos seis meses", (answer, answer))
    return article, ids, draft, context


def check_case(case, draft=None):
    article, ids, original, context = case
    return check_adjudication(
        article, canonical_json(original if draft is None else draft), ids, context
    )


def test_valid_package_roundtrips_without_changing_evidence(adjudication):
    article, ids, draft, context = adjudication
    candidate, report = check_case(adjudication)
    assert candidate and report["can_submit"]
    assert report["support"] == "not_assessed"
    assert report["assessment_report"]["support"] == "not_assessed"
    package = candidate.package()
    assert package["input_sha256"] == input_digest(article, context.scope)
    assert package["candidate_hashes"] == list(context.candidate_hashes)
    assert package["review"] == draft["review"]
    assert candidate.candidate_sha256 == prompt_hash(candidate.package_json)
    assert candidate.answer().assessments[0].citations[0].quote == QUOTE
    assert json.loads(candidate.draft_json()) == draft
    assert report["assessment_sha256"] == prompt_hash(
        canonical_json(candidate.answer().model_dump())
    )
    # The shared verifier receives the same assessment; the only replacement is guidance.
    _, shared = check_assessment(
        article, canonical_json(draft["assessment"]), ids, tool_format=True
    )
    nested = report["assessment_report"]
    assert {k: v for k, v in nested.items() if k != "message"} == {
        k: v for k, v in shared.items() if k != "message"
    }


@pytest.mark.parametrize("half", ["assessment", "review"])
@pytest.mark.parametrize("change", ["missing", "extra", "null", "array"])
def test_both_halves_require_exactly_seven_domain_objects(adjudication, half, change):
    draft = adjudication[2]
    if change == "missing":
        del draft[half]["D7"]
    elif change == "extra":
        draft[half]["D8"] = deepcopy(draft[half]["D1"])
    elif change == "null":
        draft[half]["D7"] = None
    else:
        draft[half] = list(draft[half].values())
    candidate, report = check_case(adjudication)
    assert candidate is None and not report["can_submit"]
    assert report["issues"]["schema_errors"]


@pytest.mark.parametrize(
    "field", ["citations", "visual_evidence", "judgement", "justification", "missing_information"]
)
def test_every_assessment_field_must_be_explicit(adjudication, field):
    del adjudication[2]["assessment"]["D1"][field]
    candidate, report = check_case(adjudication)
    assert candidate is None and report["issues"]["schema_errors"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("evidence_review", ""),
        ("resolution", " \n "),
        ("resolution", "x" * 2001),
        ("resolution", 12),
        ("considered_segment_ids", None),
        ("considered_segment_ids", ["x", "x"]),
        ("considered_image_ids", ["i", "i"]),
        ("considered_segment_ids", [str(i) for i in range(25)]),
        ("considered_image_ids", [True]),
        ("considered_segment_ids", ["x" * 81]),
    ],
)
def test_review_limits_and_types_are_enforced_locally(adjudication, field, value):
    adjudication[2]["review"]["D1"][field] = value
    candidate, report = check_case(adjudication)
    assert candidate is None and report["issues"]["schema_errors"]


@pytest.mark.parametrize("level", ["top", "assessment", "review"])
def test_model_cannot_supply_extra_controller_fields(adjudication, level):
    draft = adjudication[2]
    target = draft if level == "top" else draft[level]["D1"]
    target["input_sha256"] = "0" * 64
    candidate, report = check_case(adjudication)
    assert candidate is None and report["issues"]["schema_errors"]


@pytest.mark.parametrize("quote", ["too short", "not " + QUOTE, QUOTE.replace("random", "ordered")])
def test_bad_quotations_block_without_silent_repair(adjudication, quote):
    draft = adjudication[2]
    draft["assessment"]["D1"]["citations"][0]["quote"] = quote
    before = deepcopy(draft)
    candidate, report = check_case(adjudication)
    assert candidate is None and report["issues"]["assessment_invalid"]
    assert report["assessment_report"]["issues"]["unverified_citations"]
    assert report["assessment_report"]["citation_repairs"]
    assert draft == before


@pytest.mark.parametrize("field", ["considered_segment_ids", "considered_image_ids"])
def test_unknown_review_sources_block(adjudication, field):
    adjudication[2]["review"]["D4"][field] = ["not-supplied"]
    candidate, report = check_case(adjudication)
    assert candidate is None and "D4" in report["issues"]["review_references"]


def test_review_ids_do_not_replace_final_evidence(adjudication):
    for row in adjudication[2]["assessment"].values():
        row["citations"] = []
    candidate, report = check_case(adjudication)
    assert candidate and report["can_submit"]
    assert all(a.judgement == Judgement.UNCLEAR for a in candidate.answer().assessments)
    for domain in report["assessment_report"]["domains"]:
        assert {w["code"] for w in domain["warnings"]} == {"no_evidence"}
        assert domain["support"] == "not_assessed"


def test_unlocated_quote_is_warning_not_rejection(adjudication):
    candidate, report = check_case(adjudication)
    assert candidate
    assert report["assessment_report"]["domains"][0]["warnings"][0]["code"] == "unlocated"


@pytest.mark.parametrize("category", ["low", "high", "unclear"])
def test_validation_does_not_force_agreement_or_assign_clinical_labels(adjudication, category):
    adjudication[2]["assessment"]["D1"]["judgement"] = category
    candidate, report = check_case(adjudication)
    assert candidate and report["can_submit"]
    assert str(candidate.answer().assessments[0].judgement) == category
    assert report["support"] == "not_assessed"


def test_invalid_clinical_category_is_rejected(adjudication):
    adjudication[2]["assessment"]["D1"]["judgement"] = "some concerns"
    candidate, report = check_case(adjudication)
    assert candidate is None and report["issues"]["assessment_invalid"]


def test_canonical_hash_is_independent_of_json_object_key_order(adjudication):
    baseline, _ = check_case(adjudication)
    draft = adjudication[2]
    reordered = {
        "review": dict(reversed(draft["review"].items())),
        "assessment": dict(reversed(draft["assessment"].items())),
    }
    candidate, _ = check_case(adjudication, reordered)
    assert candidate and baseline and candidate == baseline


def test_supplied_image_is_valid_but_observation_not_certified(adjudication):
    article, ids, draft, context = adjudication
    image = ArticleImage(
        "img1", "synthetic.png", "synthetic.png", "0" * 64, "image/png", 1, 1, 0, []
    )
    article = replace(article, images=[image])
    context = context.model_copy(update={"input_sha256": input_digest(article, context.scope)})
    draft["review"]["D1"]["considered_image_ids"] = ["img1"]
    draft["assessment"]["D1"]["visual_evidence"] = [
        {"image_id": "img1", "observation": "Observação sintética não validada semanticamente."}
    ]
    candidate, report = check_adjudication(article, canonical_json(draft), ids, context)
    assert candidate
    evidence = report["assessment_report"]["domains"][0]["visual_evidence"][0]
    assert evidence["image_sha256"] == image.sha256 and evidence["support"] == "not_assessed"
    draft["assessment"]["D1"]["visual_evidence"][0]["image_id"] = "other"
    candidate, report = check_adjudication(article, canonical_json(draft), ids, context)
    assert candidate is None and report["issues"]["assessment_invalid"]


@pytest.mark.parametrize(
    "raw",
    [
        "{",
        "null",
        "[]",
        '{"assessment":NaN,"review":{}}',
        '{"assessment":{},"assessment":{},"review":{}}',
        '{"assessment":{"D1":{},"D1":{}},"review":{}}',
        '{"assessment":{},"review":{"D1":{"resolution":"a","resolution":"b"}}}',
        "[" * 2000 + "]" * 2000,
    ],
)
def test_malformed_and_duplicate_json_is_rejected(adjudication, raw):
    article, ids, _, context = adjudication
    candidate, report = check_adjudication(article, raw, ids, context)
    assert candidate is None and report["issues"] and not report["can_submit"]


def test_size_guards_apply_before_hashing(adjudication):
    article, ids, draft, context = adjudication
    candidate, report = check_adjudication(
        article, " " * (MAX_ADJUDICATION_CHARACTERS + 1), ids, context
    )
    assert candidate is None and report["issues"]["arguments_too_large"]
    # Both fields are individually within shared limits, but the assessment exceeds its cap.
    for row in draft["assessment"].values():
        row["justification"] = "a" * 12000
        row["missing_information"] = ["b" * 12000]
    candidate, report = check_case(adjudication)
    assert candidate is None and report["issues"]["assessment_too_large"]


def test_hash_binds_review_scope_source_order_and_input(adjudication):
    article, ids, draft, context = adjudication
    baseline, _ = check_case(adjudication)
    assert baseline
    draft["review"]["D1"]["resolution"] = "Justificativa de revisão alterada."
    altered, _ = check_case(adjudication)
    assert altered and altered.candidate_sha256 != baseline.candidate_sha256
    assert altered.answer() == baseline.answer()
    digests = {baseline.candidate_sha256, altered.candidate_sha256}
    for changed_context in [
        context.model_copy(update={"candidate_hashes": ("1" * 64, "2" * 64)}),
        context.model_copy(update={"candidate_hashes": ("2" * 64, "1" * 64)}),
        context.model_copy(
            update={
                "scope": "Outro momento",
                "input_sha256": input_digest(article, "Outro momento"),
            }
        ),
    ]:
        candidate, report = check_adjudication(article, canonical_json(draft), ids, changed_context)
        assert report["can_submit"] and candidate
        assert candidate.candidate_sha256 not in digests
        digests.add(candidate.candidate_sha256)
    candidate, report = check_adjudication(
        replace(article, manifest_sha256="different"), canonical_json(draft), ids, context
    )
    assert candidate is None and report["issues"]["input_mismatch"]
    with pytest.raises(ValueError, match="segmentos"):
        input_digest(replace(article, markdown="changed"), context.scope)


def test_context_requires_complete_checked_candidates(adjudication):
    article, _, _, context = adjudication
    candidate, _ = check_case(adjudication)
    answer = candidate.answer()
    partial = Answer(assessments=answer.assessments[:2])
    with pytest.raises(ValueError, match="candidatas completas"):
        make_context(article, context.scope, (answer, partial))
    answer.assessments[0].citations[0].quote = "invented"
    with pytest.raises(ValueError, match="candidatas completas"):
        make_context(article, context.scope, (answer, answer))


def test_gate_check_then_later_confirmation_returns_detached_immutable_package(adjudication):
    article, ids, draft, context = adjudication
    gate = AdjudicationGate(article, ids, context)
    report = gate.check(canonical_json(draft), response_index=1)
    digest = report["candidate_sha256"]
    # None of these caller-owned mutations can modify the cleared object.
    draft["review"]["D1"]["resolution"] = "Mutação externa."
    report["assessment_report"]["domains"].clear()
    ids.clear()
    article.blocks.append({"type": "injected"})
    confirmed, result = gate.confirm(canonical_json({"candidate_sha256": digest}), response_index=2)
    assert confirmed and result["can_submit"]
    assert confirmed.package()["review"]["D1"]["resolution"] != "Mutação externa."
    detached = confirmed.package()
    detached["review"].clear()
    assert len(confirmed.package()["review"]) == 7
    with pytest.raises(FrozenInstanceError):
        confirmed.package_json = "tampered"
    duplicate, report = gate.confirm(canonical_json({"candidate_sha256": digest}), response_index=3)
    assert duplicate is None and report["issues"]["check_required"]


@pytest.mark.parametrize("confirmation_index", [0, 1, True])
def test_confirmation_must_be_in_later_response(adjudication, confirmation_index):
    article, ids, draft, context = adjudication
    gate = AdjudicationGate(article, ids, context)
    report = gate.check(canonical_json(draft), response_index=1)
    candidate, report = gate.confirm(
        canonical_json({"candidate_sha256": report["candidate_sha256"]}),
        response_index=confirmation_index,
    )
    assert candidate is None and report["issues"]["invalid_response_order"]


@pytest.mark.parametrize("new_draft", ["malformed", "changed"])
def test_any_new_check_revokes_previous_candidate(adjudication, new_draft):
    article, ids, draft, context = adjudication
    gate = AdjudicationGate(article, ids, context)
    first = gate.check(canonical_json(draft), response_index=1)
    draft["review"]["D7"]["resolution"] = "Nova resolução."
    second = gate.check(
        "{" if new_draft == "malformed" else canonical_json(draft), response_index=2
    )
    assert first["candidate_sha256"] != second["candidate_sha256"]
    candidate, report = gate.confirm(
        canonical_json({"candidate_sha256": first["candidate_sha256"]}), response_index=3
    )
    assert candidate is None and report["issues"]["check_required"]


def test_repair_can_be_checked_and_confirmed_after_failure(adjudication):
    article, ids, draft, context = adjudication
    gate = AdjudicationGate(article, ids, context)
    broken = deepcopy(draft)
    broken["assessment"]["D1"]["citations"][0]["quote"] = "not evidence"
    assert not gate.check(canonical_json(broken), response_index=1)["can_submit"]
    report = gate.check(canonical_json(draft), response_index=2)
    candidate, report = gate.confirm(
        canonical_json({"candidate_sha256": report["candidate_sha256"]}), response_index=3
    )
    assert candidate and report["can_submit"]


@pytest.mark.parametrize(
    "bad_submission", ["missing_check", "wrong_hash", "extra", "extra_small", "duplicate"]
)
def test_confirmation_rejects_wrong_or_unchecked_content(adjudication, bad_submission):
    article, ids, draft, context = adjudication
    gate = AdjudicationGate(article, ids, context)
    report = gate.check(canonical_json(draft), response_index=1)
    digest = report["candidate_sha256"]
    raw = canonical_json({"candidate_sha256": digest})
    if bad_submission == "missing_check":
        gate = AdjudicationGate(article, ids, context)
    elif bad_submission == "wrong_hash":
        raw = canonical_json({"candidate_sha256": "0" * 64})
    elif bad_submission == "extra":
        raw = canonical_json({"candidate_sha256": digest, "assessment": draft["assessment"]})
    elif bad_submission == "extra_small":
        raw = canonical_json({"candidate_sha256": digest, "extra": True})
    else:
        raw = '{"candidate_sha256":"' + digest + '","candidate_sha256":"' + digest + '"}'
    candidate, report = gate.confirm(raw, response_index=2)
    assert candidate is None and report["issues"]["check_required"]
    # Even a subsequent correct hash cannot revive a revoked confirmation.
    candidate, report = gate.confirm(canonical_json({"candidate_sha256": digest}), response_index=3)
    assert candidate is None and report["issues"]["check_required"]


def test_separate_gates_do_not_share_cleared_candidates(adjudication):
    article, ids, draft, context = adjudication
    first = AdjudicationGate(article, ids, context)
    other = AdjudicationGate(article, ids, context)
    report = first.check(canonical_json(draft), response_index=1)
    candidate, report = other.confirm(
        canonical_json({"candidate_sha256": report["candidate_sha256"]}), response_index=2
    )
    assert candidate is None and not report["can_submit"]


@pytest.mark.parametrize("digest", ["", "z" * 64, "A" * 64, "0" * 63, "0" * 64 + "\n"])
def test_hash_fields_are_exact_lowercase_sha256(digest):
    with pytest.raises(ValidationError):
        SubmitAdjudication(candidate_sha256=digest)
    with pytest.raises(ValidationError):
        AdjudicationContext(input_sha256=digest, candidate_hashes=("0" * 64, "0" * 64), scope="")


def test_provider_schemas_keep_required_domain_keys_and_preserve_single_agent():
    single = tool_schemas()
    snapshot = canonical_json(single)
    tools = adjudication_tool_schemas()
    assert tools[:3] == single[:3]
    schemas = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
    assert set(schemas) == {
        "search_article",
        "read_segments",
        "verify_citations",
        "check_adjudication",
        "submit_adjudication",
    }
    check = schemas["check_adjudication"]
    assert set(check["required"]) == {"assessment", "review"}
    for half in ("assessment", "review"):
        assert set(check["properties"][half]["required"]) == set(Domain)
    assert set(check["properties"]["review"]["properties"]["D1"]["required"]) == set(
        DomainAdjudication.model_fields
    )
    assert schemas["submit_adjudication"]["required"] == ["candidate_sha256"]
    wire = canonical_json(tools)
    for omitted in ("$ref", "$defs", "maxLength", "maxItems", "maximum", "default"):
        # Descriptions may explain defaults; unsupported schema keys must stay absent.
        assert f'"{omitted}":' not in wire
    check["properties"]["assessment"]["properties"]["D1"].clear()
    assert canonical_json(tool_schemas()) == snapshot
    assert adjudication_tool_schemas()[3]["function"]["parameters"] != check
