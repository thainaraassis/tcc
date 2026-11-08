"""Scripted factual-review scenarios test transport, not model comprehension."""

import json
from dataclasses import replace

import pytest
from test_multi_agent_flow import draft, events
from test_multi_agent_flow import flow as base_flow

from rob.domain import Domain, Judgement
from rob.judgement import multi_agent
from rob.judgement.contracts import CitationOutput
from rob.judgement.input import segment_markdown
from rob.judgement.prompt import prompt_hash
from rob.model.cache import canonical_json
from rob.model.client import ToolCall

flow = base_flow

SCENARIOS = [
    {
        "id": "same_category_conflicting_numbers",
        "domain": Domain.D5,
        "source": "At six months, 150 participants had been randomized and 90 were assessed: "
        "44 in group A and 46 in group B. Outcomes for the other 60 were not reported.",
        "a": "Foram avaliados 90 de 150 participantes; a perda foi de 30%.",
        "b": "Foram avaliados 90 de 150 participantes; a perda foi de 40%.",
        "final": "Foram avaliados 90 de 150; os 60 não avaliados correspondem a 40%. "
        "Faltam razões das perdas para avaliar seu impacto.",
        "review": "As categorias coincidem, mas A informa 30% e B, 40%. "
        "O trecho registra 60 de 150 não avaliados, sustentando 40% nesse momento.",
        "category": Judgement.UNCLEAR,
        "missing": ["Razões das perdas por grupo."],
    },
    {
        "id": "source_cannot_resolve_conflict",
        "domain": Domain.D5,
        "source": "Some participants missed the six-month assessment. The report does not "
        "give the number assessed, the number missing, or the reasons for missingness.",
        "a": "A perda aos seis meses foi de 15%.",
        "b": "A perda aos seis meses foi de 25%.",
        "final": "Há perdas aos seis meses, mas o relato não informa sua quantidade "
        "ou motivos. Não é possível resolver as porcentagens conflitantes.",
        "review": "A indica 15% e B, 25%, mas a fonte não fornece contagens. "
        "Nenhuma dessas porcentagens foi mantida como fato.",
        "category": Judgement.UNCLEAR,
        "missing": ["Contagens e razões das perdas por grupo aos seis meses."],
    },
    {
        "id": "supported_agreement_preserved",
        "domain": Domain.D1,
        "source": "An independent statistician generated the allocation sequence using "
        "computer-generated random numbers before recruitment began.",
        "a": "A sequência foi gerada por números aleatórios de computador.",
        "b": "A sequência foi gerada por números aleatórios de computador.",
        "final": "A sequência foi gerada por números aleatórios de computador, "
        "atendendo ao critério de geração aleatória.",
        "review": "Nenhum conflito factual relevante foi identificado. A fonte descreve "
        "números aleatórios de computador; não há motivo documental para mudar o acordo.",
        "category": Judgement.LOW,
        "missing": [],
    },
]


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s["id"])
async def test_factual_review_roundtrips_through_existing_flow(flow, scenario):
    """The mock supplies the resolution; a passing test is not evidence of LLM quality."""

    def add_source(article):
        text = article.markdown + "\n\n" + scenario["source"]
        return replace(
            article,
            markdown=text,
            markdown_sha256=prompt_hash(text),
            segments=segment_markdown(text),
        )

    def scripted_check(client, role, items, params):
        response = client.result("check", role, items, client.counts[role] - 1)
        payload = json.loads(response.tool_calls[0].arguments)
        payload["review"][str(scenario["domain"])] = {
            "evidence_review": scenario["review"],
            "resolution": scenario["final"],
            "considered_segment_ids": [client.case["source"].segments[-1].id],
            "considered_image_ids": [],
        }
        return replace(
            response,
            tool_calls=(ToolCall("factual-check", "check_adjudication", canonical_json(payload)),),
        )

    case = flow({"adjudicator": [scripted_check, "submit"]}, change_source=add_source)
    segment_id = case["source"].segments[-1].id
    for role, key in (("reviewer_a", "a"), ("reviewer_b", "b"), ("adjudicator", "final")):
        target = next(
            a for a in case["answers"][role].assessments if a.domain == scenario["domain"]
        )
        target.judgement = scenario["category"]
        target.justification = scenario[key]
        target.missing_information = scenario["missing"]
        target.citations = [CitationOutput(segment_id=segment_id, quote=scenario["source"])]
    packet = await multi_agent.evaluate(case["service"], case["id"])
    domain = str(scenario["domain"])
    candidates = events(case, "adjudication_input")[0]
    comparison = candidates["comparison"][domain]
    assert comparison["same_fields"]["judgement"] is True
    assert comparison["same_fields"]["justification"] is (scenario["a"] == scenario["b"])
    for candidate in candidates["candidates"]:
        target = next(a for a in candidate["assessment"]["assessments"] if a["domain"] == domain)
        assert target["justification"] in (scenario["a"], scenario["b"])
    assert draft(packet.answer())[domain]["justification"] == scenario["final"]
    assert packet.package()["review"][domain]["evidence_review"] == scenario["review"]
    assert len(case["client"].calls) == 6
    assert not events(case, "repair")
    adjudicator_request = next(
        items for role, items, _ in case["client"].calls if role == "adjudicator"
    )
    assert (
        adjudicator_request[0].content == multi_agent.build_definition()["adjudicator_instruction"]
    )


async def test_factual_error_is_not_misrepresented_as_semantic_validation(flow):
    """Exact citations do not make the existing gate an arithmetic/clinical judge."""
    case = flow()
    case["answers"]["adjudicator"].assessments[
        4
    ].justification = "Foram avaliados 90 de 150; os 60 não avaliados correspondem a 30%."
    packet = await multi_agent.evaluate(case["service"], case["id"])
    assert "30%" in draft(packet.answer())["D5"]["justification"]
    report = events(case, "adjudication_comparison")[0]["final_report"]
    assert report["support"] == "not_assessed"
