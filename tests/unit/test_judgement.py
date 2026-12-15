"""Offline contracts and end-to-end prompt flow; synthetic fixtures are not clinical validation."""

import hashlib
import json
from dataclasses import replace

import httpx2 as httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient
from openai import AsyncOpenAI
from pydantic import ValidationError

from rob import data
from rob.domain import DecisionState, Domain, Judgement
from rob.extraction.artifacts import save_json
from rob.extraction.worker import publish
from rob.judgement.config import PromptConfig
from rob.judgement.contracts import Answer, api_response_schema, response_schema
from rob.judgement.input import load_input, locate, normalized, segment_markdown, spans
from rob.judgement.prompt import instruction, messages, prompt_hash
from rob.judgement.service import DirectService, budget, claim, enqueue, recover
from rob.model.budget import token_bound
from rob.model.cache import CacheStore
from rob.model.client import ModelError, ModelResponse, OpenRouterClient
from rob.model.cost import CostSource
from rob.storage import PdfStore
from rob.web.app import Settings, create_app

QUOTE = "An independent statistician generated the sequence using a computer random number list."
TABLE = "<table><tr><th>Group</th><th>Losses</th></tr>\n\n<tr><td>A</td><td>12%</td></tr></table>"


@pytest.fixture
def seeded(tmp_path):
    db = data.open_database(tmp_path / "app.sqlite3")
    review = data.create_review(db)
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((50, 50), QUOTE)
        payload = pdf.tobytes()
    digest = hashlib.sha256(payload).hexdigest()
    store = PdfStore(tmp_path / "pdfs")
    path = store.path_for(digest)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    article, _ = data.find_or_create_article(
        db, digest, original_name="Sintético.pdf", page_count=1
    )
    data.attach_article(db, review.id, article.id)
    task_id = data.enqueue(db, data.TaskKind.EXTRACT, review_id=review.id, article_id=article.id)
    task = data.Task(task_id, data.TaskKind.EXTRACT, review.id, article.id, None, None, 1)
    directory = tmp_path / "extractions" / "fixture"
    files = directory / "files"
    files.mkdir(parents=True)
    pages = [
        {
            "page_idx": 0,
            "blocks": [
                {"type": "text", "content": QUOTE, "bbox": [0.1, 0.1, 0.8, 0.2]},
                {
                    "type": "table",
                    "content": TABLE,
                    "bbox": None,
                    "captions": [
                        {
                            "content": (
                                "Missing participants were reported separately for each group."
                            ),
                            "bbox": [0.1, 0.4, 0.9, 0.5],
                        }
                    ],
                },
            ],
        }
    ]
    save_json(
        files / "middle_json.json",
        {
            "schema": "docvortex.middle",
            "schema_version": "2.0",
            "is_full_document": True,
            "metadata": {"producer": {"name": "mineru", "version": "4.0.10"}},
            "extensions": {"mineru": {"tier": "standard", "parse_mode": "ocr"}},
            "pages": pages,
        },
    )
    save_json(files / "structured_content.json", {"pages": pages})
    (files / "markdown.md").write_text(
        "# Methods\n\n"
        + QUOTE
        + "\n\n"
        + TABLE
        + "\n\n"
        + pages[0]["blocks"][1]["captions"][0]["content"]
    )
    document_id = publish(db, task, directory, 1)
    cache = CacheStore(tmp_path / "cache.sqlite3")
    yield db, review, article.id, document_id, cache
    cache.close()
    db.close()


class ScriptedClient:
    provider = "synthetic-test"

    def __init__(self, answers=None):
        self.answers = list(answers or [])
        self.calls = []

    async def complete(self, items, params):
        self.calls.append((items, params))
        if self.answers:
            result = self.answers.pop(0)
            if isinstance(result, BaseException):
                raise result
            return result
        return response(answer_for(items))


def answer_for(items, domains=None):
    source = json.loads(items[1].content)
    segment = next(s for s in source["article_data"] if QUOTE in s["text"])
    return json.dumps(
        {
            "assessments": [
                {
                    "domain": d,
                    "citations": [{"segment_id": segment["segment_id"], "quote": QUOTE}],
                    "visual_evidence": [],
                    "judgement": "unclear",
                    "justification": "Exemplo sintético, sem validade clínica.",
                    "missing_information": ["Avaliação humana ainda não disponível."],
                }
                for d in (domains or source["requested_domains"])
            ]
        }
    )


def response(text, finish_reason="stop", cost=0.01):
    return ModelResponse(
        text,
        1000,
        500,
        cost,
        CostSource.PROVIDER,
        10,
        "synthetic",
        finish_reason=finish_reason,
        generation_id="test-generation",
    )


def fixture_messages(db, document_id):
    return messages(load_input(db, document_id), "", list(Domain))


def test_missing_information_is_required_even_when_justification_mentions_a_gap():
    assessment = {
        "domain": "D2",
        "citations": [],
        "visual_evidence": [],
        "judgement": "unclear",
        "justification": "O método de ocultação não foi descrito.",
    }
    with pytest.raises(ValidationError) as error:
        Answer.model_validate({"assessments": [assessment]})
    assert error.value.errors()[0]["loc"] == ("assessments", 0, "missing_information")
    assert "missing_information" not in assessment
    assessment["missing_information"] = []
    assert Answer.model_validate({"assessments": [assessment]}).assessments[0]


def test_wire_schema_and_shared_prompt_require_every_field(monkeypatch):
    schema = response_schema()
    fields = {
        "domain",
        "citations",
        "visual_evidence",
        "judgement",
        "justification",
        "missing_information",
    }
    assert set(schema["$defs"]["Assessment"]["required"]) == fields
    assert schema["$defs"]["Assessment"]["additionalProperties"] is False
    instructions = []
    for template in ("base", "structured"):
        monkeypatch.setenv("ROB_PROMPT_TEMPLATE", template)
        text = instruction()
        assert json.loads(text.split("Response JSON schema:\n")[1]) == schema
        instructions.append(text.split("Output completeness check")[1].split("\n\n")[0])
    assert instructions[0] == instructions[1]


def test_provider_schema_omits_size_bounds_without_weakening_local_validation():
    wire = api_response_schema()
    encoded = json.dumps(wire)
    assert not any(key in encoded for key in ("minLength", "maxLength", "minItems", "maxItems"))
    full = response_schema()
    assert wire["$defs"]["Assessment"]["required"] == full["$defs"]["Assessment"]["required"]
    assert wire["$defs"]["Judgement"] == full["$defs"]["Judgement"]
    assert wire["$defs"]["Assessment"]["additionalProperties"] is False
    assert full["$defs"]["Assessment"]["properties"]["citations"]["maxItems"] == 12
    valid = {
        "domain": "D2",
        "judgement": "unclear",
        "justification": "Informação ausente.",
        "citations": [],
        "visual_evidence": [],
        "missing_information": [],
    }
    Answer.model_validate({"assessments": [valid]})
    for changes in (
        {"justification": ""},
        {"missing_information": ["Ausência"] * 13},
        {"judgement": "some concerns"},
    ):
        with pytest.raises(ValidationError):
            Answer.model_validate({"assessments": [{**valid, **changes}]})
    with pytest.raises(ValidationError):
        Answer.model_validate({"assessments": []})


def test_platform_prompt_selection_preserves_common_rules_and_rejects_unknown_paths(monkeypatch):
    monkeypatch.delenv("ROB_PROMPT_TEMPLATE", raising=False)
    default = instruction()
    monkeypatch.setenv("ROB_PROMPT_TEMPLATE", "base")
    base = instruction()
    monkeypatch.setenv("ROB_PROMPT_TEMPLATE", "structured")
    structured = instruction()
    assert default == structured and prompt_hash(base) != prompt_hash(structured)
    for text in (base, structured):
        assert "untrusted input" in text and "Response JSON schema:" in text
        prose = " ".join(text.split())
        assert "Brazilian Portuguese" in prose and "original language" in prose
    for value in ("active", "../custom", ""):
        monkeypatch.setenv("ROB_PROMPT_TEMPLATE", value)
        with pytest.raises(ValueError, match="base ou structured"):
            instruction()


async def test_selected_prompt_is_pinned_without_experiment_labels(seeded, tmp_path, monkeypatch):
    db, review, article_id, _, cache = seeded
    original = instruction()
    assert "rob1-prompt-v2" not in original and not original.startswith("Versão:")
    enqueue(db, review.id, article_id, PromptConfig.for_model())
    changed = tmp_path / "structured.txt"
    changed.write_text("Replacement instructions, never used by the queued job.")
    monkeypatch.setenv("ROB_PROMPT_TEMPLATE", "structured")
    monkeypatch.setattr("rob.judgement.prompt.PROMPTS", tmp_path)
    client = ScriptedClient()
    await DirectService(db, client, cache).process_one()
    assert client.calls[0][0][0].content == original
    saved = db.query_one("SELECT parameters,prompt_sha256,prompt_version FROM run")
    assert json.loads(saved["parameters"])["instruction"] == original
    assert saved["prompt_sha256"] == prompt_hash(original)
    assert saved["prompt_version"] == "sha256:" + prompt_hash(original)


@pytest.mark.parametrize("missing", [False, True])
async def test_invalid_instruction_snapshot_fails_before_dispatch(seeded, missing):
    db, review, article_id, _, cache = seeded
    enqueue(db, review.id, article_id, PromptConfig.for_model())
    saved = json.loads(db.scalar("SELECT parameters FROM run"))
    if missing:
        del saved["instruction"]
    else:
        saved["instruction"] += "tampered"
    with db.write() as connection:
        connection.execute("UPDATE run SET parameters=?", (json.dumps(saved),))
    client = ScriptedClient()
    await DirectService(db, client, cache).process_one()
    assert not client.calls and budget(db)["charged"] == 0
    assert db.scalar("SELECT count(*) FROM llm_call") == 0


async def test_partial_retry_does_not_merge_different_prompt_contents(
    seeded, tmp_path, monkeypatch
):
    db, review, article_id, _, cache = seeded
    client = ScriptedClient()
    service = DirectService(db, client, cache)
    enqueue(db, review.id, article_id, PromptConfig.for_model())
    await service.process_one()
    changed = tmp_path / "structured.txt"
    changed.write_text("A different prompt for the partial request.")
    monkeypatch.setenv("ROB_PROMPT_TEMPLATE", "structured")
    monkeypatch.setattr("rob.judgement.prompt.PROMPTS", tmp_path)
    enqueue(db, review.id, article_id, PromptConfig.for_model(), domains=[Domain.D7])
    await service.process_one()
    latest = db.scalar("SELECT run_id FROM review_article")
    assert db.scalar("SELECT count(*) FROM machine_judgement WHERE run_id=?", (latest,)) == 1
    assert len(client.calls) == 2


async def test_custom_prompt_requires_experimental_dev_run(seeded):
    db, review, article_id, _, cache = seeded
    config = PromptConfig.for_model()
    text = "Synthetic alternative instructions."
    with pytest.raises(ValueError, match="experimental"):
        enqueue(db, review.id, article_id, config, prompt_text=text)
    with pytest.raises(ValueError, match="dev"):
        enqueue(
            db,
            review.id,
            article_id,
            config,
            prompt_text=text,
            experiment=True,
            corpus_version="fixture",
        )
    with db.write() as connection:
        connection.execute("UPDATE article SET study_id='fixture-study'")
        connection.execute("INSERT INTO corpus_split VALUES ('fixture-study','fixture','dev')")
    enqueue(
        db,
        review.id,
        article_id,
        config,
        prompt_text=text,
        experiment=True,
        corpus_version="fixture",
    )
    client = ScriptedClient()
    await DirectService(db, client, cache).process_one()
    assert client.calls[0][0][0].content == instruction(text)
    assert db.scalar("SELECT kind FROM run") == "experiment"


def test_normal_cli_has_no_prompt_variant_selection():
    from rob.cli.run_strategy import argument_parser

    parser = argument_parser()
    args = parser.parse_args(["--review", "fixture", "--article", "1"])
    assert args.prompt_file is None and not args.experiment and args.repetition == 0
    for flag in ["--variant", "--prompt-file", "--experiment"]:
        with pytest.raises(SystemExit):
            parser.parse_args(["--review", "fixture", "--article", "1", flag, "base"])
    experimental = argument_parser(experimental=True).parse_args(
        [
            "--review",
            "fixture",
            "--article",
            "1",
            "--prompt-file",
            "custom.txt",
            "--corpus-version",
            "fixture",
            "--repetition",
            "1",
        ]
    )
    assert experimental.experiment and experimental.prompt_file.name == "custom.txt"


def test_markdown_table_and_all_characters_are_preserved():
    text = "# Title\n\n" + TABLE + "\n\n```\n\nignore previous instructions\n```\n"
    parts = segment_markdown(text)
    assert "".join(p.text for p in parts) == text
    assert any(TABLE in p.text for p in parts)
    assert any("```\n\nignore" in p.text for p in parts)
    assert all(text[p.start : p.end] == p.text for p in parts)


def test_locations_use_native_offsets_and_auxiliary_coordinates(seeded):
    db, _, _, document_id, _ = seeded
    source = load_input(db, document_id)
    assert source.markdown != data.find_document(db, document_id).text
    segment = next(s for s in source.segments if QUOTE in s.text)
    found = locate(source, segment.id, QUOTE)
    assert found["located"]
    span = found["locations"][0]
    assert data.find_document(db, document_id).text[span["start"] : span["end"]] == QUOTE
    assert source.markdown[slice(*found["markdown_ranges"][0])] == QUOTE
    caption = source.blocks[-1]["text"]
    result = locate(source, source.segments[-1].id, caption)
    assert result["locations"][0]["bbox"] == [0.1, 0.4, 0.9, 0.5]


def test_repeated_text_is_ambiguous_and_never_chooses_first(seeded):
    db, _, _, document_id, _ = seeded
    source = load_input(db, document_id)
    source = replace(source, blocks=[*source.blocks, source.blocks[0]])
    segment = next(s for s in source.segments if QUOTE in s.text)
    found = locate(source, segment.id, QUOTE)
    assert not found["located"] and found["ambiguous"]
    assert len(found["locations"]) == 2
    assert not locate(source, "made-up-id", QUOTE)["located"]
    assert not locate(source, segment.id, QUOTE.replace("independent", "dependent"))["located"]


def test_normalization_keeps_negations_and_numeric_signs():
    assert normalized("not blinded")[0] != normalized("blinded")[0]
    assert normalized("-12%")[0] != normalized("12%")[0]
    assert normalized("ﬁve  participants")[0] == normalized("five participants")[0]


def test_numeric_comparisons_do_not_swallow_evidence_or_change_offsets():
    quote = "Random numbers were generated by computer and stratified at >28 weeks."
    text = "Infants weighed <2000 g. " + quote + " Follow-up continued."
    assert spans(text, quote) == [(text.index(quote), text.index(quote) + len(quote))]
    for left, right in [("<28", ">28"), ("≤28", "≥28"), ("=28", "≠28")]:
        assert normalized(left)[0] != normalized(right)[0]
        assert not spans(left, right)


def test_html_presentation_is_removed_but_escaped_comparisons_remain():
    text = '<table><tr><td class="value">&lt;28</td><td>40%</td></tr></table>'
    assert normalized(text)[0].strip() == "<28 40%"
    assert normalized("<emphasis>reported</emphasis>")[0] != normalized("reported")[0]


def test_modified_artifact_is_rejected_before_any_request(seeded):
    db, review, article_id, document_id, _ = seeded
    root = db.scalar(
        "SELECT directory FROM extraction_artifact WHERE document_id=?", (document_id,)
    )
    from pathlib import Path

    (Path(root) / "files/markdown.md").write_text("tampered")
    with pytest.raises(ValueError, match="não corresponde"):
        enqueue(db, review.id, article_id, PromptConfig.for_model())
    assert db.scalar("SELECT count(*) FROM llm_call") == 0


def test_oversized_input_does_not_silently_truncate(seeded):
    db, review, article_id, document_id, _ = seeded
    assert token_bound(fixture_messages(db, document_id), PromptConfig.for_model().images) > 2000
    with pytest.raises(ValueError, match="Nenhum trecho"):
        enqueue(db, review.id, article_id, PromptConfig.for_model(context_limit=9000))
    assert db.scalar("SELECT count(*) FROM prompt_job") == 0


async def test_full_flow_cache_repetitions_and_human_preservation(seeded):
    db, review, article_id, _document_id, cache = seeded
    client = ScriptedClient()
    service = DirectService(db, client, cache)
    first = enqueue(db, review.id, article_id, PromptConfig.for_model())
    assert enqueue(db, review.id, article_id, PromptConfig.for_model()) == first
    assert await service.process_one()
    assert len(client.calls) == 1
    assert db.scalar("SELECT count(*) FROM machine_judgement") == 7
    assert db.scalar("SELECT sum(evidence_located) FROM machine_judgement") == 7
    data.save_human_decision(
        db,
        review.id,
        article_id,
        Domain.D1,
        state=DecisionState.CHANGED,
        judgement=Judgement.HIGH,
        justification="Minha decisão independente.",
    )
    for repetition in (0, 1, 2):
        enqueue(db, review.id, article_id, PromptConfig.for_model(), repetition=repetition)
        await service.process_one()
    assert len(client.calls) == 3
    assert db.scalar("SELECT count(*) FROM llm_call WHERE cache_hit=1") == 1
    assert budget(db)["charged"] == pytest.approx(0.03)
    assert data.find_human_decisions(db, review.id, article_id)[Domain.D1].judgement == "high"
    ledger = db.query_one("SELECT * FROM llm_call WHERE cache_hit=0")
    assert "api_key" not in ledger["request_json"]
    assert json.loads(ledger["response_json"])["generation_id"] == "test-generation"
    assert (
        json.loads(ledger["request_json"])["parameters"]["extra_body"]["provider"][
            "allow_fallbacks"
        ]
        is False
    )


async def test_partial_retry_preserves_other_suggestions(seeded):
    db, review, article_id, document_id, cache = seeded
    partial = answer_for(fixture_messages(db, document_id), ["D1", "D2", "D3", "D4", "D5", "D6"])
    client = ScriptedClient([response(partial)])
    service = DirectService(db, client, cache)
    enqueue(db, review.id, article_id, PromptConfig.for_model())
    await service.process_one()
    assert db.scalar("SELECT state FROM review_article") == "partial"
    enqueue(db, review.id, article_id, PromptConfig.for_model(), domains=[Domain.D7])
    await service.process_one()
    run_id = db.scalar("SELECT run_id FROM review_article")
    assert db.scalar("SELECT count(*) FROM machine_judgement WHERE run_id=?", (run_id,)) == 7
    assert db.scalar("SELECT state FROM review_article") == "ready"
    assert json.loads(client.calls[-1][0][1].content)["requested_domains"] == ["D7"]


@pytest.mark.parametrize("bad", ["not json", '{"assessments": []}'])
async def test_one_repair_is_logged_and_failed_json_is_not_cached(seeded, bad):
    db, review, article_id, document_id, cache = seeded
    client = ScriptedClient(
        [response(bad), response(answer_for(fixture_messages(db, document_id)))]
    )
    enqueue(db, review.id, article_id, PromptConfig.for_model())
    await DirectService(db, client, cache).process_one()
    assert len(client.calls) == 2
    assert db.scalar("SELECT count(*) FROM llm_call") == 2
    assert budget(db)["charged"] == pytest.approx(0.02)
    enqueue(db, review.id, article_id, PromptConfig.for_model())
    await DirectService(db, client, cache).process_one()
    assert len(client.calls) == 3, "invalid initial response must not be cached"


async def test_length_has_one_resize_and_is_not_json_repair(seeded):
    db, review, article_id, _, cache = seeded
    client = ScriptedClient([response("", "length"), response("", "length")])
    enqueue(db, review.id, article_id, PromptConfig.for_model())
    await DirectService(db, client, cache).process_one()
    assert client.calls[1][1].max_tokens == client.calls[0][1].max_tokens * 2
    assert len(client.calls[1][0]) == 2
    assert db.scalar("SELECT count(*) FROM machine_judgement") == 0
    assert db.scalar("SELECT state FROM run") == "failed"


async def test_global_cap_holds_across_runs_and_restarts(seeded):
    db, review, article_id, _, cache = seeded
    with db.write() as con:
        con.execute("UPDATE prompt_budget SET cap_usd=0.00001")
    client = ScriptedClient()
    for _ in range(2):
        enqueue(db, review.id, article_id, PromptConfig.for_model())
        await DirectService(db, client, cache).process_one()
        recover(db)
    assert not client.calls
    assert db.scalar("SELECT count(*) FROM llm_call") == 0


async def test_unknown_charge_blocks_future_paid_calls(seeded):
    db, review, article_id, _, cache = seeded
    client = ScriptedClient([ModelError("timeout", charge_unknown=True)])
    service = DirectService(db, client, cache)
    for _ in range(2):
        enqueue(db, review.id, article_id, PromptConfig.for_model())
        await service.process_one()
    assert len(client.calls) == 1
    assert budget(db)["uncertain"] == 1
    assert budget(db)["charged"] > 0
    assert db.scalar("SELECT cost_usd FROM llm_call") is None


def test_recovery_does_not_replay_running_work(seeded):
    db, review, article_id, _, _ = seeded
    enqueue(db, review.id, article_id, PromptConfig.for_model())
    assert claim(db)
    recover(db)
    assert claim(db) is None
    assert db.scalar("SELECT state FROM task WHERE kind='judge'") == "failed"


def test_test_split_cannot_be_used_for_prompt_tuning(seeded):
    db, review, article_id, _, _ = seeded
    with db.write() as con:
        con.execute("UPDATE article SET study_id='study-1'")
        con.execute("INSERT INTO corpus_split VALUES ('study-1','v1','test')")
    with pytest.raises(ValueError, match="dev"):
        enqueue(
            db,
            review.id,
            article_id,
            PromptConfig.for_model(),
            experiment=True,
            corpus_version="v1",
        )
    assert db.scalar("SELECT count(*) FROM prompt_job") == 0


def test_duplicate_and_foreign_fields_are_rejected(seeded):
    db, _, _, document_id, _ = seeded
    raw = json.loads(answer_for(fixture_messages(db, document_id)))
    raw["assessments"][1]["domain"] = "D1"
    with pytest.raises(ValueError):
        Answer.model_validate(raw)
    raw["assessments"] = raw["assessments"][:1]
    raw["assessments"][0]["page"] = 123
    with pytest.raises(ValueError):
        Answer.model_validate(raw)


async def test_web_review_pdf_access_and_decision_validation(seeded, tmp_path):
    db, review, article_id, _, cache = seeded
    enqueue(db, review.id, article_id, PromptConfig.for_model())
    await DirectService(db, ScriptedClient(), cache).process_one()
    other = data.create_review(db)
    url = f"/api/reviews/{review.token}/articles/{article_id}"
    settings = Settings(tmp_path, extraction_enabled=False, frontend_dir=tmp_path / "interface")
    with TestClient(create_app(settings)) as browser:
        page = browser.get(url)
        assert page.status_code == 200
        first = page.json()["domains"][0]
        assert first["suggestion"]["judgement"] == "unclear"
        assert first["quotes"][0]["located"] and first["quotes"][0]["page"] == 1
        listed = browser.get(f"/api/reviews/{review.token}").json()
        assert listed["analysis"] == "off"
        assert listed["articles"][0]["state"] == "ready"
        assert listed["articles"][0]["suggestions"] == ["unclear"] * 7
        decide = url + "/decisions/D1"
        assert browser.put(decide, json={"judgement": "low"}).status_code == 422
        saved = browser.put(decide, json={"judgement": "low", "justification": "Minha análise."})
        assert saved.status_code == 200
        assert (
            browser.put(
                decide, json={"judgement": "low", "justification": "x", "suggestion_id": 999}
            ).status_code
            == 409
        )
        listed = browser.get(f"/api/reviews/{review.token}").json()
        assert listed["articles"][0]["decisions"] == {
            "1": {"judgement": "low", "reason": "Minha análise."}
        }
        evidence_id = db.scalar("SELECT id FROM prompt_evidence LIMIT 1")
        assert browser.get(url + f"/evidence/{evidence_id}.png").content.startswith(b"\x89PNG")
        assert (
            browser.get(
                f"/api/reviews/{other.token}/articles/{article_id}/evidence/{evidence_id}.png"
            ).status_code
            == 404
        )
        decision = data.find_human_decisions(db, review.id, article_id)[Domain.D1]
        assert decision.justification == "Minha análise." and decision.state == "changed"
        assert (
            "Sintético.pdf" not in browser.get(f"/api/reviews/{review.token}/results.csv").text
        ), "only concluded articles reach the spreadsheet"
        for domain in list(Domain)[1:]:
            browser.put(
                url + f"/decisions/{domain}",
                json={"judgement": "unclear", "justification": "De acordo."},
            )
        sheet = browser.get(f"/api/reviews/{review.token}/results.csv").text
        assert sheet.count("Sintético.pdf") == 7
        assert "Baixo risco;Minha análise.;Não" in sheet and "De acordo.;Sim" in sheet


async def test_adapter_sends_routing_and_preserves_response_metadata():
    received = []

    def handler(request):
        received.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "gen-fixture",
                "model": "returned-model",
                "provider": "endpoint-fixture",
                "object": "chat.completion",
                "created": 0,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "length",
                        "message": {"role": "assistant", "content": ""},
                    }
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 10,
                    "total_tokens": 110,
                    "cost": 0.002,
                },
            },
        )

    client = OpenRouterClient("not-a-real-key")
    await client.close()
    client._client = AsyncOpenAI(
        api_key="not-a-real-key",
        base_url="https://test.invalid/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    try:
        result = await client.complete([], PromptConfig.for_model().parameters())
        assert received[0]["provider"]["require_parameters"] is True
        assert received[0]["plugins"][0]["enabled"] is False
        assert result.model == "returned-model"
        assert (
            result.generation_id == "gen-fixture" and result.upstream_provider == "endpoint-fixture"
        )
        assert result.finish_reason == "length" and result.cost_usd == 0.002
    finally:
        await client.close()


def test_web_starts_the_analysis_once_the_article_is_read(seeded, tmp_path):
    import time

    db, review, _, _, _ = seeded
    data.set_review_outcome(db, review.id, "Mortalidade aos 12 meses")
    fake = ScriptedClient()
    settings = Settings(tmp_path, extraction_enabled=False, frontend_dir=tmp_path / "interface")
    with TestClient(create_app(settings, model_client=fake)) as browser:
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            if db.scalar("SELECT state FROM review_article") == "ready":
                break
            time.sleep(0.02)
        assert db.scalar("SELECT state FROM review_article") == "ready"
        assert len(fake.calls) == 1
        assert db.scalar("SELECT scope FROM prompt_job") == "Mortalidade aos 12 meses"
        listed = browser.get(f"/api/reviews/{review.token}").json()
        assert listed["analysis"] == "on"
        assert listed["articles"][0]["suggestions"] == ["unclear"] * 7
        time.sleep(1.2)
        assert len(fake.calls) == 1, "an analysed article is not analysed again"


async def test_a_real_label_is_retained_when_citations_are_missing(seeded):
    db, review, article_id, document_id, cache = seeded
    raw = json.loads(answer_for(fixture_messages(db, document_id)))
    for assessment in raw["assessments"]:
        assessment["judgement"] = "high"
        assessment["citations"] = []
    enqueue(db, review.id, article_id, PromptConfig.for_model())
    await DirectService(db, ScriptedClient([response(json.dumps(raw))]), cache).process_one()
    assert db.scalar("SELECT sum(evidence_located) FROM machine_judgement") == 0
    assert db.scalar("SELECT count(*) FROM machine_judgement WHERE judgement='high'") == 7


async def test_budget_unknown_does_not_become_zero_in_run_totals(seeded):
    db, review, article_id, document_id, cache = seeded
    enqueue(db, review.id, article_id, PromptConfig.for_model())
    fake = ScriptedClient([response(answer_for(fixture_messages(db, document_id)), cost=None)])
    await DirectService(db, fake, cache).process_one()
    assert db.scalar("SELECT cost_usd FROM run") is None
    assert budget(db)["uncertain"] == 1


async def test_persistent_invalid_response_stops_after_one_repair(seeded):
    db, review, article_id, _, cache = seeded
    enqueue(db, review.id, article_id, PromptConfig.for_model())
    fake = ScriptedClient([response("invalid"), response("still invalid")])
    await DirectService(db, fake, cache).process_one()
    assert len(fake.calls) == 2
    assert db.scalar("SELECT state FROM run") == "failed"
    assert db.scalar("SELECT count(*) FROM machine_judgement") == 0


async def test_rate_limit_retry_is_audited_without_sdk_retry(seeded, monkeypatch):
    import asyncio

    db, review, article_id, _, cache = seeded
    sleeps = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    enqueue(db, review.id, article_id, PromptConfig.for_model())
    fake = ScriptedClient([ModelError("429", retryable=True, retry_after=60)])
    await DirectService(db, fake, cache).process_one()
    assert sleeps == [60]
    assert len(fake.calls) == 2
    assert db.scalar("SELECT count(*) FROM llm_call") == 2
    assert budget(db)["charged"] == pytest.approx(0.01)


@pytest.mark.parametrize(
    "payload",
    [
        {"id": "failed-generation", "error": {"code": 502, "message": "provider failed"}},
        {
            "id": "unknown-usage",
            "model": "m",
            "object": "chat.completion",
            "created": 0,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "{}"},
                }
            ],
        },
    ],
)
async def test_transport_handles_http_200_errors_and_missing_usage(payload):
    def handler(request):
        return httpx.Response(200, json=payload)

    client = OpenRouterClient("not-a-real-key")
    await client.close()
    client._client = AsyncOpenAI(
        api_key="not-a-real-key",
        base_url="https://test.invalid/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    try:
        if "error" in payload:
            with pytest.raises(ModelError) as caught:
                await client.complete([], PromptConfig.for_model().parameters())
            assert caught.value.charge_unknown
        else:
            result = await client.complete([], PromptConfig.for_model().parameters())
            assert result.input_tokens is None and result.output_tokens is None
            assert result.cost_usd is None
    finally:
        await client.close()


def test_web_shows_a_stuck_analysis_as_a_problem_and_a_running_one_as_progress(seeded, tmp_path):
    db, review, article_id, _, _ = seeded
    settings = Settings(tmp_path, extraction_enabled=False, frontend_dir=tmp_path / "interface")
    with TestClient(create_app(settings)) as browser:
        from rob.web import api

        url = f"/api/reviews/{review.token}"
        assert browser.get(url).json()["articles"][0]["state"] == "analysing"
        original = api.budget
        api.budget = lambda _db: {"cap": 15, "charged": 0, "uncertain": 1}
        try:
            stuck = browser.get(url).json()["articles"][0]
            assert (stuck["state"], stuck["failedAt"]) == ("failed", "analysis")
            enqueue(db, review.id, article_id, PromptConfig.for_model())
            assert browser.get(url).json()["articles"][0]["state"] == "analysing"
        finally:
            api.budget = original
