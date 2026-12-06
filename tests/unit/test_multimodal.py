"""Offline image attachment, provenance, accounting and human-review regressions."""

import base64
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import httpx2 as httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient
from openai import AsyncOpenAI
from test_judgement import ScriptedClient, answer_for, response
from test_judgement import seeded as seeded

from rob.domain import Domain
from rob.extraction.artifacts import read_artifacts, save_json, sha256
from rob.judgement.config import PromptConfig
from rob.judgement.images import load_images, locate_image
from rob.judgement.input import ArticleInput, load_input
from rob.judgement.prompt import messages
from rob.judgement.service import DirectService, budget, enqueue
from rob.model.budget import token_bound
from rob.model.cache import cache_key
from rob.model.client import OpenRouterClient
from rob.model.profiles import ImagePolicy
from rob.web.app import Settings, create_app


@pytest.fixture
def illustrated(seeded):
    db, _, _, document_id, _ = seeded
    root = Path(
        db.scalar("SELECT directory FROM extraction_artifact WHERE document_id=?", (document_id,))
    )
    folder = root / "files/images"
    folder.mkdir()
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 640, 480), False)
    pixmap.clear_with(255)
    payload = pixmap.tobytes("png")
    (folder / "figure.png").write_bytes(payload)
    (folder / "table.png").write_bytes(payload)
    structured_path = root / "files/structured_content.json"
    structured = json.loads(structured_path.read_text())
    structured["pages"][0]["blocks"][1]["image_source"] = "images/table.png"
    structured["pages"][0]["blocks"].append(
        {
            "type": "image",
            "content": "",
            "image_source": "images/figure.png",
            "bbox": [0.1, 0.1, 0.8, 0.8],
        }
    )
    save_json(structured_path, structured)
    extracted = read_artifacts(root / "files", 1)
    provenance = json.loads((root / "provenance.json").read_text())
    provenance["blocks"] = extracted.blocks
    save_json(root / "provenance.json", provenance)
    manifest = {
        "files": {
            str(p.relative_to(root)): {"sha256": sha256(p), "bytes": p.stat().st_size}
            for p in root.rglob("*")
            if p.is_file() and p.name != "manifest.json"
        }
    }
    save_json(root / "manifest.json", manifest)
    with db.write() as connection:
        connection.execute(
            "UPDATE extraction_artifact SET manifest_sha256=? WHERE document_id=?",
            (sha256(root / "manifest.json"), document_id),
        )
    return seeded, root


def prepared(illustrated):
    (db, _, _, document_id, _), _root = illustrated
    article = load_input(db, document_id)
    return article, messages(article, "", list(Domain))


def test_all_preserved_images_are_sent_without_rewriting_markdown(illustrated):
    article, items = prepared(illustrated)
    _, root = illustrated
    assert len(article.images) == 2
    assert article.markdown == (root / "files/markdown.md").read_text()
    assert "images/table.png" not in article.markdown
    assert ArticleInput.restore(article.snapshot()) == article
    payload = items[1].as_payload()["content"]
    assert payload[0]["type"] == "text"
    refs = json.loads(payload[0]["text"])["images"]
    assert all("bbox" not in origin for ref in refs for origin in ref["origins"])
    encoded_images = [part["image_url"]["url"] for part in payload if part["type"] == "image_url"]
    assert len(encoded_images) == 2
    for image, encoded in zip(article.images, encoded_images, strict=True):
        assert base64.b64decode(encoded.split(",", 1)[1]) == Path(image.path).read_bytes()


def test_image_bytes_affect_cache_and_image_tokens_affect_budget(illustrated):
    _, items = prepared(illustrated)
    params = PromptConfig.for_model().parameters()
    original = cache_key("openrouter", items, params, 0)
    attachment = items[1].images[0]
    changed = replace(
        items[1], images=(replace(attachment, data=b"different"), *items[1].images[1:])
    )
    assert original != cache_key("openrouter", [items[0], changed], params, 0)
    text_only = [replace(m, images=()) for m in items]
    assert token_bound(items, PromptConfig.for_model().images) > token_bound(
        text_only, PromptConfig.for_model().images
    )
    assert "data:image" not in json.dumps(items[1].as_record())
    with pytest.raises(ValueError, match="orçamento de imagens"):
        token_bound(items, ImagePolicy(supported=True, estimator="unconfigured"))


@pytest.mark.parametrize("failure", ["changed", "missing"])
async def test_images_are_rechecked_after_enqueue_before_any_paid_call(illustrated, failure):
    (db, review, article_id, _, cache), _root = illustrated
    article, _ = prepared(illustrated)
    enqueue(db, review.id, article_id, PromptConfig.for_model())
    path = Path(article.images[0].path)
    if failure == "changed":
        payload = path.read_bytes()
        path.write_bytes(payload[:-1] + bytes([payload[-1] ^ 1]))
    else:
        path.unlink()
    fake = ScriptedClient()
    await DirectService(db, fake, cache).process_one()
    assert not fake.calls
    assert db.scalar("SELECT count(*) FROM llm_call") == 0
    assert budget(db)["charged"] == 0


def test_image_size_and_path_limits_do_not_silently_drop_assets(illustrated, monkeypatch):
    (db, review, article_id, _, _), root = illustrated
    monkeypatch.setattr("rob.judgement.images.MAX_IMAGE_BYTES", 1)
    with pytest.raises(ValueError, match="10 MiB"):
        enqueue(db, review.id, article_id, PromptConfig.for_model())
    assert db.scalar("SELECT count(*) FROM prompt_job") == 0
    with pytest.raises(ValueError, match="artefatos preservados"):
        load_images(
            root,
            {"files": {}},
            [
                {
                    "image_source": "../../../outside.png",
                    "native_file": "structured_content.json",
                    "page": 1,
                    "locator": "/pages/0/blocks/0",
                    "type": "image",
                }
            ],
        )


def test_visual_reference_without_coordinates_and_ambiguous_origins(illustrated):
    article, _ = prepared(illustrated)
    table = article.images[0]
    found = locate_image(article.images, table.id, "Synthetic observation")
    assert found["located"] and found["locations"][0]["bbox"] is None
    assert found["quote"] is None and found["support"] == "not_assessed"
    repeated = replace(table, locations=table.locations * 2)
    ambiguous = locate_image([repeated], repeated.id, "Synthetic observation")
    assert ambiguous["ambiguous"] and not ambiguous["located"]


@pytest.mark.parametrize("name", ["orphan.gif", "disguised.png"])
def test_unsupported_or_mislabeled_assets_are_not_silently_omitted(illustrated, name):
    _, root = illustrated
    path = root / "files/images" / name
    path.write_bytes(b"GIF89a")
    manifest = {"files": {str(path.relative_to(root)): {"sha256": sha256(path)}}}
    with pytest.raises(ValueError, match=r"[Ff]ormato"):
        load_images(root, manifest, [])


def test_images_can_exceed_context_even_when_text_fits(illustrated):
    (db, review, article_id, _, _), _root = illustrated
    _, items = prepared(illustrated)
    text_only = [replace(message, images=()) for message in items]
    config = PromptConfig.for_model(
        context_limit=token_bound(text_only, PromptConfig.for_model().images) + 8192
    )
    with pytest.raises(ValueError, match="excede o contexto"):
        enqueue(db, review.id, article_id, config)
    assert db.scalar("SELECT count(*) FROM prompt_job") == 0


async def test_visual_evidence_is_published_cached_and_displayed_separately(illustrated, tmp_path):
    (db, review, article_id, _, cache), _root = illustrated
    article, items = prepared(illustrated)
    raw = json.loads(answer_for(items))
    raw["assessments"][0]["citations"] = []
    raw["assessments"][0]["visual_evidence"] = [
        {
            "image_id": article.images[1].id,
            "observation": "Observação visual sintética.",
        }
    ]
    fake = ScriptedClient([response(json.dumps(raw))])
    service = DirectService(db, fake, cache)
    enqueue(db, review.id, article_id, PromptConfig.for_model())
    await service.process_one()
    assert db.scalar("SELECT count(*) FROM machine_judgement") == 7
    stored = db.query_one("SELECT * FROM machine_judgement WHERE domain='D1'")
    assert stored["quote"] is None and stored["start_char"] is None
    evidence_row = db.query_one(
        "SELECT * FROM prompt_evidence WHERE machine_judgement_id=?", (stored["id"],)
    )
    assert json.loads(evidence_row["evidence_json"])["kind"] == "visual"
    request = db.scalar("SELECT request_json FROM llm_call")
    assert "data:image" not in request and article.images[0].sha256 in request
    settings = Settings(
        data_dir=tmp_path, extraction_enabled=False, frontend_dir=tmp_path / "interface"
    )
    with TestClient(create_app(settings)) as web:
        url = f"/api/reviews/{review.token}/articles/{article_id}"
        quote = web.get(url).json()["domains"][0]["quotes"][0]
        assert quote["kind"] == "visual" and quote["text"] == "Observação visual sintética."
        assert web.get(url + f"/evidence/{evidence_row['id']}.png").status_code == 200
        assert (
            web.get(
                f"/api/reviews/invalid/articles/{article_id}/evidence/{evidence_row['id']}.png"
            ).status_code
            == 404
        )
    enqueue(db, review.id, article_id, PromptConfig.for_model())
    await service.process_one()
    assert len(fake.calls) == 1 and budget(db)["charged"] == pytest.approx(0.01)


async def test_invented_image_id_uses_bounded_repair(illustrated):
    (db, review, article_id, _, cache), _root = illustrated
    _, items = prepared(illustrated)
    raw = json.loads(answer_for(items))
    raw["assessments"][0]["visual_evidence"] = [{"image_id": "invented", "observation": "x"}]
    fake = ScriptedClient([response(json.dumps(raw)), response(json.dumps(raw))])
    enqueue(db, review.id, article_id, PromptConfig.for_model())
    await DirectService(db, fake, cache).process_one()
    assert len(fake.calls) == 2 and db.scalar("SELECT count(*) FROM machine_judgement") == 0


async def test_transport_sends_actual_image_parts(illustrated):
    article, items = prepared(illustrated)
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "gen-images",
                "model": "fixture",
                "object": "chat.completion",
                "created": 0,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": answer_for(items)},
                    }
                ],
                "usage": {
                    "prompt_tokens": 5000,
                    "completion_tokens": 1000,
                    "total_tokens": 6000,
                    "cost": 0.01,
                },
            },
        )

    client = OpenRouterClient("fixture-key", prices={})
    await client.close()
    client._client = AsyncOpenAI(
        api_key="fixture-key",
        base_url="https://test.invalid/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    try:
        await client.complete(items, PromptConfig.for_model().parameters())
        content = requests[0]["messages"][1]["content"]
        encoded = [p["image_url"]["url"] for p in content if p["type"] == "image_url"]
        assert len(encoded) == 2
        assert (
            hashlib.sha256(base64.b64decode(encoded[0].split(",", 1)[1])).hexdigest()
            == article.images[0].sha256
        )
    finally:
        await client.close()
