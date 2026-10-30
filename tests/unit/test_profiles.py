"""Profile isolation and offline execution across synthetic OpenRouter models."""

import json

import httpx2 as httpx
import pytest
import yaml
from openai import AsyncOpenAI
from pydantic import ValidationError
from test_judgement import ScriptedClient, answer_for, response
from test_judgement import seeded as seeded
from test_multimodal import illustrated as illustrated
from test_multimodal import prepared

from rob.judgement.config import PromptConfig
from rob.judgement.service import DirectService, budget, enqueue
from rob.model.budget import token_bound
from rob.model.cache import CachedClient, UndeclaredRepetitionError
from rob.model.client import OpenRouterClient, Parameters
from rob.model.cost import Price


@pytest.fixture
def catalog(tmp_path):
    # Deliberately fictitious models and prices, never sent over the network.
    profiles = {
        "fixture/vision-a": {
            "profile_version": "fixture-a-v1",
            "endpoint": "fixture-provider-a",
            "context_limit": 200000,
            "output_limit": 5000,
            "max_tokens": 3000,
            "input_price": 2.0,
            "output_price": 6.0,
            "temperature": None,
            "json_mode": False,
            "reasoning_mode": "omit",
            "reasoning_tokens": None,
            "reasoning_effort": None,
            "images": {"supported": True, "estimator": "fixed_v1", "tokens_per_image": 3000},
        },
        "fixture/vision-b": {
            "profile_version": "fixture-b-v2",
            "endpoint": "fixture-provider-b",
            "context_limit": 300000,
            "output_limit": 12000,
            "max_tokens": 6000,
            "input_price": 3.0,
            "output_price": 9.0,
            "temperature": 0.4,
            "json_mode": True,
            "reasoning_mode": "effort",
            "reasoning_tokens": None,
            "reasoning_effort": "low",
            "images": {"supported": True, "estimator": "fixed_v1", "tokens_per_image": 4000},
        },
    }
    path = tmp_path / "profiles.yaml"
    path.write_text(yaml.safe_dump(profiles))
    return path


def test_initial_profile_requests_schema_without_changing_generation_parameters():
    config = PromptConfig.for_model()
    params = config.parameters()
    assert params.model == "google/gemini-2.5-flash"
    assert params.temperature == 0 and params.max_tokens == 8192
    assert params.response_format["type"] == "json_schema"
    assert params.response_format["json_schema"]["strict"] is True
    assert params.response_format["json_schema"]["schema"] == config.output_schema
    assert params.extra_body["reasoning"] == {"max_tokens": 1024, "exclude": True}
    assert params.extra_body["provider"]["allow_fallbacks"] is False
    assert params.extra_body["plugins"] == [{"id": "context-compression", "enabled": False}]
    assert config.images.estimator == "gemini_2_5_v1"


def test_snapshot_pins_schema_and_restores_legacy_json_mode(monkeypatch):
    config = PromptConfig.for_model()
    snapshot = json.dumps(config.snapshot())
    monkeypatch.setattr("rob.judgement.config.api_response_schema", lambda: {"changed": True})
    restored = PromptConfig.restore(snapshot)
    assert restored.parameters() == config.parameters()
    legacy = config.snapshot()
    legacy.pop("structured_outputs")
    legacy.pop("output_schema")
    assert PromptConfig.restore(json.dumps(legacy)).parameters().response_format == {
        "type": "json_object"
    }
    broken = config.snapshot()
    broken.pop("output_schema")
    with pytest.raises(ValidationError, match="schema registrado"):
        PromptConfig.restore(json.dumps(broken))


def test_schema_mode_requires_json_and_has_a_distinct_cache_key():
    from rob.model.cache import cache_key

    schema = PromptConfig.for_model()
    legacy = PromptConfig.for_model(structured_outputs=False)
    assert cache_key("openrouter", [], schema.parameters(), 0) != cache_key(
        "openrouter", [], legacy.parameters(), 0
    )
    with pytest.raises(ValidationError, match="json_mode"):
        PromptConfig.for_model(json_mode=False)


def test_schema_is_included_in_request_reservation():
    config = PromptConfig.for_model()
    response_format = config.parameters().response_format
    bound = token_bound([], config.images, response_format=response_format)
    assert bound - token_bound([], config.images) == len(
        json.dumps(response_format, ensure_ascii=False).encode("utf-8")
    )


def test_environment_selects_complete_profile_without_initial_model_defaults(catalog, monkeypatch):
    # Clear inherited local configuration so this remains an isolated offline test.
    import os

    for key in list(os.environ):
        if key.startswith("ROB_PROMPT_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("ROB_PROMPT_MODEL", "fixture/vision-a")
    monkeypatch.setenv("ROB_PROMPT_PROFILES_FILE", str(catalog))
    config = PromptConfig.from_environment()
    assert config.endpoint == "fixture-provider-a" and config.input_price == 2.0
    assert config.temperature is None and config.reasoning_tokens is None
    monkeypatch.setenv("ROB_PROMPT_MAX_TOKENS", "4000")
    assert PromptConfig.from_environment().max_tokens == 4000
    monkeypatch.setenv("ROB_PROMPT_MODEL", "missing/model")
    with pytest.raises(ValueError, match="sem perfil"):
        PromptConfig.from_environment()


@pytest.mark.parametrize(
    "changes",
    [
        {"input_price": -1.0},
        {"output_price": float("nan")},
        {"max_tokens": 5001},
        {"reasoning_tokens": 100},
        {"reasoning_mode": "effort"},
        {"images": {"supported": True, "estimator": "fixed_v1"}},
        {"images": {"supported": False, "estimator": "gemini_2_5_v1"}},
        {"images": {"supported": True, "estimator": "unknown"}},
    ],
)
def test_invalid_profiles_fail_locally(catalog, changes):
    with pytest.raises(ValidationError):
        PromptConfig.for_model("fixture/vision-a", catalog=catalog, **changes)


def test_incomplete_profile_does_not_inherit_gemini_settings(catalog):
    catalog.write_text("fixture/incomplete:\n  endpoint: fixture-provider\n")
    with pytest.raises(ValidationError):
        PromptConfig.for_model("fixture/incomplete", catalog=catalog)


@pytest.mark.parametrize("supported", [True, False])
def test_unsupported_images_or_missing_rule_fail_before_queue(illustrated, catalog, supported):
    (db, review, article_id, _, _), _ = illustrated
    config = PromptConfig.for_model(
        "fixture/vision-a",
        catalog=catalog,
        images={"supported": supported, "estimator": "unconfigured"},
    )
    with pytest.raises(ValueError, match="imagens"):
        enqueue(db, review.id, article_id, config)
    assert db.scalar("SELECT count(*) FROM prompt_job") == 0
    assert db.scalar("SELECT count(*) FROM llm_call") == 0


@pytest.mark.parametrize("schema_mode", [False, True])
async def test_two_models_share_flow_but_keep_parameters_prices_and_cache_separate(
    illustrated, catalog, schema_mode
):
    (db, review, article_id, _, cache), _ = illustrated
    _, items = prepared(illustrated)
    first = PromptConfig.for_model("fixture/vision-a", catalog=catalog)
    second = PromptConfig.for_model(
        "fixture/vision-b", catalog=catalog, structured_outputs=schema_mode
    )
    assert token_bound(items, second.images) - token_bound(items, first.images) == 2000
    requests = []

    def handler(request):
        payload = json.loads(request.content)
        requests.append(payload)
        return httpx.Response(
            200,
            json={
                "id": f"fixture-{len(requests)}",
                "model": payload["model"],
                "object": "chat.completion",
                "created": 0,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": answer_for(items)},
                    }
                ],
                # Missing provider charge exercises each job's pinned fallback price.
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            },
        )

    client = OpenRouterClient("fixture-key", prices={first.model: Price(999, 999, 100)})
    await client.close()
    client._client = AsyncOpenAI(
        api_key="fixture-key",
        base_url="https://test.invalid/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    try:
        service = DirectService(db, client, cache)
        enqueue(db, review.id, article_id, first)
        # Queued requests must not reread a modified or deleted catalog.
        catalog.unlink()
        await service.process_one()
        for config in (second, first):
            enqueue(db, review.id, article_id, config)
            await service.process_one()
        assert len(requests) == 2
        a, b = requests
        assert a["messages"] == b["messages"]
        assert "temperature" not in a and "response_format" not in a and "reasoning" not in a
        assert b["temperature"] == 0.4
        assert b["response_format"] == second.parameters().response_format
        assert b["reasoning"] == {"effort": "low", "exclude": True}
        assert a["provider"]["only"] == [first.endpoint]
        assert b["provider"]["only"] == [second.endpoint]
        assert "price_override" not in a and "price_override" not in b
        assert db.scalar("SELECT count(*) FROM machine_judgement") == 21
        assert db.scalar("SELECT sum(cache_hit) FROM llm_call") == 1
        assert budget(db)["charged"] == pytest.approx(
            first.price.cost(100, 20) + second.price.cost(100, 20)
        )
        snapshot = json.loads(
            db.scalar("SELECT config_json FROM prompt_job ORDER BY task_id LIMIT 1")
        )
        assert snapshot == first.snapshot()
    finally:
        await client.close()


async def test_output_retry_respects_profile_ceiling(seeded, catalog):
    db, review, article_id, _, cache = seeded
    config = PromptConfig.for_model("fixture/vision-a", catalog=catalog)
    client = ScriptedClient([response("", "length"), response("", "length")])
    enqueue(db, review.id, article_id, config)
    await DirectService(db, client, cache).process_one()
    assert [params.max_tokens for _, params in client.calls] == [3000, 5000]


async def test_alternative_profile_uses_shared_budget_before_dispatch(illustrated, catalog):
    (db, review, article_id, _, cache), _ = illustrated
    config = PromptConfig.for_model("fixture/vision-a", catalog=catalog)
    with db.write() as connection:
        connection.execute("UPDATE prompt_budget SET cap_usd=0.00001")
    client = ScriptedClient()
    enqueue(db, review.id, article_id, config)
    await DirectService(db, client, cache).process_one()
    assert not client.calls and db.scalar("SELECT count(*) FROM llm_call") == 0
    assert budget(db)["charged"] == 0


async def test_legacy_pending_job_requires_rescheduling_without_paid_call(seeded):
    db, review, article_id, _, cache = seeded
    enqueue(db, review.id, article_id, PromptConfig.for_model())
    with db.write() as connection:
        connection.execute("UPDATE prompt_job SET config_json=?", ('{"model":"legacy"}',))
    client = ScriptedClient()
    await DirectService(db, client, cache).process_one()
    assert not client.calls and budget(db)["charged"] == 0
    assert "configuração antiga" in db.scalar("SELECT error FROM task WHERE kind='judge'")


async def test_omitted_temperature_still_requires_explicit_experimental_repetition(seeded):
    _, _, _, _, cache = seeded
    client = CachedClient(ScriptedClient(), cache)
    with pytest.raises(UndeclaredRepetitionError):
        await client.complete([], Parameters(model="fixture", temperature=None))
