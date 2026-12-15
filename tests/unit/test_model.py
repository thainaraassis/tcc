"""Tests for the model port: cost, retry, cache key and the cache wrapper."""

from __future__ import annotations

import json
import random
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path

import httpx2 as httpx
import pytest
from openai import AsyncOpenAI

from rob.model.cache import (
    CachedClient,
    CacheStore,
    UndeclaredRepetitionError,
    cache_key,
    canonical_json,
)
from rob.model.client import (
    Message,
    ModelError,
    ModelResponse,
    OpenRouterClient,
    Parameters,
    RecordedClient,
    RetryingClient,
)
from rob.model.cost import CostSource, Price, estimate_cost, load_prices

MESSAGES = [
    Message("system", "Você avalia risco de viés."),
    Message("user", "Participants and investigators were not informed."),
]
PARAMS = Parameters(model="a/b", temperature=0.0)


@dataclass
class CountingClient:
    """A client that answers from a script and counts how often it is called."""

    provider: str = "fake"
    answers: list[ModelResponse | ModelError] = field(default_factory=list)
    calls: int = 0

    async def complete(self, messages: Sequence[Message], params: Parameters) -> ModelResponse:
        self.calls += 1
        answer = self.answers.pop(0) if self.answers else response("ok")
        if isinstance(answer, ModelError):
            raise answer
        return answer


def response(text: str, *, cost: float | None = 0.01) -> ModelResponse:
    return ModelResponse(
        text=text,
        input_tokens=1000,
        output_tokens=100,
        cost_usd=cost,
        cost_source=CostSource.TABLE,
        latency_ms=250,
        model="a/b",
    )


@pytest.fixture
def store(tmp_path: Path) -> Iterator[CacheStore]:
    cache = CacheStore(tmp_path / "cache.sqlite3")
    yield cache
    cache.close()


# ---------------------------------------------------------------- cost


def test_the_shipped_price_table_parses() -> None:
    prices = load_prices()
    assert prices, "prices.yaml must at least carry the local entry"
    for model, price in prices.items():
        assert price.context_limit > 0, model


def test_cost_is_per_million_tokens() -> None:
    prices = {"a/b": Price(input_usd_per_million=3.0, output_usd_per_million=15.0, context_limit=1)}
    cost, source = estimate_cost("a/b", 1_000_000, 1_000_000, prices)
    assert cost == pytest.approx(18.0)
    assert source is CostSource.TABLE


def test_an_unlisted_model_is_unknown_and_not_free() -> None:
    """A silent zero would understate MS-06; `unknown` says the table missed it."""
    cost, source = estimate_cost("nao/listado", 1000, 100, {})
    assert cost is None
    assert source is CostSource.UNKNOWN


# ---------------------------------------------------------------- cache key


def test_the_key_is_stable_across_dict_ordering() -> None:
    one = Parameters(model="a/b", temperature=0.0, top_p=0.9, response_format={"x": 1, "y": 2})
    two = Parameters(model="a/b", temperature=0.0, top_p=0.9, response_format={"y": 2, "x": 1})
    assert cache_key("p", MESSAGES, one, 0) == cache_key("p", MESSAGES, two, 0)


def test_the_key_moves_with_anything_that_changes_the_answer() -> None:
    base = cache_key("p", MESSAGES, PARAMS, 0)
    assert base != cache_key("outro", MESSAGES, PARAMS, 0)
    assert base != cache_key("p", [*MESSAGES, Message("user", "mais")], PARAMS, 0)
    assert base != cache_key("p", MESSAGES, Parameters(model="c/d"), 0)
    assert base != cache_key("p", MESSAGES, Parameters(model="a/b", seed=7), 0)


def test_repetition_splits_the_key() -> None:
    """Rule 4 of EXPERIMENTOS.md: identical runs must be separate samples."""
    keys = {cache_key("p", MESSAGES, PARAMS, r) for r in (0, 1, 2)}
    assert len(keys) == 3


def test_canonical_json_is_compact_and_sorted() -> None:
    assert canonical_json({"b": 1, "a": "ç"}) == '{"a":"ç","b":1}'


# ---------------------------------------------------------------- cache


async def test_a_second_identical_call_costs_nothing(store: CacheStore) -> None:
    inner = CountingClient()
    client = CachedClient(inner=inner, store=store)

    first = await client.complete(MESSAGES, PARAMS)
    second = await client.complete(MESSAGES, PARAMS)

    assert inner.calls == 1
    assert first.cache_hit is False
    assert second.cache_hit is True
    assert second.text == first.text
    assert second.cost_usd == 0.0, "a hit is free; what it avoided is recorded separately"


async def test_the_cache_does_not_confuse_two_repetitions(store: CacheStore) -> None:
    inner = CountingClient(answers=[response("um"), response("dois")])
    sampling = Parameters(model="a/b", temperature=0.7)

    first = await CachedClient(inner=inner, store=store, repetition=0).complete(MESSAGES, sampling)
    second = await CachedClient(inner=inner, store=store, repetition=1).complete(MESSAGES, sampling)

    assert inner.calls == 2
    assert (first.text, second.text) == ("um", "dois")


async def test_sampling_without_declaring_a_repetition_is_refused(store: CacheStore) -> None:
    """Loud failure beats a variance of zero nobody questions."""
    client = CachedClient(inner=CountingClient(), store=store)
    with pytest.raises(UndeclaredRepetitionError, match="variance"):
        await client.complete(MESSAGES, Parameters(model="a/b", temperature=0.7))


async def test_temperature_zero_needs_no_repetition(store: CacheStore) -> None:
    client = CachedClient(inner=CountingClient(), store=store)
    assert (await client.complete(MESSAGES, PARAMS)).text == "ok"


async def test_no_cache_still_writes(store: CacheStore) -> None:
    """`--no-cache` must not make the next run pay for the same call twice."""
    inner = CountingClient(answers=[response("um"), response("dois")])
    await CachedClient(inner=inner, store=store, read=False).complete(MESSAGES, PARAMS)
    again = await CachedClient(inner=inner, store=store).complete(MESSAGES, PARAMS)

    assert inner.calls == 1
    assert again.cache_hit is True
    assert again.text == "um"


async def test_the_cache_survives_reopening(tmp_path: Path) -> None:
    path = tmp_path / "cache.sqlite3"
    first = CacheStore(path)
    inner = CountingClient()
    await CachedClient(inner=inner, store=first).complete(MESSAGES, PARAMS)
    first.close()

    second = CacheStore(path)
    try:
        hit = await CachedClient(inner=inner, store=second).complete(MESSAGES, PARAMS)
    finally:
        second.close()

    assert inner.calls == 1
    assert hit.cache_hit is True


def test_replacing_cache_entry_updates_response_and_indexed_metadata(store: CacheStore) -> None:
    store.put("key", response("first"), "2026-10-18T10:00:00Z")
    updated = replace(
        response("second", cost=0.02),
        model="returned-model",
        generation_id="gen-second",
        upstream_provider="endpoint-second",
        usage={"cost": 0.02},
        input_tokens=2000,
    )
    store.put("key", updated, "2026-10-18T11:00:00Z")
    assert store.get("key") == updated
    row = store._connection.execute("SELECT * FROM llm_cache WHERE key='key'").fetchone()
    assert row["model"] == updated.model
    assert row["input_tokens"] == updated.input_tokens
    assert row["cost_usd"] == updated.cost_usd
    assert row["created_at"] == "2026-10-18T11:00:00Z"


def test_cache_replay_cannot_erase_original_cost(store: CacheStore) -> None:
    original = response("original")
    store.put("key", original, "2026-10-18T10:00:00Z")
    with pytest.raises(ValueError, match="replay"):
        store.put("key", original.as_cached(), "2026-10-18T11:00:00Z")
    assert store.get("key") == original


@pytest.mark.parametrize("reason", ["length", "refusal", "error"])
async def test_cache_wrapper_does_not_reuse_unfinished_responses(store: CacheStore, reason) -> None:
    incomplete = replace(response("partial"), finish_reason=reason)
    inner = CountingClient(answers=[incomplete, response("complete")])
    client = CachedClient(inner, store)
    key = cache_key("fake", MESSAGES, PARAMS, 0)
    assert (await client.complete(MESSAGES, PARAMS)).finish_reason == reason
    assert store.get(key) is None
    # Old cache files may already contain unfinished responses; do not reuse them.
    store.put(key, incomplete, "2026-10-18T10:00:00Z")
    assert (await client.complete(MESSAGES, PARAMS)).text == "complete"
    assert inner.calls == 2
    assert store.get(key).finish_reason == "stop"


async def test_nested_cache_does_not_overwrite_original_generation(store: CacheStore) -> None:
    original = response("original")
    inner = CountingClient(answers=[original.as_cached()])
    key = cache_key("fake", MESSAGES, PARAMS, 0)
    store.put(key, original, "2026-10-18T10:00:00Z")
    result = await CachedClient(inner, store, read=False).complete(MESSAGES, PARAMS)
    assert result.cache_hit and result.cost_usd == 0
    assert store.get(key) == original


async def test_forced_refresh_replaces_existing_cache_entry(store: CacheStore) -> None:
    inner = CountingClient(answers=[response("first"), response("second", cost=0.02)])
    await CachedClient(inner, store).complete(MESSAGES, PARAMS)
    refreshed = await CachedClient(inner, store, read=False).complete(MESSAGES, PARAMS)
    replay = await CachedClient(inner, store).complete(MESSAGES, PARAMS)
    assert refreshed.text == replay.text == "second"
    assert refreshed.cost_usd == 0.02 and replay.cost_usd == 0
    assert inner.calls == 2


def test_invalid_cached_json_raises_instead_of_appearing_absent(store: CacheStore) -> None:
    store._connection.execute("INSERT INTO llm_cache (key,response) VALUES ('bad','invalid')")
    with pytest.raises(json.JSONDecodeError):
        store.get("bad")


@pytest.mark.parametrize("repetition", [-1, 1.5, True])
def test_invalid_cache_repetitions_are_rejected(repetition) -> None:
    with pytest.raises(ValueError, match="repetition"):
        cache_key("fake", MESSAGES, PARAMS, repetition)


def test_nonfinite_request_values_are_not_serialized_as_json() -> None:
    with pytest.raises(ValueError):
        canonical_json({"temperature": float("nan")})


# ---------------------------------------------------------------- retry


async def test_a_retryable_failure_is_retried() -> None:
    inner = CountingClient(
        answers=[
            ModelError("429", retryable=True),
            ModelError("503", retryable=True),
            response("ok"),
        ]
    )
    client = RetryingClient(inner=inner, base_delay_s=0, max_delay_s=0)

    assert (await client.complete(MESSAGES, PARAMS)).text == "ok"
    assert inner.calls == 3


async def test_a_permanent_failure_is_not_retried() -> None:
    """A refusal or a malformed answer is not a network problem."""
    inner = CountingClient(answers=[ModelError("400", retryable=False)])
    client = RetryingClient(inner=inner, base_delay_s=0, max_delay_s=0)

    with pytest.raises(ModelError):
        await client.complete(MESSAGES, PARAMS)
    assert inner.calls == 1


async def test_retries_give_up_and_raise() -> None:
    inner = CountingClient(answers=[ModelError("429", retryable=True)] * 10)
    client = RetryingClient(inner=inner, attempts=3, base_delay_s=0, max_delay_s=0)

    with pytest.raises(ModelError):
        await client.complete(MESSAGES, PARAMS)
    assert inner.calls == 3


async def test_backoff_is_jittered() -> None:
    """Without jitter, fifty articles hit the same 429 and retry in lockstep."""
    delays: list[float] = []

    class RecordingRandom(random.Random):
        def uniform(self, a: float, b: float) -> float:
            delays.append(b)
            return 0.0

    inner = CountingClient(answers=[ModelError("429", retryable=True)] * 3 + [response("ok")])
    client = RetryingClient(inner=inner, attempts=5, base_delay_s=1.0, _random=RecordingRandom())
    await client.complete(MESSAGES, PARAMS)

    assert delays == [1.0, 2.0, 4.0], "the ceiling doubles; the draw inside it is random"


# ---------------------------------------------------------------- recorded


async def test_the_recorded_client_replays() -> None:
    recorded = RecordedClient({RecordedClient.request_key(MESSAGES, PARAMS): response("gravado")})
    assert (await recorded.complete(MESSAGES, PARAMS)).text == "gravado"
    assert len(recorded.calls) == 1


async def test_a_missing_recording_raises_instead_of_inventing() -> None:
    """A test must never pass on an answer nobody recorded."""
    with pytest.raises(ModelError, match="no recording"):
        await RecordedClient({}).complete(MESSAGES, PARAMS)


async def test_the_recorded_client_composes_with_the_cache(store: CacheStore) -> None:
    """§8.2: the recorded client is the cache mechanism with another source."""
    recorded = RecordedClient({RecordedClient.request_key(MESSAGES, PARAMS): response("gravado")})
    client = CachedClient(inner=recorded, store=store)

    await client.complete(MESSAGES, PARAMS)
    second = await client.complete(MESSAGES, PARAMS)

    assert len(recorded.calls) == 1
    assert second.cache_hit is True


async def test_retry_wrapper_stops_when_billing_is_uncertain() -> None:
    inner = CountingClient(answers=[ModelError("unknown", retryable=True, charge_unknown=True)])
    client = RetryingClient(inner, base_delay_s=0)
    with pytest.raises(ModelError):
        await client.complete(MESSAGES, PARAMS)
    assert inner.calls == 1


async def test_retry_wrapper_honors_server_delay(monkeypatch) -> None:
    delays = []

    async def sleep(seconds):
        delays.append(seconds)

    monkeypatch.setattr("rob.model.client.asyncio.sleep", sleep)
    inner = CountingClient(answers=[ModelError("429", retryable=True, retry_after=60)])
    await RetryingClient(inner, base_delay_s=0, max_delay_s=1).complete(MESSAGES, PARAMS)
    assert delays == [60]
    assert inner.calls == 2


@pytest.mark.parametrize(
    "settings", [{"attempts": 0}, {"base_delay_s": -1}, {"max_delay_s": float("inf")}]
)
def test_invalid_retry_settings_are_rejected(settings) -> None:
    with pytest.raises(ValueError):
        RetryingClient(CountingClient(), **settings)


async def test_recordings_distinguish_full_content_instructions_and_parameters() -> None:
    messages = [Message("system", "first instruction"), Message("user", "a" * 60 + "first")]
    recorded = RecordedClient({RecordedClient.request_key(messages, PARAMS): response("first")})
    assert (await recorded.complete(messages, PARAMS)).text == "first"
    for changed_messages, changed_params in [
        ([messages[0], Message("user", "a" * 60 + "second")], PARAMS),
        ([Message("system", "second instruction"), messages[1]], PARAMS),
        (messages, replace(PARAMS, max_tokens=512)),
    ]:
        with pytest.raises(ModelError, match="no recording"):
            await recorded.complete(changed_messages, changed_params)


async def test_recording_directory_preserves_response_metadata(tmp_path) -> None:
    expected = replace(
        response("partial"),
        finish_reason="length",
        generation_id="gen-fixture",
        upstream_provider="test-endpoint",
        usage={"cost": 0.01},
    )
    key = RecordedClient.request_key(MESSAGES, PARAMS)
    (tmp_path / f"{key}.json").write_text(json.dumps(asdict(expected)), encoding="utf-8")
    recorded = RecordedClient.from_directory(tmp_path)
    assert await recorded.complete(MESSAGES, PARAMS) == expected


async def test_recording_missing_usage_stays_unknown(tmp_path) -> None:
    key = RecordedClient.request_key(MESSAGES, PARAMS)
    (tmp_path / f"{key}.json").write_text('{"text": "example"}', encoding="utf-8")
    result = await RecordedClient.from_directory(tmp_path).complete(MESSAGES, PARAMS)
    assert result.input_tokens is None and result.output_tokens is None
    assert result.cost_usd is None and result.cost_source is CostSource.UNKNOWN


def test_cache_key_distinguishes_omitted_and_empty_request_options() -> None:
    original = cache_key("p", MESSAGES, PARAMS, 0)
    assert original != cache_key("p", MESSAGES, replace(PARAMS, response_format={}), 0)
    assert original != cache_key("p", MESSAGES, replace(PARAMS, extra_body={}), 0)


@pytest.mark.parametrize(
    ("header", "delay"),
    [("60", 60), ("-1", 0), ("inf", 0), ("nan", 0), ("invalid", 0), ("date", 60)],
)
async def test_rate_limit_header_is_safe_and_sdk_does_not_retry(header, delay) -> None:
    calls = []
    if header == "date":
        header = format_datetime(datetime.now(UTC) + timedelta(seconds=60), usegmt=True)

    def handler(request):
        calls.append(request)
        return httpx.Response(429, headers={"Retry-After": header}, json={"error": "limited"})

    client = OpenRouterClient("fixture-key", prices={})
    assert client._client.max_retries == 0
    await client.close()
    client._client = AsyncOpenAI(
        api_key="fixture-key",
        base_url="https://test.invalid/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    try:
        with pytest.raises(ModelError) as caught:
            await client.complete(MESSAGES, PARAMS)
        assert caught.value.retryable and not caught.value.charge_unknown
        assert caught.value.retry_after == pytest.approx(delay, abs=2)
        assert len(calls) == 1
    finally:
        await client.close()


@pytest.mark.parametrize("nested", [False, True])
async def test_tool_routing_rejection_is_actionable_without_echoing_provider_body(nested):
    calls = []
    error = {
        "message": "secret-provider-message",
        "code": 404,
        "metadata": {"failed_routing_step": "Filter by Tool Compatibility"},
    }

    def handler(request):
        calls.append(request)
        return httpx.Response(404, json={"error": error} if nested else error)

    client = OpenRouterClient("fixture-key", prices={})
    await client.close()
    client._client = AsyncOpenAI(
        api_key="fixture-key",
        base_url="https://test.invalid/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    try:
        with pytest.raises(ModelError, match="Nenhuma rota aceita") as caught:
            await client.complete(MESSAGES, PARAMS)
        assert not caught.value.retryable
        assert not caught.value.charge_unknown
        assert "secret-provider-message" not in str(caught.value)
        assert len(calls) == 1
    finally:
        await client.close()


@pytest.mark.parametrize(
    "body", [None, "unstructured", {"error": "unstructured"}, {"error": {"metadata": []}}]
)
async def test_unrecognized_http_error_still_uses_safe_generic_message(body):
    client = OpenRouterClient("fixture-key", prices={})
    await client.close()
    client._client = AsyncOpenAI(
        api_key="fixture-key",
        base_url="https://test.invalid/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(lambda request: httpx.Response(404, json=body))
        ),
    )
    try:
        with pytest.raises(ModelError) as caught:
            await client.complete(MESSAGES, PARAMS)
        assert str(caught.value) == "O serviço de análise respondeu com erro HTTP 404."
        assert not caught.value.retryable and not caught.value.charge_unknown
    finally:
        await client.close()
