"""Persist model responses under keys derived from the complete request.

The prompt service uses CacheStore directly: it records each attempt in the
main database and caches a response only after validating the judgement schema.
CachedClient is an optional wrapper for callers without that workflow; it does
not validate RoB answers or enforce a spending budget.

The separate cache.sqlite3 stores reusable responses and their original costs.
The main app.sqlite3 remains the accounting ledger and source of human decisions.
SQLite WAL mode may create sidecar files; use a SQLite backup or close connections
before copying the cache, rather than copying a live database file alone.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final

from rob.data import now
from rob.model.client import Message, ModelClient, ModelResponse, Parameters, ToolCall
from rob.model.cost import CostSource

CACHE_SCHEMA: Final = """
CREATE TABLE IF NOT EXISTS llm_cache (
    key           TEXT PRIMARY KEY,
    response      TEXT NOT NULL,
    model         TEXT,
    input_tokens  INTEGER,
    output_tokens INTEGER,
    cost_usd      REAL,
    created_at    TEXT
);
"""


def canonical_json(value: Any) -> str:
    """Serialize deterministically: sort object keys, preserve list order and Unicode."""
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )


def cache_key(
    provider: str,
    messages: Sequence[Message],
    params: Parameters,
    repetition: int,
) -> str:
    """Identify an exact request and its declared experimental repetition."""

    if type(repetition) is not int or repetition < 0:
        raise ValueError("Cache repetition must be a nonnegative integer")
    return hashlib.sha256(
        canonical_json(
            {
                "provider": provider,
                "messages": [m.as_record() for m in messages],
                "parameters": params.canonical(),
                "repetition": repetition,
            }
        ).encode("utf-8")
    ).hexdigest()


class CacheStore:
    """Read and write full responses in the supplied SQLite cache file."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA journal_mode=WAL")
        self._connection.execute("PRAGMA busy_timeout=5000")
        self._connection.executescript(CACHE_SCHEMA)

    def get(self, key: str) -> ModelResponse | None:
        """Return original generation metadata, or None if the key is absent."""

        row = self._connection.execute(
            "SELECT response FROM llm_cache WHERE key = ?", (key,)
        ).fetchone()
        if row is None:
            return None
        raw = json.loads(row["response"])
        return ModelResponse(
            text=raw["text"],
            input_tokens=raw["input_tokens"],
            output_tokens=raw["output_tokens"],
            cost_usd=raw["cost_usd"],
            cost_source=CostSource(raw["cost_source"]),
            latency_ms=raw["latency_ms"],
            model=raw["model"],
            finish_reason=raw.get("finish_reason", "stop"),
            generation_id=raw.get("generation_id"),
            upstream_provider=raw.get("upstream_provider"),
            usage=raw.get("usage"),
            provider_error=raw.get("provider_error"),
            native_finish_reason=raw.get("native_finish_reason"),
            tool_calls=tuple(ToolCall(**call) for call in raw.get("tool_calls", [])),
            reasoning_details=tuple(raw.get("reasoning_details", [])),
        )

    def put(self, key: str, response: ModelResponse, created_at: str) -> None:
        """Insert or replace an original response, keeping summary columns in sync."""

        if response.cache_hit:
            raise ValueError("A cache replay must not overwrite original generation accounting")
        payload = canonical_json(asdict(response))
        self._connection.execute(
            "INSERT INTO llm_cache"
            " (key, response, model, input_tokens, output_tokens, cost_usd, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)"
            " ON CONFLICT (key) DO UPDATE SET response=excluded.response,model=excluded.model,"
            " input_tokens=excluded.input_tokens,output_tokens=excluded.output_tokens,"
            " cost_usd=excluded.cost_usd,created_at=excluded.created_at",
            (
                key,
                payload,
                response.model,
                response.input_tokens,
                response.output_tokens,
                response.cost_usd,
                created_at,
            ),
        )

    def close(self) -> None:
        """Release the database connection when its owning application shuts down."""
        self._connection.close()


class UndeclaredRepetitionError(Exception):
    """Reject stochastic sampling without a declared repetition in CachedClient."""


@dataclass
class CachedClient:
    """Optional model-client wrapper that reuses normally completed responses."""

    inner: ModelClient
    store: CacheStore
    # Default to repetition 0 only for explicit temperature-zero use. Omission
    # uses provider defaults, so it requires a declared repetition too.
    # Experiments must vary repetitions even at zero to avoid reusing a sample.
    repetition: int | None = None
    read: bool = True
    clock: Callable[[], str] | None = None

    @property
    def provider(self) -> str:
        return self.inner.provider

    async def complete(self, messages: Sequence[Message], params: Parameters) -> ModelResponse:
        if (params.temperature is None or params.temperature > 0) and self.repetition is None:
            raise UndeclaredRepetitionError(
                f"model {params.model} is being sampled at temperature "
                f"{params.temperature} with no repetition declared: identical runs would "
                "collapse into one cache entry and the measured variance would be zero"
            )

        key = cache_key(
            self.provider, messages, params, 0 if self.repetition is None else self.repetition
        )
        if self.read:
            hit = self.store.get(key)
            if hit is not None and hit.finish_reason == "stop":
                return hit.as_cached()

        response = await self.inner.complete(messages, params)
        # Truncated/refused responses are not reusable answers. A nested cache
        # replay must not replace the historical generation cost with zero.
        if response.finish_reason == "stop" and not response.cache_hit:
            self.store.put(key, response, self._now())
        return response

    def _now(self) -> str:
        return self.clock() if self.clock is not None else now()
